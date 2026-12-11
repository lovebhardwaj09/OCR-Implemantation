"""FastAPI OCR service powered by local lightweight PaddleOCR (ONNX) models."""

from __future__ import annotations

import io
import re
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, status
from fastapi.responses import HTMLResponse
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field
from rapidocr_onnxruntime import RapidOCR

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"


@dataclass(frozen=True)
class Settings:
    """Application settings and local OCR model paths."""

    app_title: str = "Lightweight OCR API"
    app_description: str = (
        "Extract text from images (JPG, PNG, WEBP, BMP, TIFF, etc.) into clean JSON "
        "using locally stored PaddleOCR PP-OCRv4 ONNX models."
    )
    app_version: str = "1.0.0"
    models_dir: Path = MODELS_DIR
    det_model_path: Path = MODELS_DIR / "ch_PP-OCRv4_det_infer.onnx"
    cls_model_path: Path = MODELS_DIR / "ch_ppocr_mobile_v2.0_cls_infer.onnx"
    rec_model_path: Path = MODELS_DIR / "ch_PP-OCRv4_rec_infer.onnx"
    max_file_size_bytes: int = 15 * 1024 * 1024  # 15 MB


settings = Settings()

# ---------------------------------------------------------------------------
# Pydantic Schemas (Swagger UI & JSON Response Models)
# ---------------------------------------------------------------------------


class ImageMetadata(BaseModel):
    """Metadata for the uploaded image."""

    format: str = Field(..., examples=["PNG"])
    width: int = Field(..., examples=[1280])
    height: int = Field(..., examples=[720])


class TextLine(BaseModel):
    """A single recognized line of text."""

    index: int = Field(..., description="1-based reading order index.", examples=[1])
    text: str = Field(..., description="Extracted text content.", examples=["Hello World"])
    confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Model confidence score (0 to 1).", examples=[0.9842]
    )
    bounding_box: list[list[int]] | None = Field(
        default=None,
        description="Optional 4-point polygon [[x1,y1], [x2,y2], [x3,y3], [x4,y4]].",
    )


class DocumentRow(BaseModel):
    """A horizontally grouped row preserving document/table layout."""

    row_index: int = Field(..., description="1-based top-to-bottom row index.", examples=[1])
    text: str = Field(
        ...,
        description="Cells on this row joined with column separators.",
        examples=["Name of Student: LOVE BHARDWAJ  |  Enrolment No: QU2201406043"],
    )
    cells: list[str] = Field(
        ...,
        description="Individual column/field chunks ordered left-to-right on this row.",
    )


class OCRResponse(BaseModel):
    """Structured JSON payload returned by the OCR endpoint."""

    success: bool = Field(..., examples=[True])
    filename: str = Field(..., examples=["document.png"])
    image_info: ImageMetadata
    total_lines: int = Field(..., examples=[3])
    total_rows: int = Field(..., examples=[2])
    full_text: str = Field(..., examples=["Row 1\nRow 2"])
    key_values: dict[str, str] = Field(
        default_factory=dict,
        description="Automatically parsed Label: Value pairs found in the document.",
    )
    rows: list[DocumentRow] = Field(
        default_factory=list,
        description="Text grouped by horizontal rows for clean table and form reading.",
    )
    lines: list[TextLine]
    processing_time_ms: float = Field(..., examples=[124.35])


class HealthResponse(BaseModel):
    """Health check response showing loaded local models."""

    status: str = Field(..., examples=["healthy"])
    engine: str = Field(..., examples=["RapidOCR (PaddleOCR PP-OCRv4 ONNX)"])
    models_dir: str
    models_loaded: dict[str, bool]


# ---------------------------------------------------------------------------
# Image Preprocessing Helpers
# ---------------------------------------------------------------------------


def decode_image(raw_bytes: bytes, max_bytes: int) -> tuple[Image.Image, ImageMetadata]:
    """Validate uploaded bytes and normalize the image to RGB with EXIF orientation."""
    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    if len(raw_bytes) > max_bytes:
        max_mb = max_bytes // (1024 * 1024)
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds the {max_mb} MB size limit.",
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as opened:
            image_format = (opened.format or "UNKNOWN").upper()
            normalized = ImageOps.exif_transpose(opened)

            # Composite transparent PNG/WEBP images onto a white background so OCR stays legible.
            if normalized.mode in ("RGBA", "LA") or (
                normalized.mode == "P" and "transparency" in normalized.info
            ):
                rgba = normalized.convert("RGBA")
                background = Image.new("RGB", rgba.size, (255, 255, 255))
                background.paste(rgba, mask=rgba.split()[3])
                rgb_image = background
            else:
                rgb_image = normalized.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or unsupported image file. Please upload JPG, PNG, WEBP, BMP, or TIFF.",
        ) from exc

    metadata = ImageMetadata(
        format=image_format,
        width=rgb_image.width,
        height=rgb_image.height,
    )
    return rgb_image, metadata


# ---------------------------------------------------------------------------
# OCR Engine Service
# ---------------------------------------------------------------------------


@dataclass
class _DetectedBox:
    """Internal spatial representation of one OCR detection for row reconstruction."""

    box: list[list[int]]
    text: str
    confidence: float
    x_left: float
    x_right: float
    y_top: float
    y_bottom: float
    y_center: float
    height: float
    char_width: float


class OCRService:
    """Modular wrapper around RapidOCR using local models in the models/ directory."""

    def __init__(self, cfg: Settings) -> None:
        self.cfg = cfg
        self._engine: RapidOCR | None = None

    def model_presence(self) -> dict[str, bool]:
        """Return availability status for each local ONNX model file."""
        return {
            self.cfg.det_model_path.name: self.cfg.det_model_path.is_file(),
            self.cfg.cls_model_path.name: self.cfg.cls_model_path.is_file(),
            self.cfg.rec_model_path.name: self.cfg.rec_model_path.is_file(),
        }

    def load(self) -> None:
        """Initialize the OCR engine strictly from local model files."""
        missing = [name for name, exists in self.model_presence().items() if not exists]
        if missing:
            raise FileNotFoundError(
                f"Missing OCR model(s) in '{self.cfg.models_dir}': {', '.join(missing)}"
            )

        self._engine = RapidOCR(
            det_model_path=str(self.cfg.det_model_path),
            cls_model_path=str(self.cfg.cls_model_path),
            rec_model_path=str(self.cfg.rec_model_path),
        )

    @property
    def is_ready(self) -> bool:
        return self._engine is not None

    def extract_text(
        self,
        image: Image.Image,
        filename: str,
        metadata: ImageMetadata,
        include_boxes: bool = False,
        min_confidence: float = 0.0,
    ) -> OCRResponse:
        """Run OCR on a normalized RGB PIL image and format the result as JSON."""
        if self._engine is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="OCR engine is not initialized.",
            )

        start = time.perf_counter()
        # RapidOCR expects a BGR numpy array when passed an ndarray directly.
        bgr_array = np.asarray(image)[:, :, ::-1].copy()
        raw_result, _ = self._engine(bgr_array)
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

        detections = self._parse_detections(raw_result, min_confidence=min_confidence)
        grouped_rows = self._group_into_rows(detections)
        rows = self._build_document_rows(grouped_rows)
        key_values = self._extract_key_values(rows)
        lines = self._format_lines(grouped_rows, include_boxes=include_boxes)
        full_text = "\n".join(row.text for row in rows)

        return OCRResponse(
            success=True,
            filename=filename,
            image_info=metadata,
            total_lines=len(lines),
            total_rows=len(rows),
            full_text=full_text,
            key_values=key_values,
            rows=rows,
            lines=lines,
            processing_time_ms=elapsed_ms,
        )

    @staticmethod
    def _parse_detections(
        raw_result: list[Any] | None, min_confidence: float
    ) -> list[_DetectedBox]:
        if not raw_result:
            return []

        detections: list[_DetectedBox] = []
        for item in raw_result:
            box, text, score = item[0], str(item[1]).strip(), float(item[2])
            if not text or score < min_confidence:
                continue

            xs = [float(p[0]) for p in box]
            ys = [float(p[1]) for p in box]
            x_left, x_right = min(xs), max(xs)
            y_top, y_bottom = min(ys), max(ys)
            height = max(1.0, y_bottom - y_top)
            char_width = max(4.0, (x_right - x_left) / max(1, len(text)))

            detections.append(
                _DetectedBox(
                    box=[[int(round(p[0])), int(round(p[1]))] for p in box],
                    text=text,
                    confidence=round(score, 4),
                    x_left=x_left,
                    x_right=x_right,
                    y_top=y_top,
                    y_bottom=y_bottom,
                    y_center=(y_top + y_bottom) / 2.0,
                    height=height,
                    char_width=char_width,
                )
            )
        return detections

    @staticmethod
    def _group_into_rows(detections: list[_DetectedBox]) -> list[list[_DetectedBox]]:
        """Cluster detections that share the same horizontal baseline into rows."""
        if not detections:
            return []

        ordered = sorted(detections, key=lambda d: (d.y_center, d.x_left))
        rows: list[list[_DetectedBox]] = []

        for det in ordered:
            placed = False
            for row in reversed(rows):
                avg_yc = sum(item.y_center for item in row) / len(row)
                avg_h = sum(item.height for item in row) / len(row)
                row_top = sum(item.y_top for item in row) / len(row)
                row_bot = sum(item.y_bottom for item in row) / len(row)
                overlap = min(det.y_bottom, row_bot) - max(det.y_top, row_top)

                if abs(det.y_center - avg_yc) <= 0.55 * max(det.height, avg_h) and (
                    overlap > 0.2 * min(det.height, avg_h)
                ):
                    row.append(det)
                    placed = True
                    break

            if not placed:
                rows.append([det])

        for row in rows:
            row.sort(key=lambda d: d.x_left)
        rows.sort(key=lambda r: sum(d.y_center for d in r) / len(r))
        return rows

    @staticmethod
    def _build_document_rows(grouped_rows: list[list[_DetectedBox]]) -> list[DocumentRow]:
        """Merge close inline tokens and separate distinct horizontal columns into cells."""
        doc_rows: list[DocumentRow] = []
        for idx, row in enumerate(grouped_rows, start=1):
            cells: list[str] = [row[0].text]
            prev = row[0]

            for curr in row[1:]:
                gap = curr.x_left - prev.x_right
                # Keep adjacent words / 'Label: Value' together; split wider column gaps.
                if gap <= max(prev.height * 1.4, prev.char_width * 2.8):
                    cells[-1] = f"{cells[-1]} {curr.text}"
                else:
                    cells.append(curr.text)
                prev = curr

            doc_rows.append(
                DocumentRow(
                    row_index=idx,
                    text="  |  ".join(cells),
                    cells=cells,
                )
            )
        return doc_rows

    @staticmethod
    def _extract_key_values(rows: list[DocumentRow]) -> dict[str, str]:
        """Extract clean 'Label: Value' pairs from row cells without false positives."""
        kv: dict[str, str] = {}
        for row in rows:
            cells = row.cells
            i = 0
            while i < len(cells):
                cell = cells[i].strip()
                # Case 1: 'Label: Value' inside a single cell.
                if ":" in cell:
                    left, right = cell.split(":", 1)
                    key = left.strip(" -|")
                    val = right.strip()
                    if (
                        key
                        and not key.lower().startswith(("http", "www"))
                        and not re.fullmatch(r"\d+", key)
                        and len(key) <= 45
                    ):
                        if val:
                            kv[key] = val
                        elif i + 1 < len(cells) and ":" not in cells[i + 1]:
                            # Case 2: 'Label:' in one cell and 'Value' in the next cell.
                            kv[key] = cells[i + 1].strip()
                            i += 1
                i += 1
        return kv

    @staticmethod
    def _format_lines(
        grouped_rows: list[list[_DetectedBox]],
        include_boxes: bool,
    ) -> list[TextLine]:
        """Flatten reading-ordered detections into individual TextLine items."""
        formatted: list[TextLine] = []
        for row in grouped_rows:
            for det in row:
                formatted.append(
                    TextLine(
                        index=len(formatted) + 1,
                        text=det.text,
                        confidence=det.confidence,
                        bounding_box=det.box if include_boxes else None,
                    )
                )
        return formatted


# ---------------------------------------------------------------------------
# Web UI (Single-File Offline HTML / CSS / JS)
# ---------------------------------------------------------------------------

UI_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>VisionOCR Studio — Lightweight Local OCR</title>
  <style>
    :root {
      --bg-base: #070b14;
      --bg-radial-1: rgba(99, 102, 241, 0.18);
      --bg-radial-2: rgba(34, 211, 238, 0.12);
      --surface: rgba(15, 23, 42, 0.78);
      --surface-solid: #0f172a;
      --surface-elevated: rgba(30, 41, 59, 0.72);
      --border: rgba(148, 163, 184, 0.16);
      --border-strong: rgba(129, 140, 248, 0.45);
      --text-primary: #f8fafc;
      --text-secondary: #94a3b8;
      --text-muted: #64748b;
      --accent-1: #6366f1;
      --accent-2: #22d3ee;
      --accent-glow: rgba(99, 102, 241, 0.35);
      --success: #10b981;
      --success-bg: rgba(16, 185, 129, 0.14);
      --warning: #f59e0b;
      --warning-bg: rgba(245, 158, 11, 0.14);
      --danger: #f43f5e;
      --danger-bg: rgba(244, 63, 94, 0.14);
      --code-bg: #090e1a;
      --json-key: #7dd3fc;
      --json-str: #6ee7b7;
      --json-num: #fca5a5;
      --json-bool: #c4b5fd;
      --shadow-lg: 0 24px 60px -15px rgba(2, 6, 23, 0.65);
    }

    [data-theme="light"] {
      --bg-base: #f1f5f9;
      --bg-radial-1: rgba(99, 102, 241, 0.14);
      --bg-radial-2: rgba(14, 165, 233, 0.12);
      --surface: rgba(255, 255, 255, 0.88);
      --surface-solid: #ffffff;
      --surface-elevated: rgba(248, 250, 252, 0.92);
      --border: rgba(15, 23, 42, 0.1);
      --border-strong: rgba(79, 70, 229, 0.45);
      --text-primary: #0f172a;
      --text-secondary: #475569;
      --text-muted: #64748b;
      --accent-1: #4f46e5;
      --accent-2: #0891b2;
      --accent-glow: rgba(79, 70, 229, 0.22);
      --success: #059669;
      --success-bg: rgba(16, 185, 129, 0.12);
      --warning: #d97706;
      --warning-bg: rgba(245, 158, 11, 0.12);
      --danger: #e11d48;
      --danger-bg: rgba(244, 63, 94, 0.12);
      --code-bg: #0f172a;
      --json-key: #7dd3fc;
      --json-str: #6ee7b7;
      --json-num: #fca5a5;
      --json-bool: #c4b5fd;
      --shadow-lg: 0 20px 45px -15px rgba(15, 23, 42, 0.12);
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }

    body {
      font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background-color: var(--bg-base);
      background-image:
        radial-gradient(circle at 12% 10%, var(--bg-radial-1), transparent 42%),
        radial-gradient(circle at 88% 18%, var(--bg-radial-2), transparent 38%);
      color: var(--text-primary);
      min-height: 100vh;
      line-height: 1.5;
      transition: background-color 0.25s ease, color 0.25s ease;
    }

    .container {
      max-width: 1320px;
      margin: 0 auto;
      padding: 24px 20px 40px;
    }

    /* Header */
    .topbar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      padding: 14px 20px;
      margin-bottom: 24px;
      background: var(--surface);
      backdrop-filter: blur(16px);
      border: 1px solid var(--border);
      border-radius: 18px;
      box-shadow: var(--shadow-lg);
    }

    .brand {
      display: flex;
      align-items: center;
      gap: 14px;
    }

    .brand-icon {
      width: 42px;
      height: 42px;
      border-radius: 12px;
      background: linear-gradient(135deg, var(--accent-1), var(--accent-2));
      display: grid;
      place-items: center;
      color: #fff;
      box-shadow: 0 8px 20px var(--accent-glow);
      flex-shrink: 0;
    }

    .brand-title {
      font-size: 1.15rem;
      font-weight: 700;
      letter-spacing: -0.02em;
    }

    .brand-sub {
      font-size: 0.8rem;
      color: var(--text-secondary);
    }

    .topbar-actions {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
    }

    .status-pill {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 7px 12px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 600;
      background: var(--success-bg);
      color: var(--success);
      border: 1px solid rgba(16, 185, 129, 0.25);
    }

    .status-pill.loading {
      background: var(--warning-bg);
      color: var(--warning);
      border-color: rgba(245, 158, 11, 0.25);
    }

    .status-dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: currentColor;
      box-shadow: 0 0 8px currentColor;
    }

    .nav-btn {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 8px 14px;
      border-radius: 10px;
      font-size: 0.82rem;
      font-weight: 600;
      text-decoration: none;
      color: var(--text-primary);
      background: var(--surface-elevated);
      border: 1px solid var(--border);
      cursor: pointer;
      transition: all 0.18s ease;
    }

    .nav-btn:hover {
      border-color: var(--border-strong);
      transform: translateY(-1px);
    }

    /* Main Grid */
    .workspace {
      display: grid;
      grid-template-columns: minmax(340px, 1fr) minmax(380px, 1.15fr);
      gap: 22px;
      align-items: start;
    }

    @media (max-width: 960px) {
      .workspace { grid-template-columns: 1fr; }
    }

    .card {
      background: var(--surface);
      backdrop-filter: blur(18px);
      border: 1px solid var(--border);
      border-radius: 20px;
      padding: 22px;
      box-shadow: var(--shadow-lg);
    }

    .card-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 16px;
    }

    .card-title {
      font-size: 0.98rem;
      font-weight: 700;
      letter-spacing: -0.01em;
      display: flex;
      align-items: center;
      gap: 8px;
    }

    .badge {
      font-size: 0.72rem;
      font-weight: 600;
      padding: 3px 9px;
      border-radius: 999px;
      background: var(--surface-elevated);
      color: var(--text-secondary);
      border: 1px solid var(--border);
    }

    /* Dropzone */
    .dropzone {
      position: relative;
      border: 2px dashed var(--border);
      border-radius: 16px;
      padding: 34px 20px;
      text-align: center;
      background: var(--surface-elevated);
      cursor: pointer;
      transition: all 0.2s ease;
    }

    .dropzone:hover,
    .dropzone.dragover {
      border-color: var(--accent-2);
      background: rgba(99, 102, 241, 0.08);
      box-shadow: inset 0 0 0 1px rgba(34, 211, 238, 0.25);
    }

    .dropzone-icon {
      width: 52px;
      height: 52px;
      margin: 0 auto 12px;
      border-radius: 14px;
      background: linear-gradient(135deg, rgba(99, 102, 241, 0.2), rgba(34, 211, 238, 0.2));
      color: var(--accent-2);
      display: grid;
      place-items: center;
    }

    .dropzone h3 {
      font-size: 0.98rem;
      font-weight: 600;
      margin-bottom: 4px;
    }

    .dropzone p {
      font-size: 0.82rem;
      color: var(--text-secondary);
    }

    .dropzone kbd {
      background: var(--surface-solid);
      border: 1px solid var(--border);
      border-radius: 5px;
      padding: 1px 6px;
      font-size: 0.75rem;
      font-family: inherit;
    }

    /* Preview Container */
    .preview-wrap {
      display: none;
      margin-top: 16px;
      border-radius: 14px;
      overflow: hidden;
      border: 1px solid var(--border);
      background: #050811;
    }

    .preview-wrap.visible { display: block; }

    .preview-stage {
      display: flex;
      justify-content: center;
      align-items: center;
      max-height: 360px;
      overflow: hidden;
      background: repeating-conic-gradient(rgba(148,163,184,0.06) 0% 25%, transparent 0% 50%) 50% / 18px 18px;
    }

    .preview-inner {
      position: relative;
      display: inline-block;
      line-height: 0;
    }

    .preview-inner img {
      max-width: 100%;
      max-height: 360px;
      display: block;
      object-fit: contain;
    }

    .preview-inner canvas {
      position: absolute;
      top: 0;
      left: 0;
      pointer-events: none;
    }

    .preview-meta {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 10px 14px;
      background: var(--surface-elevated);
      border-top: 1px solid var(--border);
      font-size: 0.8rem;
      color: var(--text-secondary);
    }

    .preview-name {
      font-weight: 600;
      color: var(--text-primary);
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      max-width: 220px;
    }

    /* Controls */
    .controls {
      margin-top: 18px;
      display: grid;
      gap: 14px;
      padding: 16px;
      border-radius: 14px;
      background: var(--surface-elevated);
      border: 1px solid var(--border);
    }

    .control-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      font-size: 0.85rem;
    }

    .control-label {
      display: flex;
      flex-direction: column;
      gap: 2px;
    }

    .control-label span { font-weight: 600; }
    .control-label small { font-size: 0.75rem; color: var(--text-secondary); }

    /* Toggle Switch */
    .switch {
      position: relative;
      width: 44px;
      height: 24px;
      flex-shrink: 0;
    }

    .switch input { opacity: 0; width: 0; height: 0; }

    .slider-toggle {
      position: absolute;
      inset: 0;
      background: rgba(148, 163, 184, 0.28);
      border-radius: 999px;
      cursor: pointer;
      transition: 0.2s;
    }

    .slider-toggle::before {
      content: "";
      position: absolute;
      width: 18px;
      height: 18px;
      left: 3px;
      top: 3px;
      border-radius: 50%;
      background: #fff;
      transition: 0.2s;
    }

    .switch input:checked + .slider-toggle {
      background: linear-gradient(135deg, var(--accent-1), var(--accent-2));
    }

    .switch input:checked + .slider-toggle::before {
      transform: translateX(20px);
    }

    .range-wrap {
      display: flex;
      align-items: center;
      gap: 10px;
      min-width: 150px;
    }

    input[type="range"] {
      accent-color: var(--accent-2);
      width: 110px;
      cursor: pointer;
    }

    .range-val {
      font-variant-numeric: tabular-nums;
      font-weight: 700;
      font-size: 0.82rem;
      min-width: 34px;
      text-align: right;
      color: var(--accent-2);
    }

    /* Buttons */
    .btn-row {
      display: flex;
      gap: 10px;
      margin-top: 18px;
    }

    .btn-primary {
      flex: 1;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 8px;
      padding: 13px 20px;
      border: none;
      border-radius: 12px;
      font-size: 0.92rem;
      font-weight: 700;
      color: #fff;
      background: linear-gradient(135deg, var(--accent-1), #4f46e5 55%, var(--accent-2));
      box-shadow: 0 10px 26px var(--accent-glow);
      cursor: pointer;
      transition: all 0.2s ease;
    }

    .btn-primary:hover:not(:disabled) {
      transform: translateY(-1px);
      filter: brightness(1.07);
    }

    .btn-primary:disabled {
      opacity: 0.55;
      cursor: not-allowed;
      box-shadow: none;
    }

    .btn-ghost {
      padding: 10px 14px;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: var(--surface-elevated);
      color: var(--text-primary);
      font-size: 0.82rem;
      font-weight: 600;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      transition: all 0.16s ease;
    }

    .btn-ghost:hover:not(:disabled) {
      border-color: var(--border-strong);
    }

    .btn-ghost:disabled { opacity: 0.45; cursor: not-allowed; }

    /* Stats Strip */
    .stats-grid {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 10px;
      margin-bottom: 18px;
    }

    @media (max-width: 600px) {
      .stats-grid { grid-template-columns: repeat(2, 1fr); }
    }

    .stat-box {
      padding: 12px 14px;
      border-radius: 14px;
      background: var(--surface-elevated);
      border: 1px solid var(--border);
    }

    .stat-label {
      font-size: 0.72rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--text-muted);
      font-weight: 700;
    }

    .stat-value {
      font-size: 1.15rem;
      font-weight: 700;
      margin-top: 2px;
      font-variant-numeric: tabular-nums;
    }

    /* Tabs */
    .tabs-bar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      margin-bottom: 14px;
    }

    .tabs {
      display: inline-flex;
      padding: 4px;
      border-radius: 12px;
      background: var(--surface-elevated);
      border: 1px solid var(--border);
      gap: 4px;
    }

    .tab-btn {
      border: none;
      background: transparent;
      color: var(--text-secondary);
      font-size: 0.82rem;
      font-weight: 600;
      padding: 7px 14px;
      border-radius: 8px;
      cursor: pointer;
      transition: all 0.16s ease;
    }

    .tab-btn.active {
      background: linear-gradient(135deg, var(--accent-1), var(--accent-2));
      color: #fff;
      box-shadow: 0 4px 12px var(--accent-glow);
    }

    .tab-panel { display: none; }
    .tab-panel.active { display: block; }

    /* Output Areas */
    .text-output {
      width: 100%;
      min-height: 300px;
      max-height: 440px;
      resize: vertical;
      padding: 16px;
      border-radius: 14px;
      border: 1px solid var(--border);
      background: var(--surface-elevated);
      color: var(--text-primary);
      font-family: "JetBrains Mono", "Cascadia Code", Consolas, monospace;
      font-size: 0.88rem;
      line-height: 1.65;
      outline: none;
      transition: border-color 0.16s ease;
    }

    .text-output:focus {
      border-color: var(--accent-2);
    }

    .edit-hint {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      margin-bottom: 10px;
      font-size: 0.76rem;
      color: var(--text-secondary);
    }

    .edited-pill {
      display: none;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 0.72rem;
      font-weight: 700;
      background: rgba(99, 102, 241, 0.18);
      color: var(--accent-2);
    }

    .edited-pill.visible { display: inline-block; }

    .lines-list {
      display: grid;
      gap: 10px;
      max-height: 440px;
      overflow-y: auto;
      padding-right: 4px;
    }

    .line-item {
      display: grid;
      grid-template-columns: auto 1fr auto auto;
      align-items: center;
      gap: 10px;
      padding: 9px 12px;
      border-radius: 12px;
      background: var(--surface-elevated);
      border: 1px solid var(--border);
    }

    .line-idx {
      width: 28px;
      height: 28px;
      border-radius: 8px;
      background: rgba(99, 102, 241, 0.16);
      color: var(--accent-2);
      font-size: 0.78rem;
      font-weight: 700;
      display: grid;
      place-items: center;
    }

    .line-input {
      width: 100%;
      border: 1px solid transparent;
      border-radius: 8px;
      padding: 6px 8px;
      background: transparent;
      color: var(--text-primary);
      font-family: inherit;
      font-size: 0.9rem;
      outline: none;
      transition: border-color 0.15s ease, background-color 0.15s ease;
    }

    .line-input:hover {
      background: rgba(148, 163, 184, 0.08);
    }

    .line-input:focus {
      background: var(--surface-solid);
      border-color: var(--accent-2);
    }

    .line-del {
      border: none;
      background: transparent;
      color: var(--text-muted);
      font-size: 1rem;
      line-height: 1;
      padding: 4px 7px;
      border-radius: 6px;
      cursor: pointer;
    }

    .line-del:hover {
      background: var(--danger-bg);
      color: var(--danger);
    }

    .conf-pill {
      font-size: 0.76rem;
      font-weight: 700;
      padding: 4px 9px;
      border-radius: 999px;
      font-variant-numeric: tabular-nums;
      background: var(--success-bg);
      color: var(--success);
    }

    .conf-pill.mid {
      background: var(--warning-bg);
      color: var(--warning);
    }

    .json-pre {
      max-height: 440px;
      overflow: auto;
      padding: 16px;
      border-radius: 14px;
      background: var(--code-bg);
      color: #e2e8f0;
      border: 1px solid var(--border);
      font-family: "JetBrains Mono", "Cascadia Code", Consolas, monospace;
      font-size: 0.82rem;
      line-height: 1.6;
      white-space: pre;
    }

    .j-key { color: var(--json-key); }
    .j-str { color: var(--json-str); }
    .j-num { color: var(--json-num); }
    .j-bool { color: var(--json-bool); }

    .empty-state {
      min-height: 300px;
      display: grid;
      place-items: center;
      text-align: center;
      padding: 28px;
      border-radius: 14px;
      border: 1px dashed var(--border);
      color: var(--text-secondary);
      font-size: 0.9rem;
    }

    .error-banner {
      display: none;
      margin-top: 14px;
      padding: 12px 14px;
      border-radius: 12px;
      background: var(--danger-bg);
      border: 1px solid rgba(244, 63, 94, 0.35);
      color: var(--danger);
      font-size: 0.85rem;
      font-weight: 600;
    }

    .error-banner.visible { display: block; }

    .spinner {
      width: 16px;
      height: 16px;
      border: 2.5px solid rgba(255, 255, 255, 0.35);
      border-top-color: #fff;
      border-radius: 50%;
      animation: spin 0.75s linear infinite;
    }

    @keyframes spin { to { transform: rotate(360deg); } }

    /* Accent Edit Button */
    .btn-edit {
      padding: 10px 14px;
      border-radius: 10px;
      border: 1px solid var(--border-strong);
      background: linear-gradient(135deg, rgba(99, 102, 241, 0.2), rgba(34, 211, 238, 0.16));
      color: var(--text-primary);
      font-size: 0.82rem;
      font-weight: 700;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      transition: all 0.16s ease;
    }

    .btn-edit:hover:not(:disabled) {
      transform: translateY(-1px);
      box-shadow: 0 6px 16px var(--accent-glow);
    }

    .btn-edit:disabled { opacity: 0.45; cursor: not-allowed; }

    /* Structured View (Key-Value & Row Table) */
    .structured-wrap {
      display: grid;
      gap: 16px;
      max-height: 440px;
      overflow-y: auto;
      padding-right: 4px;
    }

    .kv-section-title {
      font-size: 0.76rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--text-muted);
      margin-bottom: 8px;
    }

    .kv-grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
      gap: 8px;
    }

    .kv-card {
      padding: 10px 12px;
      border-radius: 12px;
      background: var(--surface-elevated);
      border: 1px solid var(--border);
      display: flex;
      flex-direction: column;
      gap: 3px;
    }

    .kv-key {
      font-size: 0.74rem;
      font-weight: 700;
      color: var(--accent-2);
    }

    .kv-val {
      font-size: 0.88rem;
      font-weight: 600;
      color: var(--text-primary);
      word-break: break-word;
    }

    .rows-table-wrap {
      border: 1px solid var(--border);
      border-radius: 14px;
      overflow-x: auto;
      background: var(--surface-elevated);
    }

    .rows-table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.84rem;
    }

    .rows-table tr {
      border-bottom: 1px solid var(--border);
    }

    .rows-table tr:last-child { border-bottom: none; }

    .rows-table td {
      padding: 9px 12px;
      vertical-align: top;
      color: var(--text-primary);
      border-right: 1px solid var(--border);
    }

    .rows-table td:last-child { border-right: none; }

    .rows-table td.row-num {
      width: 40px;
      text-align: center;
      font-weight: 700;
      font-size: 0.76rem;
      color: var(--text-muted);
      background: rgba(99, 102, 241, 0.07);
    }

    /* Fullscreen Notepad Screen */
    .notepad-screen {
      display: none;
      min-height: 100vh;
      flex-direction: column;
      padding: 18px 22px;
      max-width: 1320px;
      margin: 0 auto;
      gap: 14px;
    }

    .notepad-screen.active {
      display: flex;
    }

    .notepad-topbar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 12px 18px;
      background: var(--surface);
      backdrop-filter: blur(16px);
      border: 1px solid var(--border);
      border-radius: 16px;
      box-shadow: var(--shadow-lg);
    }

    .notepad-title-group {
      display: flex;
      align-items: center;
      gap: 12px;
    }

    .notepad-doc-title {
      font-size: 1rem;
      font-weight: 700;
    }

    .notepad-doc-sub {
      font-size: 0.78rem;
      color: var(--text-secondary);
    }

    .notepad-actions {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }

    .notepad-sheet {
      flex: 1;
      display: flex;
      flex-direction: column;
      background: var(--surface);
      backdrop-filter: blur(18px);
      border: 1px solid var(--border);
      border-radius: 18px;
      overflow: hidden;
      box-shadow: var(--shadow-lg);
      min-height: 70vh;
    }

    .notepad-textarea {
      flex: 1;
      width: 100%;
      min-height: 64vh;
      padding: 22px 26px;
      border: none;
      outline: none;
      resize: none;
      background: var(--surface-solid);
      color: var(--text-primary);
      font-family: "JetBrains Mono", "Cascadia Code", Consolas, monospace;
      font-size: 15px;
      line-height: 1.75;
      tab-size: 4;
    }

    .notepad-statusbar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 9px 18px;
      background: var(--surface-elevated);
      border-top: 1px solid var(--border);
      font-size: 0.78rem;
      color: var(--text-secondary);
      font-variant-numeric: tabular-nums;
    }

    .btn-save {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      padding: 9px 18px;
      border: none;
      border-radius: 10px;
      font-size: 0.85rem;
      font-weight: 700;
      color: #fff;
      background: linear-gradient(135deg, var(--accent-1), var(--accent-2));
      box-shadow: 0 8px 20px var(--accent-glow);
      cursor: pointer;
      transition: all 0.18s ease;
    }

    .btn-save:hover {
      transform: translateY(-1px);
      filter: brightness(1.07);
    }
  </style>
</head>
<body>
  <div id="mainScreen" class="container">
    <header class="topbar">
      <div class="brand">
        <div class="brand-icon" aria-hidden="true">
          <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
            <path d="M4 7V5a2 2 0 0 1 2-2h2" />
            <path d="M16 3h2a2 2 0 0 1 2 2v2" />
            <path d="M20 17v2a2 2 0 0 1-2 2h-2" />
            <path d="M8 21H6a2 2 0 0 1-2-2v-2" />
            <path d="M7 12h10" />
            <path d="M9 8h6" />
            <path d="M9 16h4" />
          </svg>
        </div>
        <div>
          <div class="brand-title">VisionOCR Studio</div>
          <div class="brand-sub">Offline PaddleOCR PP-OCRv4 (ONNX) &bull; Clean JSON Extraction</div>
        </div>
      </div>

      <div class="topbar-actions">
        <div id="healthPill" class="status-pill loading">
          <span class="status-dot"></span>
          <span id="healthText">Checking model...</span>
        </div>
        <a class="nav-btn" href="/docs" target="_blank" rel="noopener">Swagger Docs</a>
        <a class="nav-btn" href="/redoc" target="_blank" rel="noopener">ReDoc</a>
        <button id="themeToggle" class="nav-btn" type="button" title="Toggle Light / Dark Theme">Light Mode</button>
      </div>
    </header>

    <main class="workspace">
      <!-- Left Column: Input -->
      <section class="card">
        <div class="card-header">
          <h2 class="card-title">1. Upload Image</h2>
          <span class="badge">JPG &bull; PNG &bull; WEBP &bull; BMP &bull; TIFF</span>
        </div>

        <input id="fileInput" type="file" accept="image/*" hidden />
        <div id="dropzone" class="dropzone" tabindex="0" role="button" aria-label="Upload image">
          <div class="dropzone-icon">
            <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
              <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
              <polyline points="17 8 12 3 7 8" />
              <line x1="12" y1="3" x2="12" y2="15" />
            </svg>
          </div>
          <h3>Drop an image here or click to browse</h3>
          <p>You can also paste from clipboard with <kbd>Ctrl</kbd> + <kbd>V</kbd> (max 15 MB)</p>
        </div>

        <div id="previewWrap" class="preview-wrap">
          <div class="preview-stage">
            <div class="preview-inner">
              <img id="previewImg" alt="Uploaded image preview" />
              <canvas id="boxCanvas"></canvas>
            </div>
          </div>
          <div class="preview-meta">
            <span id="previewName" class="preview-name">image.png</span>
            <span id="previewSize">—</span>
            <button id="clearBtn" class="btn-ghost" type="button" style="padding: 5px 10px;">Clear</button>
          </div>
        </div>

        <div class="controls">
          <div class="control-row">
            <div class="control-label">
              <span>Bounding Boxes</span>
              <small>Include 4-point coordinates &amp; draw overlay</small>
            </div>
            <label class="switch">
              <input id="includeBoxes" type="checkbox" checked />
              <span class="slider-toggle"></span>
            </label>
          </div>

          <div class="control-row">
            <div class="control-label">
              <span>Min Confidence</span>
              <small>Filter low-confidence detections</small>
            </div>
            <div class="range-wrap">
              <input id="minConfidence" type="range" min="0" max="0.95" step="0.05" value="0" />
              <span id="minConfVal" class="range-val">0.00</span>
            </div>
          </div>
        </div>

        <div id="errorBanner" class="error-banner" role="alert"></div>

        <div class="btn-row">
          <button id="extractBtn" class="btn-primary" type="button" disabled>
            Extract Text
          </button>
        </div>
      </section>

      <!-- Right Column: Output -->
      <section class="card">
        <div class="card-header">
          <h2 class="card-title">2. Extracted Output</h2>
          <span id="resultBadge" class="badge">Waiting for image</span>
        </div>

        <div class="stats-grid">
          <div class="stat-box">
            <div class="stat-label">Lines</div>
            <div id="statLines" class="stat-value">—</div>
          </div>
          <div class="stat-box">
            <div class="stat-label">Avg Score</div>
            <div id="statConf" class="stat-value">—</div>
          </div>
          <div class="stat-box">
            <div class="stat-label">Speed</div>
            <div id="statTime" class="stat-value">—</div>
          </div>
          <div class="stat-box">
            <div class="stat-label">Resolution</div>
            <div id="statRes" class="stat-value">—</div>
          </div>
        </div>

        <div class="tabs-bar">
          <div class="tabs" role="tablist">
            <button class="tab-btn active" data-tab="structuredTab" type="button">Structured</button>
            <button class="tab-btn" data-tab="textTab" type="button">Plain Text</button>
            <button class="tab-btn" data-tab="linesTab" type="button">Lines</button>
            <button class="tab-btn" data-tab="jsonTab" type="button">JSON</button>
          </div>
          <div style="display:flex; flex-wrap:wrap; gap:6px;">
            <button id="openEditBtn" class="btn-edit" type="button" disabled title="Open full-screen Notepad editor">✎ Edit</button>
            <button id="copyBtn" class="btn-ghost" type="button" disabled>Copy</button>
            <button id="resetBtn" class="btn-ghost" type="button" disabled title="Restore original OCR output">Reset</button>
            <button id="downloadJsonBtn" class="btn-ghost" type="button" disabled>↓ JSON</button>
            <button id="downloadTxtBtn" class="btn-ghost" type="button" disabled>↓ TXT</button>
            <button id="downloadCsvBtn" class="btn-ghost" type="button" disabled>↓ CSV</button>
          </div>
        </div>

        <div id="emptyState" class="empty-state">
          <div>
            <p style="font-weight:600; color:var(--text-primary); margin-bottom:6px;">No OCR results yet</p>
            <p>Upload an image on the left and click <strong>Extract Text</strong> to view structured fields, layout-aligned rows, edit in Notepad, or download JSON/TXT/CSV.</p>
          </div>
        </div>

        <div id="outputTabs" style="display:none;">
          <div class="edit-hint">
            <span>Rows &amp; columns are aligned automatically. Click <strong>✎ Edit</strong> for full-screen Notepad editing.</span>
            <span id="editedPill" class="edited-pill">Edited</span>
          </div>
          <div id="structuredTab" class="tab-panel active">
            <div id="structuredOutput" class="structured-wrap"></div>
          </div>
          <div id="textTab" class="tab-panel">
            <textarea id="plainTextOutput" class="text-output" spellcheck="false" aria-label="Editable extracted text"></textarea>
          </div>
          <div id="linesTab" class="tab-panel">
            <div id="linesOutput" class="lines-list"></div>
          </div>
          <div id="jsonTab" class="tab-panel">
            <pre id="jsonOutput" class="json-pre"></pre>
          </div>
        </div>
      </section>
    </main>
  </div>

  <!-- Dedicated Fullscreen Notepad Editor Screen -->
  <section id="notepadScreen" class="notepad-screen" aria-label="Notepad Text Editor">
    <div class="notepad-topbar">
      <div class="notepad-title-group">
        <button id="notepadBackBtn" class="btn-ghost" type="button">← Back</button>
        <div>
          <div id="notepadDocTitle" class="notepad-doc-title">Notepad — Extracted Text</div>
          <div id="notepadStats" class="notepad-doc-sub">0 lines • 0 words • 0 chars</div>
        </div>
      </div>

      <div class="notepad-actions">
        <button id="notepadFontDownBtn" class="btn-ghost" type="button" title="Decrease font size">A-</button>
        <button id="notepadFontUpBtn" class="btn-ghost" type="button" title="Increase font size">A+</button>
        <button id="notepadWrapBtn" class="btn-ghost" type="button">Wrap: On</button>
        <button id="notepadClearBtn" class="btn-ghost" type="button">Clear</button>
        <button id="notepadSaveBtn" class="btn-save" type="button">Save &amp; Back</button>
      </div>
    </div>

    <div class="notepad-sheet">
      <textarea
        id="notepadTextarea"
        class="notepad-textarea"
        spellcheck="false"
        placeholder="Type or edit your extracted text here..."
        aria-label="Notepad editor"
      ></textarea>
      <div class="notepad-statusbar">
        <span id="notepadCursorInfo">Ln 1, Col 1 &bull; UTF-8</span>
        <span>Shortcut: Ctrl + S to Save &amp; Back &bull; Esc to Cancel</span>
      </div>
    </div>
  </section>

  <script>
    const fileInput = document.getElementById("fileInput");
    const dropzone = document.getElementById("dropzone");
    const previewWrap = document.getElementById("previewWrap");
    const previewImg = document.getElementById("previewImg");
    const boxCanvas = document.getElementById("boxCanvas");
    const previewName = document.getElementById("previewName");
    const previewSize = document.getElementById("previewSize");
    const clearBtn = document.getElementById("clearBtn");
    const includeBoxes = document.getElementById("includeBoxes");
    const minConfidence = document.getElementById("minConfidence");
    const minConfVal = document.getElementById("minConfVal");
    const extractBtn = document.getElementById("extractBtn");
    const errorBanner = document.getElementById("errorBanner");

    const healthPill = document.getElementById("healthPill");
    const healthText = document.getElementById("healthText");
    const themeToggle = document.getElementById("themeToggle");

    const resultBadge = document.getElementById("resultBadge");
    const statLines = document.getElementById("statLines");
    const statConf = document.getElementById("statConf");
    const statTime = document.getElementById("statTime");
    const statRes = document.getElementById("statRes");

    const emptyState = document.getElementById("emptyState");
    const outputTabs = document.getElementById("outputTabs");
    const structuredOutput = document.getElementById("structuredOutput");
    const plainTextOutput = document.getElementById("plainTextOutput");
    const linesOutput = document.getElementById("linesOutput");
    const jsonOutput = document.getElementById("jsonOutput");
    const copyBtn = document.getElementById("copyBtn");
    const openEditBtn = document.getElementById("openEditBtn");
    const resetBtn = document.getElementById("resetBtn");
    const downloadJsonBtn = document.getElementById("downloadJsonBtn");
    const downloadTxtBtn = document.getElementById("downloadTxtBtn");
    const downloadCsvBtn = document.getElementById("downloadCsvBtn");
    const editedPill = document.getElementById("editedPill");

    const mainScreen = document.getElementById("mainScreen");
    const notepadScreen = document.getElementById("notepadScreen");
    const notepadDocTitle = document.getElementById("notepadDocTitle");
    const notepadStats = document.getElementById("notepadStats");
    const notepadTextarea = document.getElementById("notepadTextarea");
    const notepadCursorInfo = document.getElementById("notepadCursorInfo");
    const notepadBackBtn = document.getElementById("notepadBackBtn");
    const notepadSaveBtn = document.getElementById("notepadSaveBtn");
    const notepadFontDownBtn = document.getElementById("notepadFontDownBtn");
    const notepadFontUpBtn = document.getElementById("notepadFontUpBtn");
    const notepadWrapBtn = document.getElementById("notepadWrapBtn");
    const notepadClearBtn = document.getElementById("notepadClearBtn");

    let selectedFile = null;
    let originalResult = null;
    let lastResult = null;
    let activeTab = "structuredTab";
    let notepadFontSize = 15;
    let notepadWrap = true;

    // Theme persistence
    const savedTheme = localStorage.getItem("visionocr_theme") || "dark";
    applyTheme(savedTheme);

    function applyTheme(theme) {
      if (theme === "light") {
        document.documentElement.setAttribute("data-theme", "light");
        themeToggle.textContent = "Dark Mode";
      } else {
        document.documentElement.removeAttribute("data-theme");
        themeToggle.textContent = "Light Mode";
      }
      localStorage.setItem("visionocr_theme", theme);
    }

    themeToggle.addEventListener("click", () => {
      const isLight = document.documentElement.getAttribute("data-theme") === "light";
      applyTheme(isLight ? "dark" : "light");
    });

    // Check /health
    async function checkHealth() {
      try {
        const res = await fetch("/health");
        const data = await res.json();
        const allLoaded = data.models_loaded && Object.values(data.models_loaded).every(Boolean);
        if (res.ok && data.status === "healthy" && allLoaded) {
          healthPill.classList.remove("loading");
          healthText.textContent = "Model Ready • PP-OCRv4";
        } else {
          healthText.textContent = "Initializing...";
        }
      } catch {
        healthText.textContent = "API Offline";
      }
    }
    checkHealth();

    // Slider display
    minConfidence.addEventListener("input", () => {
      minConfVal.textContent = Number(minConfidence.value).toFixed(2);
    });

    // Tabs
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
        btn.classList.add("active");
        activeTab = btn.dataset.tab;
        document.getElementById(activeTab).classList.add("active");
      });
    });

    // File selection
    dropzone.addEventListener("click", () => fileInput.click());
    dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); }
    });
    fileInput.addEventListener("change", () => {
      if (fileInput.files && fileInput.files[0]) {
        const chosen = fileInput.files[0];
        fileInput.value = "";
        setFile(chosen);
      }
    });

    ["dragenter", "dragover"].forEach((evt) => {
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropzone.classList.add("dragover");
      });
    });
    ["dragleave", "drop"].forEach((evt) => {
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropzone.classList.remove("dragover");
      });
    });
    dropzone.addEventListener("drop", (e) => {
      const file = e.dataTransfer?.files?.[0];
      if (file) setFile(file);
    });

    // Clipboard paste support
    window.addEventListener("paste", (e) => {
      const items = e.clipboardData?.items || [];
      for (const item of items) {
        if (item.type.startsWith("image/")) {
          const file = item.getAsFile();
          if (file) setFile(file);
          break;
        }
      }
    });

    function resetOutputPanel(badgeText = "Waiting for image") {
      originalResult = null;
      lastResult = null;
      openEditBtn.disabled = true;
      copyBtn.disabled = true;
      resetBtn.disabled = true;
      downloadJsonBtn.disabled = true;
      downloadTxtBtn.disabled = true;
      downloadCsvBtn.disabled = true;
      editedPill.classList.remove("visible");
      structuredOutput.innerHTML = "";
      plainTextOutput.value = "";
      linesOutput.innerHTML = "";
      jsonOutput.innerHTML = "";
      emptyState.style.display = "grid";
      outputTabs.style.display = "none";
      statLines.textContent = "—";
      statConf.textContent = "—";
      statTime.textContent = "—";
      statRes.textContent = "—";
      resultBadge.textContent = badgeText;
    }

    previewImg.addEventListener("load", () => {
      if (lastResult) drawBoundingBoxes(lastResult);
    });

    function setFile(file) {
      hideError();
      selectedFile = file;
      clearCanvas();
      resetOutputPanel("Ready to extract");

      const reader = new FileReader();
      reader.onload = (ev) => {
        previewImg.src = ev.target.result;
        previewWrap.classList.add("visible");
      };
      reader.readAsDataURL(file);

      previewName.textContent = file.name || "pasted-image.png";
      previewSize.textContent = `${(file.size / 1024).toFixed(1)} KB`;
      extractBtn.disabled = false;
    }

    clearBtn.addEventListener("click", () => {
      selectedFile = null;
      fileInput.value = "";
      previewImg.src = "";
      previewWrap.classList.remove("visible");
      extractBtn.disabled = true;
      clearCanvas();
      hideError();
      resetOutputPanel("Waiting for image");
    });

    function showError(msg) {
      errorBanner.textContent = msg;
      errorBanner.classList.add("visible");
    }

    function hideError() {
      errorBanner.textContent = "";
      errorBanner.classList.remove("visible");
    }

    function clearCanvas() {
      const ctx = boxCanvas.getContext("2d");
      ctx.clearRect(0, 0, boxCanvas.width, boxCanvas.height);
    }

    function drawBoundingBoxes(result) {
      clearCanvas();
      if (!result || !result.lines || !previewImg.clientWidth || !previewImg.naturalWidth) return;

      const w = previewImg.clientWidth;
      const h = previewImg.clientHeight;
      boxCanvas.width = w;
      boxCanvas.height = h;
      boxCanvas.style.width = `${w}px`;
      boxCanvas.style.height = `${h}px`;

      const scaleX = w / result.image_info.width;
      const scaleY = h / result.image_info.height;
      const ctx = boxCanvas.getContext("2d");
      ctx.lineWidth = 2;

      result.lines.forEach((line) => {
        if (!line.bounding_box) return;
        ctx.strokeStyle = "#22d3ee";
        ctx.fillStyle = "rgba(34, 211, 238, 0.14)";
        ctx.beginPath();
        line.bounding_box.forEach(([x, y], idx) => {
          const px = x * scaleX;
          const py = y * scaleY;
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      });
    }

    window.addEventListener("resize", () => {
      if (lastResult) drawBoundingBoxes(lastResult);
    });

    function escapeHtml(str) {
      return str
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;");
    }

    function highlightJson(obj) {
      const raw = escapeHtml(JSON.stringify(obj, null, 2));
      return raw.replace(
        /("(\\u[a-zA-Z0-9]{4}|\\[^u]|[^\\"])*"(\s*:)?|\b(true|false|null)\b|-?\d+(?:\.\d*)?(?:[eE][+\-]?\d+)?)/g,
        (match) => {
          let cls = "j-num";
          if (/^"/.test(match)) {
            cls = /:$/.test(match) ? "j-key" : "j-str";
          } else if (/true|false/.test(match)) {
            cls = "j-bool";
          }
          return `<span class="${cls}">${match}</span>`;
        }
      );
    }

    // Run OCR
    extractBtn.addEventListener("click", async () => {
      if (!selectedFile) return;
      hideError();
      clearCanvas();
      resetOutputPanel("Extracting...");
      extractBtn.disabled = true;
      extractBtn.innerHTML = '<span class="spinner"></span> Extracting text...';

      try {
        const form = new FormData();
        form.append("file", selectedFile);
        const params = new URLSearchParams({
          include_boxes: String(includeBoxes.checked),
          min_confidence: minConfidence.value,
        });

        const res = await fetch(`/ocr?${params.toString()}`, {
          method: "POST",
          body: form,
        });
        const data = await res.json();
        if (!res.ok) {
          throw new Error(data.detail || "Failed to extract text from image.");
        }

        originalResult = JSON.parse(JSON.stringify(data));
        lastResult = JSON.parse(JSON.stringify(data));
        editedPill.classList.remove("visible");
        resetBtn.disabled = true;
        renderResult(lastResult);
      } catch (err) {
        showError(err.message || "Unexpected error while running OCR.");
      } finally {
        extractBtn.disabled = false;
        extractBtn.textContent = "Extract Text";
      }
    });

    function markEdited() {
      editedPill.classList.add("visible");
      resetBtn.disabled = false;
    }

    function updateSummaryAndJson(data) {
      statLines.textContent = data.total_lines;
      statTime.textContent = `${data.processing_time_ms} ms`;
      statRes.textContent = `${data.image_info.width}×${data.image_info.height}`;

      if (data.lines.length > 0) {
        const avg = data.lines.reduce((acc, l) => acc + l.confidence, 0) / data.lines.length;
        statConf.textContent = `${(avg * 100).toFixed(1)}%`;
      } else {
        statConf.textContent = "0%";
      }

      resultBadge.textContent = `${data.image_info.format} • ${data.total_rows ?? data.total_lines} rows`;
      jsonOutput.innerHTML = highlightJson(data);
    }

    function renderStructuredView(data) {
      structuredOutput.innerHTML = "";
      const kvEntries = Object.entries(data.key_values || {});

      if (kvEntries.length > 0) {
        const kvBlock = document.createElement("div");
        const title = document.createElement("div");
        title.className = "kv-section-title";
        title.textContent = `Detected Fields (${kvEntries.length})`;
        const grid = document.createElement("div");
        grid.className = "kv-grid";

        kvEntries.forEach(([k, v]) => {
          const card = document.createElement("div");
          card.className = "kv-card";
          const keyEl = document.createElement("span");
          keyEl.className = "kv-key";
          keyEl.textContent = k;
          const valEl = document.createElement("span");
          valEl.className = "kv-val";
          valEl.textContent = v;
          card.append(keyEl, valEl);
          grid.appendChild(card);
        });

        kvBlock.append(title, grid);
        structuredOutput.appendChild(kvBlock);
      }

      const rows = data.rows || [];
      if (rows.length > 0) {
        const tableBlock = document.createElement("div");
        const title = document.createElement("div");
        title.className = "kv-section-title";
        title.textContent = `Document Rows & Table (${rows.length})`;

        const maxCols = Math.max(...rows.map((r) => (r.cells ? r.cells.length : 1)), 1);
        const wrap = document.createElement("div");
        wrap.className = "rows-table-wrap";
        const table = document.createElement("table");
        table.className = "rows-table";

        rows.forEach((r) => {
          const tr = document.createElement("tr");
          const numTd = document.createElement("td");
          numTd.className = "row-num";
          numTd.textContent = r.row_index;
          tr.appendChild(numTd);

          const cells = r.cells && r.cells.length ? r.cells : [r.text];
          for (let c = 0; c < maxCols; c++) {
            const td = document.createElement("td");
            td.textContent = cells[c] ?? "";
            tr.appendChild(td);
          }
          table.appendChild(tr);
        });

        wrap.appendChild(table);
        tableBlock.append(title, wrap);
        structuredOutput.appendChild(tableBlock);
      }

      if (kvEntries.length === 0 && rows.length === 0) {
        const empty = document.createElement("div");
        empty.className = "empty-state";
        empty.textContent = "No structured rows detected.";
        structuredOutput.appendChild(empty);
      }
    }

    function renderLinesList(data) {
      linesOutput.innerHTML = "";
      if (data.lines.length === 0) {
        const msg = document.createElement("div");
        msg.className = "empty-state";
        msg.textContent = "No lines available. Switch to Plain Text to add text or adjust confidence.";
        linesOutput.appendChild(msg);
        return;
      }

      data.lines.forEach((line, i) => {
        const row = document.createElement("div");
        row.className = "line-item";

        const idx = document.createElement("span");
        idx.className = "line-idx";
        idx.textContent = line.index;

        const input = document.createElement("input");
        input.type = "text";
        input.className = "line-input";
        input.value = line.text;
        input.setAttribute("aria-label", `Line ${line.index}`);
        input.addEventListener("input", () => {
          lastResult.lines[i].text = input.value;
          lastResult.full_text = lastResult.lines.map((l) => l.text).join("\n");
          plainTextOutput.value = lastResult.full_text;
          markEdited();
          updateSummaryAndJson(lastResult);
        });

        const conf = document.createElement("span");
        conf.className = `conf-pill${line.confidence < 0.8 ? " mid" : ""}`;
        conf.textContent = `${(line.confidence * 100).toFixed(1)}%`;

        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "line-del";
        delBtn.title = "Remove line";
        delBtn.textContent = "×";
        delBtn.addEventListener("click", () => {
          lastResult.lines.splice(i, 1);
          lastResult.lines.forEach((l, n) => { l.index = n + 1; });
          lastResult.total_lines = lastResult.lines.length;
          lastResult.full_text = lastResult.lines.map((l) => l.text).join("\n");
          plainTextOutput.value = lastResult.full_text;
          markEdited();
          renderLinesList(lastResult);
          updateSummaryAndJson(lastResult);
          if (previewImg.complete) drawBoundingBoxes(lastResult);
        });

        row.append(idx, input, conf, delBtn);
        linesOutput.appendChild(row);
      });
    }

    function renderResult(data) {
      emptyState.style.display = "none";
      outputTabs.style.display = "block";
      openEditBtn.disabled = false;
      copyBtn.disabled = false;
      downloadJsonBtn.disabled = false;
      downloadTxtBtn.disabled = false;
      downloadCsvBtn.disabled = false;

      plainTextOutput.value = data.full_text || "";
      renderStructuredView(data);
      renderLinesList(data);
      updateSummaryAndJson(data);
      if (previewImg.complete) drawBoundingBoxes(data);
    }

    function parseKeyValuesFromRows(rows) {
      const kv = {};
      rows.forEach((row) => {
        const cells = row.cells || [];
        for (let i = 0; i < cells.length; i++) {
          const cell = cells[i].trim();
          const colonIdx = cell.indexOf(":");
          if (colonIdx > 0) {
            const key = cell.slice(0, colonIdx).replace(/^[\s\-|]+|[\s\-|]+$/g, "");
            const val = cell.slice(colonIdx + 1).trim();
            if (key && !/^(http|www)/i.test(key) && !/^\d+$/.test(key) && key.length <= 45) {
              if (val) kv[key] = val;
              else if (i + 1 < cells.length && !cells[i + 1].includes(":")) {
                kv[key] = cells[i + 1].trim();
                i++;
              }
            }
          }
        }
      });
      return kv;
    }

    function applyFullTextEdit(newText) {
      if (!lastResult) return;
      const splitLines = newText === "" ? [] : newText.split(/\r?\n/);
      const prevLines = lastResult.lines || [];

      lastResult.full_text = newText;
      lastResult.rows = splitLines.map((rowText, idx) => {
        const cells = rowText.split(/\s*\|\s*/).map((c) => c.trim()).filter(Boolean);
        return {
          row_index: idx + 1,
          text: rowText,
          cells: cells.length ? cells : [rowText],
        };
      });
      lastResult.total_rows = lastResult.rows.length;
      lastResult.key_values = parseKeyValuesFromRows(lastResult.rows);

      lastResult.lines = splitLines.map((txt, idx) => {
        const prev = prevLines[idx];
        const item = {
          index: idx + 1,
          text: txt,
          confidence: prev ? prev.confidence : 1.0,
        };
        if (prev && prev.bounding_box) item.bounding_box = prev.bounding_box;
        return item;
      });
      lastResult.total_lines = lastResult.lines.length;
      plainTextOutput.value = newText;
      markEdited();
      renderStructuredView(lastResult);
      renderLinesList(lastResult);
      updateSummaryAndJson(lastResult);
    }

    plainTextOutput.addEventListener("input", () => {
      applyFullTextEdit(plainTextOutput.value);
    });

    // Fullscreen Notepad Editor Logic
    function updateNotepadMeta() {
      const val = notepadTextarea.value;
      const lines = val === "" ? 0 : val.split(/\r?\n/).length;
      const words = val.trim() === "" ? 0 : val.trim().split(/\s+/).length;
      notepadStats.textContent = `${lines} lines • ${words} words • ${val.length} chars`;

      const pos = notepadTextarea.selectionStart || 0;
      const before = val.slice(0, pos).split(/\r?\n/);
      const ln = before.length;
      const col = before[before.length - 1].length + 1;
      notepadCursorInfo.textContent = `Ln ${ln}, Col ${col} • UTF-8`;
    }

    function openNotepad() {
      if (!lastResult) return;
      notepadDocTitle.textContent = `Notepad — ${lastResult.filename || "extracted_text"}`;
      notepadTextarea.value = lastResult.full_text || "";
      mainScreen.style.display = "none";
      notepadScreen.classList.add("active");
      updateNotepadMeta();
      notepadTextarea.focus();
      const len = notepadTextarea.value.length;
      notepadTextarea.setSelectionRange(len, len);
    }

    function closeNotepad() {
      notepadScreen.classList.remove("active");
      mainScreen.style.display = "block";
      if (lastResult && previewImg.complete) drawBoundingBoxes(lastResult);
    }

    function saveNotepadAndBack() {
      if (!lastResult) return;
      applyFullTextEdit(notepadTextarea.value);
      closeNotepad();
    }

    openEditBtn.addEventListener("click", openNotepad);
    notepadBackBtn.addEventListener("click", closeNotepad);
    notepadSaveBtn.addEventListener("click", saveNotepadAndBack);
    notepadTextarea.addEventListener("input", updateNotepadMeta);
    notepadTextarea.addEventListener("click", updateNotepadMeta);
    notepadTextarea.addEventListener("keyup", updateNotepadMeta);

    notepadFontDownBtn.addEventListener("click", () => {
      notepadFontSize = Math.max(12, notepadFontSize - 1);
      notepadTextarea.style.fontSize = `${notepadFontSize}px`;
    });

    notepadFontUpBtn.addEventListener("click", () => {
      notepadFontSize = Math.min(26, notepadFontSize + 1);
      notepadTextarea.style.fontSize = `${notepadFontSize}px`;
    });

    notepadWrapBtn.addEventListener("click", () => {
      notepadWrap = !notepadWrap;
      notepadTextarea.style.whiteSpace = notepadWrap ? "pre-wrap" : "pre";
      notepadTextarea.style.overflowX = notepadWrap ? "hidden" : "auto";
      notepadWrapBtn.textContent = `Wrap: ${notepadWrap ? "On" : "Off"}`;
    });

    notepadClearBtn.addEventListener("click", () => {
      notepadTextarea.value = "";
      updateNotepadMeta();
      notepadTextarea.focus();
    });

    window.addEventListener("keydown", (e) => {
      if (!notepadScreen.classList.contains("active")) return;
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") {
        e.preventDefault();
        saveNotepadAndBack();
      } else if (e.key === "Escape") {
        e.preventDefault();
        closeNotepad();
      }
    });

    resetBtn.addEventListener("click", () => {
      if (!originalResult) return;
      lastResult = JSON.parse(JSON.stringify(originalResult));
      editedPill.classList.remove("visible");
      resetBtn.disabled = true;
      renderResult(lastResult);
    });

    function triggerDownload(content, filename, mimeType) {
      const blob = new Blob([content], { type: mimeType });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      a.click();
      URL.revokeObjectURL(url);
    }

    function baseFilename() {
      return (lastResult?.filename || "ocr").replace(/\.[^.]+$/, "");
    }

    copyBtn.addEventListener("click", async () => {
      if (!lastResult) return;
      const content =
        activeTab === "jsonTab"
          ? JSON.stringify(lastResult, null, 2)
          : lastResult.full_text || "";
      await navigator.clipboard.writeText(content);
      const prev = copyBtn.textContent;
      copyBtn.textContent = "Copied!";
      setTimeout(() => { copyBtn.textContent = prev; }, 1400);
    });

    downloadJsonBtn.addEventListener("click", () => {
      if (!lastResult) return;
      triggerDownload(
        JSON.stringify(lastResult, null, 2),
        `${baseFilename()}_ocr.json`,
        "application/json"
      );
    });

    downloadTxtBtn.addEventListener("click", () => {
      if (!lastResult) return;
      triggerDownload(
        lastResult.full_text || "",
        `${baseFilename()}_ocr.txt`,
        "text/plain;charset=utf-8"
      );
    });

    downloadCsvBtn.addEventListener("click", () => {
      if (!lastResult) return;
      const escapeCsv = (v) => `"${String(v).replace(/"/g, '""')}"`;
      const docRows = lastResult.rows || [];
      if (docRows.length > 0) {
        const maxCols = Math.max(...docRows.map((r) => (r.cells ? r.cells.length : 1)), 1);
        const header = ["row", ...Array.from({ length: maxCols }, (_, i) => `col_${i + 1}`)];
        const csvLines = [header.join(",")];
        docRows.forEach((r) => {
          const cells = r.cells && r.cells.length ? r.cells : [r.text];
          const padded = Array.from({ length: maxCols }, (_, i) => escapeCsv(cells[i] ?? ""));
          csvLines.push([r.row_index, ...padded].join(","));
        });
        triggerDownload(
          csvLines.join("\n"),
          `${baseFilename()}_ocr.csv`,
          "text/csv;charset=utf-8"
        );
        return;
      }

      const rows = ["index,text,confidence"];
      (lastResult.lines || []).forEach((l) => {
        rows.push([l.index, escapeCsv(l.text), l.confidence].join(","));
      });
      triggerDownload(
        rows.join("\n"),
        `${baseFilename()}_ocr.csv`,
        "text/csv;charset=utf-8"
      );
    });
  </script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# FastAPI Application Factory & Routes
# ---------------------------------------------------------------------------


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    ocr_service = OCRService(settings)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        ocr_service.load()
        yield

    application = FastAPI(
        title=settings.app_title,
        description=settings.app_description,
        version=settings.app_version,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    @application.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def root() -> HTMLResponse:
        """Serve the interactive VisionOCR Studio web UI."""
        return HTMLResponse(content=UI_HTML)

    @application.get("/health", response_model=HealthResponse, tags=["System"])
    async def health_check() -> HealthResponse:
        """Verify that the service and local OCR models are ready."""
        return HealthResponse(
            status="healthy" if ocr_service.is_ready else "initializing",
            engine="RapidOCR (PaddleOCR PP-OCRv4 ONNX)",
            models_dir=str(settings.models_dir),
            models_loaded=ocr_service.model_presence(),
        )

    @application.post(
        "/ocr",
        response_model=OCRResponse,
        response_model_exclude_none=True,
        tags=["OCR"],
        summary="Extract text from an image",
    )
    async def extract_text_from_image(
        file: UploadFile = File(..., description="Image file (JPG, PNG, WEBP, BMP, TIFF)."),
        include_boxes: bool = Query(
            default=False,
            description="Set true to include 4-point bounding box coordinates for each line.",
        ),
        min_confidence: float = Query(
            default=0.0,
            ge=0.0,
            le=1.0,
            description="Filter out lines with confidence lower than this threshold.",
        ),
    ) -> OCRResponse:
        """Upload an image and receive extracted text in clean, structured JSON."""
        raw_bytes = await file.read()
        rgb_image, metadata = decode_image(raw_bytes, settings.max_file_size_bytes)
        return ocr_service.extract_text(
            image=rgb_image,
            filename=file.filename or "uploaded_image",
            metadata=metadata,
            include_boxes=include_boxes,
            min_confidence=min_confidence,
        )

    return application


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
