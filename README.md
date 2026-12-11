# Lightweight OCR FastAPI Service

A clean, modular, single-file FastAPI application (`main.py`) that extracts text from uploaded images (`JPG`, `JPEG`, `PNG`, `WEBP`, `BMP`, `TIFF`, etc.) into structured JSON using locally stored **PaddleOCR PP-OCRv4 (ONNX)** models—with interactive **Swagger UI** testing out of the box.

---

## Project Structure

```text
Learn OCR/
├── main.py              # Modular single-file FastAPI OCR service
├── requirements.txt     # Python dependencies (FastAPI, Uvicorn, Gunicorn, RapidOCR, Pillow)
├── README.md            # Setup, run commands, and API documentation
├── models/              # Local offline OCR models (~15.5 MB total)
│   ├── ch_PP-OCRv4_det_infer.onnx          # Text detection model
│   ├── ch_ppocr_mobile_v2.0_cls_infer.onnx # Text orientation classifier
│   └── ch_PP-OCRv4_rec_infer.onnx          # Text recognition model
└── venv/                # Python virtual environment
```

---

## Setup Instructions

> A virtual environment (`venv/`) is already created and populated in this workspace. If you ever need to recreate it on a fresh machine, run the commands below.

### 1. Create and Activate Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Windows (CMD):**
```cmd
python -m venv venv
venv\Scripts\activate.bat
```

**Linux / macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Running the Server

### Option A: Uvicorn (Windows & Local Development)

With the virtual environment activated:

```powershell
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

Or without activating `venv` on Windows:

```powershell
.\venv\Scripts\uvicorn.exe main:app --host 127.0.0.1 --port 8000
```

Or run `main.py` directly:

```powershell
.\venv\Scripts\python.exe main.py
```

### Option B: Gunicorn + Uvicorn Worker (Linux / macOS / Production)

> **Note:** `gunicorn` uses POSIX process management (`fcntl`/`fork`), so it runs on Linux/macOS/Docker. On Windows, use `uvicorn` (Option A).

```bash
gunicorn main:app -w 2 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000
```

---

## Using the Web UI & FastAPI Swagger Docs

1. Start the server (see above).
2. Open your browser to:
   - **VisionOCR Studio (Web UI):** [http://127.0.0.1:8000/](http://127.0.0.1:8000/) — Drag-and-drop or paste (`Ctrl+V`) an image, toggle dark/light theme, preview bounding-box overlays, view the **Structured** tab (auto-parsed `Key-Value` fields & horizontal table rows), click **`✎ Edit`** for the full-screen Notepad editor (**`Save & Back`** / `Ctrl+S`), or download **JSON**, **TXT**, and **CSV**.
   - **Swagger UI:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) — Interactive FastAPI API documentation.
   - **ReDoc:** [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)
3. To test directly in **Swagger UI**:
   - Expand **`POST /ocr`** -> click **Try it out**.
   - Choose any image file (`jpg`, `png`, `webp`, `bmp`, `tiff`) in the **`file`** field.
   - *(Optional)* Set `include_boxes=true` or `min_confidence=0.7`.
   - Click **Execute** — the extracted text and metadata appear clearly in the **Response body** as JSON.

---

## API Endpoints

### `GET /health`
Verifies that the service is running and all 3 ONNX models in `models/` are loaded.

**Sample Response:**
```json
{
  "status": "healthy",
  "engine": "RapidOCR (PaddleOCR PP-OCRv4 ONNX)",
  "models_dir": "C:\\Users\\sept9\\OneDrive\\Desktop\\Learn OCR\\models",
  "models_loaded": {
    "ch_PP-OCRv4_det_infer.onnx": true,
    "ch_ppocr_mobile_v2.0_cls_infer.onnx": true,
    "ch_PP-OCRv4_rec_infer.onnx": true
  }
}
```

### `POST /ocr`
Extracts text from an uploaded image and returns clean JSON.

**Query Parameters:**
| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `include_boxes` | `bool` | `false` | Include `[[x1,y1], [x2,y2], [x3,y3], [x4,y4]]` bounding boxes per line |
| `min_confidence` | `float` | `0.0` | Minimum confidence threshold (`0.0` to `1.0`) |

**Sample JSON Response (`include_boxes=false`):**
```json
{
  "success": true,
  "filename": "invoice.png",
  "image_info": {
    "format": "PNG",
    "width": 1024,
    "height": 768
  },
  "total_lines": 2,
  "total_rows": 2,
  "full_text": "INVOICE #1042\nTotal: $149.00",
  "key_values": {
    "Total": "$149.00"
  },
  "rows": [
    {
      "row_index": 1,
      "text": "INVOICE #1042",
      "cells": ["INVOICE #1042"]
    },
    {
      "row_index": 2,
      "text": "Total: $149.00",
      "cells": ["Total: $149.00"]
    }
  ],
  "lines": [
    {
      "index": 1,
      "text": "INVOICE #1042",
      "confidence": 0.9912
    },
    {
      "index": 2,
      "text": "Total: $149.00",
      "confidence": 0.9845
    }
  ],
  "processing_time_ms": 96.42
}
```

### Command-Line Test (`curl`)

```bash
curl -X POST "http://127.0.0.1:8000/ocr?include_boxes=false" \
  -F "file=@sample.png"
```
