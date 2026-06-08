# Power Meter Seal Detection System

An AI-powered Power Meter Seal Detection System developed using YOLOv8, Streamlit, FastAPI, and a custom Orientation Classification Model.

The system automatically:

- Detects meter seals
- Identifies mandatory seals
- Detects missing seals
- Analyzes bottom seal alignment
- Corrects meter orientation automatically
- Generates structured reports
- Exposes functionality through a REST API

---

# Project Architecture

```text
Input Meter Image
        │
        ▼
Orientation Model
(orientation_model.pt)
        │
        ▼
Auto Rotate Image
(0°, 90°, 180°, 270°)
        │
        ▼
Seal Detection Model
(best_v3.pt)
        │
        ▼
Seal Analysis
        │
 ┌──────┼────────┐
 ▼      ▼        ▼
Temple  Bottom   Alignment
Seal    Seals    Analysis
        │
        ▼
Results + Reports
```

---

# Features

## Seal Detection

Detects meter seals using a custom-trained YOLOv8 model.

Detected seals are highlighted with bounding boxes and confidence scores.

---

## Orientation Correction

Uses a dedicated Orientation Classification Model to identify:

- Upright
- Rotated 90°
- Rotated 180°
- Rotated 270°

The image is automatically corrected before seal analysis.

No EXIF metadata is used.

---

## Mandatory Seal Analysis

The system verifies the presence of:

- Temple Seal
- Bottom Left Seal
- Bottom Right Seal

Outputs:

```text
Temple Seal : Present / Missing
Bottom Left Seal : Present / Missing
Bottom Right Seal : Present / Missing
```

---

## Alignment Analysis

For detected bottom seals, the system calculates:

- Distance
- Angle
- Vertical Offset

Outputs:

```text
Aligned
Misaligned
```

based on predefined thresholds.

---

## Streamlit Dashboard

Interactive web interface allowing users to:

- Upload meter images
- View annotated results
- Inspect seal analysis
- Download reports

---

## FastAPI REST API

Provides REST endpoints for external integration.

### Health Check

```http
GET /health
```

Response:

```json
{
  "status": "running"
}
```

---

### Predict

```http
POST /predict
```

Upload a meter image and receive JSON results.

Example response:

```json
{
  "filename": "meter.png",
  "orientation": "upright",
  "auto_corrected": false,
  "total_seals_detected": 4,
  "temple_seal": true,
  "bottom_left_seal": true,
  "bottom_right_seal": true,
  "mandatory_seals_found": 3,
  "extra_seals": 1,
  "alignment_status": "Aligned",
  "angle": 2.3,
  "distance": 271.2,
  "vertical_offset": 11.0
}
```

---

# Models Used

## 1. Seal Detection Model

File:

```text
best_v3.pt
```

Framework:

```text
YOLOv8
```

Purpose:

```text
Detect meter seals
```

---

## 2. Orientation Classification Model

File:

```text
orientation_model.pt
```

Framework:

```text
YOLOv8 Classification
```

Classes:

```text
upright
rotated_90
rotated_180
rotated_270
```

Purpose:

```text
Detect meter orientation and auto-correct before seal detection
```

---

# Project Structure

```text
Seal-Detection-System/
│
├── app.py
├── api.py
├── pipeline.py
├── detection.py
├── reporting.py
├── models.py
│
├── best_v3.pt
├── orientation_model.pt
│
├── requirements.txt
│
└── predictions/
```

---

# Installation

Clone repository:

```bash
git clone https://github.com/rasika-gup/Seal-Detection-System.git
cd Seal-Detection-System
```

Create virtual environment:

```bash
python -m venv streamlit_env
```

Activate environment:

Windows:

```bash
streamlit_env\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# Running Streamlit

```bash
streamlit run app.py
```

Application will start at:

```text
http://localhost:8501
```

---

# Running FastAPI

```bash
uvicorn api:app --reload --port 8000
```

API:

```text
http://localhost:8000
```

Swagger Documentation:

```text
http://localhost:8000/docs
```

---

# Technologies Used

- Python
- YOLOv8
- Ultralytics
- OpenCV
- NumPy
- Pandas
- Pillow
- Streamlit
- FastAPI

---

# Future Improvements

- Tilt correction for arbitrarily skewed meter images
---

# Author

Rasika Gupta

Developed as part of an AI-based Power Meter Seal Detection project.
