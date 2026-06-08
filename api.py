# api.py
#
# FastAPI REST API for the Power Meter Seal Detection system.
#
# Endpoints:
#   GET  /health   — confirm the API is running
#   POST /predict  — upload one or more meter images, get results as JSON
#
# Run with:
#   uvicorn api:app --reload --port 8000

import io
import numpy as np
from PIL import Image

from fastapi           import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, HTMLResponse

from pipeline import run_pipeline

# -------------------------------------------------------------------
# Create the FastAPI app
# -------------------------------------------------------------------
app = FastAPI(
    title       = "Power Meter Seal Detection API",
    description = "Upload meter images to detect seals and check alignment.",
    version     = "1.0.0"
)

ALLOWED_TYPES = {"image/jpeg", "image/jpg", "image/png"}


def load_image(file_bytes: bytes) -> np.ndarray:
    """Convert raw uploaded bytes into an RGB numpy array."""
    image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    return np.array(image)


def build_result(filename: str, results: dict) -> dict:
    """Build the JSON result dict for one image."""
    return {
        "filename":              filename,
        "orientation":           results["orientation"],
        "auto_corrected":        results["auto_corrected"],
        "total_seals_detected":  results["total_seals_detected"],
        "temple_seal":           results["temple_seal"],
        "bottom_left_seal":      results["bottom_left_seal"],
        "bottom_right_seal":     results["bottom_right_seal"],
        "mandatory_seals_found": results["mandatory_seals_found"],
        "extra_seals":           results["extra_seals"],
        "alignment_status":      results["alignment_status"],
        "angle":                 results["angle"],
        "distance":              results["distance"],
        "vertical_offset":       results["vertical_offset"],
    }


# -------------------------------------------------------------------
# GET /health
# -------------------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "running"}


# -------------------------------------------------------------------
# POST /predict
#
# Swagger renders individual UploadFile fields correctly.
# We declare file1 + file2 + file3 ... up to 10 as optional fields.
# The endpoint collects whichever ones were actually uploaded.
# Single image: just fill file1. Multiple: fill file1, file2, etc.
# -------------------------------------------------------------------
@app.post("/predict")
async def predict(
    file: UploadFile = File(...)
):
    # Fixed confidence threshold
    confidence = 0.3

    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Only JPG and PNG images are supported."
        )

    try:
        image_np = load_image(await file.read())

        results = run_pipeline(
            image_np,
            confidence=confidence
        )

        return JSONResponse(
            content=build_result(
                file.filename,
                results
            )
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )