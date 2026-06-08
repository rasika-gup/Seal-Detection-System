# pipeline.py
#
# Contains the single shared function that runs the full detection pipeline.
# Both app.py (Streamlit) and api.py (FastAPI) call this — zero duplication.
#
# Input  : a numpy image (RGB)
# Output : a plain dict with all results + the annotated image

import numpy as np
from models    import OrientationCorrector
from detection import SealDetector, SealAnalyser

# -------------------------------------------------------------------
# Initialise models ONCE here so both app.py and api.py share them.
# Loading a YOLO model is expensive — we never want to do it per request.
# -------------------------------------------------------------------
corrector = OrientationCorrector()
detector  = SealDetector()
analyser  = SealAnalyser()


def run_pipeline(image_np: np.ndarray, confidence: float = 0.5) -> dict:
    """
    Run the full seal detection pipeline on a single image.

    Steps:
        1. Correct orientation  (rotated_90 / 180 / 270 → upright)
        2. Run seal detection   (YOLO + overlap filter)
        3. Draw bounding boxes
        4. Alignment analysis   (best bottom pair, angle, distance)
        5. Mandatory seal check (temple, bottom-left, bottom-right)

    Args:
        image_np   : RGB numpy array of the meter image
        confidence : YOLO confidence threshold (default 0.5)

    Returns a dict with keys:
        annotated_image      : numpy array with boxes + line drawn
        orientation          : str  — e.g. "upright", "rotated_180"
        auto_corrected       : bool — True if orientation was changed
        total_seals_detected : int
        temple_seal          : str  — "Present" or "Missing"
        bottom_left_seal     : str  — "Present" or "Missing"
        bottom_right_seal    : str  — "Present" or "Missing"
        mandatory_seals_found: str  — e.g. "3/3"
        extra_seals          : int
        alignment_status     : str  — "Aligned", "Misaligned", or "No pair found"
        angle                : float
        distance             : float
        vertical_offset      : float
    """

    # ------------------------------------------------------------------
    # STEP 1 — Orientation correction
    # ------------------------------------------------------------------
    image_np, orientation_class = corrector.correct(image_np)
    auto_corrected = orientation_class != "upright"

    # ------------------------------------------------------------------
    # STEP 2 — Seal detection
    # ------------------------------------------------------------------
    filtered_boxes, xyxy, confs = detector.run(image_np, confidence)

    # ------------------------------------------------------------------
    # STEP 3 — Draw boxes, collect seal centers
    # ------------------------------------------------------------------
    annotated_image, seal_centers = detector.draw(
        image_np, filtered_boxes, xyxy, confs
    )

    # ------------------------------------------------------------------
    # STEP 4 — Alignment analysis (best bottom pair)
    # ------------------------------------------------------------------
    annotated_image, best_pair, distance, angle, vertical_offset, suspicious = (
        analyser.find_best_pair(seal_centers, annotated_image)
    )

    if best_pair is None:
        alignment_status = "No pair found"
    elif suspicious:
        alignment_status = "Misaligned"
    else:
        alignment_status = "Aligned"

    # ------------------------------------------------------------------
    # STEP 5 — Mandatory seal presence check
    # ------------------------------------------------------------------
    temple_present       = False
    bottom_left_present  = False
    bottom_right_present = False

    if seal_centers:
        img_h, img_w = annotated_image.shape[:2]
        temple_present, bottom_left_present, bottom_right_present = (
            analyser.check_mandatory_seals(seal_centers, img_w, img_h)
        )

    mandatory_count = (
        int(temple_present) +
        int(bottom_left_present) +
        int(bottom_right_present)
    )

    extra_seals = max(0, len(filtered_boxes) - mandatory_count)

    # ------------------------------------------------------------------
    # Return everything as a plain dict
    # ------------------------------------------------------------------
    return {
        "annotated_image":       annotated_image,
        "orientation":           orientation_class,
        "auto_corrected":        auto_corrected,
        "total_seals_detected":  len(filtered_boxes),
        "temple_seal":           "Present" if temple_present       else "Missing",
        "bottom_left_seal":      "Present" if bottom_left_present  else "Missing",
        "bottom_right_seal":     "Present" if bottom_right_present else "Missing",
        "mandatory_seals_found": f"{mandatory_count}/3",
        "extra_seals":           extra_seals,
        "alignment_status":      alignment_status,
        "angle":                 round(angle, 2),
        "distance":              round(distance, 2),
        "vertical_offset":       round(vertical_offset, 2),
    }