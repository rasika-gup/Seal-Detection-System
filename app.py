# app.py
#
# Streamlit UI for Power Meter Seal Detection.
# All detection logic lives in pipeline.py — this file is UI only.

import os
import numpy as np
import streamlit as st
from PIL import Image

from pipeline  import run_pipeline
from reporting import ReportGenerator

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="Power Meter Seal Detection",
    page_icon="🔍",
    layout="wide"
)

st.title("Power Meter Seal Detection")
st.markdown("Upload power meter images to detect seals using YOLOv8")

# -----------------------------
# OUTPUT FOLDER
# -----------------------------
OUTPUT_DIR = "predictions"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------
# REPORTER — collects rows for Excel export
# -----------------------------
reporter = ReportGenerator()

# -----------------------------
# SIDEBAR
# -----------------------------
st.sidebar.header("Detection Settings")

confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.1,
    max_value=1.0,
    value=0.5,
    step=0.05
)

# -----------------------------
# FILE UPLOADER
# -----------------------------
uploaded_files = st.file_uploader(
    "Upload Images",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True
)

# -----------------------------
# PROCESS IMAGES
# -----------------------------
if uploaded_files:

    # Clear old predictions
    for file in os.listdir(OUTPUT_DIR):
        os.remove(os.path.join(OUTPUT_DIR, file))

    for uploaded_file in uploaded_files:

        st.markdown("---")
        st.subheader(f"📁 {uploaded_file.name}")

        # Load image
        image    = Image.open(uploaded_file).convert("RGB")
        image_np = np.array(image)

        # Run the full pipeline (same code path as the API)
        with st.spinner("Running detection..."):
            results = run_pipeline(image_np, confidence=confidence)

        # ---------------------------
        # DISPLAY IMAGE
        # ---------------------------
        st.image(
            results["annotated_image"],
            caption="Detection Result",
            width=500
        )

        # Save output image
        output_path = os.path.join(OUTPUT_DIR, f"pred_{uploaded_file.name}")
        Image.fromarray(results["annotated_image"]).save(output_path)

        # ---------------------------
        # ORIENTATION INFO
        # ---------------------------
        st.write(
            f"**Meter Orientation:** {results['orientation']} &nbsp;&nbsp; "
            f"**Image Auto-Corrected:** {'Yes' if results['auto_corrected'] else 'No'}"
        )

        # ---------------------------
        # DETECTION SUMMARY
        # ---------------------------
        st.subheader("Detection Summary")

        if results["total_seals_detected"] > 0:

            st.success(f"Detected {results['total_seals_detected']} seal(s)")

            # ---------------------------
            # MANDATORY SEAL ANALYSIS
            # ---------------------------
            st.subheader("Mandatory Seal Analysis")

            # Temple seal
            if results["temple_seal"] == "Present":
                st.success("Temple Seal : Present")
            else:
                st.error("Temple Seal : Missing")

            # Bottom left seal
            if results["bottom_left_seal"] == "Present":
                st.success("Bottom Left Seal : Present")
            else:
                st.error("Bottom Left Seal : Missing")

            # Bottom right seal
            if results["bottom_right_seal"] == "Present":
                st.success("Bottom Right Seal : Present")
            else:
                st.error("Bottom Right Seal : Missing")

            st.info(f"Mandatory Seals Found : {results['mandatory_seals_found']}")
            st.info(f"Extra Seals : {results['extra_seals']}")

            if results["mandatory_seals_found"] == "3/3":
                st.success("All Mandatory Seals Present")
            else:
                st.warning("One or More Mandatory Seals Missing")

            # ---------------------------
            # ALIGNMENT ANALYSIS
            # Only shown when a bottom pair was found
            # ---------------------------
            if results["alignment_status"] != "No pair found":

                st.subheader("Bottom Seal Analysis")

                st.write(f"Distance: {results['distance']} px")
                st.write(f"Angle: {results['angle']}°")
                st.write(f"Vertical Offset: {results['vertical_offset']} px")

                if results["alignment_status"] == "Misaligned":
                    st.error("Possible seal misalignment detected")
                else:
                    st.success("Bottom seals appear properly aligned")

                # Add to Excel report
                reporter.add_row(
                    image_name           = uploaded_file.name,
                    total_seals          = results["total_seals_detected"],
                    distance             = results["distance"],
                    angle                = results["angle"],
                    vertical_offset      = results["vertical_offset"],
                    alignment_status     = results["alignment_status"],
                    temple_present       = results["temple_seal"] == "Present",
                    bottom_left_present  = results["bottom_left_seal"] == "Present",
                    bottom_right_present = results["bottom_right_seal"] == "Present",
                    mandatory_count      = int(results["mandatory_seals_found"][0]),
                )

        else:
            st.warning("No seals detected")

    # ---------------------------
    # EXCEL REPORT DOWNLOAD
    # ---------------------------
    if reporter.has_data():

        report_path = reporter.save_excel()

        with open(report_path, "rb") as f:
            st.download_button(
                label     = "📥 Download Excel Report",
                data      = f,
                file_name = "seal_detection_report.xlsx",
                mime      = (
                    "application/vnd.openxmlformats-officedocument"
                    ".spreadsheetml.sheet"
                )
            )

# -----------------------------
# FOOTER
# -----------------------------
st.markdown("---")
st.markdown("YOLOv8 Power Meter Seal Detection System")