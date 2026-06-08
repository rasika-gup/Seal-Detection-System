import pandas as pd


class ReportGenerator:
    """
    Collects per-image result rows and writes them to an Excel report.
    """

    def __init__(self):
        self.rows = []

    def add_row(
        self,
        image_name,
        total_seals,
        distance,
        angle,
        vertical_offset,
        alignment_status,
        temple_present,
        bottom_left_present,
        bottom_right_present,
        mandatory_count
    ):
        """
        Add one row of results for a processed image.
        """
        self.rows.append({
            "Image Name":                image_name,
            "Total Seals Detected":      total_seals,
            "Bottom Seal Distance (px)": round(distance, 2),
            "Bottom Seal Angle":         round(angle, 2),
            "Vertical Offset":           round(vertical_offset, 2),
            "Alignment Status":          alignment_status,
            "Temple Seal":               "Present" if temple_present       else "Missing",
            "Bottom Left Seal":          "Present" if bottom_left_present  else "Missing",
            "Bottom Right Seal":         "Present" if bottom_right_present else "Missing",
            "Mandatory Seals Found":     f"{mandatory_count}/3",
        })

    def save_excel(self, output_path="seal_detection_report.xlsx"):
        """
        Write all collected rows to an Excel file.
        Returns the output path so the caller can open it.
        """
        df = pd.DataFrame(self.rows)
        df.to_excel(output_path, index=False)
        return output_path

    def has_data(self):
        """
        Returns True if at least one row has been added.
        """
        return len(self.rows) > 0
