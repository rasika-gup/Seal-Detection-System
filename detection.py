import cv2
import math
import numpy as np
from ultralytics import YOLO


class SealDetector:
    """
    Loads the YOLO seal detection model.
    Runs inference, filters overlapping boxes, and draws results.
    """

    def __init__(self):
        self.model = YOLO("best_v3.pt")

    def run(self, image_np, confidence):
        """
        Run YOLO seal detection and remove duplicate boxes (IoU > 0.80).

        Returns:
            filtered_boxes  : list of kept indices
            xyxy            : numpy array of all box coordinates
            confs           : numpy array of all confidence scores
        Returns ([], None, None) when no boxes are detected.
        """
        results = self.model.predict(
            source=image_np,
            conf=confidence,
            iou=0.45
        )

        boxes = results[0].boxes

        if len(boxes) == 0:
            return [], None, None

        xyxy  = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()

        # Sort by confidence descending — keep highest confidence first
        indices = np.argsort(confs)[::-1]
        keep    = []

        for i in indices:

            x1, y1, x2, y2 = xyxy[i]
            current_area    = (x2 - x1) * (y2 - y1)
            keep_box        = True

            for kept_idx in keep:

                kx1, ky1, kx2, ky2 = xyxy[kept_idx]
                kept_area    = (kx2 - kx1) * (ky2 - ky1)

                xx1 = max(x1, kx1);  yy1 = max(y1, ky1)
                xx2 = min(x2, kx2);  yy2 = min(y2, ky2)

                intersection = max(0, xx2 - xx1) * max(0, yy2 - yy1)
                union        = current_area + kept_area - intersection
                iou          = intersection / union if union > 0 else 0

                # Remove duplicate boxes
                if iou > 0.80:
                    keep_box = False
                    break

            if keep_box:
                keep.append(i)

        return keep, xyxy, confs

    def draw(self, image_np, filtered_boxes, xyxy, confs):
        """
        Draw green bounding boxes on a copy of the image.
        Collect the center point of each detected seal.

        Returns:
            annotated_image : image with boxes drawn
            seal_centers    : list of dicts with keys:
                              center, box, conf, cx, cy
        """
        annotated_image = image_np.copy()
        seal_centers    = []

        for idx in filtered_boxes:

            x1, y1, x2, y2 = map(int, xyxy[idx])
            conf = confs[idx]
            cx   = int((x1 + x2) / 2)
            cy   = int((y1 + y2) / 2)

            seal_centers.append({
                "center": (cx, cy),
                "box":    (x1, y1, x2, y2),
                "conf":   conf,
                "cx":     cx,
                "cy":     cy
            })

            # Draw bounding box
            cv2.rectangle(
                annotated_image,
                (x1, y1), (x2, y2),
                (0, 255, 0), 2
            )

            # Draw label
            cv2.putText(
                annotated_image,
                f"Seal {conf:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 255, 0), 2
            )

        return annotated_image, seal_centers


class SealAnalyser:
    """
    Analyses seal positions to determine:
      1. The best bottom pair and whether it looks misaligned.
      2. Which mandatory seals are present based on image regions.

    No model is needed here — purely geometry and thresholds.
    """

    # -------------------------------------------------
    # Alignment thresholds (do not change)
    # -------------------------------------------------
    ANGLE_THRESHOLD          = 19     # degrees
    VERTICAL_OFFSET_THRESHOLD = 190   # pixels
    MIN_HORIZONTAL_DISTANCE  = 120    # pixels — ignore seals too close together
    LOWER_HALF_CUTOFF        = 0.45   # seals must be in the bottom 55% of image

    # -------------------------------------------------
    # Mandatory seal region boundaries (do not change)
    # -------------------------------------------------
    TEMPLE_Y_LIMIT     = 0.45   # top 45% of image height
    TEMPLE_X_MIN       = 0.25   # middle 50% of image width
    TEMPLE_X_MAX       = 0.75
    BOTTOM_Y_MIN       = 0.60   # bottom 40% of image height
    BOTTOM_LEFT_X_MAX  = 0.50   # left half
    BOTTOM_RIGHT_X_MIN = 0.50   # right half

    def find_best_pair(self, seal_centers, annotated_image):
        """
        Find the best horizontally-separated pair of lower seals.
        Score each candidate pair and pick the highest-scoring one.
        Draw a connecting line (green = aligned, red = suspicious).

        Returns:
            annotated_image : image with line drawn
            best_pair       : tuple (s1, s2) or None
            distance        : float, pixel distance between pair centers
            angle           : float, degrees from horizontal
            vertical_offset : float, pixel height difference
            suspicious      : bool, True if misalignment thresholds exceeded
        """
        best_pair       = None
        distance        = 0
        angle           = 0
        vertical_offset = 0
        suspicious      = False

        if len(seal_centers) < 2:
            return annotated_image, best_pair, distance, angle, vertical_offset, suspicious

        image_height = annotated_image.shape[0]
        best_score   = -999999

        for i in range(len(seal_centers)):
            for j in range(i + 1, len(seal_centers)):

                s1 = seal_centers[i]
                s2 = seal_centers[j]

                x1, y1 = s1["center"]
                x2, y2 = s2["center"]

                # Only consider lower-half seals
                if y1 < image_height * self.LOWER_HALF_CUTOFF:
                    continue
                if y2 < image_height * self.LOWER_HALF_CUTOFF:
                    continue

                dx = abs(x2 - x1)
                dy = abs(y2 - y1)

                # Ignore seals that are too close horizontally
                if dx < self.MIN_HORIZONTAL_DISTANCE:
                    continue

                # Scoring: prefer lower, wider, vertically-aligned pairs
                bottom_priority   = (y1 + y2) * 2
                vertical_penalty  = dy * 6
                horizontal_reward = dx * 2

                score = horizontal_reward + bottom_priority - vertical_penalty

                if score > best_score:
                    best_score = score
                    best_pair  = (s1, s2)

        if best_pair is None:
            return annotated_image, best_pair, distance, angle, vertical_offset, suspicious

        # Calculate distance, angle, vertical offset
        s1, s2  = best_pair
        x1, y1  = s1["center"]
        x2, y2  = s2["center"]

        dx = x2 - x1
        dy = y2 - y1

        distance  = math.sqrt(dx**2 + dy**2)
        raw_angle = math.degrees(math.atan2(dy, dx))
        angle     = abs(raw_angle)

        if angle > 90:
            angle = 180 - angle

        vertical_offset = abs(dy)

        # Tamper detection thresholds
        if angle > self.ANGLE_THRESHOLD:
            suspicious = True
        elif vertical_offset > self.VERTICAL_OFFSET_THRESHOLD:
            suspicious = True

        # Draw connecting line on image
        line_color = (255, 0, 0) if suspicious else (0, 255, 0)

        cv2.line(annotated_image, (x1, y1), (x2, y2), line_color, 3)

        mid_x = int((x1 + x2) / 2)
        mid_y = int((y1 + y2) / 2)

        cv2.putText(
            annotated_image,
            f"Angle: {angle:.1f}",
            (mid_x, mid_y - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, line_color, 2
        )

        cv2.putText(
            annotated_image,
            f"Dist: {distance:.1f}",
            (mid_x, mid_y + 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, line_color, 2
        )

        return annotated_image, best_pair, distance, angle, vertical_offset, suspicious

    def check_mandatory_seals(self, seal_centers, image_width, image_height):
        """
        Determine presence of each mandatory seal purely from seal positions.
        No dependency on best_pair, suspicious, angle, or distance.

        Three mandatory seals:
          - Temple seal    : upper-centre region
          - Bottom Left    : lower-left region
          - Bottom Right   : lower-right region

        Returns:
            temple_present       : bool
            bottom_left_present  : bool
            bottom_right_present : bool
        """
        temple_y_limit     = image_height * self.TEMPLE_Y_LIMIT
        temple_x_min       = image_width  * self.TEMPLE_X_MIN
        temple_x_max       = image_width  * self.TEMPLE_X_MAX
        bottom_y_min       = image_height * self.BOTTOM_Y_MIN
        bottom_left_x_max  = image_width  * self.BOTTOM_LEFT_X_MAX
        bottom_right_x_min = image_width  * self.BOTTOM_RIGHT_X_MIN

        temple_present       = False
        bottom_left_present  = False
        bottom_right_present = False

        for seal in seal_centers:

            cx = seal["cx"]
            cy = seal["cy"]

            if cy < temple_y_limit and temple_x_min <= cx <= temple_x_max:
                temple_present = True

            if cy >= bottom_y_min and cx < bottom_left_x_max:
                bottom_left_present = True

            if cy >= bottom_y_min and cx >= bottom_right_x_min:
                bottom_right_present = True

        return temple_present, bottom_left_present, bottom_right_present
