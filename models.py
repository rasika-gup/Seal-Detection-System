import cv2
from ultralytics import YOLO


class OrientationCorrector:
    """
    Loads the orientation model and corrects meter images
    that are rotated 90, 180, or 270 degrees.
    """

    def __init__(self):
        self.model = YOLO("orientation_model.pt")

    def correct(self, image_np):
        """
        Run the orientation model on the image.
        Rotate the image back to upright if needed.

        Returns:
            corrected_image_np  : numpy array, always upright
            orientation_class   : string — 'upright', 'rotated_90',
                                  'rotated_180', or 'rotated_270'
        """
        results = self.model.predict(source=image_np, verbose=False)

        class_id          = int(results[0].probs.top1)
        orientation_class = results[0].names[class_id]

        if orientation_class == "upright":
            return image_np, orientation_class

        elif orientation_class == "rotated_90":
            # Camera rotated 90 CW → rotate 90 CCW to correct
            corrected = cv2.rotate(image_np, cv2.ROTATE_90_COUNTERCLOCKWISE)

        elif orientation_class == "rotated_180":
            corrected = cv2.rotate(image_np, cv2.ROTATE_180)

        elif orientation_class == "rotated_270":
            # Camera rotated 90 CCW → rotate 90 CW to correct
            corrected = cv2.rotate(image_np, cv2.ROTATE_90_CLOCKWISE)

        else:
            # Unknown class — return as-is
            corrected = image_np

        return corrected, orientation_class
