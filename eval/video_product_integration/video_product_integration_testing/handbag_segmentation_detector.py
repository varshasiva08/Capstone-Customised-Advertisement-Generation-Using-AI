
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


class HandbagSegmentationDetector:
    """Extracts the segmentation mask matching a detected handbag."""

    HANDBAG_CLASS_ID = 26

    def __init__(
        self,
        model_path="yolov8s-seg.pt",
        confidence=0.10
    ):
        model_path = Path(model_path)

        if not model_path.exists():
            raise FileNotFoundError(
                f"Segmentation model not found: {model_path.resolve()}"
            )

        self.model = YOLO(str(model_path))
        self.confidence = confidence

    @staticmethod
    def calculate_iou(box_a, box_b):
        """Calculate intersection over union between two boxes."""

        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b

        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)

        intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)

        area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
        area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

        union = area_a + area_b - intersection

        return intersection / union if union > 0 else 0.0

    def detect(self, image, handbag_detections):
        """
        Find the segmentation mask matching the selected YOLO-World bag.

        Returns None if no sufficiently matching mask is found.
        """

        if not handbag_detections:
            return None

        # Select the same handbag used by the evaluator.
        selected_bag = max(
            handbag_detections,
            key=lambda item: item["confidence"]
        )

        target_box = selected_bag["bounding_box"]

        result = self.model.predict(
            image,
            conf=self.confidence,
            classes=[self.HANDBAG_CLASS_ID],
            verbose=False
        )[0]

        if result.masks is None or result.boxes is None:
            return None

        if len(result.masks.data) == 0:
            return None

        # Match each segmentation box to the YOLO-World box.
        best_index = None
        best_iou = 0.0

        for index, box in enumerate(result.boxes.xyxy):
            segmentation_box = box.cpu().numpy().tolist()

            iou = self.calculate_iou(
                target_box,
                segmentation_box
            )

            if iou > best_iou:
                best_iou = iou
                best_index = index

        # Avoid using an unrelated segmentation mask.
        if best_index is None or best_iou < 0.10:
            return None

        polygon = result.masks.xy[best_index].astype(np.int32)

        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [polygon], 255)

        segmentation_confidence = float(
            result.boxes.conf[best_index]
        )

        return {
            "bounding_box": result.boxes.xyxy[
                best_index
            ].cpu().numpy().tolist(),
            "confidence": round(segmentation_confidence, 4),
            "mask": mask,
            "iou": round(best_iou, 4)
        }
