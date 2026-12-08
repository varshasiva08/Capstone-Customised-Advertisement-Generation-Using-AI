
from pathlib import Path
from ultralytics import YOLO


class HandbagDetector:
    """Automatically detects handbags in images and video frames."""

    def __init__(
        self,
        model_path="yolov8s-worldv2.pt",
        confidence=0.10,
        iou_threshold=0.45
    ):
        model_path = Path(model_path)

        if not model_path.exists():
            raise FileNotFoundError(
                f"YOLO model not found: {model_path.resolve()}"
            )

        self.model = YOLO(str(model_path))
        self.confidence = confidence
        self.iou_threshold = iou_threshold

        self.model.set_classes(["handbag"])

    def detect(self, image):
        """
        Detect handbags and suppress duplicate overlapping boxes.

        Returns:
        - bounding_box: [x1, y1, x2, y2]
        - confidence: detection confidence
        """

        result = self.model.predict(
            source=image,
            conf=self.confidence,
            iou=self.iou_threshold,
            agnostic_nms=True,
            verbose=False
        )[0]

        detections = []

        for box in result.boxes:
            detections.append({
                "bounding_box": [
                    round(float(value), 2)
                    for value in box.xyxy[0]
                ],
                "confidence": round(float(box.conf[0]), 4)
            })

        return detections
