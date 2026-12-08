
import cv2
import mediapipe as mp


class HandLandmarkDetector:
    """
    Detects left and right hands and their 21 landmarks.

    Returns landmark coordinates in both normalized and pixel form.
    This detects hand geometry; it does not prove physical grip.
    """

    LANDMARK_NAMES = [
        "wrist",
        "thumb_cmc",
        "thumb_mcp",
        "thumb_ip",
        "thumb_tip",
        "index_mcp",
        "index_pip",
        "index_dip",
        "index_tip",
        "middle_mcp",
        "middle_pip",
        "middle_dip",
        "middle_tip",
        "ring_mcp",
        "ring_pip",
        "ring_dip",
        "ring_tip",
        "pinky_mcp",
        "pinky_pip",
        "pinky_dip",
        "pinky_tip"
    ]

    def __init__(
        self,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ):
        self.mp_hands = mp.solutions.hands

        self.detector = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_num_hands,
            model_complexity=1,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )

    def detect(self, image):
        """
        Detect hands in an OpenCV BGR image.

        Returns a list containing handedness and 21 landmarks
        for each detected hand.
        """

        if image is None or image.size == 0:
            raise ValueError("Input image is empty")

        height, width = image.shape[:2]

        rgb_image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        results = self.detector.process(rgb_image)

        detections = []

        if not results.multi_hand_landmarks:
            return detections

        for i, hand_landmarks in enumerate(
            results.multi_hand_landmarks
        ):
            handedness = "Unknown"
            handedness_score = None

            if results.multi_handedness:
                classification = (
                    results.multi_handedness[i].classification[0]
                )

                handedness = classification.label
                handedness_score = round(
                    classification.score, 4
                )

            landmarks = []

            for index, landmark in enumerate(
                hand_landmarks.landmark
            ):
                landmarks.append({
                    "name": self.LANDMARK_NAMES[index],
                    "x": round(landmark.x, 6),
                    "y": round(landmark.y, 6),
                    "z": round(landmark.z, 6),
                    "pixel_x": round(landmark.x * width, 2),
                    "pixel_y": round(landmark.y * height, 2)
                })

            detections.append({
                "handedness": handedness,
                "handedness_confidence": handedness_score,
                "landmark_count": len(landmarks),
                "landmarks": landmarks
            })

        return detections

    def close(self):
        """Release MediaPipe resources."""
        self.detector.close()
