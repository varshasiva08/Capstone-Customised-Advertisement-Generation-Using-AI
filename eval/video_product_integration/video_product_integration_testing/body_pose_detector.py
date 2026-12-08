import cv2
import mediapipe as mp


class BodyPoseDetector:
    """Automatically detects body landmarks using MediaPipe."""

    LANDMARKS = {
        "left_shoulder": 11,
        "right_shoulder": 12,
        "left_elbow": 13,
        "right_elbow": 14,
        "left_wrist": 15,
        "right_wrist": 16
    }

    def __init__(
        self,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ):
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )

    def detect(self, image):
        """
        Detect body landmarks in an OpenCV image.

        Returns pixel coordinates and visibility confidence.
        Returns None when no person is detected.
        """
        if image is None:
            return None

        height, width = image.shape[:2]

        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        result = self.pose.process(rgb_image)

        if not result.pose_landmarks:
            return None

        landmarks = {}

        for name, index in self.LANDMARKS.items():
            point = result.pose_landmarks.landmark[index]

            landmarks[name] = {
                "x": round(point.x * width, 2),
                "y": round(point.y * height, 2),
                "visibility": round(point.visibility, 4)
            }

        return {
            "image_width": width,
            "image_height": height,
            "landmarks": landmarks
        }

    def close(self):
        self.pose.close()
