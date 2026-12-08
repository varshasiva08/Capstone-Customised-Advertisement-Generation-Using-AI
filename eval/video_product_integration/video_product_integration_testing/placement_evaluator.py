
import numpy as np
from math import hypot

class PlacementEvaluator:
    """
    Evaluates handbag presence and approximate carrying position.

    Supported positions:
    - hand_held
    - elbow_held
    - shoulder_carried

    Classification uses distances between the handbag segmentation
    mask and detected body/hand landmarks.

    Physical grip is not verified.
    """

    MIN_BAG_CONFIDENCE = 0.10
    MIN_LANDMARK_VISIBILITY = 0.50

    # Provisional thresholds based on the calibration videos.
    ELBOW_DISTANCE_LIMIT = 0.06

    HAND_FINGER_DISTANCE_LIMIT = 0.06
    HAND_ELBOW_DISTANCE_MIN = 0.10
    HAND_ELBOW_DISTANCE_MAX = 0.14

    SHOULDER_DISTANCE_LIMIT = 0.22
    SHOULDER_ELBOW_DISTANCE_MIN = 0.24

    FINGERTIP_NAMES = {
        "thumb_tip",
        "index_tip",
        "middle_tip",
        "ring_tip",
        "pinky_tip"
    }

    @staticmethod
    def _distance_to_mask(point, handbag_mask):
        """Return minimum pixel distance from a point to the mask."""

        mask_y, mask_x = np.where(handbag_mask > 0)

        if len(mask_x) == 0:
            return None

        distances = np.sqrt(
            (mask_x - point["x"]) ** 2
            + (mask_y - point["y"]) ** 2
        )

        return float(distances.min())

    def evaluate(
        self,
        handbag_detections,
        pose_result,
        hand_detections,
        handbag_segmentation=None
    ):

        if not handbag_detections:
            return {
                "status": "FAIL",
                "detected_position": None,
                "reason": "No handbag detected"
            }

        valid_bags = [
            bag for bag in handbag_detections
            if bag["confidence"] >= self.MIN_BAG_CONFIDENCE
        ]

        if not valid_bags:
            return {
                "status": "INCONCLUSIVE",
                "detected_position": None,
                "reason": "Handbag confidence is insufficient"
            }

        if pose_result is None:
            return {
                "status": "INCONCLUSIVE",
                "detected_position": None,
                "reason": "Person or body landmarks not detected"
            }

        bag = max(valid_bags, key=lambda item: item["confidence"])

        # Validate the handbag segmentation mask.
        handbag_mask = None

        if handbag_segmentation is not None:
            candidate_mask = handbag_segmentation.get("mask")

            if (
                isinstance(candidate_mask, np.ndarray)
                and candidate_mask.ndim == 2
                and candidate_mask.shape == (
                    pose_result["image_height"],
                    pose_result["image_width"]
                )
                and np.any(candidate_mask)
            ):
                handbag_mask = candidate_mask

        if handbag_mask is None:
            return {
                "status": "INCONCLUSIVE",
                "detected_position": None,
                "reason": "Valid handbag segmentation mask unavailable",
                "handbag_confidence": bag["confidence"],
                "physical_grip_verified": False
            }

        # Calculate a reference point from the upper portion of the mask.
        mask = handbag_mask
        row_widths = (mask > 0).sum(axis=1)
        max_width = int(row_widths.max())

        valid_rows = [
            row for row, row_width in enumerate(row_widths)
            if row_width >= 0.50 * max_width
        ]

        if not valid_rows:
            return {
                "status": "INCONCLUSIVE",
                "detected_position": None,
                "reason": "Unable to calculate handbag reference point",
                "handbag_confidence": bag["confidence"],
                "physical_grip_verified": False
            }

        reference_y = valid_rows[0]
        reference_x_values = np.where(mask[reference_y] > 0)[0]

        if len(reference_x_values) == 0:
            return {
                "status": "INCONCLUSIVE",
                "detected_position": None,
                "reason": "Unable to calculate handbag reference point",
                "handbag_confidence": bag["confidence"],
                "physical_grip_verified": False
            }

        bag_reference = (
            float(reference_x_values.mean()),
            float(reference_y)
        )

        width = pose_result["image_width"]
        height = pose_result["image_height"]

        diagonal = hypot(width, height)

        if diagonal <= 0:
            return {
                "status": "INCONCLUSIVE",
                "detected_position": None,
                "reason": "Invalid image dimensions"
            }

        landmarks = pose_result["landmarks"]

        # Calculate the minimum distance from selected body landmarks.
        def body_distance(names):

            points = [
                landmarks[name]
                for name in names
                if name in landmarks
                and landmarks[name]["visibility"]
                >= self.MIN_LANDMARK_VISIBILITY
            ]

            if not points:
                return None

            mask_distances = [
                self._distance_to_mask(point, handbag_mask)
                for point in points
            ]

            mask_distances = [
                distance for distance in mask_distances
                if distance is not None
            ]

            if not mask_distances:
                return None

            return min(mask_distances) / diagonal

        elbow_distance = body_distance([
            "left_elbow",
            "right_elbow"
        ])

        shoulder_distance = body_distance([
            "left_shoulder",
            "right_shoulder"
        ])

        # Convert normalized fingertip coordinates into pixels.
        fingertip_points = []

        for hand in hand_detections or []:
            for point in hand.get("landmarks", []):
                if point["name"] in self.FINGERTIP_NAMES:
                    fingertip_points.append({
                        "x": point["x"] * width,
                        "y": point["y"] * height
                    })

        finger_distance = None

        if fingertip_points:
            mask_distances = [
                self._distance_to_mask(point, handbag_mask)
                for point in fingertip_points
            ]

            mask_distances = [
                distance for distance in mask_distances
                if distance is not None
            ]

            if mask_distances:
                finger_distance = min(mask_distances) / diagonal

        distances = {
            "reference_method": "segmentation_mask_nearest_distance",
            "finger_held": (
                round(finger_distance, 4)
                if finger_distance is not None else None
            ),
            "elbow_held": (
                round(elbow_distance, 4)
                if elbow_distance is not None else None
            ),
            "shoulder_carried": (
                round(shoulder_distance, 4)
                if shoulder_distance is not None else None
            )
        }

        possible_positions = []

        # Elbow-held classification.
        if (
            elbow_distance is not None
            and shoulder_distance is not None
            and elbow_distance <= self.ELBOW_DISTANCE_LIMIT
            and shoulder_distance - elbow_distance >= 0.02
        ):
            possible_positions.append("elbow_held")

        # Hand-held classification.
        if (
            finger_distance is not None
            and elbow_distance is not None
            and finger_distance <= self.HAND_FINGER_DISTANCE_LIMIT
            and self.HAND_ELBOW_DISTANCE_MIN
            <= elbow_distance
            <= self.HAND_ELBOW_DISTANCE_MAX
        ):
            possible_positions.append("hand_held")

        # Shoulder-carried classification.
        if (
            shoulder_distance is not None
            and elbow_distance is not None
            and shoulder_distance <= self.SHOULDER_DISTANCE_LIMIT
            and elbow_distance >= self.SHOULDER_ELBOW_DISTANCE_MIN
        ):
            possible_positions.append("shoulder_carried")

        common_result = {
            "handbag_confidence": bag["confidence"],
            "normalized_distances": distances,
            "physical_grip_verified": False,
            "bag_reference_point": [
                round(bag_reference[0], 2),
                round(bag_reference[1], 2)
            ],
            "reference_method": "segmentation_mask_nearest_distance"
        }

        if len(possible_positions) == 1:
            return {
                "status": "PASS",
                "detected_position": possible_positions[0],
                "reason": (
                    "Carrying position matched the calibrated "
                    "distance conditions"
                ),
                **common_result
            }

        return {
            "status": "INCONCLUSIVE",
            "detected_position": None,
            "reason": (
                "Measurements were insufficient or did not uniquely "
                "match a carrying position"
            ),
            "possible_positions": possible_positions,
            **common_result
        }
