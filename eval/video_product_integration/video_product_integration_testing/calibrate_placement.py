
import argparse
import csv
import cv2
import numpy as np

from math import hypot
from pathlib import Path

from .handbag_detector import HandbagDetector
from .handbag_segmentation_detector import HandbagSegmentationDetector
from .body_pose_detector import BodyPoseDetector
from .hand_landmark_detector import HandLandmarkDetector


def distance_to_mask(point, handbag_mask):
    """Calculate minimum pixel distance from a point to the handbag mask."""

    mask_y, mask_x = np.where(handbag_mask > 0)

    if len(mask_x) == 0:
        return None

    distances = np.sqrt(
        (mask_x - point["x"]) ** 2
        + (mask_y - point["y"]) ** 2
    )

    return float(distances.min())


def calibrate_video(video_path, expected_position, sample_interval=1.0):

    video_path = Path(video_path)

    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0 or total_frames <= 0:
        cap.release()
        raise ValueError(f"Invalid video properties: {video_path}")

    duration = total_frames / fps

    handbag_detector = HandbagDetector()
    segmentation_detector = HandbagSegmentationDetector()
    pose_detector = BodyPoseDetector()
    hand_detector = HandLandmarkDetector()

    rows = []
    timestamp = 0.0

    print(f"\nProcessing: {video_path.name}")
    print(f"Reference position: {expected_position}")

    try:
        while timestamp < duration:

            cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
            success, frame = cap.read()

            if not success:
                timestamp += sample_interval
                continue

            height, width = frame.shape[:2]
            diagonal = hypot(width, height)

            if diagonal <= 0:
                timestamp += sample_interval
                continue

            handbags = handbag_detector.detect(frame)

            segmentation = segmentation_detector.detect(
                frame,
                handbags
            )

            pose = pose_detector.detect(frame)
            hands = hand_detector.detect(frame)

            row = {
                "reference_video_position": expected_position,
                "timestamp_seconds": round(timestamp, 2),
                "handbag_detected": bool(handbags),
                "hand_confidence": "",
                "finger_distance_normalized": "",
                "elbow_distance_normalized": "",
                "shoulder_distance_normalized": ""
            }

            handbag_mask = None

            if segmentation is not None:
                candidate_mask = segmentation.get("mask")

                if (
                    isinstance(candidate_mask, np.ndarray)
                    and candidate_mask.ndim == 2
                    and candidate_mask.shape == (height, width)
                    and np.any(candidate_mask)
                ):
                    handbag_mask = candidate_mask

            if handbags:
                bag = max(
                    handbags,
                    key=lambda item: item["confidence"]
                )

                row["hand_confidence"] = bag["confidence"]

            # Record distances only when a valid segmentation mask exists.
            if handbag_mask is not None:

                if hands:
                    finger_points = [
                        {
                            "x": landmark["pixel_x"],
                            "y": landmark["pixel_y"]
                        }
                        for hand in hands
                        for landmark in hand["landmarks"]
                        if landmark["name"] in {
                            "thumb_tip",
                            "index_tip",
                            "middle_tip",
                            "ring_tip",
                            "pinky_tip"
                        }
                    ]

                    if finger_points:
                        distances = [
                            distance_to_mask(point, handbag_mask)
                            for point in finger_points
                        ]

                        distances = [
                            distance for distance in distances
                            if distance is not None
                        ]

                        if distances:
                            row["finger_distance_normalized"] = round(
                                min(distances) / diagonal, 4
                            )

                if pose:
                    landmarks = pose["landmarks"]

                    for column, names in {
                        "elbow_distance_normalized": [
                            "left_elbow",
                            "right_elbow"
                        ],
                        "shoulder_distance_normalized": [
                            "left_shoulder",
                            "right_shoulder"
                        ]
                    }.items():

                        points = [
                            landmarks[name]
                            for name in names
                            if name in landmarks
                            and landmarks[name]["visibility"] >= 0.50
                        ]

                        if points:
                            distances = [
                                distance_to_mask(point, handbag_mask)
                                for point in points
                            ]

                            distances = [
                                distance for distance in distances
                                if distance is not None
                            ]

                            if distances:
                                row[column] = round(
                                    min(distances) / diagonal, 4
                                )

            rows.append(row)

            print(
                f"{timestamp:.1f}s | "
                f"Handbag: {bool(handbags)} | "
                f"Valid mask: {handbag_mask is not None}"
            )

            timestamp += sample_interval

    finally:
        cap.release()
        pose_detector.close()
        hand_detector.close()

    return rows


def main():

    parser = argparse.ArgumentParser(
        description="Generate handbag placement calibration measurements"
    )

    parser.add_argument("--hand-held", required=True)
    parser.add_argument("--elbow-held", required=True)
    parser.add_argument("--shoulder-carried", required=True)

    parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="Seconds between sampled frames"
    )

    parser.add_argument(
        "--output",
        default=str(
            Path(__file__).parent / "placement_calibration.csv"
        ),
        help="Output CSV path"
    )

    args = parser.parse_args()

    if args.interval <= 0:
        parser.error("--interval must be greater than zero")

    video_inputs = [
        ("hand_held", args.hand_held),
        ("elbow_held", args.elbow_held),
        ("shoulder_carried", args.shoulder_carried)
    ]

    all_rows = []

    for expected_position, video_path in video_inputs:
        rows = calibrate_video(
            video_path,
            expected_position,
            args.interval
        )

        all_rows.extend(rows)

    fieldnames = [
        "reference_video_position",
        "timestamp_seconds",
        "handbag_detected",
        "hand_confidence",
        "finger_distance_normalized",
        "elbow_distance_normalized",
        "shoulder_distance_normalized"
    ]

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    print("\nCALIBRATION COMPLETE")
    print("--------------------")
    print("Total sampled frames:", len(all_rows))
    print("CSV saved:", output_path)


if __name__ == "__main__":
    main()
