
import argparse
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .handbag_detector import HandbagDetector
from .handbag_segmentation_detector import HandbagSegmentationDetector
from .body_pose_detector import BodyPoseDetector
from .hand_landmark_detector import HandLandmarkDetector
from .placement_evaluator import PlacementEvaluator


VALID_POSITIONS = [
    "hand_held",
    "elbow_held",
    "shoulder_carried"
]


def test_video(video_path, sample_interval=1.0):

    video_path = Path(video_path)

    if not video_path.is_file():
        raise FileNotFoundError(
            f"Video not found: {video_path}"
        )

    if sample_interval <= 0:
        raise ValueError("Sample interval must be greater than zero")

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError(
            f"Could not open video: {video_path}"
        )

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0 or total_frames <= 0:
        cap.release()
        raise ValueError("Invalid video properties")

    duration = total_frames / fps

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    results_dir = Path(__file__).parent / "results" / "videos"

    run_dir = results_dir / f"{video_path.stem}_{run_id}"
    frames_dir = run_dir / "annotated_frames"

    frames_dir.mkdir(parents=True, exist_ok=True)

    handbag_detector = HandbagDetector()
    segmentation_detector = HandbagSegmentationDetector()
    pose_detector = BodyPoseDetector()
    hand_detector = HandLandmarkDetector()
    evaluator = PlacementEvaluator()

    frame_results = []
    timestamp = 0.0

    try:

        while timestamp < duration:

            cap.set(
                cv2.CAP_PROP_POS_MSEC,
                timestamp * 1000
            )

            success, frame = cap.read()

            if not success:
                timestamp += sample_interval
                continue

            # 1. Detect handbags.
            handbags = handbag_detector.detect(frame)

            # 2. Obtain the handbag segmentation mask.
            handbag_segmentation = segmentation_detector.detect(
                frame,
                handbags
            )

            # 3. Detect body landmarks.
            pose = pose_detector.detect(frame)

            # 4. Detect hand landmarks.
            hands = hand_detector.detect(frame)

            # Prepare annotated frame.
            annotated_frame = frame.copy()

            # Display the segmentation mask when available.
            if handbag_segmentation is not None:

                mask = handbag_segmentation["mask"] > 0

                overlay = annotated_frame.copy()
                overlay[mask] = (0, 0, 255)

                annotated_frame = cv2.addWeighted(
                    overlay,
                    0.35,
                    annotated_frame,
                    0.65,
                    0
                )

                # Draw only the selected handbag detection.
                if handbags:
                    selected_handbag = max(
                        handbags,
                        key=lambda item: item["confidence"]
                    )

                    x1, y1, x2, y2 = map(
                        int,
                        selected_handbag["bounding_box"]
                    )

                    confidence = selected_handbag["confidence"]

                    cv2.rectangle(
                        annotated_frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        3
                    )

                    cv2.putText(
                        annotated_frame,
                        f"Handbag: {confidence:.2f}",
                        (x1, max(y1 - 10, 25)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2
                    )

            # 5. Evaluate carrying position.
            if not handbags:

                evaluation = {
                    "status": "NOT_APPLICABLE",
                    "detected_position": None,
                    "reason": "No handbag detected"
                }

            elif pose is None:

                evaluation = {
                    "status": "NOT_APPLICABLE",
                    "detected_position": None,
                    "reason": "Person or body landmarks not detected"
                }

            else:

                evaluation = evaluator.evaluate(
                    handbags,
                    pose,
                    hands,
                    handbag_segmentation
                )

            # Draw the handbag reference point if available.
            reference_point = evaluation.get(
                "bag_reference_point"
            )

            if reference_point is not None:

                point_x, point_y = map(
                    int,
                    reference_point
                )

                cv2.circle(
                    annotated_frame,
                    (point_x, point_y),
                    8,
                    (255, 0, 255),
                    -1
                )

            # Display classification status on every frame.
            detected_position = evaluation.get(
                "detected_position"
            )

            evaluation_status = evaluation["status"]

            if detected_position:
                display_label = (
                    f"{detected_position.upper()} - "
                    f"{evaluation_status}"
                )
            else:
                display_label = evaluation_status

            if evaluation_status == "PASS":
                label_color = (0, 180, 0)
            elif evaluation_status == "FAIL":
                label_color = (0, 0, 220)
            else:
                label_color = (0, 165, 255)

            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.9
            thickness = 2

            (text_width, text_height), baseline = cv2.getTextSize(
                display_label,
                font,
                font_scale,
                thickness
            )

            cv2.rectangle(
                annotated_frame,
                (15, 15),
                (
                    30 + text_width,
                    30 + text_height + baseline
                ),
                label_color,
                -1
            )

            cv2.putText(
                annotated_frame,
                display_label,
                (25, 25 + text_height),
                font,
                font_scale,
                (255, 255, 255),
                thickness
            )

            # Save every sampled frame.
            frame_filename = (
                f"frame_{timestamp:06.2f}s.jpg"
            )

            cv2.imwrite(
                str(frames_dir / frame_filename),
                annotated_frame
            )

            # Save frame-level results.
            frame_results.append({
                "timestamp_seconds": round(timestamp, 2),
                "handbag_detected": bool(handbags),
                "handbag_segmentation_available": (
                    handbag_segmentation is not None
                ),
                "person_detected": pose is not None,
                "hands_detected": len(hands),
                "evaluation": evaluation
            })

            print(
                f"{timestamp:6.1f}s | "
                f"Handbag: {bool(handbags)} | "
                f"Person: {pose is not None} | "
                f"Position: {detected_position or 'UNKNOWN'} | "
                f"Status: {evaluation_status}"
            )

            timestamp += sample_interval

    finally:
        cap.release()
        pose_detector.close()
        hand_detector.close()

    # --------------------------------------------------
    # Generate contact sheet of annotated frames.
    # --------------------------------------------------

    frame_paths = sorted(
        frames_dir.glob("frame_*.jpg")
    )

    contact_sheet_path = None

    if frame_paths:

        columns = 4
        thumbnail_width = 320
        thumbnail_height = 240
        cell_height = 265

        thumbnails = []

        for frame_path in frame_paths:

            image = cv2.imread(str(frame_path))

            if image is None:
                continue

            height, width = image.shape[:2]

            scale = min(
                thumbnail_width / width,
                thumbnail_height / height
            )

            new_width = int(width * scale)
            new_height = int(height * scale)

            resized = cv2.resize(
                image,
                (new_width, new_height)
            )

            cell = np.zeros(
                (cell_height, thumbnail_width, 3),
                dtype=np.uint8
            )

            x_offset = (thumbnail_width - new_width) // 2

            cell[
                0:new_height,
                x_offset:x_offset + new_width
            ] = resized

            thumbnails.append(cell)

        if thumbnails:

            rows = []

            for start in range(
                0,
                len(thumbnails),
                columns
            ):

                row_images = thumbnails[
                    start:start + columns
                ]

                while len(row_images) < columns:

                    blank_cell = np.zeros(
                        (
                            cell_height,
                            thumbnail_width,
                            3
                        ),
                        dtype=np.uint8
                    )

                    row_images.append(blank_cell)

                rows.append(cv2.hconcat(row_images))

            contact_sheet = cv2.vconcat(rows)

            contact_sheet_path = (
                run_dir / "contact_sheet.jpg"
            )

            cv2.imwrite(
                str(contact_sheet_path),
                contact_sheet
            )

            print("Contact sheet saved:", contact_sheet_path)

    # --------------------------------------------------
    # Video-level evaluation.
    # --------------------------------------------------

    handbag_present = any(
        item["handbag_detected"]
        for item in frame_results
    )

    # Only evaluate frames where both the handbag and
    # person are detected.
    carrying_frames = [
        item for item in frame_results
        if item["handbag_detected"]
        and item["person_detected"]
    ]

    detected_positions = [
        item["evaluation"]["detected_position"]
        for item in carrying_frames
        if item["evaluation"].get("detected_position") is not None
    ]

    position_frame_counts = {
        "hand_held": detected_positions.count("hand_held"),
        "elbow_held": detected_positions.count("elbow_held"),
        "shoulder_carried": detected_positions.count(
            "shoulder_carried"
        )
    }

    total_samples = len(frame_results)
    carrying_frame_count = len(carrying_frames)
    classified_frames = len(detected_positions)

    pass_frames = sum(
        item["evaluation"]["status"] == "PASS"
        for item in carrying_frames
    )

    inconclusive_frames = sum(
        item["evaluation"]["status"] == "INCONCLUSIVE"
        for item in carrying_frames
    )

    fail_frames = sum(
        item["evaluation"]["status"] == "FAIL"
        for item in carrying_frames
    )

    # Count frames that could not be evaluated because
    # the handbag or person was missing.
    not_applicable_frames = sum(
        item["evaluation"]["status"] == "NOT_APPLICABLE"
        for item in frame_results
    )

    # Overall classification.
    if not handbag_present:

        overall_status = "FAIL"
        overall_position = None

        reason = (
            "No handbag detected anywhere in the sampled video"
        )

    elif carrying_frame_count < 3:

        overall_status = "INCONCLUSIVE"
        overall_position = None

        reason = (
            "Not enough frames contained both a handbag "
            "and a detected person"
        )

    else:

        overall_position = max(
            position_frame_counts,
            key=position_frame_counts.get
        )

        majority_count = position_frame_counts[
            overall_position
        ]

        # IMPORTANT:
        # Use ALL carrying frames as the denominator.
        # This includes inconclusive frames.
        majority_percentage = (
            majority_count / carrying_frame_count
        )

        if (
            majority_count >= 3
            and majority_percentage >= 0.70
        ):

            overall_status = "PASS"

            reason = (
                f"{overall_position} was consistently detected "
                f"in {majority_count} of {carrying_frame_count} "
                f"carrying frames "
                f"({majority_percentage * 100:.1f}%)"
            )

        else:

            overall_status = "INCONCLUSIVE"
            overall_position = None

            reason = (
                "No carrying position received at least 70% "
                "support across all carrying frames"
            )

    handbag_frames = sum(
        item["handbag_detected"]
        for item in frame_results
    )

    segmentation_frames = sum(
        item["handbag_segmentation_available"]
        for item in frame_results
    )

    report = {
        "test_type": "automatic_video_placement",
        "input_file": str(video_path),
        "video_duration_seconds": round(duration, 2),
        "fps": fps,
        "sample_interval_seconds": sample_interval,
        "total_sampled_frames": total_samples,

        "handbag_present": handbag_present,
        "handbag_detection_rate_percent": round(
            handbag_frames / total_samples * 100,
            2
        ) if total_samples else 0,

        "segmentation_available_frames": segmentation_frames,

        "carrying_frames": carrying_frame_count,
        "classified_frames": classified_frames,

        "detected_position": overall_position,
        "position_frame_counts": position_frame_counts,

        "pass_frames": pass_frames,
        "inconclusive_frames": inconclusive_frames,
        "fail_frames": fail_frames,
        "not_applicable_frames": not_applicable_frames,

        "overall_status": overall_status,
        "reason": reason,

        "frame_results": frame_results,
        "timestamp": datetime.now().isoformat()
    }

    # --------------------------------------------------
    # Save JSON report.
    # --------------------------------------------------

    report_path = run_dir / "report.json"

    with report_path.open("w") as file:
        json.dump(report, file, indent=4)

    # --------------------------------------------------
    # Print video summary.
    # --------------------------------------------------

    print("\nVIDEO PLACEMENT SUMMARY")
    print("-----------------------")
    print("Handbag present:", handbag_present)
    print("Total sampled frames:", total_samples)
    print("Carrying frames:", carrying_frame_count)
    print("Detected position:", overall_position or "INCONCLUSIVE")

    print("\nPosition counts:")

    for position, count in position_frame_counts.items():
        print(f"{position}: {count}")

    print("\nFrame results:")
    print("PASS:", pass_frames)
    print("INCONCLUSIVE:", inconclusive_frames)
    print("FAIL:", fail_frames)
    print("NOT APPLICABLE:", not_applicable_frames)

    print("\nOverall status:", overall_status)
    print("Reason:", reason)
    print("JSON report saved:", report_path)
    print("Annotated frames saved:", frames_dir)

    # --------------------------------------------------
    # Generate visual summary.
    # --------------------------------------------------

    summary_size = 800

    summary_image = np.ones(
        (summary_size, summary_size, 3),
        dtype=np.uint8
    ) * 255

    cv2.putText(
        summary_image,
        "HANDBAG VIDEO PLACEMENT TEST",
        (40, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (30, 30, 30),
        2
    )

    summary_lines = [
        f"Video: {video_path.name}",
        f"Handbag detected: {'YES' if handbag_present else 'NO'}",
        f"Total sampled frames: {total_samples}",
        f"Carrying frames: {carrying_frame_count}",
        f"Hand-held: {position_frame_counts['hand_held']}",
        f"Elbow-held: {position_frame_counts['elbow_held']}",
        f"Shoulder-carried: {position_frame_counts['shoulder_carried']}",
        f"PASS frames: {pass_frames}",
        f"INCONCLUSIVE frames: {inconclusive_frames}",
        f"FAIL frames: {fail_frames}",
        f"Overall result: {overall_status}",
        f"Reason: {reason}"
    ]

    y = 130

    for line in summary_lines:

        cv2.putText(
            summary_image,
            line[:85],
            (40, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (30, 30, 30),
            2
        )

        y += 48

    if overall_status == "PASS":
        status_color = (0, 150, 0)
    elif overall_status == "FAIL":
        status_color = (0, 0, 220)
    else:
        status_color = (0, 140, 255)

    cv2.putText(
        summary_image,
        overall_status,
        (40, 740),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.3,
        status_color,
        3
    )

    summary_path = run_dir / "summary.jpg"

    cv2.imwrite(
        str(summary_path),
        summary_image
    )

    print("Visual summary saved:", summary_path)

    return report


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Automatically evaluate handbag placement in a video"
        )
    )

    parser.add_argument(
        "video",
        help="Path to the input video"
    )

    parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="Seconds between sampled frames (default: 1)"
    )

    args = parser.parse_args()

    if args.interval <= 0:
        parser.error("--interval must be greater than zero")

    test_video(
        args.video,
        args.interval
    )
