# Automated Handbag Carrying Position Detection and Video Testing

## 1. Project Overview

This module implements an automated video testing system to identify how a handbag is carried by a person.

The system classifies handbag carrying positions into three categories:

- `hand_held` – Handbag carried using the hand.
- `elbow_held` – Handbag supported around the elbow.
- `shoulder_carried` – Handbag carried on the shoulder.

The system processes video frames automatically, detects the handbag and human body landmarks, calculates distances between the handbag and relevant body landmarks, and determines the carrying position.

It generates annotated frames, contact sheets, visual summaries and JSON test reports.

The system also supports testing previously unseen videos without requiring manually specified carrying positions.

## 2. Technologies Used

- **Python:** Main programming language.
- **OpenCV:** Video reading, frame extraction and image annotation.
- **YOLOv8:** Handbag detection.
- **YOLOv8 Segmentation:** Handbag mask generation.
- **MediaPipe Pose:** Human body landmark detection.
- **MediaPipe Hands:** Hand and fingertip landmark detection.
- **NumPy:** Distance calculations and mask processing.
- **JSON:** Storage of test results and evaluation reports.

## 3. System Architecture

The video testing process follows these steps:

1. Input video is provided through the command line.
2. The video is sampled at regular intervals.
3. YOLO detects handbags in the selected frames.
4. The segmentation model generates a handbag mask.
5. MediaPipe detects body landmarks, including shoulders and elbows.
6. MediaPipe Hands detects hand landmarks and fingertips.
7. The evaluator calculates normalized distances between the handbag mask and relevant body landmarks.
8. Calibrated distance conditions are applied to classify the carrying position.
9. Each frame receives a PASS, FAIL, INCONCLUSIVE or NOT_APPLICABLE status.
10. The system calculates the overall video result and generates reports.

## 4. Folder Structure

```text
video_product_integration_testing/
    │
    ├── README.md
    ├── handbag_detector.py
    ├── handbag_segmentation_detector.py
    ├── body_pose_detector.py
    ├── hand_landmark_detector.py
    ├── placement_evaluator.py
    ├── calibrate_placement.py
    ├── placement_calibration.csv
    ├── video_placement_test.py
    │
    │
    └── results/
        └── videos/
            └── video_name_timestamp/
                ├── report.json
                ├── summary.jpg
                ├── contact_sheet.jpg
                └── annotated_frames/ 
```

## 5. Main Python Files

| File | Purpose |
|---|---|
| handbag_detector.py | Detects handbags in video frames. |
| handbag_segmentation_detector.py | Generates the handbag segmentation mask. |
| body_pose_detector.py | Detects body landmarks such as shoulders and elbows. |
| hand_landmark_detector.py | Detects hands and fingertips. |
| placement_evaluator.py | Calculates distances and determines carrying positions. |
| calibrate_placement.py | Collects measurements from labelled videos and generates calibration data. |
| video_placement_test.py | Runs automated video testing and generates reports. |

## 6. Calibration Process

The system uses three labelled videos to collect reference measurements:

- Hand-held video
- Elbow-held video
- Shoulder-carried video

The calibration script processes the videos at regular intervals and records normalized distances between the handbag segmentation mask and relevant body landmarks.

The measurements are stored in:

`placement_calibration.csv`

The evaluator uses calibrated distance conditions to distinguish the three carrying positions.

The current thresholds are provisional and based on the available calibration videos. Additional videos are required for broader validation.

## 7. Running the Calibration

Run the following command from the repository root:

```bash
python -m eval.video_product_integration.placement_tests.calibrate_placement \
  --hand-held "eval/video_product_integration/inputs/handbag/placement_videos/hand_held.mp4" \
  --elbow-held "eval/video_product_integration/inputs/handbag/placement_videos/elbow_held.mp4" \
  --shoulder-carried "eval/video_product_integration/inputs/handbag/placement_videos/shoulder_carried.mp4"
```

The generated calibration measurements are saved in `placement_calibration.csv`.

## 8. Running Video Placement Tests

The testing script accepts any video path through the command line.

Example:

```bash
python -m eval.video_product_integration.placement_tests.video_placement_test \
  "path/to/your/video.mp4"
```

The script does not require the expected carrying position as an input.

By default, the video is sampled at one-second intervals.

To change the sampling interval:

```bash
python -m eval.video_product_integration.placement_tests.video_placement_test \
  "path/to/your/video.mp4" \
  --interval 2
```

This processes one frame every two seconds.

## 9. Evaluation Statuses

The system uses four frame-level statuses:

- **PASS:** A carrying position was successfully identified.
- **FAIL:** The evaluator identifies a failure condition during frame evaluation.
- **INCONCLUSIVE:** The available measurements are insufficient to determine a unique carrying position.
- **NOT_APPLICABLE:** A carrying position cannot be evaluated because the required handbag or person is not detected.

The overall video evaluation uses the classifications across carrying frames.

A position must receive at least 70% support across carrying frames, with a minimum of three classified frames, to receive an overall PASS.

## 10. Generated Outputs

Each video test creates a separate timestamped result folder.

### report.json

Contains:
- Input video information
- Video duration and FPS
- Number of sampled frames
- Handbag detection information
- Detected carrying position
- Frame-level evaluation results
- Overall test status and reason

### annotated_frames/

Contains individual sampled frames with visual annotations, including handbag detection, segmentation mask, reference point and evaluation status.

### contact_sheet.jpg

Displays the annotated sampled frames together in one image.

### summary.jpg

Provides a visual summary of the video testing results.

## 11. Validation Results

The following videos were used for validation:

| Test video | Expected outcome | Result |
|---|---|---|
| `hand_held.mp4` | Hand-held | PASS |
| `elbow_held.mp4` | Elbow-held | PASS |
| `shoulder_carried.mp4` | Shoulder-carried | PASS |
| `handbag_ad.mp4` | Floating handbag / no established carrying position | INCONCLUSIVE |

The primary carrying-position videos achieved:

- Hand-held: 10 out of 10 carrying frames classified correctly.
- Elbow-held: 10 out of 10 carrying frames classified correctly.
- Shoulder-carried: 9 out of 11 carrying frames classified correctly; 2 frames were inconclusive.

The floating handbag test did not receive a carrying-position classification. This demonstrates that the evaluator did not automatically assign a carrying position merely because a handbag was detected.

## 12. Limitations

- The calibration dataset currently contains one reference video per carrying position.
- Distance-based classification does not independently prove physical contact or grip.
- The field `physical_grip_verified` therefore remains `False`.
- Occlusion, camera angle, lighting and missed detections can affect the results.
- Additional videos and different carrying scenarios are needed for more comprehensive validation.

## 13. Conclusion

The automated video testing system detects handbags, identifies human body landmarks, calculates normalized distances and classifies handbag carrying positions.

It supports arbitrary video inputs, performs frame-level and video-level evaluation, and generates visual and JSON reports.

The system currently supports three carrying positions: hand-held, elbow-held and shoulder-carried.