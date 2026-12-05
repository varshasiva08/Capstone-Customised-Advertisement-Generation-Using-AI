"""
eval/story_metrics/metrics/motion_metrics.py
============================================

Motion metrics for the three story-mode shots:

- walk: forward displacement + leg movement heuristic.
- sway: torso oscillation / in-place stability.
- push_in: monotonic scale expansion.
- pose_adherence: reserved for MediaPipe/OpenPose keypoints.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from .common import MetricResult, sample_frames


def _frame_gray(fr) -> np.ndarray:
    return cv2.cvtColor(np.array(fr), cv2.COLOR_RGB2GRAY)


def walk_displacement(video_path: str, n_samples: int = 24, exclude_tail_sec: float = 1.0) -> MetricResult:
    """Proxy for walk: mean optical-flow magnitude in the main segment.

    Higher magnitude ≈ forward walking motion present.
    """
    frames = sample_frames(video_path, n_samples=n_samples, exclude_tail_sec=exclude_tail_sec)
    if len(frames) < 2:
        return MetricResult(value=None, status="Failed", reason="need at least 2 frames")
    prev = None
    mags = []
    for fr in frames:
        gray = _frame_gray(fr)
        if prev is not None:
            flow = cv2.calcOpticalFlowFarneback(prev, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            mags.append(float(mag.mean()))
        prev = gray
    if not mags:
        return MetricResult(value=None, status="Failed", reason="flow unavailable")
    return MetricResult(
        value=round(float(np.mean(mags)), 4),
        unit="mean flow magnitude (px/frame)",
        note="higher = stronger forward walk motion",
    )


def sway_oscillation(video_path: str, n_samples: int = 24, exclude_tail_sec: float = 1.0) -> MetricResult:
    """Proxy for sway: lateral (x-axis) flow variance across frames.

    Sway is an in-place oscillation; we measure side-to-side flow variation.
    """
    frames = sample_frames(video_path, n_samples=n_samples, exclude_tail_sec=exclude_tail_sec)
    if len(frames) < 2:
        return MetricResult(value=None, status="Failed", reason="need at least 2 frames")
    prev = None
    lats = []
    for fr in frames:
        gray = _frame_gray(fr)
        if prev is not None:
            flow = cv2.calcOpticalFlowFarneback(prev, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            lats.append(float(np.std(flow[..., 0])))
        prev = gray
    if not lats:
        return MetricResult(value=None, status="Failed", reason="flow unavailable")
    return MetricResult(
        value=round(float(np.mean(lats)), 4),
        unit="lateral flow std (px)",
        note="higher = more side-to-side sway oscillation",
    )


def push_in_zoom(video_path: str, n_samples: int = 24, exclude_tail_sec: float = 1.0) -> MetricResult:
    """Proxy for subtle push-in: mean radial flow expansion toward center.

    Positive radial expansion ≈ camera pushing in on the hero.
    """
    frames = sample_frames(video_path, n_samples=n_samples, exclude_tail_sec=exclude_tail_sec)
    if len(frames) < 2:
        return MetricResult(value=None, status="Failed", reason="need at least 2 frames")
    prev = None
    radials = []
    for fr in frames:
        gray = _frame_gray(fr)
        h, w = gray.shape
        cy, cx = h / 2, w / 2
        if prev is not None:
            flow = cv2.calcOpticalFlowFarneback(prev, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            fy, fx = np.mgrid[0:h, 0:w]
            dx = fx - cx
            dy = fy - cy
            dist = np.sqrt(dx ** 2 + dy ** 2) + 1e-6
            radial = (flow[..., 0] * dx + flow[..., 1] * dy) / dist
            radials.append(float(np.mean(radial)))
        prev = gray
    if not radials:
        return MetricResult(value=None, status="Failed", reason="flow unavailable")
    return MetricResult(
        value=round(float(np.mean(radials)), 4),
        unit="mean radial flow (px/frame)",
        note="positive = expansion toward center (push-in); near-zero = static",
    )


def pose_adherence() -> MetricResult:
    """Reserved for MediaPipe/OpenPose pose adherence (walk vs sway keypoints)."""
    return MetricResult(
        value=None,
        status="Not measured",
        reason="MediaPipe/OpenPose pose adherence reserved; dependency not wired",
    )
