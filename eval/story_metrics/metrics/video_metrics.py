"""
eval/story_metrics/metrics/video_metrics.py
==========================================

Video-level metrics:

- temporal_flicker: mean adjacent-frame SSIM / luminance difference (lower = more stable).
- resolution / fps / duration vs target.
- brand_card detection: fraction of sampled frames in the tail that differ from main segment.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from PIL import Image

from .common import MetricResult, sample_frames, video_ref


def _ssim_small(a: np.ndarray, b: np.ndarray) -> float:
    """Approximate SSIM on grayscale resized frames (no scikit-image dependency)."""
    a = cv2.resize(a, (64, 64), interpolation=cv2.INTER_AREA)
    b = cv2.resize(b, (64, 64), interpolation=cv2.INTER_AREA)
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    mu_a = a.mean()
    mu_b = b.mean()
    var_a = a.var()
    var_b = b.var()
    cov = ((a - mu_a) * (b - mu_b)).mean()
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    num = (2 * mu_a * mu_b + c1) * (2 * cov + c2)
    den = (mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2)
    if den == 0:
        return 0.0
    return float(num / den)


def temporal_flicker(video_path: str, n_samples: int = 24, exclude_tail_sec: float = 1.0) -> MetricResult:
    """Mean adjacent-frame SSIM over the main segment.

    Higher SSIM = less flicker = smoother video. We report both SSIM and a
    flicker index = 1 - mean SSIM so the table direction is explicit.
    """
    frames = sample_frames(video_path, n_samples=n_samples, exclude_tail_sec=exclude_tail_sec)
    if len(frames) < 2:
        return MetricResult(value=None, status="Failed", reason="need at least 2 frames")
    ssim_vals = []
    for i in range(len(frames) - 1):
        a = cv2.cvtColor(np.array(frames[i]), cv2.COLOR_RGB2GRAY)
        b = cv2.cvtColor(np.array(frames[i + 1]), cv2.COLOR_RGB2GRAY)
        ssim_vals.append(_ssim_small(a, b))
    mean_ssim = float(np.mean(ssim_vals))
    flicker = 1.0 - mean_ssim
    return MetricResult(
        value=round(flicker, 4),
        unit="flicker index (1-SSIM)",
        note=f"mean SSIM={round(mean_ssim,4)} over {len(ssim_vals)} adjacent pairs; lower flicker = smoother",
    )


def optical_flow_jerk(video_path: str, n_samples: int = 24, exclude_tail_sec: float = 1.0) -> MetricResult:
    """Farneback optical-flow jerk: frame-to-frame variation in mean flow magnitude.

    Lower jerk = smoother, more consistent motion (walk/sway/push-in).
    """
    frames = sample_frames(video_path, n_samples=n_samples, exclude_tail_sec=exclude_tail_sec)
    if len(frames) < 2:
        return MetricResult(value=None, status="Failed", reason="need at least 2 frames")
    prev = None
    mags = []
    for fr in frames:
        gray = cv2.cvtColor(np.array(fr), cv2.COLOR_RGB2GRAY)
        if prev is not None:
            flow = cv2.calcOpticalFlowFarneback(
                prev, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
            )
            mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            mags.append(float(mag.mean()))
        prev = gray
    if len(mags) < 2:
        return MetricResult(value=None, status="Failed", reason="could not compute flow")
    jerk = float(np.std(np.diff(mags)))  # variation in flow magnitude between frames
    mean_mag = float(np.mean(mags))
    return MetricResult(
        value=round(jerk, 4),
        unit="flow magnitude std (px/frame)",
        note=f"mean flow magnitude={round(mean_mag,4)}; lower jerk = smoother motion",
    )


def video_metadata(video_path: str) -> dict[str, Any]:
    ref = video_ref(video_path)
    if ref is None:
        return {
            "video_duration_sec": None,
            "video_fps": None,
            "video_width": None,
            "video_height": None,
            "video_n_frames": None,
        }
    return {
        "video_duration_sec": ref.duration_sec,
        "video_fps": ref.fps,
        "video_width": ref.width,
        "video_height": ref.height,
        "video_n_frames": ref.n_frames,
    }


def duration_vs_target(video_path: str, target_sec: float = 20.0) -> MetricResult:
    ref = video_ref(video_path)
    if ref is None:
        return MetricResult(value=None, status="Failed", reason="cannot read video")
    diff = abs(ref.duration_sec - target_sec)
    return MetricResult(
        value=round(diff, 3),
        unit="seconds",
        note=f"actual={ref.duration_sec}s target={target_sec}s; lower diff = closer to target",
    )
