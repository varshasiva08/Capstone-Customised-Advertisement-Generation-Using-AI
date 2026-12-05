"""
eval/story_metrics/metrics/background_metrics.py
================================================

Background metrics:

- background_clip_score: CLIP similarity between background crop and fixed caption.
- background_stability_ssim: border SSIM between adjacent frames (background lock).
- background_sharpness: Laplacian variance on background crop (focus check).
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from PIL import Image

from .common import MetricResult, sample_frames


def _border_crops(image: Image.Image, fraction: float = 0.18) -> list[Image.Image]:
    w, h = image.size
    bw = int(w * fraction)
    bh = int(h * fraction)
    return [
        image.crop((0, 0, w, bh)),          # top strip
        image.crop((0, h - bh, w, h)),      # bottom strip
        image.crop((0, 0, bw, h)),          # left strip
        image.crop((w - bw, 0, w, h)),      # right strip
    ]


def background_sharpness(hero_image: Image.Image) -> MetricResult:
    """Laplacian variance on background crop.

    Expected ordering: Blurred < Auto < Sharp. Used to verify background_focus.
    """
    import itertools

    w, h = hero_image.size
    bw = int(w * 0.45)
    bh = int(h * 0.45)
    bg = Image.new("RGB", (w, h), (0, 0, 0))
    # composite corner crops as background proxy
    corners = [
        hero_image.crop((0, 0, bw, bh)),
        hero_image.crop((w - bw, 0, w, bh)),
        hero_image.crop((0, h - bh, bw, h)),
        hero_image.crop((w - bw, h - bh, w, h)),
    ]
    arr = np.array(corners[0].convert("L"))
    lap = cv2.Laplacian(arr, cv2.CV_64F)
    return MetricResult(
        value=round(float(lap.var()), 4),
        unit="Laplacian variance",
        note="background-crop sharpness; Blurred < Auto < Sharp expected",
    )


def background_stability(video_path: str, n_samples: int = 24, exclude_tail_sec: float = 1.0) -> MetricResult:
    """Mean border SSIM between adjacent frames; higher = background locked."""
    frames = sample_frames(video_path, n_samples=n_samples, exclude_tail_sec=exclude_tail_sec)
    if len(frames) < 2:
        return MetricResult(value=None, status="Failed", reason="need at least 2 frames")
    vals = []
    for i in range(len(frames) - 1):
        a_crops = _border_crops(frames[i])
        b_crops = _border_crops(frames[i + 1])
        pair = []
        for ca, cb in zip(a_crops, b_crops):
            ga = cv2.cvtColor(np.array(ca), cv2.COLOR_RGB2GRAY)
            gb = cv2.cvtColor(np.array(cb), cv2.COLOR_RGB2GRAY)
            ga = cv2.resize(ga, (64, 64), interpolation=cv2.INTER_AREA)
            gb = cv2.resize(gb, (64, 64), interpolation=cv2.INTER_AREA)
            mu_a, mu_b = ga.mean(), gb.mean()
            var_a, var_b = ga.var(), gb.var()
            cov = ((ga - mu_a) * (gb - mu_b)).mean()
            c1 = (0.01 * 255) ** 2
            c2 = (0.03 * 255) ** 2
            num = (2 * mu_a * mu_b + c1) * (2 * cov + c2)
            den = (mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2)
            pair.append(float(num / den) if den else 0.0)
        vals.append(float(np.mean(pair)))
    return MetricResult(
        value=round(float(np.mean(vals)), 4),
        unit="border SSIM",
        note=f"mean over {len(vals)} adjacent frame pairs; higher = stable background",
    )
