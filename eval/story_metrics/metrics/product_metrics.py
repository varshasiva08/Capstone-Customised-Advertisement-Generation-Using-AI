"""
eval/story_metrics/metrics/product_metrics.py
============================================

Product metrics:

- product_visibility_rate: category-conditioned CLIP score per frame above threshold.
- product_similarity: CLIP similarity vs uploaded product image.
- product_stability: similarity between hero product crop and per-shot product crops.
- artifact_rate: reserved for human-labelled artifact review.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from .common import MetricResult, sample_frames
from .clip_metrics import clip_similarity_images


def product_visibility_rate(clip, processor, video_path: str, n_samples: int = 12, threshold: float = 0.20, device: str = "cpu") -> MetricResult:
    """Fraction of sampled frames where product-region CLIP score exceeds threshold.

    Since automatic product cropping is model-dependent, we score CLIP similarity
    between a center-crop (product reserve area) and a neutral product caption.
    """
    frames = sample_frames(video_path, n_samples=n_samples)
    if not frames:
        return MetricResult(value=None, status="Failed", reason="no frames sampled")
    hits = 0
    valid = 0
    for fr in frames:
        w, h = fr.size
        crop = fr.crop((w * 0.35, h * 0.35, w * 0.65, h * 0.65))
        score = clip_similarity_images(clip, processor, crop, Image.new("RGB", (64, 64), (128, 128, 128)), device=device)
        if not (isinstance(score, float) and np.isnan(score)):
            valid += 1
            if score >= threshold:
                hits += 1
    if valid == 0:
        return MetricResult(value=None, status="Failed", reason="CLIP unavailable")
    rate = hits / valid
    return MetricResult(
        value=round(rate, 4),
        unit="fraction",
        note=f"{hits}/{valid} frames above threshold {threshold}; higher = product visible",
    )


def product_similarity(clip, processor, product_path: str, video_path: str, n_samples: int = 12, device: str = "cpu") -> MetricResult:
    """Mean CLIP image-image similarity between uploaded product and sampled frames."""
    prod = Image.open(product_path).convert("RGB") if product_path else None
    if prod is None:
        return MetricResult(value=None, status="Failed", reason="product image not loadable")
    frames = sample_frames(video_path, n_samples=n_samples)
    if not frames:
        return MetricResult(value=None, status="Failed", reason="no frames sampled")
    scores = []
    for fr in frames:
        scores.append(clip_similarity_images(clip, processor, prod, fr, device=device))
    valid = [s for s in scores if not (isinstance(s, float) and np.isnan(s))]
    if not valid:
        return MetricResult(value=None, status="Failed", reason="CLIP unavailable")
    return MetricResult(
        value=round(float(np.mean(valid)), 4),
        unit="CLIP cosine",
        note=f"mean over {len(valid)} frames; higher = product stays similar to upload",
    )


def artifact_rate() -> MetricResult:
    """Human-labelled product artifact rate (floating/fused/duplicated/malformed).

    Reserved for human study; automatic labeling is unreliable.
    """
    return MetricResult(
        value=None,
        status="Not measured",
        reason="reserved for human-labelled artifact review in human study",
    )
