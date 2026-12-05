"""
eval/story_metrics/metrics/clip_metrics.py
==========================================

CLIP-based metrics (model-agnostic, comparable across generators):

- prompt_adherence: CLIP similarity between storyboard prompt and hero image.
- background_match: CLIP similarity between background crop and fixed background caption.
- subject_consistency: CLIP similarity between hero and sampled video frames.
- product_similarity: CLIP similarity between product reference and video product region.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from .common import MetricResult, clip_similarity_text_image, clip_similarity_images, load_image, sample_frames


def _center_subject_crop(image: Image.Image, fraction: float = 0.6) -> Image.Image:
    """Crop the central subject region (fallback when no face/body detector)."""
    w, h = image.size
    cw, ch = int(w * fraction), int(h * fraction)
    left = (w - cw) // 2
    top = (h - ch) // 2
    return image.crop((left, top, left + cw, top + ch))


def _background_crop(image: Image.Image, fraction: float = 0.45) -> Image.Image:
    """Border-heavy background crop: corners + edges, excluding the center subject."""
    w, h = image.size
    bw = int(w * fraction)
    bh = int(h * fraction)
    crops = [
        image.crop((0, 0, bw, bh)),                     # top-left
        image.crop((w - bw, 0, w, bh)),                 # top-right
        image.crop((0, h - bh, w, h)),                  # bottom-left
        image.crop((w - bw, h - bh, w, h)),             # bottom-right
    ]
    # Blend into one composite background strip by resizing to same height
    target_h = max(c.size[1] for c in crops)
    resized = [c.resize((int(c.size[0] * target_h / c.size[1]), target_h)) for c in crops]
    widths = sum(c.size[0] for c in resized)
    composite = Image.new("RGB", (widths, target_h))
    x = 0
    for c in resized:
        composite.paste(c, (x, 0))
        x += c.size[0]
    return composite


def prompt_adherence(clip, processor, image: Image.Image, prompt: str, device: str = "cpu") -> MetricResult:
    """CLIP score between the hero image and the full storyboard prompt."""
    try:
        score = clip_similarity_text_image(clip, processor, image, prompt, device=device)
        return MetricResult(value=round(score, 4), unit="CLIP logit", note="higher = better prompt adherence")
    except Exception as exc:  # pragma: no cover
        return MetricResult(value=None, status="Failed", reason=str(exc))


def video_prompt_adherence(clip, processor, video_path: str, prompt: str, n_samples: int = 12, device: str = "cpu") -> MetricResult:
    """Mean CLIP prompt adherence across sampled frames (main segment only)."""
    frames = sample_frames(video_path, n_samples=n_samples)
    if not frames:
        return MetricResult(value=None, status="Failed", reason="no frames sampled")
    scores = []
    for fr in frames:
        scores.append(clip_similarity_text_image(clip, processor, fr, prompt, device=device))
    valid = [s for s in scores if not (isinstance(s, float) and np.isnan(s))]
    if not valid:
        return MetricResult(value=None, status="Failed", reason="CLIP unavailable or all frames failed")
    return MetricResult(
        value=round(float(np.mean(valid)), 4),
        unit="CLIP logit",
        note=f"mean over {len(valid)} sampled frames; higher = better",
    )


def background_match(clip, processor, hero_image: Image.Image, background_caption: str, device: str = "cpu") -> MetricResult:
    """CLIP similarity between background crop of hero and the fixed background caption."""
    bg = _background_crop(hero_image)
    try:
        score = clip_similarity_text_image(clip, processor, bg, background_caption, device=device)
        return MetricResult(value=round(score, 4), unit="CLIP logit", note="higher = background matches caption")
    except Exception as exc:  # pragma: no cover
        return MetricResult(value=None, status="Failed", reason=str(exc))


def subject_consistency(clip, processor, hero_image: Image.Image, video_path: str, n_samples: int = 12, device: str = "cpu") -> MetricResult:
    """Mean CLIP image-image similarity between hero subject crop and sampled frames."""
    hero_crop = _center_subject_crop(hero_image)
    frames = sample_frames(video_path, n_samples=n_samples)
    if not frames:
        return MetricResult(value=None, status="Failed", reason="no frames sampled")
    scores = []
    for fr in frames:
        scores.append(clip_similarity_images(clip, processor, hero_crop, fr, device=device))
    valid = [s for s in scores if not (isinstance(s, float) and np.isnan(s))]
    if not valid:
        return MetricResult(value=None, status="Failed", reason="CLIP unavailable or all frames failed")
    return MetricResult(
        value=round(float(np.mean(valid)), 4),
        unit="CLIP cosine",
        note=f"mean over {len(valid)} frames; higher = subject stays consistent",
    )


def product_similarity(clip, processor, product_path: str, video_path: str, n_samples: int = 12, device: str = "cpu") -> MetricResult:
    """Mean CLIP image-image similarity between uploaded product and sampled frames."""
    prod = load_image(product_path)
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
        return MetricResult(value=None, status="Failed", reason="CLIP unavailable or all frames failed")
    return MetricResult(
        value=round(float(np.mean(valid)), 4),
        unit="CLIP cosine",
        note=f"mean over {len(valid)} frames; higher = product stays similar",
    )


def score_all_clip(
    clip,
    processor,
    hero_path: str | None,
    video_path: str,
    prompt: str,
    background_caption: str,
    product_path: str | None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Convenience: compute every CLIP metric for one case."""
    out: dict[str, Any] = {}
    hero = load_image(hero_path) if hero_path else None

    out["clip_prompt_adherence"] = (
        prompt_adherence(clip, processor, hero, prompt, device=device) if hero else MetricResult(value=None, status="Not measured", reason="no hero image")
    ).to_dict()

    out["clip_background_match"] = (
        background_match(clip, processor, hero, background_caption, device=device) if hero else MetricResult(value=None, status="Not measured", reason="no hero image")
    ).to_dict()

    out["clip_video_prompt_adherence"] = video_prompt_adherence(clip, processor, video_path, prompt, device=device).to_dict()
    out["clip_subject_consistency"] = subject_consistency(clip, processor, hero, video_path, device=device).to_dict() if hero else MetricResult(value=None, status="Not measured", reason="no hero image").to_dict()

    if product_path:
        out["clip_product_similarity"] = product_similarity(clip, processor, product_path, video_path, device=device).to_dict()
    else:
        out["clip_product_similarity"] = MetricResult(value=None, status="Not measured", reason="no product image").to_dict()

    return out
