"""
eval/story_metrics/metrics/common.py
=====================================

Shared helpers for story-mode metric computation:

- Lazy CLIP loader (openai/clip-vit-base-patch32) reused across metric modules.
- Frame sampling from story-mode videos (excludes brand-card tail).
- JSON/CSV IO helpers.
- Safe degradation when optional dependencies are missing.
"""

from __future__ import annotations

import csv
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# Optional CLIP (loaded once, shared by all metric modules)
# ---------------------------------------------------------------------------

_CLIP_MODEL = None
_CLIP_PROCESSOR = None
_CLIP_DEVICE = "cpu"


def _set_device(device: str | None = None) -> str:
    global _CLIP_DEVICE
    if device is not None:
        _CLIP_DEVICE = device
    return _CLIP_DEVICE


def load_clip(model_name: str = "openai/clip-vit-base-patch32", device: str | None = None):
    """Load CLIP model + processor once and cache them.

    Returns (model, processor). Degrades gracefully if transformers/torch
    are not installed (returns None, None).
    """
    global _CLIP_MODEL, _CLIP_PROCESSOR
    if _CLIP_MODEL is not None and _CLIP_PROCESSOR is not None:
        return _CLIP_MODEL, _CLIP_PROCESSOR
    try:
        import torch  # noqa: F401
        from transformers import CLIPModel, CLIPProcessor

        dev = _set_device(device)
        _CLIP_PROCESSOR = CLIPProcessor.from_pretrained(model_name)
        _CLIP_MODEL = CLIPModel.from_pretrained(model_name).to(dev)
        _CLIP_MODEL.eval()
        return _CLIP_MODEL, _CLIP_PROCESSOR
    except Exception as exc:  # pragma: no cover - optional dep
        print(f"[common] CLIP unavailable ({type(exc).__name__}): {exc}")
        return None, None


def clip_similarity_text_image(model, processor, image: Image.Image, text: str, device: str = "cpu") -> float:
    """CLIP cosine similarity between a single image and a single text caption."""
    if model is None or processor is None:
        return float("nan")
    try:
        import torch

        inputs = processor(text=[text], images=image, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
            logits_per_image = outputs.logits_per_image  # (1, 1)
        return float(logits_per_image.cpu().numpy()[0][0])
    except Exception as exc:  # pragma: no cover
        print(f"[common] CLIP similarity failed ({type(exc).__name__}): {exc}")
        return float("nan")


def clip_similarity_images(model, processor, img_a: Image.Image, img_b: Image.Image, device: str = "cpu") -> float:
    """CLIP cosine similarity between two images (image-only encoding)."""
    if model is None or processor is None:
        return float("nan")
    try:
        import torch

        inputs = processor(images=[img_a, img_b], return_tensors="pt").to(device)
        with torch.no_grad():
            image_features = model.get_image_features(pixel_values=inputs.pixel_values)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            sim = (image_features[0] @ image_features[1]).item()
        return float(sim)
    except Exception as exc:  # pragma: no cover
        print(f"[common] CLIP image-image failed ({type(exc).__name__}): {exc}")
        return float("nan")


# ---------------------------------------------------------------------------
# Frame sampling
# ---------------------------------------------------------------------------


@dataclass
class VideoRef:
    path: str
    duration_sec: float
    fps: float
    width: int
    height: int
    n_frames: int


def open_video(path: str | Path) -> cv2.VideoCapture | None:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    return cap


def video_ref(path: str | Path) -> VideoRef | None:
    cap = open_video(path)
    if cap is None:
        return None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = (n / fps) if fps else 0.0
        return VideoRef(
            path=str(path),
            duration_sec=round(duration, 4),
            fps=round(fps, 4),
            width=w,
            height=h,
            n_frames=n,
        )
    finally:
        cap.release()


def sample_frames(path: str | Path, n_samples: int = 24, exclude_tail_sec: float = 0.0) -> list[Image.Image]:
    """Sample up to n_samples frames evenly from the main advertisement segment.

    exclude_tail_sec removes the final brand-card portion so motion/background
    / human / product metrics only cover walk / sway / push-in.
    """
    cap = open_video(path)
    if cap is None:
        return []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if fps <= 0 or n <= 0:
            return []
        duration = n / fps
        end = duration - exclude_tail_sec
        if end <= 0:
            end = duration
        times = np.linspace(0, end, min(n_samples, max(1, int(round(end * fps)))))
        frames = []
        for t in times:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(frame))
        return frames
    finally:
        cap.release()


def load_image(path: str | Path) -> Image.Image | None:
    try:
        return Image.open(path).convert("RGB")
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Safe metric wrapper
# ---------------------------------------------------------------------------


@dataclass
class MetricResult:
    value: float | str | None = None
    unit: str = ""
    note: str = ""
    status: str = "Measured"  # Measured | Not measured | Failed | Unavailable
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "unit": self.unit,
            "note": self.note,
            "status": self.status,
            "reason": self.reason,
        }


def failed(reason: str) -> MetricResult:
    return MetricResult(value=None, status="Failed", reason=reason)


def unavailable(reason: str) -> MetricResult:
    return MetricResult(value=None, status="Unavailable", reason=reason)


def not_measured(reason: str) -> MetricResult:
    return MetricResult(value=None, status="Not measured", reason=reason)


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------


def read_json(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str | Path, obj: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def read_csv_rows(path: str | Path) -> list[dict]:
    rows = []
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def write_csv_rows(path: str | Path, rows: list[dict], fieldnames: list[str]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def safe_mean(values: list[float]) -> float:
    vals = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return float("nan")
    return float(sum(vals) / len(vals))


def safe_std(values: list[float]) -> float:
    vals = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if len(vals) < 2:
        return float("nan")
    m = sum(vals) / len(vals)
    var = sum((v - m) ** 2 for v in vals) / (len(vals) - 1)
    return float(math.sqrt(var))
