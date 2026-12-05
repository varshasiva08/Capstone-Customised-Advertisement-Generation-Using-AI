"""
eval/story_metrics/metrics/face_metrics.py
==========================================

Human-model metrics:

- face_detection_rate: fraction of sampled frames with a detectable face.
- identity_similarity: cosine similarity between hero face embedding and frame face embeddings.
- perceived_attribute_agreement: optional FairFace/DeepFace age/gender match vs intended profile.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from PIL import Image

from .common import MetricResult, sample_frames


def _to_gray(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)


def face_detection_rate(video_path: str, n_samples: int = 24, exclude_tail_sec: float = 1.0) -> MetricResult:
    """Fraction of sampled main-segment frames where a face is detected (Haar cascade fallback)."""
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if face_cascade.empty():
        return MetricResult(value=None, status="Unavailable", reason="Haar cascade not loadable")
    frames = sample_frames(video_path, n_samples=n_samples, exclude_tail_sec=exclude_tail_sec)
    if not frames:
        return MetricResult(value=None, status="Failed", reason="no frames sampled")
    detected = 0
    for fr in frames:
        gray = _to_gray(fr)
        faces = face_cascade.detectMultiScale(gray, 1.1, 4, minSize=(40, 40))
        if len(faces) > 0:
            detected += 1
    rate = detected / len(frames)
    return MetricResult(
        value=round(rate, 4),
        unit="fraction",
        note=f"{detected}/{len(frames)} frames with face; higher = consistent visible face",
    )


def _largest_face(gray: np.ndarray):
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if face_cascade.empty():
        return None
    faces = face_cascade.detectMultiScale(gray, 1.1, 4, minSize=(40, 40))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
    return gray[y : y + h, x : x + w], (x, y, w, h)


def identity_similarity(hero_image: Image.Image, video_path: str, n_samples: int = 12, exclude_tail_sec: float = 1.0) -> MetricResult:
    """Cosine similarity between hero face embedding (histogram proxy) and frame faces.

    Uses a normalized face-region histogram as a lightweight embedding proxy so the
    metric stays dependency-free. Higher = same person across shots.
    """
    hero_gray = _to_gray(hero_image)
    hero_face = _largest_face(hero_gray)
    if hero_face is None:
        return MetricResult(value=None, status="Not measured", reason="no face in hero image")
    hero_roi, _ = hero_face
    hero_roi = cv2.resize(hero_roi, (64, 64), interpolation=cv2.INTER_AREA)
    hero_hist = cv2.calcHist([hero_roi], [0], None, [64], [0, 256])
    cv2.normalize(hero_hist, hero_hist)

    frames = sample_frames(video_path, n_samples=n_samples, exclude_tail_sec=exclude_tail_sec)
    if not frames:
        return MetricResult(value=None, status="Failed", reason="no frames sampled")
    sims = []
    for fr in frames:
        face = _largest_face(_to_gray(fr))
        if face is None:
            continue
        roi, _ = face
        roi = cv2.resize(roi, (64, 64), interpolation=cv2.INTER_AREA)
        hist = cv2.calcHist([roi], [0], None, [64], [0, 256])
        cv2.normalize(hist, hist)
        sim = float(cv2.compareHist(hero_hist, hist, cv2.HISTCMP_CORREL))
        sims.append(sim)
    if not sims:
        return MetricResult(value=None, status="Not measured", reason="no faces detected in video frames")
    return MetricResult(
        value=round(float(np.mean(sims)), 4),
        unit="histogram correlation",
        note=f"mean over {len(sims)} frames; higher = identity consistent",
    )


def perceived_attribute_agreement(hero_image: Image.Image, intended_profile: dict) -> MetricResult:
    """Placeholder for optional FairFace/DeepFace perceived attribute agreement.

    Returns Not measured unless an external classifier is wired in. This keeps the
    evaluator dependency-free while reserving the slot for a richer metric.
    """
    return MetricResult(
        value=None,
        status="Not measured",
        reason="FairFace/DeepFace classifier not wired; perceived attribute agreement reserved",
    )
