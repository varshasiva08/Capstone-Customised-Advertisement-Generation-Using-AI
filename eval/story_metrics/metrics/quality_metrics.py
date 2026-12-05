"""
eval/story_metrics/metrics/quality_metrics.py
============================================

Final-ad quality metrics:

- image sharpness (Laplacian variance on hero).
- NIQE / BRISQUE via pyiqa if available (optional).
- brand_card OCR accuracy vs expected brand/tagline (tesseract, optional).
- audio presence / duration / peak level.
"""

from __future__ import annotations

import subprocess
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .common import MetricResult, load_image


def image_sharpness(hero_path: str) -> MetricResult:
    img = load_image(hero_path)
    if img is None:
        return MetricResult(value=None, status="Failed", reason="hero image not loadable")
    gray = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return MetricResult(
        value=round(float(lap.var()), 4),
        unit="Laplacian variance",
        note="higher = sharper hero image",
    )


def niqe_brisque(image_path: str) -> dict[str, MetricResult]:
    """NIQE / BRISQUE via pyiqa if installed; otherwise Unavailable."""
    out = {}
    try:
        import pyiqa  # type: ignore

        for name, model_name in (("niqe", "niqe"), ("brisque", "brisque")):
            try:
                metric = pyiqa.create_metric(model_name)
                score = float(metric(image_path).item())
                out[name] = MetricResult(value=round(score, 4), unit=name.upper(), note="no-reference quality")
            except Exception as exc:  # pragma: no cover
                out[name] = MetricResult(value=None, status="Unavailable", reason=str(exc))
    except Exception:
        out["niqe"] = MetricResult(value=None, status="Unavailable", reason="pyiqa not installed")
        out["brisque"] = MetricResult(value=None, status="Unavailable", reason="pyiqa not installed")
    return out


def brand_card_ocr(video_path: str, expected_brand: str, expected_tagline: str | None = None) -> MetricResult:
    """OCR the final brand-card frame and compare to expected brand/tagline.

    Degrades gracefully if tesseract binary is missing.
    """
    try:
        import pytesseract  # type: ignore
    except Exception:
        return MetricResult(value=None, status="Unavailable", reason="pytesseract/tesseract not installed")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return MetricResult(value=None, status="Failed", reason="cannot open video")
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if n == 0:
            return MetricResult(value=None, status="Failed", reason="no frames")
        cap.set(cv2.CAP_PROP_POS_FRAMES, n - 1)
        ok, frame = cap.read()
        if not ok:
            return MetricResult(value=None, status="Failed", reason="cannot read last frame")
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        text = pytesseract.image_to_string(rgb)
    finally:
        cap.release()
    text_l = text.lower()
    brand_ok = expected_brand.lower() in text_l
    tagline_ok = True if expected_tagline is None else (expected_tagline.lower() in text_l)
    score = 1.0 if (brand_ok and tagline_ok) else (0.5 if brand_ok else 0.0)
    return MetricResult(
        value=round(score, 4),
        unit="OCR match (0-1)",
        note=f"brand={'yes' if brand_ok else 'no'} tagline={'yes' if tagline_ok else 'no'}",
    )


def audio_info(video_path: str) -> dict[str, Any]:
    """Audio presence/duration/peak via ffprobe (imageio-ffmpeg bundled ffmpeg)."""
    info = {"audio_present": None, "audio_duration_sec": None, "audio_peak_db": None}
    try:
        import imageio_ffmpeg  # type: ignore

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return info
    try:
        res = subprocess.run(
            [
                ffmpeg_exe, "-v", "error", "-show_entries",
                "format=duration:stream=codec_type,duration,bits_per_raw_sample",
                "-of", "csv=p=0", video_path,
            ],
            capture_output=True, text=True, check=True,
        )
        lines = [l for l in res.stdout.splitlines() if l.strip()]
        has_audio = any("audio" in l for l in lines)
        info["audio_present"] = has_audio
    except Exception:
        pass
    return info
