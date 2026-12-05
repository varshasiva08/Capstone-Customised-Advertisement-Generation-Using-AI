"""
eval/story_metrics/adapters/normalize_outputs.py
=================================================

Normalizes story-mode outputs from different generators into the shared manifest
format used by the story-mode metric evaluator.

Supported input layout:

    <assets-root>/<model>/<case_id>/final.mp4            (required)
    <assets-root>/<model>/<case_id>/hero.png              (optional; first video frame used if absent)
    <assets-root>/<model>/<case_id>/product.png           (optional; uploaded product reference)

The normalizer does NOT call any model API. It only inspects exported files and
writes eval/results/story_metrics/manifests/main.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

try:
    import yaml
except Exception:  # pragma: no cover - yaml is a hard dependency of the app
    yaml = None

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None


def load_benchmark(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        if yaml is None:
            raise RuntimeError("PyYAML is required to read benchmark_cases.yaml")
        return yaml.safe_load(f)


def _video_info(path: str | Path) -> dict:
    """Return duration/fps/width/height for a video file, or blanks if unreadable."""
    info = {
        "duration_sec": "",
        "fps": "",
        "width": "",
        "height": "",
    }
    if cv2 is None:
        return info
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return info
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        w = cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0
        h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        duration = (n / fps) if fps else ""
        info.update(
            {
                "duration_sec": round(duration, 3) if duration else "",
                "fps": round(fps, 3) if fps else "",
                "width": int(w) if w else "",
                "height": int(h) if h else "",
            }
        )
    finally:
        cap.release()
    return info


def find_case_dirs(assets_root: str | Path, models: list[str]) -> dict:
    """
    Returns {model: {case_id: case_dir}} by scanning:
        <assets_root>/<model>/<case_id>/
    """
    root = Path(assets_root)
    out = {m: {} for m in models}
    if not root.exists():
        return out
    for model in models:
        model_dir = root / model
        if not model_dir.is_dir():
            continue
        for case_dir in sorted(model_dir.iterdir()):
            if not case_dir.is_dir():
                continue
            case_id = case_dir.name
            out[model][case_id] = case_dir
    return out


def normalize(
    benchmark_path: str | Path,
    assets_root: str | Path,
    models: list[str],
    output_csv: str | Path,
) -> str:
    benchmark = load_benchmark(benchmark_path)
    cases = benchmark.get("cases", {})
    case_dirs = find_case_dirs(assets_root, models)

    rows = []
    for case_id, case_cfg in cases.items():
        for model in models:
            cdir = case_dirs.get(model, {}).get(case_id)
            if cdir is None:
                rows.append(
                    {
                        "case_id": case_id,
                        "model": model,
                        "status": "missing",
                        "notes": "case directory not found",
                    }
                )
                continue

            video = cdir / "final.mp4"
            hero = cdir / "hero.png"
            product = cdir / "product.png"

            if not video.exists():
                # fall back to any mp4 in the case dir
                mp4s = list(cdir.glob("*.mp4"))
                video = mp4s[0] if mp4s else None

            vid_info = _video_info(video) if video and video.exists() else {}

            rows.append(
                {
                    "case_id": case_id,
                    "model": model,
                    "run_id": "",
                    "seed": "",
                    "prompt": case_cfg.get("prompt", ""),
                    "profile_json": json.dumps(case_cfg.get("profile", {})),
                    "background_mode": case_cfg.get("background_mode", ""),
                    "background_value": case_cfg.get("background_value", ""),
                    "background_focus": case_cfg.get("background_focus", ""),
                    "context": case_cfg.get("brand_name", ""),
                    "product_category": case_cfg.get("product_category", ""),
                    "product_image_path": str(product) if product and product.exists() else "",
                    "hero_path": str(hero) if hero and hero.exists() else "",
                    "video_path": str(video) if video and video.exists() else "",
                    "shot_boundaries_json": json.dumps(case_cfg.get("shot_boundaries_sec", {})),
                    "generation_time_sec": vid_info.get("duration_sec", ""),
                    "estimated_cost_usd": "",
                    "generation_gate_score": "",
                    "status": "ok" if video and video.exists() else "failed",
                    "notes": f"fps={vid_info.get('fps','')} "
                    f"size={vid_info.get('width','')}x{vid_info.get('height','')}"
                    f" dur={vid_info.get('duration_sec','')}s",
                }
            )

    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "case_id",
        "model",
        "run_id",
        "seed",
        "prompt",
        "profile_json",
        "background_mode",
        "background_value",
        "background_focus",
        "context",
        "product_category",
        "product_image_path",
        "hero_path",
        "video_path",
        "shot_boundaries_json",
        "generation_time_sec",
        "estimated_cost_usd",
        "generation_gate_score",
        "status",
        "notes",
    ]
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return str(output_csv)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Normalize story-mode model outputs into a shared manifest."
    )
    parser.add_argument("--benchmark", required=True, help="Path to benchmark_cases.yaml")
    parser.add_argument(
        "--assets-root", required=True, help="Root folder containing <model>/<case_id>/ folders"
    )
    parser.add_argument(
        "--models",
        required=True,
        help="Comma-separated model names, e.g. ADFidelity,OpenAI,Gemini",
    )
    parser.add_argument(
        "--output", required=True, help="Output manifest CSV path"
    )
    args = parser.parse_args(argv)

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    out = normalize(args.benchmark, args.assets_root, models, args.output)
    print(f"[normalize_outputs] wrote {len(models)} models x cases -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
