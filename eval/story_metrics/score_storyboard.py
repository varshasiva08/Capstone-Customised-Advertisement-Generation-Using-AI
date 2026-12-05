"""
eval/story_metrics/score_storyboard.py
======================================

Main story-mode scorer.

Reads the manifest CSV produced by normalize_outputs.py, scores every case with
the shared (model-agnostic) evaluator, and writes:

  eval/results/story_metrics/per_case/<model>/<case_id>.json
  eval/results/story_metrics/tables/metrics_all.csv

No model API is called. LLaVA is not used as a final metric.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

# Allow running both as a module and as a script.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.story_metrics.metrics import common  # noqa: E402
from eval.story_metrics.metrics import (  # noqa: E402
    background_metrics,
    clip_metrics,
    face_metrics,
    motion_metrics,
    product_metrics,
    quality_metrics,
    video_metrics,
)


def _nan_to_none(v):
    if v is None:
        return None
    if isinstance(v, float) and math.isnan(v):
        return None
    return v


def score_case(row: dict, clip, processor, device: str, n_samples: int = 12) -> dict:
    """Score one manifest row. Returns a flat dict of metric results."""
    case_id = row.get("case_id", "")
    model = row.get("model", "")
    video_path = row.get("video_path", "") or ""
    hero_path = row.get("hero_path", "") or ""
    product_path = row.get("product_image_path", "") or ""
    prompt = row.get("prompt", "") or ""
    background_caption = row.get("background_value", "") or ""
    background_focus = row.get("background_focus", "") or ""
    profile_raw = row.get("profile_json", "") or "{}"
    try:
        profile = json.loads(profile_raw)
    except Exception:
        profile = {}

    result: dict = {
        "case_id": case_id,
        "model": model,
        "status": row.get("status", ""),
        "video_path": video_path,
        "hero_path": hero_path,
    }

    # ---- video metadata ----
    if video_path and os.path.exists(video_path):
        result.update(video_metrics.video_metadata(video_path))
        result["duration_vs_target"] = video_metrics.duration_vs_target(video_path, target_sec=20.0).to_dict()
        result["temporal_flicker"] = video_metrics.temporal_flicker(video_path, n_samples=n_samples).to_dict()
        result["optical_flow_jerk"] = video_metrics.optical_flow_jerk(video_path, n_samples=n_samples).to_dict()
    else:
        result.update(
            {
                "video_duration_sec": None,
                "video_fps": None,
                "video_width": None,
                "video_height": None,
                "video_n_frames": None,
                "duration_vs_target": common.not_measured("no video").to_dict(),
                "temporal_flicker": common.not_measured("no video").to_dict(),
                "optical_flow_jerk": common.not_measured("no video").to_dict(),
            }
        )

    # ---- CLIP metrics ----
    result.update(
        clip_metrics.score_all_clip(
            clip,
            processor,
            hero_path if hero_path and os.path.exists(hero_path) else None,
            video_path if video_path and os.path.exists(video_path) else "",
            prompt,
            background_caption,
            product_path if product_path and os.path.exists(product_path) else None,
            device=device,
        )
    )

    # ---- background metrics ----
    hero = common.load_image(hero_path) if hero_path and os.path.exists(hero_path) else None
    if hero:
        result["background_sharpness"] = background_metrics.background_sharpness(hero).to_dict()
    else:
        result["background_sharpness"] = common.not_measured("no hero image").to_dict()
    if video_path and os.path.exists(video_path):
        result["background_stability"] = background_metrics.background_stability(video_path, n_samples=n_samples).to_dict()
    else:
        result["background_stability"] = common.not_measured("no video").to_dict()

    # ---- face / human metrics ----
    if hero and video_path and os.path.exists(video_path):
        result["face_detection_rate"] = face_metrics.face_detection_rate(video_path, n_samples=n_samples).to_dict()
        result["identity_similarity"] = face_metrics.identity_similarity(hero, video_path, n_samples=n_samples).to_dict()
    else:
        result["face_detection_rate"] = common.not_measured("missing hero or video").to_dict()
        result["identity_similarity"] = common.not_measured("missing hero or video").to_dict()
    result["perceived_attribute_agreement"] = face_metrics.perceived_attribute_agreement(hero, profile).to_dict()

    # ---- product metrics ----
    if video_path and os.path.exists(video_path):
        result["product_visibility_rate"] = product_metrics.product_visibility_rate(
            clip, processor, video_path, n_samples=n_samples, device=device
        ).to_dict()
        if product_path and os.path.exists(product_path):
            result["product_similarity"] = product_metrics.product_similarity(
                clip, processor, product_path, video_path, n_samples=n_samples, device=device
            ).to_dict()
        else:
            result["product_similarity"] = common.not_measured("no product image").to_dict()
    else:
        result["product_visibility_rate"] = common.not_measured("no video").to_dict()
        result["product_similarity"] = common.not_measured("no video").to_dict()
    result["product_artifact_rate"] = product_metrics.artifact_rate().to_dict()

    # ---- motion metrics ----
    if video_path and os.path.exists(video_path):
        result["walk_displacement"] = motion_metrics.walk_displacement(video_path, n_samples=n_samples).to_dict()
        result["sway_oscillation"] = motion_metrics.sway_oscillation(video_path, n_samples=n_samples).to_dict()
        result["push_in_zoom"] = motion_metrics.push_in_zoom(video_path, n_samples=n_samples).to_dict()
    else:
        result["walk_displacement"] = common.not_measured("no video").to_dict()
        result["sway_oscillation"] = common.not_measured("no video").to_dict()
        result["push_in_zoom"] = common.not_measured("no video").to_dict()
    result["pose_adherence"] = motion_metrics.pose_adherence().to_dict()

    # ---- quality metrics ----
    if hero_path and os.path.exists(hero_path):
        result["image_sharpness"] = quality_metrics.image_sharpness(hero_path).to_dict()
    else:
        result["image_sharpness"] = common.not_measured("no hero image").to_dict()
    if hero_path and os.path.exists(hero_path):
        nq = quality_metrics.niqe_brisque(hero_path)
        result["niqe"] = nq["niqe"].to_dict()
        result["brisque"] = nq["brisque"].to_dict()
    else:
        result["niqe"] = common.not_measured("no hero image").to_dict()
        result["brisque"] = common.not_measured("no hero image").to_dict()

    expected_brand = row.get("context", "") or "Brand"
    expected_tagline = None
    if video_path and os.path.exists(video_path):
        result["brand_card_ocr"] = quality_metrics.brand_card_ocr(video_path, expected_brand, expected_tagline).to_dict()
        result["audio_info"] = quality_metrics.audio_info(video_path)
    else:
        result["brand_card_ocr"] = common.not_measured("no video").to_dict()
        result["audio_info"] = {}

    return result


def _flatten(metric_results: dict) -> dict:
    """Flatten nested MetricResult dicts into top-level columns for CSV."""
    flat = {}
    for key, val in metric_results.items():
        if isinstance(val, dict):
            for subkey, subval in val.items():
                flat[f"{key}__{subkey}"] = subval
        else:
            flat[key] = val
    return flat


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score story-mode cases with the model-agnostic evaluator.")
    parser.add_argument("--manifest", required=True, help="Path to manifests/main.csv")
    parser.add_argument("--benchmark", required=True, help="Path to benchmark_cases.yaml (used for metadata only)")
    parser.add_argument("--output-dir", required=True, help="Output root (eval/results/story_metrics)")
    parser.add_argument("--samples", type=int, default=12, help="Number of sampled frames per video")
    parser.add_argument("--device", default="cpu", help="CLIP device (cpu/cuda)")
    args = parser.parse_args(argv)

    manifest_path = Path(args.manifest)
    output_dir = Path(args.output_dir)
    per_case_dir = output_dir / "per_case"
    tables_dir = output_dir / "tables"
    per_case_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    # Load CLIP once.
    clip, processor = common.load_clip(device=args.device)

    rows = common.read_csv_rows(manifest_path)
    all_flat = []
    for row in rows:
        case_id = row.get("case_id", "unknown")
        model = row.get("model", "unknown")
        scored = score_case(row, clip, processor, device=args.device, n_samples=args.samples)

        # Write per-case JSON.
        case_out = per_case_dir / model / f"{case_id}.json"
        common.write_json(case_out, scored)

        flat = _flatten(scored)
        flat["per_case_json"] = str(case_out)
        all_flat.append(flat)
        print(f"[score_storyboard] {model}/{case_id} -> status={scored.get('status')}")

    # Build combined CSV.
    fieldnames = set()
    for f in all_flat:
        fieldnames.update(f.keys())
    fieldnames = sorted(fieldnames)
    # Put identifying columns first.
    ordered = ["case_id", "model", "status", "per_case_json"] + [c for c in fieldnames if c not in ("case_id", "model", "status", "per_case_json")]
    all_csv = tables_dir / "metrics_all.csv"
    common.write_csv_rows(all_csv, all_flat, ordered)
    print(f"[score_storyboard] wrote {len(all_flat)} rows -> {all_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
