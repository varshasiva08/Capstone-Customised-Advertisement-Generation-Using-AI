"""
eval/story_metrics/compare_reports.py
======================================

Produces two reports:

  Report 1 - Quality of ALL ADFidelity story-mode videos
    (CLIP prompt adherence, blur/sharpness, flicker, jerk, face detection,
     identity consistency, product visibility, duration/fps/resolution)

  Report 2 - Head-to-head comparison of compare1.mp4 (ADFidelity) vs
    compare2.mp4 (Gemini) for a single prompt.

No model API is called. LLaVA is not used as a metric.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.story_metrics.metrics import common  # noqa: E402
from eval.story_metrics.metrics import (  # noqa: E402
    clip_metrics,
    face_metrics,
    motion_metrics,
    product_metrics,
    quality_metrics,
    video_metrics,
    background_metrics,
)


def _fmt(v):
    if v is None:
        return "—"
    try:
        return f"{float(v):.4f}"
    except (TypeError, ValueError):
        return str(v)


def score_one(video_path, clip, processor, prompt, device, n_samples=12):
    """Score a single video with every available metric. Returns a flat dict."""
    res = {"video_path": str(video_path)}
    if not video_path or not os.path.exists(video_path):
        res["error"] = "file not found"
        return res

    # ---- metadata ----
    ref = common.video_ref(video_path)
    if ref:
        res.update(
            {
                "duration_sec": ref.duration_sec,
                "fps": ref.fps,
                "width": ref.width,
                "height": ref.height,
                "n_frames": ref.n_frames,
            }
        )
    else:
        res.update(
            {
                "duration_sec": None,
                "fps": None,
                "width": None,
                "height": None,
                "n_frames": None,
            }
        )

    # ---- frames (main segment, exclude brand-card tail) ----
    frames = common.sample_frames(video_path, n_samples=n_samples, exclude_tail_sec=1.0)
    hero_frame = frames[0] if frames else None

    # ---- CLIP prompt adherence (mean over sampled frames) ----
    if frames:
        p_scores = []
        for fr in frames:
            p_scores.append(
                common.clip_similarity_text_image(clip, processor, fr, prompt, device=device)
            )
        valid = [s for s in p_scores if not (isinstance(s, float) and math.isnan(s))]
        res["clip_prompt_adherence"] = (
            round(float(sum(valid) / len(valid)), 4) if valid else None
        )
        res["clip_prompt_n"] = len(valid)
    else:
        res["clip_prompt_adherence"] = None
        res["clip_prompt_n"] = 0

    # ---- sharpness / blur (Laplacian on first frame) ----
    if hero_frame:
        gray = __import__("cv2").cvtColor(
            __import__("numpy").array(hero_frame), __import__("cv2").COLOR_RGB2GRAY
        )
        lap = __import__("cv2").Laplacian(gray, __import__("cv2").CV_64F)
        res["sharpness_laplacian"] = round(float(lap.var()), 4)
        # lower variance = blurrier; higher = sharper
    else:
        res["sharpness_laplacian"] = None

    # ---- flicker (1 - mean adjacent SSIM) ----
    flicker = video_metrics.temporal_flicker(video_path, n_samples=n_samples)
    res["flicker_index"] = flicker.value  # lower = smoother

    # ---- optical-flow jerk ----
    jerk = video_metrics.optical_flow_jerk(video_path, n_samples=n_samples)
    res["flow_jerk"] = jerk.value  # lower = smoother motion

    # ---- face detection rate ----
    fdr = face_metrics.face_detection_rate(video_path, n_samples=n_samples)
    res["face_detection_rate"] = fdr.value  # fraction 0-1

    # ---- identity consistency (frame 0 as hero reference vs other frames) ----
    if hero_frame and len(frames) > 1:
        ident = face_metrics.identity_similarity(hero_frame, video_path, n_samples=n_samples)
        res["identity_similarity"] = ident.value  # higher = same person
    else:
        res["identity_similarity"] = None

    # ---- product visibility (CLIP score in center reserve area) ----
    prod_vis = product_metrics.product_visibility_rate(
        clip, processor, video_path, n_samples=n_samples, device=device
    )
    res["product_visibility_rate"] = prod_vis.value  # fraction 0-1

    # ---- background sharpness proxy ----
    if hero_frame:
        bg_sharp = background_metrics.background_sharpness(hero_frame)
        res["background_sharpness"] = bg_sharp.value
    else:
        res["background_sharpness"] = None

    # ---- NIQE / BRISQUE (optional, image-only; skipped for video) ----
    res["niqe"] = None
    res["brisque"] = None

    return res


def write_markdown_report(path, title, sections):
    lines = []
    lines.append(f"# {title}")
    lines.append("")
    for heading, rows in sections:
        lines.append(f"## {heading}")
        lines.append("")
        if not rows:
            lines.append("*No data.*")
            lines.append("")
            continue
        # header
        keys = list(rows[0].keys())
        lines.append("| " + " | ".join(keys) + " |")
        lines.append("|" + "|".join(["---"] * len(keys)) + "|")
        for r in rows:
            lines.append("| " + " | ".join(_fmt(r.get(k)) for k in keys) + " |")
        lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[compare_reports] wrote {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Quality report for ADFidelity videos + compare1 vs compare2."
    )
    parser.add_argument("--adf-dir", default="eval/results/story_metrics/adfidelity")
    parser.add_argument("--gemini-dir", default="eval/results/story_metrics/gemini")
    parser.add_argument("--compare1", default="compare1.mp4")
    parser.add_argument("--compare2", default="compare2.mp4")
    parser.add_argument(
        "--prompt",
        default="Create an ad of 20s for a green handbag featuring a 20s white medium built american in a summer red way top with full jeans having zara design in a commercial street in the evening, you can do it with a voice over if you want.",
    )
    parser.add_argument("--output-dir", default="eval/results/story_metrics/reports")
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    adf_dir = Path(args.adf_dir)
    gemini_dir = Path(args.gemini_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    clip, processor = common.load_clip(device=args.device)

    # ---- collect all adfidelity videos ----
    adf_videos = sorted(adf_dir.glob("*.mp4"))
    print(f"[compare_reports] found {len(adf_videos)} ADFidelity videos")

    adf_results = []
    for v in adf_videos:
        print(f"[compare_reports] scoring ADFidelity: {v.name}")
        adf_results.append(score_one(v, clip, processor, args.prompt, args.device, args.samples))

    # ---- score compare1 (adfidelity) and compare2 (gemini) ----
    compare1 = gemini_dir / args.compare2  # gemini side
    # compare1 is in adfidelity dir, compare2 in gemini dir
    c1_path = adf_dir / args.compare1
    c2_path = gemini_dir / args.compare2

    c1 = score_one(c1_path, clip, processor, args.prompt, args.device, args.samples)
    c2 = score_one(c2_path, clip, processor, args.prompt, args.device, args.samples)
    c1["label"] = "ADFidelity (compare1.mp4)"
    c2["label"] = "Gemini (compare2.mp4)"

    # ---- Report 1: all ADFidelity videos ----
    report1 = output_dir / "adfidelity_quality_report.md"
    # pick key columns
    keys1 = [
        "video_path", "duration_sec", "fps", "width", "height",
        "clip_prompt_adherence", "sharpness_laplacian", "flicker_index",
        "flow_jerk", "face_detection_rate", "identity_similarity",
        "product_visibility_rate", "background_sharpness",
    ]
    rows1 = [{k: r.get(k) for k in keys1} for r in adf_results]
    write_markdown_report(
        report1,
        "Report 1 — ADFidelity Story-Mode Video Quality (CLIP + objective metrics)",
        [("All ADFidelity videos", rows1)],
    )

    # ---- Report 2: compare1 vs compare2 ----
    report2 = output_dir / "compare1_vs_compare2_report.md"
    keys2 = [
        "label", "duration_sec", "fps", "width", "height",
        "clip_prompt_adherence", "sharpness_laplacian", "flicker_index",
        "flow_jerk", "face_detection_rate", "identity_similarity",
        "product_visibility_rate", "background_sharpness",
    ]
    rows2 = [{k: r.get(k) for k in keys2} for r in (c1, c2)]
    write_markdown_report(
        report2,
        "Report 2 — compare1.mp4 (ADFidelity) vs compare2.mp4 (Gemini)",
        [("Head-to-head comparison (same prompt)", rows2)],
    )

    # ---- also write raw JSON for reference ----
    raw = {
        "prompt": args.prompt,
        "adfidelity_all": adf_results,
        "compare1": c1,
        "compare2": c2,
    }
    raw_path = output_dir / "compare_raw_results.json"
    common.write_json(raw_path, raw)
    print(f"[compare_reports] wrote raw results -> {raw_path}")

    # ---- print quick summary to stdout ----
    print("\n========== QUICK SUMMARY ==========")
    print(f"Prompt: {args.prompt[:90]}...")
    print(f"\nADFidelity videos scored: {len(adf_results)}")
    for r in adf_results:
        name = Path(r["video_path"]).name
        print(
            f"  {name}: CLIP={_fmt(r.get('clip_prompt_adherence'))} "
            f"sharp={_fmt(r.get('sharpness_laplacian'))} "
            f"flicker={_fmt(r.get('flicker_index'))} "
            f"faceRate={_fmt(r.get('face_detection_rate'))} "
            f"dur={_fmt(r.get('duration_sec'))}s"
        )
    print(f"\nCOMPARE1 (ADFidelity): CLIP={_fmt(c1.get('clip_prompt_adherence'))} "
          f"sharp={_fmt(c1.get('sharpness_laplacian'))} "
          f"flicker={_fmt(c1.get('flicker_index'))}")
    print(f"COMPARE2 (Gemini):    CLIP={_fmt(c2.get('clip_prompt_adherence'))} "
          f"sharp={_fmt(c2.get('sharpness_laplacian'))} "
          f"flicker={_fmt(c2.get('flicker_index'))}")
    print("===================================\n")


if __name__ == "__main__":
    raise SystemExit(main())
