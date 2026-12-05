"""
eval/story_metrics/make_report.py
=================================

Generates a Markdown report and a methods-text paragraph from the aggregated
tables for the story-mode model-agnostic evaluation.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.story_metrics.metrics import common  # noqa: E402


def _fmt(v):
    if v is None:
        return "—"
    try:
        return f"{float(v):.4f}"
    except (TypeError, ValueError):
        return str(v)


def _read(path: str | Path) -> list[dict]:
    return common.read_csv_rows(path)


def build_report(tables_dir: str | Path, output_dir: str | Path) -> dict:
    tables_dir = Path(tables_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = _read(tables_dir / "summary_by_model.csv") if (tables_dir / "summary_by_model.csv").exists() else []
    paired = _read(tables_dir / "paired_comparisons.csv") if (tables_dir / "paired_comparisons.csv").exists() else []

    models = sorted({r.get("model", "") for r in summary})
    metrics = sorted({r.get("metric", "") for r in summary})

    lines = []
    lines.append("# Story Mode Model-Agnostic Evaluation Report")
    lines.append("")
    lines.append("## 1. Experimental setup")
    lines.append("")
    lines.append("All systems were evaluated using a **common, fixed benchmark** so that the")
    lines.append("comparison is fair and reproducible. Every model received the same fixed")
    lines.append("prompts, backgrounds, motions, and products, and was scored by the **same**")
    lines.append("model-agnostic evaluator.")
    lines.append("")
    lines.append("Story mode structure (preserved): one verified hero image → shot 1 `walk` →")
    lines.append("shot 2 `sway` → shot 3 subtle `push-in` → brand card → TTS/voiceover.")
    lines.append("")
    lines.append("**Models compared:** " + ", ".join(models) + ".")
    lines.append("**Benchmark cases:** " + str(len({r.get('case_id') for r in summary}) if summary else "N/A") + " (aligned by case).")
    lines.append("")
    lines.append("> LLaVA was not used as the final comparison metric. Its `80` score in")
    lines.append("> `modules/narrative.py` remains only a generation-time early-acceptance")
    lines.append("> selector and does not appear in the comparison tables.")
    lines.append("")
    lines.append("## 2. Objective metrics by model")
    lines.append("")
    lines.append("Mean ± SD with 95% bootstrap CI. `n_measured` is the number of cases with a")
    lines.append("valid value; `n_failed` counts missing/failed outputs (not dropped).")
    lines.append("")

    # Build metric -> model -> stats lookup
    lookup = {}
    for r in summary:
        lookup[(r.get("model"), r.get("metric"))] = r

    header = ["metric"] + models + ["direction"]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(["---"] * len(header)) + "|")

    direction = {
        "clip_prompt_adherence": "higher",
        "clip_background_match": "higher",
        "clip_video_prompt_adherence": "higher",
        "clip_subject_consistency": "higher",
        "clip_product_similarity": "higher",
        "background_sharpness": "Blurred<Auto<Sharp",
        "background_stability": "higher",
        "face_detection_rate": "higher",
        "identity_similarity": "higher",
        "perceived_attribute_agreement": "higher",
        "product_visibility_rate": "higher",
        "product_similarity": "higher",
        "product_artifact_rate": "lower",
        "walk_displacement": "motion present",
        "sway_oscillation": "motion present",
        "push_in_zoom": "positive",
        "pose_adherence": "higher",
        "image_sharpness": "higher",
        "niqe": "lower",
        "brisque": "lower",
        "brand_card_ocr": "higher",
        "duration_vs_target": "closer to 0",
        "temporal_flicker": "lower",
        "optical_flow_jerk": "lower",
    }

    for metric in metrics:
        row = [metric]
        for m in models:
            r = lookup.get((m, metric), {})
            mean = _fmt(r.get("mean"))
            sd = _fmt(r.get("sd"))
            n = r.get("n_measured", "—")
            nf = r.get("n_failed", "—")
            row.append(f"{mean} ± {sd} (n={n}, fail={nf})")
        row.append(direction.get(metric, "—"))
        lines.append("| " + " | ".join(row) + " |")

    lines.append("")
    lines.append("## 3. Paired statistical comparisons")
    lines.append("")
    lines.append("Paired Wilcoxon signed-rank test (case-aligned). `mean_difference` =")
    lines.append("comparison − baseline. Significant at α = 0.05 when `p_value < 0.05`.")
    lines.append("")
    if paired:
        pheader = ["metric", "baseline", "comparison", "mean_diff", "p_value", "n"]
        lines.append("| " + " | ".join(pheader) + " |")
        lines.append("|" + "|".join(["---"] * len(pheader)) + "|")
        for r in paired:
            lines.append(
                "| " + " | ".join(
                    [
                        r.get("metric", ""),
                        r.get("baseline_model", ""),
                        r.get("comparison_model", ""),
                        _fmt(r.get("mean_difference")),
                        _fmt(r.get("p_value")),
                        str(r.get("n", "—")),
                    ]
                ) + " |"
            )
    else:
        lines.append("*No paired-comparison table available (run aggregate_results.py first).*")
    lines.append("")

    lines.append("## 4. Failure analysis")
    lines.append("")
    lines.append("Missing/failed generations are reported per model rather than silently dropped.")
    lines.append("Inspect `per_case/<model>/<case_id>.json` for per-metric status and reasons.")
    lines.append("")
    lines.append("## 5. Methods (viva-ready paragraph)")
    lines.append("")
    lines.append("> For story-mode evaluation, all systems were assessed with a common,")
    lines.append("> model-agnostic benchmark. Each model received the same fixed prompts and was")
    lines.append("> scored by the same evaluator. We measured prompt adherence with CLIP,")
    lines.append("> background adherence and stability with background-crop CLIP and border")
    lines.append("> SSIM, human consistency with face detection rate and identity similarity,")
    lines.append("> motion quality with optical-flow jerk and flicker, product consistency with")
    lines.append("> visibility rate and image similarity, and final-ad quality with brand-card")
    lines.append("> OCR and optional NIQE/BRISQUE. Results are reported as mean ± SD with")
    lines.append("> bootstrap 95% CIs and paired Wilcoxon comparisons. LLaVA was not used as")
    lines.append("> the final comparison metric.")

    report_path = output_dir / "story_metrics_report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[make_report] wrote {report_path}")

    # Methods text (standalone paragraph for paper)
    methods = (
        "For story-mode evaluation, all systems were assessed using a common, "
        "model-agnostic benchmark so that results are comparable across generators "
        "(e.g. ADFidelity, OpenAI, Gemini). Each model received the same fixed "
        "prompts and was scored by the same evaluator. Story mode preserves one "
        "verified hero image followed by walk, sway, and subtle push-in shots, a "
        "brand card, and TTS voiceover. We measured prompt adherence with CLIP, "
        "background adherence and stability with background-crop CLIP and border "
        "SSIM, background-focus sharpness with Laplacian variance, human "
        "consistency with face detection rate and face-identity similarity, motion "
        "quality with optical-flow jerk and temporal flicker, product consistency "
        "with visibility rate and image similarity, and final-ad quality with "
        "brand-card OCR and optional NIQE/BRISQUE. Results are reported as mean "
        "± SD with bootstrap 95% confidence intervals and paired Wilcoxon "
        "signed-rank tests. Missing or failed outputs are reported rather than "
        "dropped. LLaVA was not used as the final comparison metric; its internal "
        "80 score remains only a generation-time early-acceptance selector."
    )
    methods_path = output_dir / "methods_text.md"
    with open(methods_path, "w", encoding="utf-8") as f:
        f.write(methods + "\n")
    print(f"[make_report] wrote {methods_path}")

    return {"report": str(report_path), "methods": str(methods_path)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the story-mode evaluation Markdown report and methods text.")
    parser.add_argument("--tables-dir", required=True, help="Directory containing summary_by_model.csv and paired_comparisons.csv")
    parser.add_argument("--output-dir", required=True, help="Output directory for reports")
    args = parser.parse_args(argv)
    build_report(args.tables_dir, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
