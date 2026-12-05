"""
eval/story_metrics/human_study/score_human_ratings.py
=====================================================

Scores collected human ratings:

- mean ± SD and 95% CI per question per model (blinded labels).
- paired Wilcoxon signed-rank test between model pairs.
- writes human/human_summary.csv and appends to tables/paired_comparisons.csv.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.story_metrics.metrics import common  # noqa: E402


QUESTIONS = [
    "q_background_match",
    "q_background_focus",
    "q_profile_match",
    "q_identity_consistency",
    "q_product_integration",
    "q_motion_naturalness",
    "q_overall_ad_quality",
]


def _to_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _mean_std_ci(values, alpha=0.05):
    vals = [v for v in values if v is not None]
    n = len(vals)
    if n == 0:
        return {"mean": None, "sd": None, "ci_low": None, "ci_high": None, "n": 0}
    mean = sum(vals) / n
    if n == 1:
        return {"mean": round(mean, 4), "sd": 0.0, "ci_low": mean, "ci_high": mean, "n": 1}
    sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / (n - 1))
    import random

    random.seed(7)
    boot = []
    for _ in range(2000):
        boot.append(sum(random.choice(vals) for _ in range(n)) / n)
    boot.sort()
    lo = boot[int((alpha / 2) * len(boot))]
    hi = boot[int((1 - alpha / 2) * len(boot))]
    return {"mean": round(mean, 4), "sd": round(sd, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4), "n": n}


def _wilcoxon(a, b):
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    diffs = [x - y for x, y in pairs]
    diffs = [d for d in diffs if d != 0]
    n = len(diffs)
    if n == 0:
        return 1.0
    try:
        from scipy.stats import wilcoxon

        return float(wilcoxon(diffs).pvalue)
    except Exception:
        md = sum(diffs) / n
        sd = math.sqrt(sum((d - md) ** 2 for d in diffs) / (n - 1)) if n > 1 else 0.0
        if sd == 0:
            return 1.0
        z = md / (sd / math.sqrt(n))
        return float(math.erfc(abs(z) / math.sqrt(2)))


def score(ratings_dir: str | Path, output_csv: str | Path):
    ratings_dir = Path(ratings_dir)
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    all_rows = []
    for rater_dir in sorted(ratings_dir.iterdir()):
        if not rater_dir.is_dir():
            continue
        rcsv = rater_dir / "ratings.csv"
        if not rcsv.exists():
            continue
        all_rows.extend(common.read_csv_rows(rcsv))

    if not all_rows:
        print("[score_human_ratings] no ratings found")
        return

    summary_rows = []
    for q in QUESTIONS:
        for model in sorted({r.get("model_label", "") for r in all_rows}):
            vals = [_to_float(r.get(q)) for r in all_rows if r.get("model_label") == model]
            stats = _mean_std_ci(vals)
            summary_rows.append(
                {
                    "question": q,
                    "model": model,
                    "mean": stats["mean"],
                    "sd": stats["sd"],
                    "ci_low": stats["ci_low"],
                    "ci_high": stats["ci_high"],
                    "n": stats["n"],
                }
            )
    common.write_csv_rows(output_csv, summary_rows, [
        "question", "model", "mean", "sd", "ci_low", "ci_high", "n",
    ])
    print(f"[score_human_ratings] wrote {output_csv} ({len(summary_rows)} rows)")

    # Paired comparisons on overall quality between model pairs (case-aligned via presentation order).
    models = sorted({r.get("model_label", "") for r in all_rows})
    paired_rows = []
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            m_a, m_b = models[i], models[j]
            rows_a = {int(r.get("presentation_order") or 0): r for r in all_rows if r.get("model_label") == m_a}
            rows_b = {int(r.get("presentation_order") or 0): r for r in all_rows if r.get("model_label") == m_b}
            common_orders = sorted(set(rows_a) & set(rows_b))
            va, vb = [], []
            for o in common_orders:
                xa = _to_float(rows_a[o].get("q_overall_ad_quality"))
                xb = _to_float(rows_b[o].get("q_overall_ad_quality"))
                if xa is not None and xb is not None:
                    va.append(xa)
                    vb.append(xb)
            p = _wilcoxon(va, vb)
            diffs = [x - y for x, y in zip(va, vb)]
            import statistics
            md = (sum(diffs) / len(diffs)) if diffs else 0.0
            paired_rows.append(
                {
                    "metric": "human_overall_ad_quality",
                    "baseline_model": m_a,
                    "comparison_model": m_b,
                    "mean_difference": round(md, 4),
                    "sd": round(statistics.pstdev(diffs), 4) if len(diffs) > 1 else 0.0,
                    "ci_low": "—",
                    "ci_high": "—",
                    "p_value": round(p, 6),
                    "test": "wilcoxon",
                    "n": len(va),
                }
            )
    paired_path = output_csv.parent / "human_paired_comparisons.csv"
    common.write_csv_rows(paired_path, paired_rows, [
        "metric", "baseline_model", "comparison_model", "mean_difference",
        "sd", "ci_low", "ci_high", "p_value", "test", "n",
    ])
    print(f"[score_human_ratings] wrote paired comparisons -> {paired_path} ({len(paired_rows)} rows)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score blinded human Likert ratings.")
    parser.add_argument("--ratings-dir", required=True, help="human/ratings directory")
    parser.add_argument("--output", required=True, help="human/human_summary.csv output path")
    args = parser.parse_args(argv)
    score(args.ratings_dir, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
