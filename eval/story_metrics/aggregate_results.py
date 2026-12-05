"""
eval/story_metrics/aggregate_results.py
=======================================

Aggregates scored metrics into:

  tables/summary_by_model.csv      mean ± SD / CI per metric per model
  tables/paired_comparisons.csv    paired Wilcoxon / t-test per model pair

Uses bootstrap CIs (reusing the logic pattern from eval/bootstrap_ci.py) and
paired non-parametric tests by default. Missing/failed values are reported,
not dropped.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.story_metrics.metrics import common  # noqa: E402


def _extract_number(metric_cell: str | None):
    """Pull a float out of a metrics_all.csv cell (JSON string or bare number)."""
    if metric_cell is None or metric_cell == "":
        return None
    s = str(metric_cell).strip()
    if s == "":
        return None
    try:
        return float(s)
    except ValueError:
        pass
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return _extract_number(obj.get("value"))
        if isinstance(obj, (int, float)):
            return float(obj)
    except Exception:
        pass
    return None


def _metric_status(metric_cell: str | None) -> str:
    if metric_cell is None or str(metric_cell).strip() == "":
        return "Missing"
    try:
        obj = json.loads(str(metric_cell))
        if isinstance(obj, dict):
            return str(obj.get("status", "Unknown"))
    except Exception:
        return "Measured"
    return "Measured"


def _mean_std_ci(values: list[float], alpha: float = 0.05):
    vals = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    n = len(vals)
    if n == 0:
        return {"mean": None, "sd": None, "ci_low": None, "ci_high": None, "n": 0}
    mean = sum(vals) / n
    if n == 1:
        return {"mean": mean, "sd": 0.0, "ci_low": mean, "ci_high": mean, "n": 1}
    sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / (n - 1))
    # bootstrap CI on the mean
    import random

    random.seed(42)
    boot = []
    for _ in range(2000):
        sample = [random.choice(vals) for _ in range(n)]
        boot.append(sum(sample) / n)
    boot.sort()
    lo = boot[int((alpha / 2) * len(boot))]
    hi = boot[int((1 - alpha / 2) * len(boot))]
    return {"mean": round(mean, 4), "sd": round(sd, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4), "n": n}


def _wilcoxon_paired(a: list[float], b: list[float]) -> float:
    """Paired Wilcoxon signed-rank p-value (scipy if available, else normal approx)."""
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    diffs = [x - y for x, y in pairs]
    diffs = [d for d in diffs if d != 0]
    n = len(diffs)
    if n == 0:
        return 1.0
    try:
        from scipy.stats import wilcoxon

        res = wilcoxon(diffs)
        return float(res.pvalue)
    except Exception:
        # Normal approximation: z = mean(diff) / (sd(diff)/sqrt(n))
        import math as _m

        md = sum(diffs) / n
        sd = _m.sqrt(sum((d - md) ** 2 for d in diffs) / (n - 1)) if n > 1 else 0.0
        if sd == 0:
            return 1.0
        z = md / (sd / _m.sqrt(n))
        # two-tailed p from standard normal (erfc)
        p = _m.erfc(abs(z) / _m.sqrt(2))
        return float(p)


def load_scored(metrics_all_csv: str | Path) -> list[dict]:
    return common.read_csv_rows(metrics_all_csv)


def aggregate(metrics_all_csv: str | Path, human_csv: str | Path | None, output_dir: str | Path, alpha: float = 0.05):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_scored(metrics_all_csv)
    if not rows:
        print("[aggregate_results] no rows found")
        return

    models = sorted({r.get("model", "") for r in rows})
    cases = sorted({r.get("case_id", "") for r in rows})

    # Identify metric columns (flattened __ keys) that carry numeric values.
    metric_cols = set()
    for r in rows:
        for k in r:
            if "__" in k:
                metric_cols.add(k)

    # --- Summary by model ---
    summary_rows = []
    for model in models:
        model_rows = [r for r in rows if r.get("model") == model]
        n_success = sum(1 for r in model_rows if r.get("status") == "ok")
        n_failed = sum(1 for r in model_rows if r.get("status") != "ok")
        for col in sorted(metric_cols):
            metric_name = col.split("__", 1)[0]
            values = []
            statuses = []
            for r in model_rows:
                v = _extract_number(r.get(col))
                values.append(v)
                statuses.append(_metric_status(r.get(col)))
            stats = _mean_std_ci(values, alpha=alpha)
            summary_rows.append(
                {
                    "model": model,
                    "metric": metric_name,
                    "mean": stats["mean"],
                    "sd": stats["sd"],
                    "ci_low": stats["ci_low"],
                    "ci_high": stats["ci_high"],
                    "n_measured": stats["n"],
                    "n_cases": len(model_rows),
                    "n_success": n_success,
                    "n_failed": n_failed,
                    "statuses": ";".join(sorted(set(statuses))),
                }
            )
    summary_path = output_dir / "summary_by_model.csv"
    common.write_csv_rows(summary_path, summary_rows, [
        "model", "metric", "mean", "sd", "ci_low", "ci_high",
        "n_measured", "n_cases", "n_success", "n_failed", "statuses",
    ])
    print(f"[aggregate_results] wrote summary -> {summary_path} ({len(summary_rows)} rows)")

    # --- Paired comparisons (case-aligned) ---
    paired_rows = []
    model_list = models
    for i in range(len(model_list)):
        for j in range(i + 1, len(model_list)):
            m_a, m_b = model_list[i], model_list[j]
            rows_a = {r.get("case_id"): r for r in rows if r.get("model") == m_a}
            rows_b = {r.get("case_id"): r for r in rows if r.get("model") == m_b}
            common_cases = sorted(set(rows_a) & set(rows_b))
            for col in sorted(metric_cols):
                metric_name = col.split("__", 1)[0]
                vals_a, vals_b = [], []
                for cid in common_cases:
                    va = _extract_number(rows_a[cid].get(col))
                    vb = _extract_number(rows_b[cid].get(col))
                    if va is not None and vb is not None:
                        vals_a.append(va)
                        vals_b.append(vb)
                p = _wilcoxon_paired(vals_a, vals_b)
                diffs = [x - y for x, y in zip(vals_a, vals_b)]
                stats = _mean_std_ci(diffs, alpha=alpha)
                paired_rows.append(
                    {
                        "metric": metric_name,
                        "baseline_model": m_a,
                        "comparison_model": m_b,
                        "mean_difference": stats["mean"],
                        "sd": stats["sd"],
                        "ci_low": stats["ci_low"],
                        "ci_high": stats["ci_high"],
                        "p_value": round(p, 6),
                        "test": "wilcoxon",
                        "n": len(vals_a),
                    }
                )
    paired_path = output_dir / "paired_comparisons.csv"
    common.write_csv_rows(paired_path, paired_rows, [
        "metric", "baseline_model", "comparison_model", "mean_difference",
        "sd", "ci_low", "ci_high", "p_value", "test", "n",
    ])
    print(f"[aggregate_results] wrote paired comparisons -> {paired_path} ({len(paired_rows)} rows)")

    # Optional human study merge
    if human_csv and os.path.exists(human_csv):
        human_rows = common.read_csv_rows(human_csv)
        human_path = output_dir / "human_summary_from_study.csv"
        common.write_csv_rows(human_path, human_rows, list(human_rows[0].keys()) if human_rows else [])
        print(f"[aggregate_results] merged human study -> {human_path}")

    return {
        "summary": str(summary_path),
        "paired": str(paired_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Aggregate story-mode metrics into summary and paired-comparison tables.")
    parser.add_argument("--metrics", required=True, help="tables/metrics_all.csv")
    parser.add_argument("--human", default=None, help="optional human/human_summary.csv")
    parser.add_argument("--output-dir", required=True, help="tables output dir")
    parser.add_argument("--alpha", type=float, default=0.05, help="significance level")
    args = parser.parse_args(argv)
    aggregate(args.metrics, args.human, args.output_dir, alpha=args.alpha)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
