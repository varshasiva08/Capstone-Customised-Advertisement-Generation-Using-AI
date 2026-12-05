"""
eval/story_metrics/pipeline.py
================================

Single-command story-mode evaluation pipeline.

Run everything in one go:

    python eval/story_metrics/pipeline.py ^
        --models ADFidelity,Gemini,OpenAI ^
        --assets-root path/to/all_model_outputs ^

What it does, in order:

  1. normalize_outputs.py   -> builds eval/results/story_metrics/manifests/main.csv
  2. score_storyboard.py    -> scores every case with CLIP + objective metrics
  3. aggregate_results.py   -> mean ± SD / bootstrap CI + paired Wilcoxon tests
  4. make_report.py         -> Markdown report + methods text
  5. make_word_doc.py       -> combined Word document

No model API is called. LLaVA is not used as a final metric.

Adding a new model (e.g. Gemini, OpenAI):
    Drop its exported storyboard videos into:
        <assets-root>/<ModelName>/<case_id>/final.mp4
    Then re-run this pipeline with the new model in --models.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def run(cmd: list[str], cwd: str | Path = REPO_ROOT) -> None:
    """Run a command, streaming output, and raise on failure."""
    print(f"[pipeline] running: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=str(cwd), text=True)
    if result.returncode != 0:
        raise SystemExit(f"[pipeline] command failed with exit code {result.returncode}")


def pipeline(
    models: list[str],
    assets_root: str | Path,
    benchmark: str | Path,
    output_dir: str | Path,
    samples: int = 12,
    device: str = "cpu",
    skip_word_doc: bool = False,
) -> None:
    output_dir = Path(output_dir)
    manifests_dir = output_dir / "manifests"
    tables_dir = output_dir / "tables"
    reports_dir = output_dir / "reports"

    manifests_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    manifest_csv = manifests_dir / "main.csv"

    # ---- Step 1: normalize outputs into a shared manifest ----
    run(
        [
            sys.executable,
            "eval/story_metrics/adapters/normalize_outputs.py",
            "--benchmark", str(benchmark),
            "--assets-root", str(assets_root),
            "--models", ",".join(models),
            "--output", str(manifest_csv),
        ]
    )

    # ---- Step 2: score every case ----
    run(
        [
            sys.executable,
            "eval/story_metrics/score_storyboard.py",
            "--manifest", str(manifest_csv),
            "--benchmark", str(benchmark),
            "--output-dir", str(output_dir),
            "--samples", str(samples),
            "--device", device,
        ]
    )

    # ---- Step 3: aggregate + statistics ----
    run(
        [
            sys.executable,
            "eval/story_metrics/aggregate_results.py",
            "--metrics", str(tables_dir / "metrics_all.csv"),
            "--output-dir", str(tables_dir),
        ]
    )

    # ---- Step 4: Markdown report + methods text ----
    run(
        [
            sys.executable,
            "eval/story_metrics/make_report.py",
            "--tables-dir", str(tables_dir),
            "--output-dir", str(reports_dir),
        ]
    )

    # ---- Step 5: combined Word document (optional) ----
    if not skip_word_doc:
        run(
            [
                sys.executable,
                "eval/story_metrics/make_word_doc.py",
            ]
        )

    print("\n[pipeline] DONE. Outputs:")
    print(f"  manifest:     {manifest_csv}")
    print(f"  metrics csv:  {tables_dir / 'metrics_all.csv'}")
    print(f"  summary:      {tables_dir / 'summary_by_model.csv'}")
    print(f"  paired tests: {tables_dir / 'paired_comparisons.csv'}")
    print(f"  report md:    {reports_dir / 'story_metrics_report.md'}")
    print(f"  methods md:   {reports_dir / 'methods_text.md'}")
    if not skip_word_doc:
        print(f"  word doc:     {reports_dir / 'Story_Mode_Evaluation_Report.docx'}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the full story-mode evaluation pipeline in one command."
    )
    parser.add_argument(
        "--models",
        required=True,
        help="Comma-separated model names, e.g. ADFidelity,Gemini,OpenAI",
    )
    parser.add_argument(
        "--assets-root",
        required=True,
        help="Root folder containing <model>/<case_id>/final.mp4",
    )
    parser.add_argument(
        "--benchmark",
        default="eval/story_metrics/benchmark_cases.yaml",
        help="Path to benchmark_cases.yaml",
    )
    parser.add_argument(
        "--output-dir",
        default="eval/results/story_metrics",
        help="Output root directory",
    )
    parser.add_argument(
        "--samples", type=int, default=12, help="Sampled frames per video"
    )
    parser.add_argument(
        "--device", default="cpu", help="CLIP device (cpu/cuda)"
    )
    parser.add_argument(
        "--skip-word-doc",
        action="store_true",
        help="Skip generating the combined Word document",
    )
    args = parser.parse_args(argv)

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    pipeline(
        models=models,
        assets_root=args.assets_root,
        benchmark=args.benchmark,
        output_dir=args.output_dir,
        samples=args.samples,
        device=args.device,
        skip_word_doc=args.skip_word_doc,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
