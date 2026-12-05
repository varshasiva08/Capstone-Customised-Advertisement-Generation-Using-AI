# Story Mode Model-Agnostic Metrics

This directory contains the story-mode evaluation suite for AdFidelity.

## Goal

Report fair, repeatable, model-agnostic metrics for story mode so results can be
compared against other generators such as Gemini, OpenAI (Neon-like), FLUX-only
baselines, or any future model.

Every model receives the **same fixed prompts/cases** and is scored by the **same
evaluator**. LLaVA is NOT used as the final comparison metric — its `80` score in
`modules/narrative.py` remains only a generation-time early-acceptance selector.

Story mode structure (preserved): one verified hero image → shot 1 `walk` →
shot 2 `sway` → shot 3 subtle `push-in` → brand card → TTS voiceover.

## Quick start — single command

Run the whole pipeline in one go. It normalizes, scores, aggregates, reports,
and builds the Word document automatically:

```powershell
python eval/story_metrics/pipeline.py ^
  --models ADFidelity,Gemini,OpenAI ^
  --assets-root path/to/all_model_outputs ^
  --samples 12 ^
  --device cpu
```

What it does, in order:

1. `normalize_outputs.py`   → builds `eval/results/story_metrics/manifests/main.csv`
2. `score_storyboard.py`    → scores every case (CLIP + objective metrics)
3. `aggregate_results.py`   → mean ± SD / bootstrap CI + paired Wilcoxon tests
4. `make_report.py`         → Markdown report + methods text
5. `make_word_doc.py`       → combined Word document

Skip the Word document with `--skip-word-doc`.

## Prerequisites

Install the extra (optional) evaluation dependencies:

```powershell
pip install -r requirements-story-metrics.txt
```

Core dependencies (torch, opencv, transformers, CLIP, etc.) come from
`requirements-eval.txt`. Optional packages degrade gracefully if missing:

| Package | Purpose | Required? |
|---|---|---|
| `pyiqa` | NIQE / BRISQUE no-reference quality | Optional |
| `pytesseract` | Brand-card OCR (also needs Tesseract binary on Windows) | Optional |
| `mediapipe` | Pose adherence (reserved slot) | Optional |
| `scipy` | Wilcoxon signed-rank test | Optional (fallback built in) |

## Step-by-step (manual)

If you prefer to run each stage individually:

### 1. Build the manifest

Place each model's exported storyboard outputs under its own folder:

```
<assets-root>/
  ADFidelity/
    case_01/final.mp4
    case_02/final.mp4
    ...
  Gemini/
    case_01/final.mp4
    ...
  OpenAI/
    ...
```

Then run:

```powershell
python eval/story_metrics/adapters/normalize_outputs.py ^
  --benchmark eval/story_metrics/benchmark_cases.yaml ^
  --assets-root path/to/all_model_outputs ^
  --models ADFidelity,Gemini,OpenAI ^
  --output eval/results/story_metrics/manifests/main.csv
```

### 2. Score every case

```powershell
python eval/story_metrics/score_storyboard.py ^
  --manifest eval/results/story_metrics/manifests/main.csv ^
  --benchmark eval/story_metrics/benchmark_cases.yaml ^
  --output-dir eval/results/story_metrics ^
  --samples 12 ^
  --device cpu
```

### 3. Aggregate + statistics

```powershell
python eval/story_metrics/aggregate_results.py ^
  --metrics eval/results/story_metrics/tables/metrics_all.csv ^
  --output-dir eval/results/story_metrics/tables
```

### 4. Markdown report + methods text

```powershell
python eval/story_metrics/make_report.py ^
  --tables-dir eval/results/story_metrics/tables ^
  --output-dir eval/results/story_metrics/reports
```

### 5. Combined Word document

```powershell
python eval/story_metrics/make_word_doc.py
```

## Adding a new model (Gemini, OpenAI, Neon, …)

Drop its exported storyboard videos into:

```
<assets-root>/<ModelName>/<case_id>/final.mp4
```

Then re-run the pipeline with the new model name added to `--models`. No code
changes are needed — the same fixed benchmark, prompts, and scoring apply to
every model, keeping the comparison fair.

## Reproducing ADFidelity results

The ADFidelity story-mode MP4s are already committed locally under:

```
eval/results/story_metrics/adfidelity/
```

(Note: `*.mp4` is in `.gitignore`, so MP4s are not tracked by git. If you pull
the branch on a fresh machine, you'll need to copy your own story-mode MP4s
into `eval/results/story_metrics/adfidelity/` or point `--assets-root` at
your own output folders.)

To regenerate ADFidelity results:

```powershell
python eval/story_metrics/pipeline.py ^
  --models ADFidelity ^
  --assets-root eval/results/story_metrics ^
```

## Project structure

```
eval/story_metrics/
  README.md                 # this file
  benchmark_cases.yaml      # fixed benchmark cases (same for every model)
  manifest_template.csv     # CSV schema for model outputs
  pipeline.py               # single-command pipeline orchestrator

  adapters/
    __init__.py
    normalize_outputs.py    # builds manifests from model output folders

  metrics/
    __init__.py
    common.py               # shared helpers (CLIP loader, sampling, IO, safe wrappers)
    clip_metrics.py         # CLIP prompt/background/subject/product similarity
    video_metrics.py        # flicker, flow jerk, resolution, fps, duration
    face_metrics.py         # face detection, identity similarity
    background_metrics.py   # background crop sharpness, border SSIM stability
    product_metrics.py      # product visibility rate, similarity
    motion_metrics.py       # walk/sway/push-in motion proxies, pose adherence
    quality_metrics.py      # sharpness, NIQE/BRISQUE, OCR, audio info

  score_storyboard.py       # main scorer (manifest → per-case JSON + CSV)
  aggregate_results.py      # summary + paired statistics + bootstrap CIs
  make_report.py            # Markdown report + methods text
  make_word_doc.py          # combined Word document
  compare_reports.py        # dedicated compare1 vs compare2 report tool

  human_study/
    instructions.md
    rating_form_template.csv
    prepare_human_packet.py
    score_human_ratings.py

eval/results/story_metrics/
  manifests/
    main.csv
  per_case/
    <model>/<case_id>.json
  tables/
    metrics_all.csv
    summary_by_model.csv
    paired_comparisons.csv
  human/
    packets/
    ratings/
    human_summary.csv
  reports/
    story_metrics_report.md
    methods_text.md
    Story_Mode_Evaluation_Report.docx
```

## Metrics explained

| Metric | What it measures | Better direction |
|---|---|---|
| CLIP prompt adherence | How well frames match the text prompt | Higher |
| Sharpness (Laplacian) | Edge contrast / blur level | Higher |
| Flicker index | Frame-to-frame temporal stability | Lower |
| Flow jerk | Smoothness of optical-flow motion | Lower |
| Face detection rate | How often a face is visible | Higher |
| Identity similarity | Same person across shots | Higher |
| Product visibility | Product present in frames | Higher |
| Background sharpness | Background edge contrast | Blurred < Auto < Sharp |
| NIQE / BRISQUE | No-reference image quality | Lower |
| Brand-card OCR | Brand/tagline text detected | Higher |
| Duration vs target | How close to 20s | Closer to 0 |

CLIP logits are raw scores — only compare videos scored on the same prompt.
Missing/failed outputs are reported, never silently dropped.

## Output files

After running the pipeline, find results under `eval/results/story_metrics/`:

- `manifests/main.csv` — one row per case × model
- `tables/metrics_all.csv` — all per-case metric values
- `tables/summary_by_model.csv` — mean ± SD / CI per metric per model
- `tables/paired_comparisons.csv` — paired Wilcoxon tests between models
- `per_case/<model>/<case_id>.json` — full per-case metric detail
- `reports/story_metrics_report.md` — human-readable Markdown report
- `reports/methods_text.md` — viva-ready methods paragraph
- `reports/Story_Mode_Evaluation_Report.docx` — combined Word document

## Constraints

- Existing `eval/results/` paper numbers are never overwritten.
- All new outputs live under `eval/results/story_metrics/`.
- No paid APIs in the evaluator; scoring runs locally/free.
- LLaVA is not used as a final metric anywhere.
