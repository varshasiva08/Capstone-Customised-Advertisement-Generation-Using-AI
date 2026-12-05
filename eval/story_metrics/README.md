# Story Mode Model-Agnostic Metrics

This directory contains the story-mode evaluation suite for AdFidelity.

## Goal

Report fair, repeatable, model-agnostic metrics for story mode so results can be
compared against other generators such as Gemini, OpenAI (Neon-like), FLUX-only
baselines, or any future model.

Every model receives the **same fixed prompts/cases** and is scored by the **same
evaluator**. LLaVA is NOT used as the final comparison metric — its `80` score in
`modules/narrative.py` remains only a generation-time early-acceptance selector.

## Folder layout

```text
eval/story_metrics/
  README.md                 # this file
  benchmark_cases.yaml      # fixed benchmark cases (same for every model)
  manifest_template.csv     # CSV schema for model outputs

  adapters/
    __init__.py
    normalize_outputs.py    # builds manifests from model output folders

  metrics/
    __init__.py
    common.py               # shared helpers (CLIP loader, sampling, IO)
    clip_metrics.py         # CLIP prompt/background adherence
    video_metrics.py        # flicker, resolution, fps, duration
    face_metrics.py         # face detection, identity similarity
    background_metrics.py   # background crop CLIP, focus sharpness
    product_metrics.py      # product visibility/similarity
    motion_metrics.py       # optical-flow smoothness, pose heuristics
    quality_metrics.py      # OCR, audio, NIQE/BRISQUE

  score_storyboard.py       # main scorer (manifest -> per-case JSON + CSV)
  aggregate_results.py      # summary + paired statistics + bootstrap CIs
  make_report.py            # Markdown report + methods text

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
```

## Minimal metric set (required)

| Area | Metric | Direction |
|---|---|---|
| Prompt adherence | CLIP prompt score | Higher |
| Background match | Background CLIP score vs fixed caption | Higher |
| Background stability | Border SSIM between frames | Higher |
| Background focus | Laplacian variance on background crop | Blurred < Auto < Sharp |
| Human model | Face detection rate | Higher |
| Human model | Identity similarity (hero vs frames) | Higher |
| Motion | Optical-flow jerk | Lower |
| Motion | Temporal flicker | Lower |
| Product | Visibility rate | Higher |
| Product | Product similarity vs uploaded image | Higher |
| Final ad | Brand-card OCR accuracy | Higher |
| Final ad | Duration/fps/resolution vs target | Closer to target |

## Usage — single command (recommended)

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

1. `normalize_outputs.py`   -> builds `eval/results/story_metrics/manifests/main.csv`
2. `score_storyboard.py`    -> scores every case (CLIP + objective metrics)
3. `aggregate_results.py`   -> mean ± SD / bootstrap CI + paired Wilcoxon tests
4. `make_report.py`         -> Markdown report + methods text
5. `make_word_doc.py`       -> combined Word document

Skip the Word document with `--skip-word-doc`.

### Step-by-step (if you prefer to run manually)

```powershell
# 1. Build the manifest from model output folders
python eval/story_metrics/adapters/normalize_outputs.py ^
  --benchmark eval/story_metrics/benchmark_cases.yaml ^
  --assets-root path/to/all_model_outputs ^
  --models ADFidelity,Gemini,OpenAI ^
  --output eval/results/story_metrics/manifests/main.csv

# 2. Score every case
python eval/story_metrics/score_storyboard.py ^
  --manifest eval/results/story_metrics/manifests/main.csv ^
  --benchmark eval/story_metrics/benchmark_cases.yaml ^
  --output-dir eval/results/story_metrics ^
  --samples 12

# 3. Aggregate + statistics
python eval/story_metrics/aggregate_results.py ^
  --metrics eval/results/story_metrics/tables/metrics_all.csv ^
  --output-dir eval/results/story_metrics/tables

# 4. Markdown report + methods text
python eval/story_metrics/make_report.py ^
  --tables-dir eval/results/story_metrics/tables ^
  --output-dir eval/results/story_metrics/reports

# 5. Combined Word document
python eval/story_metrics/make_word_doc.py
```

### Adding a new model (e.g. Gemini, OpenAI, Neon)

Drop its exported storyboard videos into:

    <assets-root>/<ModelName>/<case_id>/final.mp4

Then re-run the pipeline with the new model name added to `--models`. No code
changes are needed — the same fixed benchmark, prompts, and scoring apply to
every model.

### Reproducing an existing model's results

The ADFidelity story-mode MP4s are already committed under:

    eval/results/story_metrics/adfidelity/

To regenerate ADFidelity results:

```powershell
python eval/story_metrics/pipeline.py ^
  --models ADFidelity ^
  --assets-root eval/results/story_metrics ^
```

## Constraints

- Existing `eval/results/` paper numbers are never overwritten.
- All new outputs live under `eval/results/story_metrics/`.
- No paid APIs in the evaluator; scoring runs locally/free.
