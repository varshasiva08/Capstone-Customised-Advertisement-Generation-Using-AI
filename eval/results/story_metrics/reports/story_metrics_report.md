# Story Mode Model-Agnostic Evaluation Report

## 1. Experimental setup

All systems were evaluated using a **common, fixed benchmark** so that the
comparison is fair and reproducible. Every model received the same fixed
prompts, backgrounds, motions, and products, and was scored by the **same**
model-agnostic evaluator.

Story mode structure (preserved): one verified hero image → shot 1 `walk` →
shot 2 `sway` → shot 3 subtle `push-in` → brand card → TTS/voiceover.

**Models compared:** ADFidelity.
**Benchmark cases:** 1 (aligned by case).

> LLaVA was not used as the final comparison metric. Its `80` score in
> `modules/narrative.py` remains only a generation-time early-acceptance
> selector and does not appear in the comparison tables.

## 2. Objective metrics by model

Mean ± SD with 95% bootstrap CI. `n_measured` is the number of cases with a
valid value; `n_failed` counts missing/failed outputs (not dropped).

| metric | ADFidelity | direction |
|---|---|---|
| audio_info |  ±  (n=0, fail=0) | — |
| background_sharpness |  ±  (n=0, fail=0) | Blurred<Auto<Sharp |
| background_stability | 0.6766 ± 0.0853 (n=5, fail=0) | higher |
| brand_card_ocr |  ±  (n=0, fail=0) | higher |
| brisque |  ±  (n=0, fail=0) | lower |
| clip_background_match |  ±  (n=0, fail=0) | higher |
| clip_product_similarity |  ±  (n=0, fail=0) | higher |
| clip_prompt_adherence |  ±  (n=0, fail=0) | higher |
| clip_subject_consistency |  ±  (n=0, fail=0) | higher |
| clip_video_prompt_adherence | 23.7420 ± 3.4411 (n=5, fail=0) | higher |
| duration_vs_target | 0.0000 ± 0.0000 (n=5, fail=0) | closer to 0 |
| face_detection_rate |  ±  (n=0, fail=0) | higher |
| identity_similarity |  ±  (n=0, fail=0) | higher |
| image_sharpness |  ±  (n=0, fail=0) | higher |
| niqe |  ±  (n=0, fail=0) | lower |
| optical_flow_jerk | 4.3063 ± 1.8168 (n=5, fail=0) | lower |
| perceived_attribute_agreement |  ±  (n=0, fail=0) | higher |
| pose_adherence |  ±  (n=0, fail=0) | higher |
| product_artifact_rate |  ±  (n=0, fail=0) | lower |
| product_similarity |  ±  (n=0, fail=0) | higher |
| product_visibility_rate | 1.0000 ± 0.0000 (n=5, fail=0) | higher |
| push_in_zoom | 0.7114 ± 0.7513 (n=5, fail=0) | positive |
| sway_oscillation | 7.0203 ± 2.2701 (n=5, fail=0) | motion present |
| temporal_flicker | 0.2906 ± 0.1016 (n=5, fail=0) | lower |
| walk_displacement | 5.6613 ± 1.4212 (n=5, fail=0) | motion present |

## 3. Paired statistical comparisons

Paired Wilcoxon signed-rank test (case-aligned). `mean_difference` =
comparison − baseline. Significant at α = 0.05 when `p_value < 0.05`.

*No paired-comparison table available (run aggregate_results.py first).*

## 4. Failure analysis

Missing/failed generations are reported per model rather than silently dropped.
Inspect `per_case/<model>/<case_id>.json` for per-metric status and reasons.

## 5. Methods (viva-ready paragraph)

> For story-mode evaluation, all systems were assessed with a common,
> model-agnostic benchmark. Each model received the same fixed prompts and was
> scored by the same evaluator. We measured prompt adherence with CLIP,
> background adherence and stability with background-crop CLIP and border
> SSIM, human consistency with face detection rate and identity similarity,
> motion quality with optical-flow jerk and flicker, product consistency with
> visibility rate and image similarity, and final-ad quality with brand-card
> OCR and optional NIQE/BRISQUE. Results are reported as mean ± SD with
> bootstrap 95% CIs and paired Wilcoxon comparisons. LLaVA was not used as
> the final comparison metric.
