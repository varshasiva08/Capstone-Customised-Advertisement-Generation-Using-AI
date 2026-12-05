# Blinded human study — story mode

## Purpose

Collect blinded 1–5 Likert ratings for story-mode advertisement quality so the
objective metrics can be validated with human judgment. Raters do NOT see model
names; videos are presented in randomized order.

## Rating questions (1 = strongly disagree, 5 = strongly agree)

| # | Question | What it measures |
|---|----------|------------------|
| q_background_match | "The background matches the requested scene." | Background adherence |
| q_background_focus | "The background focus (Auto / Blurred / Sharp) looks as intended." | Background focus control |
| q_profile_match | "The person matches the requested demographic profile." | Human model fidelity |
| q_identity_consistency | "The same person appears across all shots." | Identity consistency |
| q_product_integration | "The product is visible and naturally integrated." | Product consistency |
| q_motion_naturalness | "The walk / sway / push-in motion looks natural." | Motion quality |
| q_overall_ad_quality | "Overall advertisement quality." | Final ad quality |

## How to run

1. Generate the blinded packets:

   ```powershell
   python eval/story_metrics/human_study/prepare_human_packet.py ^
     --manifest eval/results/story_metrics/manifests/main.csv ^
     --raters 5 ^
     --output-dir eval/results/story_metrics/human/packets
   ```

2. Distribute one packet folder per rater. Each rater watches the videos and
   fills in `ratings.csv` (1–5 per question).

3. Collect completed `ratings.csv` files into:

   ```text
   eval/results/story_metrics/human/ratings/<rater_id>/ratings.csv
   ```

4. Score the ratings:

   ```powershell
   python eval/story_metrics/human_study/score_human_ratings.py ^
     --ratings-dir eval/results/story_metrics/human/ratings ^
     --output eval/results/story_metrics/human/human_summary.csv
   ```

## Data policy

- Raters are blinded to model identity (file names are anonymized).
- Presentation order is randomized per rater.
- Missing ratings are reported, not imputed.
- Results feed into `aggregate_results.py` via `--human`.
