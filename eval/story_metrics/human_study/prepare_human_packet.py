"""
eval/story_metrics/human_study/prepare_human_packet.py
=======================================================

Builds blinded, randomized human-study packets from the story-mode manifest.

Each packet contains anonymized video copies plus a blank ratings form. Model
names are replaced with neutral labels (e.g. Model_A) so raters cannot tell
which generator produced which video.
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.story_metrics.metrics import common  # noqa: E402


def prepare_packets(manifest_path: str | Path, raters: int, output_dir: str | Path, seed: int = 42):
    manifest_path = Path(manifest_path)
    output_dir = Path(output_dir)
    rows = common.read_csv_rows(manifest_path)

    # Only include cases that actually have a video.
    valid_rows = [r for r in rows if r.get("video_path") and os.path.exists(r["video_path"])]
    if not valid_rows:
        print("[prepare_human_packet] no valid video rows found")
        return

    rng = random.Random(seed)

    # Anonymize models to neutral labels.
    models = sorted({r.get("model", "") for r in valid_rows})
    model_labels = {m: f"Model_{chr(65 + i)}" for i, m in enumerate(models)}

    output_dir.mkdir(parents=True, exist_ok=True)
    mapping_path = output_dir / "model_mapping.json"
    common.write_json(mapping_path, model_labels)
    print(f"[prepare_human_packet] model mapping -> {mapping_path}")
    print("[prepare_human_packet] KEEP THIS PRIVATE: " + str(model_labels))

    for rater in range(1, raters + 1):
        rater_dir = output_dir / f"rater_{rater:02d}"
        vids_dir = rater_dir / "videos"
        vids_dir.mkdir(parents=True, exist_ok=True)

        # Randomized order per rater.
        ordered = list(valid_rows)
        rng.shuffle(ordered)

        rating_rows = []
        for order_idx, row in enumerate(ordered, start=1):
            src = Path(row["video_path"])
            label = model_labels.get(row.get("model", ""), "Model_?")
            # Anonymized filename: order + model label + case id
            dst_name = f"{order_idx:02d}_{label}_{row.get('case_id','case')}.mp4"
            dst = vids_dir / dst_name
            if not dst.exists():
                shutil.copy2(src, dst)

            rating_rows.append(
                {
                    "rater_id": f"rater_{rater:02d}",
                    "case_id": row.get("case_id", ""),
                    "model_label": label,
                    "presentation_order": order_idx,
                    "video_file": dst_name,
                    "q_background_match": "",
                    "q_background_focus": "",
                    "q_profile_match": "",
                    "q_identity_consistency": "",
                    "q_product_integration": "",
                    "q_motion_naturalness": "",
                    "q_overall_ad_quality": "",
                    "comments": "",
                }
            )

        ratings_csv = rater_dir / "ratings.csv"
        fieldnames = list(rating_rows[0].keys()) if rating_rows else []
        common.write_csv_rows(ratings_csv, rating_rows, fieldnames)
        print(f"[prepare_human_packet] rater {rater}: {len(rating_rows)} videos -> {ratings_csv}")

    print(f"[prepare_human_packet] done. Packets in {output_dir}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare blinded human-study packets.")
    parser.add_argument("--manifest", required=True, help="manifests/main.csv")
    parser.add_argument("--raters", type=int, default=5, help="number of raters")
    parser.add_argument("--output-dir", required=True, help="human/packets output dir")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    args = parser.parse_args(argv)
    prepare_packets(args.manifest, args.raters, args.output_dir, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
