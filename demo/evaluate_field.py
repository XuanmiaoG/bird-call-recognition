"""Compare two saved checkpoints on field recordings with recording-level labels."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch

from demo.demo import predict_audio


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("results/seattle_field/recordings.csv"))
    parser.add_argument("--audio-dir", type=Path, default=Path("data/field_audio"))
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--out", type=Path, default=Path("runs/field"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)

    with args.manifest.open(newline="") as f:
        recordings = list(csv.DictReader(f))
    summaries, windows = [], []
    breakdown = defaultdict(Counter)
    hashes = {}
    for model in ("original", "augmented"):
        checkpoint = args.checkpoints / f"{model}_cnn.pt"
        with checkpoint.open("rb") as f:
            hashes[model] = hashlib.file_digest(f, "sha256").hexdigest()
        for item in recordings:
            key = item["expected_code"]
            rows = predict_audio(args.audio_dir / item["file"], checkpoint, verbose=False)
            scored_codes = {row["species_code"] for row in rows}
            assert not key or key in scored_codes
            flagged = {row["species_code"] for row in rows if row["detected"]}
            strongest = max(rows, key=lambda row: row["score"])
            relevant = [row for row in rows if row["species_code"] == key]
            peak = max(relevant, key=lambda row: row["score"]) if relevant else {}
            summaries.append({
                **item, "model": model, "duration_s": max(row["end_s"] for row in rows),
                "subject_detected": int(key in flagged) if key else "",
                "subject_peak_score": peak.get("score", ""),
                "subject_peak_window_start_s": peak.get("start_s", ""),
                "subject_threshold": peak.get("threshold", ""),
                "highest_scoring_species": strongest["species"],
                "highest_score": strongest["score"],
                "flagged_species_codes": " ".join(sorted(flagged)),
            })
            windows.extend({"file": item["file"], "model": model, **row} for row in rows)
            for group in (item["group"], "All labeled target recordings" if key else ""):
                if not group:
                    continue
                counts = breakdown[model, group]
                counts["recordings"] += 1
                if key:
                    counts["subject_detected"] += int(key in flagged)
                    counts["subject_top_score"] += int(key == strongest["species_code"])
                else:
                    counts["any_target_flagged"] += int(bool(flagged))
    write_csv(args.out / "recording_results.csv", summaries)
    write_csv(args.out / "window_predictions.csv", windows)
    summary = {"checkpoint_sha256": hashes, "results": [
        {"model": model, "group": group, **counts} for (model, group), counts in breakdown.items()
    ]}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
