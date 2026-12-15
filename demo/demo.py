"""Run the saved BirdCall CNN on a WAV file and write per-window predictions."""
import argparse
import csv
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from src.model import BirdCNN
from src.utils import WINDOW, features, resample_mono


def predict_audio(path, checkpoint, *, verbose=True):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    bird_model = BirdCNN(len(saved["species"]))
    bird_model.load_state_dict(saved["weights"])
    bird_model.eval()
    wave, sr = sf.read(path, dtype="float32", always_2d=True)
    wave = resample_mono(wave, sr)
    if wave.size == 0 or not np.isfinite(wave).all():
        raise ValueError("The audio is empty or contains invalid samples.")
    duration = len(wave) / (WINDOW // 2)
    pad = (-len(wave)) % WINDOW
    chunks = np.pad(wave, (0, pad)).reshape(-1, WINDOW)
    threshold = np.array(saved["thresholds"])
    if verbose:
        print("Detected species by 2-second window")
    rows = []
    for base in range(0, len(chunks), 32):
        batch = chunks[base:base + 32]
        x = features(batch - batch.mean(axis=1, keepdims=True))
        x = (x - saved["mean"]) / saved["std"]
        with torch.inference_mode():
            scores = bird_model(torch.from_numpy(x)).sigmoid().numpy()
        for i, score in enumerate(scores, base):
            start, end = i * 2, min((i + 1) * 2, duration)
            flagged = score >= threshold
            if verbose:
                names = [bird["name"] for bird, found in zip(saved["species"], flagged) if found]
                print(f"{start:.2f}–{end:.2f}s  " + (", ".join(names) if names else "(no target species)"))
            rows.extend({
                "start_s": start, "end_s": end, "species_code": bird["code"],
                "species": bird["name"], "score": round(float(p), 6),
                "threshold": float(t), "detected": int(found),
            } for bird, p, t, found in zip(saved["species"], score, threshold, flagged))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, default=Path("demo/sample.wav"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/augmented_cnn.pt"))
    parser.add_argument("--output", type=Path, default=Path("results/demo_predictions.csv"))
    args = parser.parse_args()
    torch.set_num_threads(3)
    if not args.checkpoint.is_file():
        parser.error(f"Missing {args.checkpoint}. See the trained models section in README.md.")
    if not args.audio.is_file():
        parser.error(f"Audio file not found: {args.audio}")
    rows = predict_audio(args.audio, args.checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} scores to {args.output}")


if __name__ == "__main__":
    main()
