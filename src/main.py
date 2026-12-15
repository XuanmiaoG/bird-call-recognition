"""Train and evaluate the original-audio and noise-augmented BirdCall CNNs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from . import config
from .model import BirdCNN
from .utils import SNRS


class ClipSet(Dataset):
    def __init__(self, arrays, indices, labels, condition, stats, seed):
        self.arrays = arrays
        self.indices = indices
        self.labels = labels
        self.condition = condition
        self.mean, self.std = map(np.float32, stats)
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, j):
        i = self.indices[j]
        key = self.condition
        if key == "augmented":
            key = "original"
            if self.rng.random() < config.NOISE_FRACTION:
                key = str(self.rng.choice(SNRS))
        x = self.arrays[key][i].astype(np.float32)
        return (x - self.mean) / self.std, self.labels[i]


def evaluate_counts(y, predicted):
    return np.stack([(y & predicted).sum(0), (~y & predicted).sum(0),
                     (y & ~predicted).sum(0)])


def ratios(numerator, denominator):
    return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float),
                     where=denominator != 0)


def score_counts(counts):
    tp, fp, fn = counts
    return ratios(tp, tp + fp), ratios(tp, tp + fn), ratios(2 * tp, 2 * tp + fp + fn)


def calibrate(y, probs):
    thresholds = np.array(config.THRESHOLDS)
    scores = np.stack([score_counts(evaluate_counts(y, probs >= t))[2] for t in thresholds])
    # Break equal-F1 ties in favor of a threshold closer to 0.5.
    order = np.argsort(np.abs(thresholds - 0.5), kind="stable")
    return thresholds[order[scores[order].argmax(axis=0)]]


@torch.inference_mode()
def predict(model, loader, device, loss):
    model.eval()
    probabilities, labels = [], []
    total = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total += loss(logits, y).item() * len(y)
        labels.append(y.cpu().numpy().astype(bool))
        probabilities.append(logits.sigmoid().cpu().numpy())
    return np.concatenate(labels), np.concatenate(probabilities), total / len(loader.dataset)


def fit(mode, make_loader, info, loss, args, device):
    torch.manual_seed(args.seed)
    model = BirdCNN(len(info["species"])).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE,
                            weight_decay=config.WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    train = make_loader("train", mode, shuffle=True)
    val = make_loader("validation", "original")
    history, best_f1 = [], -1.0
    checkpoint = args.checkpoints / f"{mode}_cnn.pt"
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for x, y in train:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            value = loss(model(x), y)
            value.backward()
            opt.step()
            running += value.item() * len(y)
        train_loss = running / len(train.dataset)
        y, probs, val_loss = predict(model, val, device, loss)
        thresholds = calibrate(y, probs)
        val_f1 = score_counts(evaluate_counts(y, probs >= thresholds))[2].mean()
        if val_f1 > best_f1:
            best_f1 = val_f1
            state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
            torch.save({"weights": state, "species": info["species"], "mean": info["mean"],
                        "std": info["std"], "thresholds": thresholds.tolist(),
                        "epoch": epoch, "validation_macro_f1": float(val_f1)}, checkpoint)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "val_macro_f1": float(val_f1), "lr": opt.param_groups[0]["lr"]})
        schedule.step()
        print(f"{mode} {epoch:02}/{args.epochs}: train BCE {train_loss:.4f}, "
              f"val BCE {val_loss:.4f}, val macro F1 {val_f1:.4f}", flush=True)
        (args.results / f"{mode}_history.json").write_text(json.dumps(history, indent=2))
    saved = torch.load(checkpoint, weights_only=True, map_location=device)
    model.load_state_dict(saved["weights"])
    return model, np.array(saved["thresholds"]), saved


def summarize(y, probs, threshold, species):
    pred = probs >= threshold
    counts = evaluate_counts(y, pred)
    precision, recall, f1 = score_counts(counts)
    summary = {"macro_precision": float(precision.mean()), "macro_recall": float(recall.mean()),
               "macro_f1": float(f1.mean()), "per_species": []}
    for i, bird in enumerate(species):
        tp, fp, fn = map(int, counts[:, i])
        summary["per_species"].append({**bird, "precision": float(precision[i]),
            "recall": float(recall[i]), "f1": float(f1[i]), "tp": tp, "fp": fp, "fn": fn,
            "support": tp + fn, "threshold": float(threshold[i])})
    return summary, pred


def paired_interval(y, base, aug, sites):
    per_site = np.unique(sites)
    indices = [sites == site for site in per_site]
    counts = [np.stack([evaluate_counts(y[i], pred[i]) for i in indices]) for pred in (base, aug)]
    selected = np.random.default_rng(2026).integers(0, len(per_site), (2000, len(per_site)))
    f1 = []
    for model_counts in counts:
        tp, fp, fn = model_counts[selected].sum(axis=1).transpose((1, 0, 2))
        f1.append(ratios(2 * tp, 2 * tp + fp + fn).mean(axis=1))
    return np.quantile(f1[1] - f1[0], [0.025, 0.975]).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=Path("features"))
    parser.add_argument("--checkpoints", type=Path, default=Path("runs/new/checkpoints"))
    parser.add_argument("--results", type=Path, default=Path("runs/new/results"))
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(3)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.deterministic = True
    print(f"Training on {torch.cuda.get_device_name(device) if device.type == 'cuda' else device}",
          flush=True)
    args.results.mkdir(parents=True, exist_ok=True)
    args.checkpoints.mkdir(parents=True, exist_ok=True)
    assert (args.features / "ready").exists(), "Run python -m src.prepare first."
    meta = pd.read_csv(args.features / "clips.csv")
    info = json.loads((args.features / "dataset.json").read_text())
    codes = [s["code"] for s in info["species"]]
    labels = meta[codes].to_numpy(dtype=np.float32)
    arrays = {k: np.load(args.features / f"{k}.npy", mmap_mode="r")
              for k in ("original", *map(str, SNRS))}
    indices = {k: np.flatnonzero(meta["split"].eq(k)) for k in ("train", "validation", "test")}
    assert meta.groupby("site")["split"].nunique().max() == 1
    n = 0
    total = total_square = 0.0
    for batch in np.array_split(indices["train"], 128):
        x = arrays["original"][batch].astype(np.float32)
        n += x.size
        total += x.sum(dtype=np.float64)
        total_square += np.square(x).sum(dtype=np.float64)
    mean = total / n
    std = np.sqrt(total_square / n - mean ** 2)
    info.update(mean=float(mean), std=float(std))
    sites = meta["site"].to_numpy()[indices["test"]]

    def make_loader(part, condition, shuffle=False):
        dataset = ClipSet(arrays, indices[part], labels, condition, (mean, std), args.seed)
        return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle, num_workers=0,
                          generator=torch.Generator().manual_seed(args.seed))

    y_train = labels[indices["train"]]
    weights = np.sqrt((len(y_train) - y_train.sum(0)) / y_train.sum(0))
    loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weights, device=device, dtype=torch.float32))
    all_results = {"dataset": info, "device": str(device), "epochs": args.epochs,
                   "batch_size": args.batch_size, "seed": args.seed}
    models = {}
    for mode in ("original", "augmented"):
        model, thresholds, saved = fit(mode, make_loader, info, loss, args, device)
        models[mode] = (model.cpu(), thresholds)
        all_results[mode] = {"epochs": saved["epoch"], "val_macro_f1": saved["validation_macro_f1"],
                             "parameters": sum(p.numel() for p in model.parameters()), "test": {}}

    # Open the held-out test sites after both models and thresholds are fixed.
    output = meta.iloc[indices["test"]].copy()
    all_results["comparison"] = {}
    for condition in ("original", *map(str, SNRS)):
        predictions = {}
        for mode, (model, thresholds) in models.items():
            model.to(device)
            y, probabilities, _ = predict(model, make_loader("test", condition), device, loss)
            summary, predictions[mode] = summarize(y, probabilities, thresholds, info["species"])
            all_results[mode]["test"][condition] = summary
            for j, code in enumerate(codes):
                output[f"{mode}_{condition}_{code}"] = probabilities[:, j]
            model.cpu()
        original, augmented = (all_results[m]["test"][condition]["macro_f1"]
                               for m in ("original", "augmented"))
        all_results["comparison"][condition] = {
            "delta_macro_f1": augmented - original,
            "site_bootstrap_95ci": paired_interval(y, predictions["original"], predictions["augmented"], sites),
        }
        print(f"Test {condition}: original {original:.4f}, augmented {augmented:.4f}", flush=True)
    output.to_csv(args.results / "test_predictions.csv", index=False)
    (args.results / "metrics.json").write_text(json.dumps(all_results, indent=2))


if __name__ == "__main__":
    main()
