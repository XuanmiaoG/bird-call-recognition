"""Build a site split and convert Dawn Chorus recordings into 2-second features."""
import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from .utils import RATE, WINDOW, SNRS, features, pink_noise, resample_mono

def load_metadata(data, seed, n_species):
    files = pd.read_csv(data / "acoustic_files.tsv", sep="\t")
    files = files[files["annotated"].eq("complete")].sort_values("file").reset_index(drop=True)
    ann = pd.read_csv(data / "acoustic_annotations.tsv", sep="\t")
    meta = pd.read_csv(data / "annotation_metadata.tsv", sep="\t")
    source = ann[ann["file"].isin(files["file"])].copy()
    groups = source.groupby(["file", "start"])["eBird_2021"].agg(set).to_dict()
    assert len(files) == 141 and files["file"].is_unique
    assert len(groups) == len(files) * 150 and source["end"].sub(source["start"]).eq(2).all()
    clips = [(row.file, row.site, t, groups[row.file, t])
             for row in files.itertuples() for t in range(0, 300, 2)]
    taxa = meta.dropna(subset=["scientific_name", "common_name", "eBird_2021"])
    # Keep named species. Exclude non-birds and aggregate labels (e.g., Warbler spp.).
    named = taxa["scientific_name"].str.fullmatch(r"[A-Z][a-z]+ [a-z]+")
    nonbirds = taxa["scientific_name"].str.match(
        r"^(Rana|Lithobates|Glaucomys|Tamias|Neotamias|Sciurus|Tamiasciurus|Pseudacris) "
    )
    taxa = taxa[named & ~nonbirds]
    names = dict(zip(taxa.eBird_2021, taxa.common_name))
    sites = sorted(files["site"].unique())
    all_codes = sorted(names)
    all_labels = np.array([[code in labels for code in all_codes] for _, _, _, labels in clips])
    site_counts = np.stack([all_labels[[site == s for _, site, _, _ in clips]].sum(axis=0)
                            for s in sites])
    eligible = np.flatnonzero((site_counts > 0).sum(axis=0) >= 12)
    keep = sorted(eligible, key=lambda j: (-int(site_counts[:, j].sum()), all_codes[j]))[:n_species]
    assert len(keep) == n_species
    codes = [all_codes[j] for j in keep]
    positives = site_counts[:, keep]
    labels = all_labels[:, keep].astype(np.uint8)

    # Use label counts to balance the site split before fitting any model.
    rng = np.random.default_rng(seed)
    n_each = [round(len(sites) * 0.70), round(len(sites) * 0.15)]
    n_each.append(len(sites) - sum(n_each))
    targets = np.array(n_each)[:, None] / len(sites)
    totals = positives.sum(axis=0)
    best_score, best = float("inf"), None
    for _ in range(4000):
        candidate = np.split(rng.permutation(len(sites)), np.cumsum(n_each)[:-1])
        counts = np.stack([positives[s].sum(axis=0) for s in candidate])
        score = ((counts / totals - targets) ** 2 / targets).mean()
        if np.all(counts >= 12) and score < best_score:
            best_score, best = score, candidate
    if best is None:
        raise RuntimeError("Could not find a site split with enough positives per class")
    partitions = ("train", "validation", "test")
    site_split = {sites[i]: name for name, idx in zip(partitions, best) for i in idx}
    split = np.array([site_split[site] for _, site, _, _ in clips])
    info = {
        "source": "https://doi.org/10.5281/zenodo.10895837",
        "split_seed": seed,
        "recordings": len(files),
        "raw_annotation_rows": len(source),
        "raw_ebird_codes": int(source.eBird_2021.nunique()),
        "unidentified_windows": int(source[source["label"].isin(["unk", "unknown"])][["file", "start"]].drop_duplicates().shape[0]),
        "species": [{"code": code, "name": names[code]} for code in codes],
        "partitions": {
            part: {
                "sites": len({site for _, site, _, _ in clips if site_split[site] == part}),
                "clips": int((split == part).sum()),
                "positive_counts": labels[split == part].sum(axis=0).tolist(),
                "multiple_target_species": int((labels[split == part].sum(axis=1) > 1).sum()),
                "no_target_species": int((labels[split == part].sum(axis=1) == 0).sum()),
            }
            for part in partitions
        },
        "top_eligible": [
            {"code": all_codes[j], "name": names[all_codes[j]], "clips": int(site_counts[:, j].sum()),
             "sites": int((site_counts[:, j] > 0).sum())}
            for j in sorted(eligible, key=lambda j: -int(site_counts[:, j].sum()))[:15]
        ],
    }
    return files, clips, labels, split, info


def prepare_features(data, out, files, clips, labels, split, info):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "clips.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "site", "start", "split", *[s["code"] for s in info["species"]]])
        writer.writerows((file, site, start, part, *y)
                         for (file, site, start, _), part, y in zip(clips, split, labels))
    (out / "dataset.json").write_text(json.dumps(info, indent=2))
    archive = data / "annotated_recordings.zip"
    paths = {condition: out / f"{condition}.npy" for condition in ("original", *map(str, SNRS))}
    arrays = {k: np.lib.format.open_memmap(str(p) + ".part", mode="w+", dtype=np.float16,
                                          shape=(len(clips), 1, 64, 128))
              for k, p in paths.items()}
    rng = np.random.default_rng(921)
    formats = set()
    with ZipFile(archive) as z:
        audio = {Path(name).name: name for name in z.namelist() if name.lower().endswith(".wav")
                 and not Path(name).name.startswith("._")}
        assert set(files["file"]) == set(audio)
        for i, file in enumerate(files["file"]):
            signal, sr = sf.read(io.BytesIO(z.read(audio[file])), dtype="float32", always_2d=True)
            formats.add((sr, signal.shape[1], len(signal)))
            assert len(signal) == 300 * sr and np.isfinite(signal).all(), file
            signal = resample_mono(signal, sr)
            chunks = signal.reshape(150, WINDOW)
            offset = i * 150
            for start in range(0, len(chunks), 30):
                batch = chunks[start:start + 30].copy()
                batch -= batch.mean(axis=1, keepdims=True)
                target = slice(offset + start, offset + start + len(batch))
                arrays["original"][target] = features(batch)
                noise = pink_noise(rng, batch.shape)
                power = np.maximum(np.sqrt(np.mean(batch ** 2, axis=-1, keepdims=True)), 1e-7)
                for snr in SNRS:
                    arrays[str(snr)][target] = features(batch + noise * power * 10 ** (-snr / 20))
            if i % 10 == 0 or i + 1 == len(files):
                print(f"Converted {i + 1}/{len(files)} recordings", flush=True)
    for key, array in arrays.items():
        array.flush()
        Path(str(paths[key]) + ".part").replace(paths[key])
    info["source_audio_formats"] = [{"sample_rate": sr, "channels": ch, "samples": samples}
                                   for sr, ch, samples in sorted(formats)]
    (out / "dataset.json").write_text(json.dumps(info, indent=2))
    (out / "ready").touch()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("features"))
    parser.add_argument("--seed", type=int, default=596)
    parser.add_argument("--species", type=int, default=8, choices=range(6, 11))
    parser.add_argument("--inspect-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    result = load_metadata(args.data, args.seed, args.species)
    print(json.dumps(result[-1], indent=2))
    if not args.inspect_only:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "ready").unlink(missing_ok=True)
        prepare_features(args.data, args.out, *result)


if __name__ == "__main__":
    main()
