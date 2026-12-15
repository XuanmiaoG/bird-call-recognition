"""Save one labeled example from a held-out site before viewing predictions."""
import io
import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import soundfile as sf


def main():
    meta = pd.read_csv("features/clips.csv")
    info = json.loads(Path("features/dataset.json").read_text())
    birds = {s["code"]: s["name"] for s in info["species"]}
    test = meta[meta["split"].eq("test")].copy()
    # Use a fixed excerpt with one annotated call and audible background noise.
    file = "Site_443_Rep_A.wav"
    selected = test[test["file"].eq(file) & test["start"].between(0, 4)]
    assert len(selected) == 3
    with ZipFile("data/annotated_recordings.zip") as z:
        name = next(n for n in z.namelist() if Path(n).name == file)
        audio, sample_rate = sf.read(io.BytesIO(z.read(name)), dtype="int16", always_2d=True)
    start = int(selected["start"].iloc[0])
    end = int(selected["start"].iloc[-1]) + 2
    sf.write("demo/sample.wav", audio[start * sample_rate:end * sample_rate], sample_rate)
    lines = ["# Sample audio", "", f"Source: `{file}`, seconds {start}–{end}.",
             "Weldy et al. [Dawn Chorus](https://doi.org/10.5281/zenodo.10895837), CC BY 4.0.",
             "We cropped the source recording to the time span above.", "",
             "| Demo window | Annotated target species |", "|---|---|"]
    for _, row in selected.iterrows():
        names = ", ".join(name for code, name in birds.items() if row[code]) or "None"
        t = int(row["start"]) - start
        lines.append(f"| {t}–{t + 2}s | {names} |")
    Path("demo/SAMPLE.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
