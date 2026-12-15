# Seattle field recording check (original A6000 experiment)

We evaluated the two frozen Dawn Chorus checkpoints on 36 individually labeled
iNaturalist recordings (about 8 minutes). We kept the thresholds picked on the
original validation split. These additional clips were not used for training
or threshold selection.

| Source group | Recordings | Original training | Noise training |
|---|---:|---:|---:|
| Seattle parks and greenspaces | 19 | 12 | 16 |
| Other Seattle locations | 9 | 4 | 4 |
| Nearby Kenmore sites | 2 | 1 | 1 |
| All recordings with a target species | 30 | 17 | 21 |

A recording counts as a hit when the posted focal species is flagged in at
least one two-second window. This is a recording-level detection check using
the posted species label. The field recordings do not have exhaustive labels
for each window, so we cannot measure window-level precision or macro F1
from these data. Duration, recorder, and background sound vary across clips.

In six more recordings, the posted focal species was outside our eight
targets. Both models flagged at least one target in all six. Additional
species may be audible in the background, so these flags need listening
or complete annotations before they can be categorized as false alarms.

- [Recording sources, dates, licenses, and credits](recordings.csv)
- [Recording-level predictions](recording_results.csv)
- [Two-second window scores](window_predictions.csv)
- [Summary and checkpoint hashes](summary.json)

To reproduce, retrieve the sound identified in each observation listed in
`recordings.csv`. Decode it as WAV without changing the sample rate or applying
a volume adjustment, and save it under its listed name in `data/field_audio/`.
Run `python -m demo.evaluate_field --out runs/field` from the repository root.
Compare the SHA-256 hashes in the output summary with the published summary before comparing scores.
