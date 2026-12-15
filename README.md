# Bird call recognition

Yuan Gao and Ruohan Zhao · EEP 596 · University of Washington · Autumn 2026

A forest recorder can run for hours. This project flags two-second windows where a reviewer might hear one or more of eight bird species. We compared two small CNNs trained from scratch on Dawn Chorus recordings. One used the original field audio. The other also heard synthetic pink noise during training.

## Run the demo on CPU

Use Python 3.12 and Git. The sample audio and both trained models are included in the repository. No dataset download or GPU is needed for inference.

```bash
git clone https://github.com/XuanmiaoG/bird-call-recognition.git
cd bird-call-recognition
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, create the environment with `py -3.12 -m venv .venv` and activate it in PowerShell with `.venv\Scripts\Activate.ps1`. Run all module commands from the repository root.

Run the demo from the repository root.

```bash
python -m demo.demo
```

### Expected output

The default [six-second sample](demo/sample.wav) comes from a held-out forest site. The annotation identifies a Hermit Thrush in the middle window. The console shows model predictions. With the noise-trained model, no target species is detected in any of the three windows, so the annotated Hermit Thrush is missed.

For the Seward Park example below, the A6000 noise-trained model scored Pacific Wren at 0.973, 0.982 and 0.901 in consecutive windows. All three scores exceed its 0.70 cutoff.

Open `results/demo_predictions.csv` for the 24 decisions (3 windows × 8 birds). Each row contains the time interval, species code and name, sigmoid score, validation cutoff and a 0/1 detection flag. A clip may have multiple detections or none.

For the [Seward Park recording](demo/seward_park.wav) used in the presentation, or your own WAV, run the following and change the path as needed.

```bash
python -m demo.demo --audio demo/seward_park.wav --output results/park_predictions.csv
python -m unittest discover -s tests -v
```

### Trained models

| Checkpoint | Local path | Best epoch | Validation macro F1 |
|---|---|---:|---:|
| [Original CNN](https://github.com/XuanmiaoG/bird-call-recognition/raw/refs/heads/main/checkpoints/original_cnn.pt) | `checkpoints/original_cnn.pt` | 23 | 0.622 |
| [Noise-trained CNN](https://github.com/XuanmiaoG/bird-call-recognition/raw/refs/heads/main/checkpoints/augmented_cnn.pt) | `checkpoints/augmented_cnn.pt` | 12 | 0.662 |

To generate the files from scratch, use the training instructions below with `--checkpoints checkpoints`. Each checkpoint stores model weights, the species order, normalization statistics and eight cutoffs. To run the baseline, add `--checkpoint checkpoints/original_cnn.pt` to the demo command. The [field evaluation summary](results/seattle_field/summary.json) records the SHA-256 hashes of both original checkpoints.

We trained both models on an NVIDIA RTX A6000. See [full metrics and cutoffs](results/metrics.json).

## Forest evaluation

Both models saw the same 3,150 windows from 21 held-out sites in each condition. Macro F1 averages the eight species' F1 scores with equal weight. The original recordings already include outdoor background sounds. Lower signal-to-noise ratios (SNR) mean stronger added interference.

| Test audio | Original training | Noise training |
|---|---:|---:|
| Original | 0.577 | 0.661 |
| 20 dB | 0.535 | 0.648 |
| 10 dB | 0.488 | 0.629 |
| 0 dB | 0.360 | 0.522 |

### Seattle field check

The focal bird passed its cutoff in 17 of 30 public recordings with the baseline and 21 with noise training. A hit means at least one window crossed the cutoff for the named species. The labels do not cover every background call. See [recording sources, results and instructions](results/seattle_field/) for the 30 target recordings and six additional checks.

## Reproduce training and evaluation

The training pipeline uses `curl` to download and check the public dataset. Allow at least 4 GB of free space after installing dependencies for the 1.8 GB archive, feature cache and results. The commands below keep new outputs separate from the supplied weights. Choose `--device cuda` for an NVIDIA GPU with CUDA-enabled PyTorch, `--device mps` for Apple Silicon, or `--device cpu` for CPU training.

```bash
python -m src.download
python -m src.prepare
python -m src.main --device cuda --checkpoints runs/new/checkpoints --results runs/new/results
python -m src.figures --results runs/new/results
python -m demo.demo --checkpoint runs/new/checkpoints/augmented_cnn.pt --output runs/new/results/demo.csv
```

Training saves both checkpoints, epoch histories, held-out predictions and `metrics.json`. The figure script plots the noise comparison, species scores at 10 dB and validation curves. Numerical differences across devices can change which epoch and cutoffs win.

### Data and features

- We used 141 fully annotated five-minute recordings from Washington, Oregon and California. Grouping calls by eBird code gives 21,150 non-overlapping windows. We retained the eight named bird species with the most positive windows among those present at 12 or more sites. Empty and multi-species windows stay in the dataset.
- We chose a site-disjoint split from 4,000 candidates using positive counts to balance species coverage. Training has 99 sites (14,850 clips), validation 21 (3,150) and testing 21 (3,150). Seed 596 fixes the split. Holding out whole sites reduces overlap in background sound.
- We resample to 32 kHz mono, subtract the window mean and compute a short-time Fourier transform with a 1,024-sample Hann window and 500-sample hop. We project power onto 64 Mel bands from 100 Hz to 14 kHz, take the natural log and resize to 64 × 128. Both runs use the mean and standard deviation of the original training features.
- We cache the original and three noisy versions of each window. We shape white noise in the frequency domain to approximate pink noise above 50 Hz, then scale it to unit RMS (seed 921). We add the noise to the waveform at the original clip RMS times `10 ** (-SNR / 20)`. In the augmented run each training example has a 65% chance of using a noisy copy, choosing 20, 10 or 0 dB equally. Each epoch still uses 14,850 examples.

### Model and optimization

| Setting | Choice |
|---|---|
| CNN | Four 3 × 3 convolution blocks with 24, 48, 96 and 128 channels. Each uses batch normalization, ReLU and 2 × 2 max pooling. |
| Classification | Concatenate global means and maxima, apply 25% dropout and map 256 features to 8 logits. Independent sigmoid scores allow overlapping calls. |
| Loss | Binary cross-entropy with logits. Each bird's positive weight is the square root of its negative-to-positive training count ratio. |
| Optimizer | AdamW, initial learning rate 0.001, weight decay 0.0001, cosine decay over 24 epochs, batch size 32, training seed 596. |
| Selection | Each epoch we maximize per-species F1 on original validation audio over cutoffs 0.05 to 0.95 in 0.05 steps. Ties favor the cutoff nearest 0.5. We keep the epoch with the highest validation macro F1. |
| Uncertainty | We resample whole test sites in pairs across models 2,000 times (seed 2026). The 95% intervals describe variation across sites for these fitted models. |

See [configuration](src/config.py), [model](src/model.py), [audio transforms](src/utils.py) and [training entry point](src/main.py).

## Acknowledgments

- Weldy et al. (2024), [Dawn Chorus data](https://doi.org/10.5281/zenodo.10895837) and [paper](https://doi.org/10.3897/BDJ.12.e118315). We cropped the forest sample under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- rachelbuckthorn, [Seward Park Pacific Wren](https://www.inaturalist.org/observations/204435993), CC0. See [sample edits](demo/SAMPLE.md) and [individual field recording credits](results/seattle_field/recordings.csv).
- We used PyTorch for training and inference, NumPy, SciPy and SoundFile for audio processing, pandas for metadata and Matplotlib for plots.
