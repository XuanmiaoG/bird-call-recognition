"""Shared audio processing for training and inference."""
from functools import lru_cache

import numpy as np
from scipy.signal import resample_poly
import torch
from torch.nn import functional as F

RATE = 32000
WINDOW = 2 * RATE
N_FFT = 1024
HOP = 500
SNRS = (20, 10, 0)


def resample_mono(signal, sr):
    gcd = np.gcd(sr, RATE)
    return resample_poly(signal.mean(axis=1), RATE // gcd, sr // gcd)


@lru_cache(maxsize=1)
def mel_filters():
    def hz_to_mel(x):
        return 2595 * np.log10(1 + x / 700)

    edges = 700 * (10 ** (np.linspace(hz_to_mel(100), hz_to_mel(14000), 66) / 2595) - 1)
    hz = np.fft.rfftfreq(N_FFT, 1 / RATE)[None]
    rising = (hz - edges[:-2, None]) / (edges[1:-1, None] - edges[:-2, None])
    falling = (edges[2:, None] - hz) / (edges[2:, None] - edges[1:-1, None])
    triangles = np.maximum(0, np.minimum(rising, falling))
    triangles /= triangles.sum(axis=1, keepdims=True)
    return torch.from_numpy(triangles.astype(np.float32))


@torch.no_grad()
def features(wave):
    spectrum = torch.stft(torch.from_numpy(wave), N_FFT, HOP, window=torch.hann_window(N_FFT),
                          return_complex=True)
    power = spectrum.abs().square() / N_FFT
    mel = (mel_filters() @ power).clamp_min(1e-9).log()
    return F.interpolate(mel[:, None], size=(64, 128), mode="bilinear", align_corners=False).numpy()


def pink_noise(rng, shape):
    noise = rng.standard_normal(shape, dtype=np.float32)
    hz = np.fft.rfftfreq(WINDOW, 1 / RATE)
    scale = np.sqrt(200 / np.maximum(hz, 50))
    scale[0] = 0
    noise = np.fft.irfft(np.fft.rfft(noise, axis=-1) * scale, n=WINDOW).astype(np.float32)
    return noise / np.maximum(np.sqrt(np.mean(noise ** 2, axis=1, keepdims=True)), 1e-8)
