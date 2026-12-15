"""Small CPU checks for the demo, audio transforms and evaluation code."""
import unittest
from pathlib import Path
import numpy as np
import torch

from demo.demo import predict_audio
from src.main import calibrate, evaluate_counts, score_counts
from src.model import BirdCNN
from src.utils import WINDOW, features, pink_noise


class BirdTests(unittest.TestCase):
    def test_audio_and_model(self):
        audio = pink_noise(np.random.default_rng(921), (2, WINDOW))
        np.testing.assert_allclose((audio**2).mean(1), 1.0, atol=1e-5)
        x = features(audio)
        self.assertEqual(x.shape, (2, 1, 64, 128))
        self.assertTrue(np.isfinite(x).all())
        model = BirdCNN(8).eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 165296)
        self.assertEqual(model(torch.from_numpy(x)).shape, (2, 8))

    def test_two_birds(self):
        labels = np.array([[1, 1], [0, 1], [0, 0]], dtype=bool)
        scores = np.array([[.9, .4], [.1, .3], [.2, .1]])
        cutoffs = calibrate(labels, scores)
        np.testing.assert_allclose(cutoffs, [.5, .3])
        counts = evaluate_counts(labels, scores >= cutoffs)
        np.testing.assert_allclose(score_counts(counts)[2], [1., 1.])

    @unittest.skipUnless(Path("checkpoints/augmented_cnn.pt").is_file(), "Requires trained weights")
    def test_pretrained_demo(self):
        rows = predict_audio(Path("demo/sample.wav"), Path("checkpoints/augmented_cnn.pt"),
                             verbose=False)
        self.assertEqual(len(rows), 24)
        self.assertEqual(len({(r["start_s"], r["species_code"]) for r in rows}), 24)
        for row in rows:
            self.assertTrue(0 <= row["score"] <= 1)
            self.assertEqual(row["detected"], row["score"] >= row["threshold"])
