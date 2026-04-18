import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from threading import Event

import torch

from latent_anticipation.config import Config, horizon
from latent_anticipation.data import Windows, save_episode
from latent_anticipation.evaluation import Trial, summarize
from latent_anticipation.model import TemporalPredictor, latent_loss
from latent_anticipation.robotics import extrapolate, ik_step
from latent_anticipation.runtime import ActionBuffer, Scheduler
from latent_anticipation.train import train

CONFIG = Path(__file__).resolve().parents[1] / "configs/workstation.toml"


def episode(path, offset=0):
    x = torch.arange(8.).view(8, 1) + offset
    save_episode(path, tokens=x[:, :, None].expand(-1, 2, 3).contiguous(),
                 state=x, action=x + 100, time_ms=torch.arange(8) * 50,
                 provenance="test/ordered-cameras/encoder/normalization-v1")


class ResearchTests(unittest.TestCase):
    def test_windows(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            episode(root / "a.pt")
            episode(root / "b.pt", 1000)
            ds = Windows(root.glob("*.pt"), 3, [2], 50)
            self.assertEqual(len(ds), 6)
            for i in (0, 2, 3, 5):
                x, s, a, seconds, y = ds[i]
                torch.testing.assert_close(a[:, 0], s[:, 0] + 99)
                self.assertEqual(y[0, 0], x[-1, 0, 0] + 2)
                self.assertAlmostEqual(seconds.item(), .1)
            with self.assertRaises(ValueError):
                Windows(root.glob("*.pt"), 2, [1], 49)
