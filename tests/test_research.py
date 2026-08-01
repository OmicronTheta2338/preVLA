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

    def test_predictor(self):
        x = torch.randn(2, 4, 3, 8)
        net = TemporalPredictor(8, 6, 6, 12)
        state = torch.randn(2, 4, 6)
        target = torch.randn_like(x[:, -1], requires_grad=True)
        seconds = torch.tensor([0., .15])
        out = net(x, state, state, seconds)
        latent_loss(out, target).backward()
        self.assertIsNone(target.grad)
        self.assertGreater(net.readout.weight.grad.norm(), 0)
        with torch.no_grad():
            net.readout.bias.fill_(1.)
        updated = net(x, state, state, seconds)
        torch.testing.assert_close(updated[0], x[0, -1])
        torch.testing.assert_close(updated[1], x[1, -1] + .15)

    def test_training_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            episode(root / "train" / "e1.pt")
            episode(root / "val" / "e2.pt")
            cfg = replace(Config.load(CONFIG), hidden=4, epochs=1, history=2, batch_size=3)
            path = root / "best.pt"
            train(cfg, root, path, "cpu")
            saved = torch.load(path, weights_only=True)
            self.assertTrue(torch.isfinite(torch.tensor(saved["val_loss"])))
            TemporalPredictor(3, 1, 1, 4).load_state_dict(saved["model"])

    def test_buffer(self):
        buf = ActionBuffer()
        buf.publish(0, 0, range(6), 2)
        self.assertEqual(buf.pop(2), 2)
        buf.publish(3, 4, [10, 11], 3)
        buf.publish(1, 4, [99], 3)
        self.assertEqual([buf.pop(t) for t in (3, 4, 5, 6)], [3, 10, 11, None])

    def test_schedule(self):
        self.assertEqual(horizon(51, 50), 2)
        for anticipate, expected in ((True, 0), (False, 2)):
            rt = Scheduler(50, 51)
            gate = Event()

            def predict(snapshot, seconds):
                gate.wait(1)
                self.assertEqual(seconds, .1 if anticipate else 0.)
                return list(range(4))

            try:
                self.assertTrue(rt.submit(5, None, predict, anticipate=anticipate))
                self.assertFalse(rt.submit(6, None, predict, anticipate=anticipate))
                gate.set()
                rt.pending[-1].result(timeout=2)
                self.assertFalse(rt.poll(6))
                self.assertTrue(rt.poll(7))
                self.assertEqual(rt.buffer.pop(7), expected)
            finally:
                rt.close()

    def test_ik_tracking_metrics(self):
        q = torch.zeros(3)
        target = torch.ones(3)
        step = ik_step(q, torch.eye(3), target, -target, target, max_step=.03)
        torch.testing.assert_close(step, target * .03)
        torch.testing.assert_close(extrapolate(target, q, .1, .2), 3 * target)
        summary = summarize([Trial(True, False, 0, 0, 10), Trial(True, True, .01, 1, 5)])
        self.assertEqual(summary["success_rate"], .5)
        self.assertAlmostEqual(summary["underrun_fraction"], 1/15)
