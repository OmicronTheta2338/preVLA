import unittest
from types import SimpleNamespace

import torch
from torch import nn

from latent_anticipation.model import TemporalPredictor
from latent_anticipation.policy import AnticipatoryPolicy
from latent_anticipation.smolvla import extract_tokens


class FixturePolicy(nn.Module):
    """Shape fixture for testing our adapter; contains no LeRobot components."""
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(image_features={"front": None, "wrist": None})
        encoder = SimpleNamespace(embed_image=lambda img: img.flatten(2).transpose(1, 2))
        self.model = SimpleNamespace(vlm_with_expert=encoder)

    def prepare_images(self, batch):
        images = [batch[k] for k in self.config.image_features]
        return images, [torch.ones(len(x), dtype=torch.bool) for x in images]


class BoundaryTests(unittest.TestCase):
    def test_camera_order_and_inference(self):
        batch = {"wrist": torch.ones(1, 3, 2, 2), "front": torch.zeros(1, 3, 2, 2)}
        policy = FixturePolicy()
        with self.assertRaises(ValueError):
            extract_tokens(policy, batch, ("wrist", "front"))
        z, lengths = extract_tokens(policy, batch, ("front", "wrist"))
        self.assertEqual(lengths, (4, 4))
        self.assertEqual(z.shape, (1, 8, 3))
        self.assertEqual(z[:, :4].sum(), 0)
        self.assertEqual(z[:, 4:].sum(), 12)

    def test_zero_horizon_decode(self):
        predictor = TemporalPredictor(8, 6, 6, 4)
        tokens = torch.randn(1, 4, 5, 8)
        state = torch.randn(1, 4, 6)
        batch = {"instruction": "intercept the red ball"}
        chunk = torch.randn(1, 50, 6)

        def decode(visual, observed):
            torch.testing.assert_close(visual, tokens[:, -1])
            self.assertIs(observed, batch)
            self.assertFalse(torch.is_grad_enabled())
            return chunk

        policy = AnticipatoryPolicy(predictor, decode)
        torch.testing.assert_close(policy((tokens, state, state, batch), 0.), chunk[0])
