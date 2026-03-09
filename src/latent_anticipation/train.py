"""Train on episode archives. Supply disjoint train/ and val/ directories."""
import argparse
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .config import Config, horizon
from .data import Windows
from .model import TemporalPredictor, latent_loss


def epoch(model, loader, device, weight, optimizer=None):
    model.train(optimizer is not None)
    total = 0.
    with torch.set_grad_enabled(optimizer is not None):
        for batch in loader:
            tokens, state, action, seconds, target = (x.to(device) for x in batch)
            prediction = model(tokens, state, action, seconds)
            loss = latent_loss(prediction, target, weight)
            if not loss.isfinite().item():
                raise ValueError("nonfinite loss; inspect cached inputs and optimizer settings")
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
            total += loss.item() * len(tokens)
    return total / len(loader.dataset)
