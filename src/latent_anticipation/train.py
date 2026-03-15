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


def train(cfg, root, output, device):
    torch.manual_seed(cfg.seed)
    steps = [horizon(ms, cfg.period_ms) for ms in cfg.latencies_ms]
    paths = [list((root / s).glob("*.pt")) for s in ("train", "val")]
    if {p.stem for p in paths[0]} & {p.stem for p in paths[1]}:
        raise ValueError("episode identifiers overlap between splits")
    training, validation = (Windows(p, cfg.history, steps, cfg.period_ms) for p in paths)
    if training.signature != validation.signature:
        raise ValueError("train and validation cache schemas differ")
    _, (_, d), (s,), (a,) = training.signature
    model = TemporalPredictor(d, s, a, cfg.hidden).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    loaders = [DataLoader(ds, batch_size=cfg.batch_size, shuffle=shuffle)
               for ds, shuffle in ((training, True), (validation, False))]
    best = float("inf")
    output.parent.mkdir(parents=True, exist_ok=True)
    for i in range(cfg.epochs):
        fit = epoch(model, loaders[0], device, cfg.cosine_weight, optimizer)
        score = epoch(model, loaders[1], device, cfg.cosine_weight)
        print(f"epoch={i+1} train={fit:.6g} val={score:.6g}")
        if score < best:
            tmp = output.with_suffix(".partial")
            torch.save(dict(model=model.state_dict(), config=asdict(cfg),
                            signature=training.signature, epoch=i+1, val_loss=score), tmp)
            tmp.replace(output)
            best = score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    train(Config.load(args.config), args.cache, args.checkpoint, args.device)


if __name__ == "__main__":
    main()
