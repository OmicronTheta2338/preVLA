"""One memory-mapped torch archive per uninterrupted fixed-rate episode."""
from bisect import bisect_right
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch.utils.data import Dataset


def save_episode(path, *, tokens, state, action, time_ms, provenance):
    """action[i] is the command applied after observing frame i."""
    episode = dict(tokens=tokens, state=state, action=action, time_ms=time_ms, provenance=provenance)
    validate(episode)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = Path(tmp.name)
    try:
        torch.save(episode, name)
        name.replace(path)
    finally:
        name.unlink(missing_ok=True)


def validate(ep):
    ts = ep["time_ms"]
    if ts.ndim != 1 or ts.dtype != torch.int64 or len(ts) < 2:
        raise ValueError("expected at least two integer millisecond timestamps")
    dt = ts.diff()
    if dt[0] <= 0 or not (dt == dt[0]).all():
        raise ValueError("split or resample episodes at timestamp gaps")
    for key, rank in (("tokens", 3), ("state", 2), ("action", 2)):
        x = ep[key]
        if x.ndim != rank or len(x) != len(ts) or not x.is_floating_point() or min(x.shape) < 1:
            raise ValueError(f"invalid {key} shape or dtype")
    if not isinstance(ep["provenance"], str) or not ep["provenance"].strip():
        raise ValueError("cache provenance required")
    return int(dt[0])


class Windows(Dataset):
    def __init__(self, files, history, horizons, period_ms):
        self.history = history
        self.blocks = []
        self.ends = []
        self.signature = None
        if history < 1 or not horizons or min(horizons) < 0:
            raise ValueError("invalid history or horizons")
        for path in sorted(files):
            ep = torch.load(path, mmap=True, weights_only=True, map_location="cpu")
            if validate(ep) != period_ms:
                raise ValueError(f"control period mismatch in {path}")
            signature = (ep["provenance"], *(ep[k].shape[1:] for k in ("tokens", "state", "action")))
            if self.signature and signature != self.signature:
                raise ValueError("incompatible episode schemas or encoder provenance")
            self.signature = signature
            for k in sorted(set(horizons)):
                # First window starts at frame 1 so every frame has a prior command.
                count = len(ep["time_ms"]) - history - k
                if count > 0:
                    self.blocks.append((ep, k, period_ms))
                    self.ends.append(count + (self.ends[-1] if self.ends else 0))
        if not self.ends:
            raise ValueError("no complete windows")

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, i):
        if not 0 <= i < len(self):
            raise IndexError(i)
        block = bisect_right(self.ends, i)
        ep, k, period = self.blocks[block]
        start = 1 + i - (self.ends[block - 1] if block else 0)
        stop = start + self.history
        return (ep["tokens"][start:stop].float(), ep["state"][start:stop].float(),
                ep["action"][start-1:stop-1].float(), torch.tensor(k * period / 1000.),
                ep["tokens"][stop-1+k].float())
