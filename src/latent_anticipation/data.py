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
