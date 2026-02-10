import math
import tomllib
from dataclasses import dataclass
from pathlib import Path


def horizon(latency_ms: float, period_ms: int) -> int:
    """First control tick at or after the expected actuation time."""
    if not math.isfinite(latency_ms) or latency_ms < 0 or period_ms <= 0:
        raise ValueError("expected finite nonnegative delay and positive control period")
    return math.ceil(latency_ms / period_ms)


@dataclass(frozen=True)
class Config:
    history: int
    period_ms: int
    latencies_ms: list[int]
    hidden: int
    batch_size: int
    epochs: int
    learning_rate: float
    cosine_weight: float
    seed: int

    @classmethod
    def load(cls, path):
        cfg = cls(**tomllib.loads(Path(path).read_text()))
        if any(type(n) is not int or n < 1 for n in (
            cfg.history, cfg.period_ms, cfg.hidden, cfg.batch_size, cfg.epochs
        )):
            raise ValueError("counts and period_ms must be positive integers")
        if not cfg.latencies_ms or not math.isfinite(cfg.learning_rate) or cfg.learning_rate <= 0:
            raise ValueError("expected delays and positive finite learning rate")
        if not math.isfinite(cfg.cosine_weight) or cfg.cosine_weight < 0:
            raise ValueError("invalid cosine weight")
        for latency in cfg.latencies_ms:
            horizon(latency, cfg.period_ms)
        return cfg
