import math
import tomllib
from dataclasses import dataclass
from pathlib import Path


def horizon(latency_ms: float, period_ms: int) -> int:
    """First control tick at or after the expected actuation time."""
    if not math.isfinite(latency_ms) or latency_ms < 0 or period_ms <= 0:
        raise ValueError("expected finite nonnegative delay and positive control period")
    return math.ceil(latency_ms / period_ms)
