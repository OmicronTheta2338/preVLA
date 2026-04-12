from dataclasses import dataclass
from statistics import mean
import math


@dataclass(frozen=True)
class Trial:
    target_contact: bool
    distractor_contact: bool
    closest_distance_m: float
    missed_ticks: int
    total_ticks: int


def summarize(trials):
    rows = list(trials)
    if not rows or any(not 0 <= r.missed_ticks <= r.total_ticks or r.total_ticks < 1
                       or not math.isfinite(r.closest_distance_m) or r.closest_distance_m < 0
                       for r in rows):
        raise ValueError("expected complete trial measurements")
    return dict(trials=len(rows),
                success_rate=mean(r.target_contact and not r.distractor_contact for r in rows),
                distractor_rate=mean(r.distractor_contact for r in rows),
                mean_closest_distance_m=mean(r.closest_distance_m for r in rows),
                underrun_fraction=sum(r.missed_ticks for r in rows) / sum(r.total_ticks for r in rows))
