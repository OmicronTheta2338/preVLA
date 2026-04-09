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
