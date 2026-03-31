"""Cartesian prediction and position-only IK primitives in SI units."""
import torch


def extrapolate(position, previous_position, elapsed_s, horizon_s):
    if elapsed_s <= 0 or horizon_s < 0:
        raise ValueError("invalid tracking interval")
    return position + (position - previous_position) * (horizon_s / elapsed_s)
