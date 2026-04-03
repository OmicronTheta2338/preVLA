"""Cartesian prediction and position-only IK primitives in SI units."""
import torch


def extrapolate(position, previous_position, elapsed_s, horizon_s):
    if elapsed_s <= 0 or horizon_s < 0:
        raise ValueError("invalid tracking interval")
    return position + (position - previous_position) * (horizon_s / elapsed_s)


def ik_step(q, jacobian, error, lower, upper, damping=0.02, max_step=0.05):
    """Damped least-squares position update for the arm joints (gripper excluded)."""
    if jacobian.shape != (3, q.numel()) or damping <= 0 or max_step <= 0:
        raise ValueError("invalid site Jacobian or IK settings")
    identity = torch.eye(3, dtype=q.dtype, device=q.device)
    step = jacobian.T @ torch.linalg.solve(jacobian @ jacobian.T + damping**2 * identity, error)
    return torch.clamp(q + step.clamp(-max_step, max_step), lower, upper)
