import torch
from torch import nn
from torch.nn import functional as F


class TemporalPredictor(nn.Module):
    """Shared per-token GRU with global scene context and a residual decoder."""

    def __init__(self, width, state_dim, action_dim, hidden):
        super().__init__()
        self.project = nn.Linear(width, hidden)
        self.gru = nn.GRU(2 * hidden + state_dim + action_dim + 1, hidden, batch_first=True)
        self.readout = nn.Linear(hidden, width)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, tokens, state, previous_action, seconds):
        b, t, n, d = tokens.shape
        if seconds.shape != (b,) or (seconds < 0).any() or not seconds.isfinite().all():
            raise ValueError("seconds must contain one finite nonnegative horizon per sample")
        local = self.project(tokens)
        context = torch.cat((local.mean(2), state, previous_action,
                             seconds[:, None, None].expand(b, t, 1)), dim=-1)
        sequence = torch.cat((local, context.unsqueeze(2).expand(-1, -1, n, -1)), -1)
        _, last = self.gru(sequence.transpose(1, 2).reshape(b * n, t, -1))
        velocity = self.readout(last[0]).reshape(b, n, d)
        return tokens[:, -1] + seconds[:, None, None] * velocity


def latent_loss(prediction, target, cosine_weight=0.1):
    if prediction.shape != target.shape or prediction.ndim != 3:
        raise ValueError("expected matching [batch, tokens, width] tensors")
    target = target.detach().float()
    prediction = prediction.float()
    return (F.mse_loss(prediction, target)
            + cosine_weight * (1 - F.cosine_similarity(prediction, target, dim=-1)).mean())
