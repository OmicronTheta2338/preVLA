"""Composition boundary. The checkpoint-specific prefix decoder is supplied by the caller."""
from typing import Protocol
import torch


class PrefixDecoder(Protocol):
    def __call__(self, visual_tokens: torch.Tensor, batch: dict) -> torch.Tensor:
        """Consume unscaled connector tokens and return postprocessed [B,K,A] commands."""
        ...


class AnticipatoryPolicy:
    def __init__(self, predictor, decode: PrefixDecoder):
        self.predictor = predictor.eval()
        self.decode = decode

    @torch.inference_mode()
    def __call__(self, snapshot, seconds):
        tokens, state, previous_action, batch = snapshot
        if len(tokens) != 1:
            raise ValueError("the runtime controls one arm")
        future = self.predictor(tokens, state, previous_action, tokens.new_tensor([seconds]))
        return self.decode(future, batch)[0]
