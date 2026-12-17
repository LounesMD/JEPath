"""Embedding of a discrete action sequence, the action conditioning of NWM and RAE-NWM.

The two diffusion world models condition on the actions executed between the last context frame
and the frame they generate. With one generated frame per action (the paper's setting) the
sequence has length 1; the embedder still takes a ``(B, L)`` sequence right-padded with the
index ``num_actions`` so that it can encode jumps of several actions.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class DiscreteActionEmbedder(nn.Module):
    """``(B, L)`` int action indices -> ``(B, D)`` conditioning vector.

    Each action index has an embedding row, multiplied by a per-position gain
    ``1 + step_emb[l]``; the result is averaged over the real (non-padding) positions. A gain
    rather than an additive position embedding keeps the order of the actions visible after the
    average. The padding index ``num_actions`` embeds to zero and is excluded from the mean.

    Attributes:
        action_emb: ``(num_actions + 1, D)`` embedding table, row ``num_actions`` = padding.
        step_emb: ``(max_horizon, D)`` per-position gain.
    """

    def __init__(self, hidden_size: int, num_actions: int, max_horizon: int) -> None:
        super().__init__()
        self.num_actions = num_actions
        self.max_horizon = max_horizon
        self.pad_idx = num_actions
        self.action_emb = nn.Embedding(num_actions + 1, hidden_size, padding_idx=self.pad_idx)
        self.step_emb = nn.Parameter(torch.zeros(max_horizon, hidden_size))

    def forward(self, actions: Tensor) -> Tensor:
        """``actions`` ``(B, L)`` int32 / int64 with ``L <= max_horizon`` -> ``(B, D)``."""
        if actions.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"expected int32 / int64 action indices, got {actions.dtype}")
        if actions.dim() != 2 or actions.shape[1] > self.max_horizon:
            raise ValueError(
                f"expected a (B, L <= {self.max_horizon}) action tensor, got {tuple(actions.shape)}"
            )
        length = actions.shape[1]
        emb = self.action_emb(actions) * (1.0 + self.step_emb[:length])  # (B, L, D)
        real = (actions != self.pad_idx).unsqueeze(-1).to(emb.dtype)  # (B, L, 1)
        return (emb * real).sum(1) / real.sum(1).clamp(min=1.0)
