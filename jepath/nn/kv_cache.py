"""Key / value cache for autoregressive rollouts of the block-causal predictor.

Caching is exact in structure because of three properties of
:class:`jepath.nn.predictor.CausalAdaLNPredictor`:

1. it has no positional embedding: temporal order comes from the attention mask alone, so the
   stored keys and values stay valid for any append-only continuation, including sequences
   longer than the training clips;
2. frame ``t`` attends to every frame ``<= t``, so the keys and values of a frame are final as
   soon as the frame has been processed;
3. a frame is conditioned on its own action (and pose token) only, and a rollout never revisits
   a past frame.

A cache belongs to one rollout and is passed to the predictor explicitly; it is never module
state. The cached rollout is not bit-identical to recomputing the whole sequence at every step
(the matrix products have other shapes, which matters under TF32): it is the computation the
paper's planning numbers come from.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor


class KVCache:
    """Append-only store of the attention keys and values of every layer.

    The first predictor call fills it with the context frames; each later call appends one new
    frame and attends to everything stored. Entries are ``(B, heads, tokens, head_dim)`` per
    layer, ``tokens`` being a multiple of ``frame_tokens``.

    Args:
        num_layers: number of attention layers of the predictor.
        frame_tokens: tokens per frame INSIDE the transformer (353 for both models of the paper:
            JEPath's CLS + 352 patches, JEPA-WM's pose token + 352 patches).

    Inference only: :meth:`update` refuses tensors that carry a gradient.
    """

    def __init__(self, num_layers: int, frame_tokens: int) -> None:
        if num_layers <= 0 or frame_tokens <= 0:
            raise ValueError(
                f"num_layers and frame_tokens must be positive, got {num_layers}, {frame_tokens}"
            )
        self.num_layers = num_layers
        self.frame_tokens = frame_tokens
        self.keys: list[Optional[Tensor]] = [None] * num_layers
        self.values: list[Optional[Tensor]] = [None] * num_layers

    @property
    def frames(self) -> int:
        """Number of frames stored (0 for a fresh cache).

        Raises when the layers disagree: a forward pass that failed half-way (out of memory,
        for instance) leaves the first layers one frame ahead, and such a cache must be discarded.
        """
        first = self.keys[0]
        if first is None:
            return 0
        tokens = first.shape[2]
        for layer, keys in enumerate(self.keys[1:], start=1):
            if keys is None or keys.shape[2] != tokens:
                raise RuntimeError(
                    f"inconsistent cache: layer 0 holds {tokens} tokens, layer {layer} holds "
                    f"{'none' if keys is None else keys.shape[2]}; discard it and restart the "
                    "rollout"
                )
        if tokens % self.frame_tokens != 0:
            raise RuntimeError(
                f"cache holds {tokens} tokens, not a multiple of {self.frame_tokens} per frame"
            )
        return tokens // self.frame_tokens

    def update(self, layer: int, keys: Tensor, values: Tensor) -> tuple[Tensor, Tensor]:
        """Append the keys and values of the new tokens of ``layer``; return everything stored."""
        if torch.is_grad_enabled() and (keys.requires_grad or values.requires_grad):
            raise RuntimeError(
                "the key / value cache is inference only: wrap the rollout in "
                "torch.inference_mode() or torch.no_grad()"
            )
        if self.keys[layer] is None:
            self.keys[layer], self.values[layer] = keys, values
        else:
            self.keys[layer] = torch.cat([self.keys[layer], keys], dim=2)
            self.values[layer] = torch.cat([self.values[layer], values], dim=2)
        return self.keys[layer], self.values[layer]
