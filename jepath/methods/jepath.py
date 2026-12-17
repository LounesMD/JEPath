"""JEPath: a JEPA world model that predicts its own motion (the paper's method).

A frozen DINOv2 encodes each frame into its CLS token and its 16 x 22 patch tokens. A causal
transformer, conditioned on the action executed from each frame, predicts the tokens of the next
frame, and a linear head reads the agent's ego-motion over that step from the post-norm feature
of the CLS slot (``jepath.geometry`` defines the motion). The model never reads a pose: at
planning time the predicted motions are chained from the pose the planner is told (dead
reckoning), which gives the position of every imagined frame.

Training minimises, with teacher forcing over a clip, a smooth-L1 loss between the predicted and
the encoded next-frame tokens (the CLS token is one of the 353 tokens of a frame) plus a smooth-L1
loss on the ego-motion.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor

from jepath.data.transforms import imagenet_center_crop
from jepath.geometry import ego_motion, integrate_ego_motion
from jepath.methods.base import Context, Goal, Rollout, WorldModel
from jepath.nn.encoder import FrozenDinoV2
from jepath.nn.predictor import CausalAdaLNPredictor


@dataclass
class JEPathContext:
    """Encoded contexts, what :meth:`JEPath.rollout` starts from.

    :meth:`JEPath.encode_context` builds one (``B = 1``, shared by every candidate of a plan); an
    evaluation over clips may build a batch of ``B`` contexts directly and roll out one action
    sequence from each (``S = B``).

    Attributes:
        latents: ``(B, K, N, D)`` encoder tokens of the ``K`` context frames.
        actions: ``(B, K - 1)`` int64 actions that led from each context frame to the next.
        anchor: ``(B, 3)`` float32 pose ``(x, y, yaw_deg)`` of the last context frame.
    """

    latents: Tensor
    actions: Tensor
    anchor: Tensor


class JEPath(WorldModel):
    """The JEPath world model (``method: jepath``).

    ``stats["ego_motion"]["sigma"]`` (training-set scale of the per-step body-frame displacement)
    sets the units of the motion head; it is stored in the checkpoint.
    """

    name = "jepath"
    frozen_modules = ("encoder",)
    needs_context_poses = False
    provides = frozenset({"poses", "latents"})

    def __init__(self, cfg: Mapping[str, Any], stats: Optional[Mapping[str, Any]] = None) -> None:
        super().__init__(cfg, stats)
        if "ego_motion" not in self.stats:
            raise KeyError(
                "JEPath needs the scale of the per-step ego-motion of its training set: "
                "stats['ego_motion']['sigma'] (see scripts/compute_stats.py)"
            )
        #: ``(sigma_x, sigma_y)``: scale of the body-frame displacement the head predicts.
        self.motion_sigma = tuple(float(v) for v in self.stats["ego_motion"]["sigma"])
        self.smooth_l1_beta = float(cfg["loss"]["smooth_l1_beta"])
        self.motion_weight = float(cfg["loss"]["motion_weight"])
        self.context_frames = int(cfg["planning"]["context_frames"])

        model = cfg["model"]
        self.encoder = FrozenDinoV2(
            with_cls=True,
            image_size=tuple(model["encoder"]["image_size"]),
            pretrained=bool(model["encoder"]["pretrained"]),
            name=model["encoder"]["name"],
        )
        self.predictor = CausalAdaLNPredictor(
            input_dim=self.encoder.embed_dim,
            width=int(model["predictor"]["width"]),
            depth=int(model["predictor"]["depth"]),
            heads=int(model["predictor"]["heads"]),
            frame_tokens=self.encoder.tokens_per_frame,
            num_actions=int(model["num_actions"]),
            slot="cls",
            head_dim=4,
        )

    @property
    def device(self) -> torch.device:
        return self.predictor.embed.weight.device

    def checkpoint_stats(self) -> dict[str, Any]:
        return {"ego_motion": {"sigma": list(self.motion_sigma)}}

    # ------------------------------------------------------------------ teacher forcing
    def encode_frames(self, frames: Tensor) -> Tensor:
        """``(B, T, 3, H, W)`` preprocessed frames -> ``(B, T, N, D)`` tokens ``[CLS, patches]``.

        In training this runs inside the trainer's autocast region, as in the paper's runs (the
        targets are then encoded by bf16 blocks); evaluation encodes in float32.
        """
        # Contiguous whatever the dataloader returned (its batches are channels-last without
        # worker processes): the layout of the paper's training and odometry batches.
        latents = self.encoder(rearrange(frames, "b t c h w -> (b t) c h w").contiguous())
        return rearrange(latents, "(b t) n d -> b t n d", b=frames.shape[0])

    def predict(self, latents: Tensor, actions: Tensor) -> tuple[Tensor, Tensor]:
        """One teacher-forced pass over real frames.

        Args:
            latents: ``(B, T, N, D)`` tokens of ``T`` frames.
            actions: ``(B, T)`` int64; ``actions[:, t]`` is the action executed from frame ``t``.

        Returns:
            ``(B, T, N, D)`` predicted tokens and ``(B, T, 4)`` predicted ego-motions; entry ``t``
            is the prediction of frame ``t + 1``, and of the step into it, from frames ``0..t``.
        """
        tokens, motions = self.predictor(rearrange(latents, "b t n d -> b (t n) d"), actions)
        return rearrange(tokens, "b (t n) d -> b t n d", t=latents.shape[1]), motions

    def training_step(self, batch: Mapping[str, Tensor]) -> tuple[Tensor, dict[str, Tensor]]:
        """Teacher-forcing loss of a batch of clips.

        ``batch``: ``frames`` ``(B, T, 3, H, W)`` preprocessed, ``actions`` ``(B, T)`` int64 and
        ``poses`` ``(B, T, 3)`` float32. The last action of a clip is not used.
        """
        poses = batch["poses"]
        if poses.dtype != torch.float32:
            raise TypeError(f"poses must be float32, got {poses.dtype} (bf16 rounds to 8 units)")
        latents = self.encode_frames(batch["frames"])
        predicted, motions = self.predict(latents[:, :-1], batch["actions"][:, :-1])
        loss_latent = F.smooth_l1_loss(predicted, latents[:, 1:], beta=self.smooth_l1_beta)
        target = ego_motion(poses, self.motion_sigma)
        loss_motion = F.smooth_l1_loss(motions, target, beta=self.smooth_l1_beta)
        loss = loss_latent + self.motion_weight * loss_motion
        return loss, {"loss_latent": loss_latent.detach(), "loss_motion": loss_motion.detach()}

    # ------------------------------------------------------------------ planning
    def _encode_images(self, frames: np.ndarray) -> Tensor:
        """``(B, H, W, 3)`` uint8 observations -> ``(B, N, D)`` tokens on the model's device."""
        # Preprocessed on the CPU, like the training frames, then moved to the device; the
        # channels-last layout of the permuted array is kept (see FrozenDinoV2.forward).
        pixels = torch.from_numpy(frames).permute(0, 3, 1, 2)
        return self.encoder(imagenet_center_crop(pixels, self.encoder.image_size).to(self.device))

    @torch.no_grad()
    def encode_context(self, ctx: Context) -> JEPathContext:
        """Encode the ``K`` context frames in one batch; the anchor pose is kept, never encoded."""
        if ctx.anchor is None:
            raise ValueError("JEPath integrates its motions from ctx.anchor, which is missing")
        if len(ctx.actions) != len(ctx.frames) - 1:
            raise ValueError(f"{len(ctx.frames)} context frames need {len(ctx.frames) - 1} actions")
        return JEPathContext(
            latents=self._encode_images(ctx.frames)[None],
            actions=torch.as_tensor(ctx.actions, dtype=torch.long, device=self.device)[None],
            anchor=torch.tensor([tuple(ctx.anchor)], dtype=torch.float32, device=self.device),
        )

    @torch.no_grad()
    def rollout(self, state: JEPathContext, actions: Tensor, want: frozenset[str]) -> Rollout:
        """Imagine ``actions`` ``(S, H)`` int64 from ``state`` (the model must be in ``eval()``).

        Every imagined frame is fed back whole, its predicted CLS token included; the predicted
        motions are never fed back. With the key / value cache, the first predictor call runs the
        ``K`` context frames and each later call the newest imagined frame alone.

        Returns:
            ``Rollout.poses`` ``(S, 1 + H, 3)``: the anchor, then the motions chained from it;
            ``Rollout.latents`` ``(S, 1 + H, N, D)`` when asked: the last context frame, then the
            imagined ones.
        """
        if not want <= self.provides:
            raise ValueError(f"JEPath provides {sorted(self.provides)}, not {sorted(want)}")
        candidates, horizon = actions.shape
        num_context = state.latents.shape[1]
        n = self.predictor.frame_tokens
        actions = torch.cat([state.actions.expand(candidates, -1), actions], dim=1)
        # The growing sequence is kept whole and its newest frame sliced off it: the predictor
        # then sees tensors with the memory layout of the paper's runs.
        z_seq = rearrange(state.latents, "b k n d -> b (k n) d").expand(candidates, -1, -1)
        cache = self.predictor.make_cache()
        motions = []
        for step in range(horizon):
            if step == 0:
                new_tokens, new_actions = z_seq, actions[:, :num_context]
            else:
                new_tokens = z_seq[:, -n:]
                new_actions = actions[:, num_context + step - 1 : num_context + step]
            predicted, head = self.predictor(new_tokens, new_actions, cache=cache)
            z_seq = torch.cat([z_seq, predicted[:, -n:]], dim=1)
            motions.append(head[:, -1])

        rollout = Rollout()
        if "poses" in want:
            anchor = state.anchor.expand(candidates, 3)
            motions = torch.stack(motions, dim=1).float()
            rollout.poses = integrate_ego_motion(anchor, motions, self.motion_sigma)
        if "latents" in want:
            from_last_context = z_seq[:, (num_context - 1) * n :]
            rollout.latents = rearrange(from_last_context, "s (t n) d -> s t n d", n=n)
        return rollout

    @torch.no_grad()
    def encode_goal(
        self, frame: Optional[np.ndarray], pose: tuple[float, float, float], want: frozenset[str]
    ) -> Goal:
        """The goal position comes from ``pose``; the goal frame is encoded for the image cost."""
        goal = Goal(pose=tuple(float(v) for v in pose))
        if "latents" in want:
            if frame is None:
                raise ValueError("the image cost needs the observation at the goal pose")
            goal.latents = self._encode_images(frame[None])
        return goal
