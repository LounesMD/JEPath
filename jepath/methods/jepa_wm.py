"""JEPA-WM_prop: a JEPA world model that takes the agent's pose as an input token (baseline).

Same frozen DINOv2 (patch tokens only) and causal transformer as JEPath, with the pose handled as
in JEPA-WM / DINO-WM: the pose of each frame, ``(x, y)`` min-max normalised to [-1, 1] and the
heading as ``(sin, cos)``, is embedded by a trainable linear layer (with a bias) into one token
prepended to the frame's patch tokens. A linear head reads that token and predicts the pose
EMBEDDING of the next frame; the target is the same embedding layer applied to the next pose,
with a stop-gradient, so the embedding is trained through the input token only.

At planning time the model is given the true pose of the context frames, then feeds its own
predicted embedding back as the pose token of each imagined frame. No pose is ever decoded: the
planning cost compares the predicted embedding with the embedding of the goal pose.

Both losses are mean squared errors averaged over their own elements (352 x 384 latent values,
1024 embedding values per transition), summed with weight 1.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor

from jepath.data.stats import minmax_affine, pose_to_state
from jepath.data.transforms import imagenet_center_crop
from jepath.methods.base import Context, Goal, Rollout, WorldModel
from jepath.nn.encoder import FrozenDinoV2
from jepath.nn.predictor import CausalAdaLNPredictor


@dataclass
class JEPAWMContext:
    """Encoded contexts, what :meth:`JEPAWM.rollout` starts from.

    Attributes:
        latents: ``(B, K, N, D)`` encoder tokens of the ``K`` context frames.
        actions: ``(B, K - 1)`` int64 actions that led from each context frame to the next.
        states: ``(B, K, 4)`` float32 normalised pose ``(x_n, y_n, sin yaw, cos yaw)`` of each
            context frame.
    """

    latents: Tensor
    actions: Tensor
    states: Tensor


class JEPAWM(WorldModel):
    """The JEPA-WM_prop world model (``method: jepa_wm``).

    ``stats["pose_minmax"]`` (``{"min": [x, y], "max": [x, y]}`` of the training poses) fixes the
    normalisation of every pose the model reads; it is stored in the checkpoint.
    """

    name = "jepa_wm"
    frozen_modules = ("encoder",)
    needs_context_poses = True
    provides = frozenset({"latents", "proprio"})

    def __init__(self, cfg: Mapping[str, Any], stats: Optional[Mapping[str, Any]] = None) -> None:
        super().__init__(cfg, stats)
        if "pose_minmax" not in self.stats:
            raise KeyError(
                "JEPA-WM needs the extent of the training poses to normalise its pose input: "
                "stats['pose_minmax'] = {'min': [x, y], 'max': [x, y]} "
                "(see scripts/compute_stats.py)"
            )
        self.proprio_weight = float(cfg["loss"]["proprio_weight"])
        self.context_frames = int(cfg["planning"]["context_frames"])

        model = cfg["model"]
        self.encoder = FrozenDinoV2(
            with_cls=False,
            image_size=tuple(model["encoder"]["image_size"]),
            pretrained=bool(model["encoder"]["pretrained"]),
            name=model["encoder"]["name"],
        )
        width = int(model["predictor"]["width"])
        self.predictor = CausalAdaLNPredictor(
            input_dim=self.encoder.embed_dim,
            width=width,
            depth=int(model["predictor"]["depth"]),
            heads=int(model["predictor"]["heads"]),
            frame_tokens=self.encoder.tokens_per_frame,
            num_actions=int(model["num_actions"]),
            slot="pose",
            pose_dim=4,
            head_dim=width,
            fp32_head=True,
        )

    @property
    def device(self) -> torch.device:
        return self.predictor.embed.weight.device

    def checkpoint_stats(self) -> dict[str, Any]:
        extent = self.stats["pose_minmax"]
        return {"pose_minmax": {"min": list(extent["min"]), "max": list(extent["max"])}}

    def normalize_poses(self, poses: Tensor) -> Tensor:
        """``(..., 3)`` float32 poses ``(x, y, yaw_deg)`` -> ``(..., 4)`` ``(x_n, y_n, sin, cos)``.

        ``x_n, y_n`` map the training box to [-1, 1] (``jepath.data.stats.pose_to_state``).
        """
        return pose_to_state(poses, self.stats)

    # ------------------------------------------------------------------ teacher forcing
    def encode_frames(self, frames: Tensor) -> Tensor:
        """``(B, T, 3, H, W)`` preprocessed frames -> ``(B, T, N, D)`` patch tokens."""
        # Contiguous whatever the dataloader returned (its batches are channels-last without
        # worker processes): the layout of the paper's training batches.
        latents = self.encoder(rearrange(frames, "b t c h w -> (b t) c h w").contiguous())
        return rearrange(latents, "(b t) n d -> b t n d", b=frames.shape[0])

    def predict(self, latents: Tensor, actions: Tensor, poses: Tensor) -> tuple[Tensor, Tensor]:
        """One teacher-forced pass over real frames and their true poses.

        Args:
            latents: ``(B, T, N, D)`` tokens of ``T`` frames.
            actions: ``(B, T)`` int64; ``actions[:, t]`` is the action executed from frame ``t``.
            poses: ``(B, T, 3)`` float32 pose of each frame.

        Returns:
            ``(B, T, N, D)`` predicted tokens and ``(B, T, width)`` predicted pose embeddings;
            entry ``t`` is the prediction for frame ``t + 1`` from frames ``0..t``.
        """
        # Embedded here, inside the caller's autocast region, like every other input token.
        pose_tokens = self.predictor.embed_poses(self.normalize_poses(poses))
        tokens, proprio = self.predictor(
            rearrange(latents, "b t n d -> b (t n) d"), actions, pose_tokens=pose_tokens
        )
        return rearrange(tokens, "b (t n) d -> b t n d", t=latents.shape[1]), proprio

    def training_step(self, batch: Mapping[str, Tensor]) -> tuple[Tensor, dict[str, Tensor]]:
        """Teacher-forcing loss of a batch of clips.

        ``batch``: ``frames`` ``(B, T, 3, H, W)`` preprocessed, ``actions`` ``(B, T)`` int64 and
        ``poses`` ``(B, T, 3)`` float32. The last action of a clip is not used.
        """
        poses = batch["poses"]
        if poses.dtype != torch.float32:
            raise TypeError(f"poses must be float32, got {poses.dtype} (bf16 rounds to 8 units)")
        latents = self.encode_frames(batch["frames"])
        # Poses are normalised on the training device (the paper's loader did it on the CPU: the
        # sines and cosines can differ by one float32 ulp, below what bf16 training resolves).
        predicted, proprio = self.predict(latents[:, :-1], batch["actions"][:, :-1], poses[:, :-1])
        loss_latent = F.mse_loss(predicted, latents[:, 1:])
        # Target: embedding of the next pose, in float32 and without gradient.
        with torch.autocast(device_type=poses.device.type, enabled=False):
            target = self.predictor.embed_poses(self.normalize_poses(poses[:, 1:]).float())
        loss_proprio = F.mse_loss(proprio.float(), target[:, :, 0].detach().float())
        loss = loss_latent + self.proprio_weight * loss_proprio
        return loss, {"loss_latent": loss_latent.detach(), "loss_proprio": loss_proprio.detach()}

    # ------------------------------------------------------------------ planning
    def _encode_images(self, frames: np.ndarray) -> Tensor:
        """``(B, H, W, 3)`` uint8 observations -> ``(B, N, D)`` tokens on the model's device."""
        # Preprocessed on the CPU, like the training frames, then moved to the device; the
        # channels-last layout of the permuted array is kept (see FrozenDinoV2.forward).
        pixels = torch.from_numpy(frames).permute(0, 3, 1, 2)
        return self.encoder(imagenet_center_crop(pixels, self.encoder.image_size).to(self.device))

    @torch.no_grad()
    def encode_context(self, ctx: Context) -> JEPAWMContext:
        """Encode the ``K`` context frames in one batch and normalise their true poses."""
        if ctx.poses is None:
            raise ValueError("JEPA-WM reads the pose of every context frame: ctx.poses is missing")
        if len(ctx.actions) != len(ctx.frames) - 1 or len(ctx.poses) != len(ctx.frames):
            raise ValueError(
                f"{len(ctx.frames)} context frames need as many poses and one action less"
            )
        # Normalised on the CPU in float32 as in the paper's planning runs, then moved over.
        states = self.normalize_poses(torch.from_numpy(np.asarray(ctx.poses, dtype=np.float32)))
        return JEPAWMContext(
            latents=self._encode_images(ctx.frames)[None],
            actions=torch.as_tensor(ctx.actions, dtype=torch.long, device=self.device)[None],
            states=states[None].to(self.device),
        )

    @torch.no_grad()
    def rollout(self, state: JEPAWMContext, actions: Tensor, want: frozenset[str]) -> Rollout:
        """Imagine ``actions`` ``(S, H)`` int64 from ``state`` (the model must be in ``eval()``).

        Each imagined frame is fed back with the pose embedding predicted for it as its pose token.
        With the key / value cache, the first predictor call runs the ``K`` context frames and
        each later call the newest imagined frame alone.

        Returns:
            ``Rollout.latents`` ``(S, 1 + H, N, D)``: the last context frame, then the imagined
            ones; ``Rollout.proprio`` ``(S, 1 + H, width)``: the pose embedding fed for the last
            context frame, then the predicted ones.
        """
        if not want <= self.provides:
            raise ValueError(f"JEPA-WM provides {sorted(self.provides)}, not {sorted(want)}")
        candidates, horizon = actions.shape
        num_context = state.latents.shape[1]
        n = self.predictor.frame_tokens
        actions = torch.cat([state.actions.expand(candidates, -1), actions], dim=1)
        # The growing sequences are kept whole and their newest frame sliced off them: the
        # predictor then sees tensors with the memory layout of the paper's runs.
        z_seq = rearrange(state.latents, "b k n d -> b (k n) d").expand(candidates, -1, -1)
        pose_seq = self.predictor.embed_poses(state.states.expand(candidates, -1, -1))
        cache = self.predictor.make_cache()
        embeddings = [pose_seq[:, -1, 0]]
        for step in range(horizon):
            if step == 0:
                new_tokens, new_poses = z_seq, pose_seq
                new_actions = actions[:, :num_context]
            else:
                new_tokens, new_poses = z_seq[:, -n:], pose_seq[:, -1:]
                new_actions = actions[:, num_context + step - 1 : num_context + step]
            predicted, head = self.predictor(
                new_tokens, new_actions, pose_tokens=new_poses, cache=cache
            )
            z_seq = torch.cat([z_seq, predicted[:, -n:]], dim=1)
            # The embedding predicted for the new frame is that frame's pose token.
            embedding = head[:, -1]
            pose_seq = torch.cat([pose_seq, rearrange(embedding, "s d -> s 1 1 d")], dim=1)
            embeddings.append(embedding)

        rollout = Rollout()
        if "latents" in want:
            rollout.latents = rearrange(
                z_seq[:, (num_context - 1) * n :], "s (t n) d -> s t n d", n=n
            )
        if "proprio" in want:
            rollout.proprio = torch.stack(embeddings, dim=1)
        return rollout

    @torch.no_grad()
    def encode_goal(
        self, frame: Optional[np.ndarray], pose: tuple[float, float, float], want: frozenset[str]
    ) -> Goal:
        """Goal patch tokens (image cost) and the embedding of the goal pose (proprio cost)."""
        goal = Goal(pose=tuple(float(v) for v in pose))
        if "latents" in want:
            if frame is None:
                raise ValueError("the image cost needs the observation at the goal pose")
            goal.latents = self._encode_images(frame[None])
        if "proprio" in want:
            goal.proprio = self.predictor.embed_poses(self._goal_state(goal.pose))[:, :, 0]
        return goal

    def _goal_state(self, pose: tuple[float, float, float]) -> Tensor:
        """Normalised goal pose ``(1, 1, 4)``, with the affine of the context poses."""
        # Computed in double precision and rounded once, as the paper's planning runs did for the
        # goal (the context poses are normalised in float32; the two agree to one float32 ulp).
        (offset_x, offset_y), (scale_x, scale_y) = minmax_affine(self.stats)
        yaw = math.radians(pose[2])
        state = [
            (pose[0] - offset_x) / scale_x,
            (pose[1] - offset_y) / scale_y,
            math.sin(yaw),
            math.cos(yaw),
        ]
        return torch.tensor(state, dtype=torch.float32, device=self.device).view(1, 1, 4)
