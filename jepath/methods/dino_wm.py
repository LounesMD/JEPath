# Adapted from DINO-WM (https://github.com/gaoyuezhou/dino_wm: models/visual_world_model.py,
# models/proprio.py), MIT licence, Copyright (c) 2025 gaoyuezhou.
# Changes: one class holding the model, its loss and its planning interface; discrete actions are
# one-hot vectors; the pose input is (x, y, sin yaw, cos yaw) z-scored with the training split's
# statistics; the decoder, the token-concatenation variant, the repeat factors and every option
# the paper's runs did not use are removed.
"""DINO-WM, the baseline of the rows DINO-WM and DINO-WM_prop (one set of weights, two costs).

The model (Zhou et al., 2024), as trained for the paper:

* a frozen DINOv2 ViT-S/14 (no registers) encodes each frame, resized to 196 x 196 pixels, into
  196 patch tokens of 384 channels;
* the pose of each frame, ``(x, y, sin yaw, cos yaw)`` z-scored with the mean and standard
  deviation of the training split, and the one-hot action executed from it are embedded into 10
  channels each by kernel-1 convolutions (linear maps; the action one an embedding table);
* both embeddings are tiled on every patch token and concatenated to it: 384 + 10 + 10 = 404
  channels per token;
* a block-causal ViT reads a window of 3 frames (588 tokens) and predicts, at every frame, the
  404 channels of the next one. The loss is the mean squared error between the prediction and the
  next frame's tokens (target detached) on the 394 visual and pose channels of the 3 predicted
  frames; the action channels are predicted but never scored.

Planning imagines a rollout by sliding the 3-frame window: each predicted frame keeps its own
predicted pose channels (closed loop), gets the next action's embedding written into its action
channels, and is appended. The image cost compares the last imagined frame's visual channels with
the goal frame's tokens (DINO-WM); DINO-WM_prop adds the error between the predicted pose
channels and the embedding of the goal pose. Both rows feed the true poses of the context frames.

Frames go through ``data.frame_transform`` (224 x 224, range [-1, 1]): ``unit_resize_crop`` for
first-person views, ``unit_square_resize`` for the top-down view, whose centre crop would cut the
map; then a 196-pixel bilinear resize on the model's device. During training the pose features
are computed on the CPU by :attr:`DinoWM.sample_fn` in the data workers; during planning on the
model's device. CPU and CUDA ``sin`` / ``cos`` differ in the last bit for about a third of the
dataset's headings, and the paper's runs used the CPU for the first and the device for the second.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Mapping, Optional

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from torch import Tensor, nn

from jepath.data.stats import pose_features
from jepath.data.transforms import make_frame_transform
from jepath.methods.base import Context, Goal, Rollout, WorldModel
from jepath.nn.causal_vit import CausalViTPredictor
from jepath.nn.dinov2_patch import FrozenDinoV2Patches

#: Channels of the pose input: ``(x, y, sin yaw, cos yaw)``.
POSE_FEATURES = 4
#: Frame transforms a DINO-WM checkpoint may be trained with (``data.frame_transform``).
FRAME_TRANSFORMS = ("unit_resize_crop", "unit_square_resize")


def zscored_pose_features(poses: Tensor, mean: Tensor, std: Tensor) -> Tensor:
    """``(..., 3)`` float32 poses ``(x, y, yaw_deg)`` -> ``(..., 4)`` z-scored pose features.

    Runs on the device of ``poses``; ``mean`` and ``std`` are ``(4,)`` float32.
    """
    return (pose_features(poses) - mean.to(poses.device)) / std.to(poses.device)


def add_proprio(clip: dict[str, Any], mean: Tensor, std: Tensor) -> dict[str, Any]:
    """Data-worker hook: ``clip["proprio"]`` = z-scored pose features ``(T, 4)`` of the clip.

    Computed on the CPU from the clip's float32 ``poses``, as the paper's training data were.
    """
    poses = clip["poses"]
    if poses.dtype != torch.float32:
        raise TypeError(f"poses must be float32, got {poses.dtype}")
    return {**clip, "proprio": zscored_pose_features(poses, mean, std)}


class ConvEmbedding(nn.Module):
    """Per-frame linear embedding written as a kernel-1 ``Conv1d`` (upstream's form).

    ``(B, T, C) -> (B, T, E)``. A ``Linear`` with the squeezed weight computes the same map but
    follows the float32 matmul precision, so at the planning precision it rounds differently;
    the convolution keeps the numerics the paper's runs had.
    """

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.patch_embed = nn.Conv1d(in_dim, out_dim, kernel_size=1, stride=1)

    def forward(self, x: Tensor) -> Tensor:
        return rearrange(self.patch_embed(rearrange(x, "b t c -> b c t")), "b e t -> b t e")


@dataclass
class DinoWMContext:
    """What :meth:`DinoWM.rollout` starts from (one decision of the planner).

    Attributes:
        visual: ``(K, N, D)`` encoder tokens of the ``K`` context frames.
        proprio: ``(K, 4)`` z-scored pose features of the context frames (not yet embedded).
        actions: ``(K - 1,)`` int64 actions between consecutive context frames.
    """

    visual: Tensor
    proprio: Tensor
    actions: Tensor


class DinoWM(WorldModel):
    """The DINO-WM world model (``method: dino_wm``).

    ``stats["pose_zscore"]`` (``{"mean": [4], "std": [4]}`` of the training split's pose
    features) fixes the normalisation of every pose the model reads; it is stored in the
    checkpoint.

    Subclasses (TS) change the model through small methods: :meth:`visual_token_dim` and
    :meth:`encode_visual` (a trained head on the backbone tokens), :meth:`make_embedding`,
    :meth:`embed_poses`, :meth:`embed_actions` and :meth:`predict` (each one module call, so a
    precision policy can wrap it), :meth:`encode_window` and :meth:`prediction_loss` (the two
    halves of :meth:`training_step`, so a loss term can be added).
    """

    name = "dino_wm"
    frozen_modules = ("encoder",)
    needs_context_poses = True
    provides = frozenset({"latents", "proprio"})

    def __init__(self, cfg: Mapping[str, Any], stats: Optional[Mapping[str, Any]] = None) -> None:
        super().__init__(cfg, stats)
        if "pose_zscore" not in self.stats:
            raise KeyError(
                "DINO-WM z-scores its pose input with the training split's statistics: "
                "stats['pose_zscore'] = {'mean': [4], 'std': [4]} (see scripts/compute_stats.py)"
            )
        model = cfg["model"]
        data = cfg["data"]
        self.history = int(model["history"])
        self.num_actions = int(model["num_actions"])
        self.context_frames = int(cfg["planning"]["context_frames"])
        if int(data["clip_len"]) != self.history + 1:
            raise ValueError(
                f"a training clip is the predictor's window plus the frame it predicts: "
                f"data.clip_len must be {self.history + 1}, got {data['clip_len']}"
            )
        if data["frame_transform"] not in FRAME_TRANSFORMS:
            raise ValueError(
                f"DINO-WM frames go through one of {FRAME_TRANSFORMS}, "
                f"got data.frame_transform={data['frame_transform']!r}"
            )
        if "dataset" in cfg and int(cfg["dataset"]["action_dim"]) != self.num_actions:
            raise ValueError(
                f"model.num_actions is {self.num_actions} but the dataset was recorded with "
                f"{cfg['dataset']['action_dim']} actions"
            )
        self.frame_transform = make_frame_transform(data["frame_transform"], data["frame_size"])

        # Not parameters and not in the state dict: they come from the checkpoint's `stats`.
        zscore = self.stats["pose_zscore"]
        mean = torch.tensor(zscore["mean"], dtype=torch.float32)
        std = torch.tensor(zscore["std"], dtype=torch.float32)
        self.register_buffer("pose_mean", mean, persistent=False)
        self.register_buffer("pose_std", std, persistent=False)

        # Built in the upstream order (encoder, pose and action embeddings, predictor): from the
        # same seed, every trained tensor starts from the upstream initial value.
        encoder = model["encoder"]
        self.encoder = FrozenDinoV2Patches(
            str(encoder["name"]),
            image_size=int(encoder["image_size"]),
            pretrained=bool(encoder["pretrained"]),
        )
        self.visual_dim = self.visual_token_dim()
        self.proprio_dim = int(model["proprio_embed_dim"])
        self.action_dim = int(model["action_embed_dim"])
        self.proprio_encoder = self.make_embedding(POSE_FEATURES, self.proprio_dim)
        self.action_encoder = self.make_embedding(self.num_actions, self.action_dim)
        predictor = model["predictor"]
        self.predictor = CausalViTPredictor(
            num_patches=self.encoder.num_patches,
            num_frames=self.history,
            dim=self.visual_dim + self.proprio_dim + self.action_dim,
            depth=int(predictor["depth"]),
            heads=int(predictor["heads"]),
            dim_head=int(predictor["dim_head"]),
            mlp_dim=int(predictor["mlp_dim"]),
            dropout=float(predictor["dropout"]),
        )

    @property
    def device(self) -> torch.device:
        return self.predictor.pos_embedding.device

    def checkpoint_stats(self) -> dict[str, Any]:
        zscore = self.stats["pose_zscore"]
        return {
            "pose_zscore": {
                "layout": ["x", "y", "sin_yaw", "cos_yaw"],
                "mean": [float(v) for v in zscore["mean"]],
                "std": [float(v) for v in zscore["std"]],
            }
        }

    @property
    def sample_fn(self) -> Callable[[dict[str, Any]], dict[str, Any]]:
        """Run on every training and validation clip in the data workers: adds ``proprio``.

        A picklable function of the clip that holds copies of the z-score statistics.
        """
        mean, std = self.pose_mean.cpu().clone(), self.pose_std.cpu().clone()
        return partial(add_proprio, mean=mean, std=std)

    # ------------------------------------------------------------------ building blocks
    def visual_token_dim(self) -> int:
        """Channels of the visual part of a token (the encoder's width)."""
        return self.encoder.embed_dim

    def make_embedding(self, in_dim: int, out_dim: int) -> nn.Module:
        """Embedding ``(B, T, in) -> (B, T, out)`` of the pose features or of one-hot actions."""
        return ConvEmbedding(in_dim, out_dim)

    def encode_visual(self, frames: Tensor) -> Tensor:
        """``(B, 3, S, S)`` transformed frames -> ``(B, N, visual_dim)`` tokens.

        The frames are resized to the encoder's input size here, on their device.
        """
        side = self.encoder.image_size
        frames = F.interpolate(
            frames, size=(side, side), mode="bilinear", align_corners=False, antialias=True
        )
        return self.encoder(frames)

    def embed_poses(self, proprio: Tensor) -> Tensor:
        """``(B, T, 4)`` z-scored pose features -> ``(B, T, proprio_dim)``."""
        return self.proprio_encoder(proprio)

    def embed_actions(self, actions: Tensor) -> Tensor:
        """``(B, T)`` int64 actions -> ``(B, T, action_dim)`` (embedding of the one-hot vector)."""
        return self.action_encoder(F.one_hot(actions, self.num_actions).float())

    def predict(self, z: Tensor) -> Tensor:
        """``(B, T, N, C)`` fused tokens of ``T <= history`` frames -> the prediction of each
        frame's successor, same shape."""
        out = self.predictor(rearrange(z, "b t n c -> b (t n) c"))
        return rearrange(out, "b (t n) c -> b t n c", t=z.shape[1])

    def pose_to_proprio(self, poses: Tensor) -> Tensor:
        """``(..., 3)`` float32 poses ``(x, y, yaw_deg)`` -> ``(..., 4)`` z-scored features,
        computed on the device of ``poses``."""
        return zscored_pose_features(poses, self.pose_mean, self.pose_std)

    @staticmethod
    def fuse(visual: Tensor, proprio: Tensor, actions: Tensor) -> Tensor:
        """Tile the embeddings on every token: ``(B, T, N, D)``, ``(B, T, P)``, ``(B, T, A)``
        -> ``(B, T, N, D + P + A)``."""
        n = visual.shape[2]
        return torch.cat(
            [
                visual,
                repeat(proprio, "b t p -> b t n p", n=n),
                repeat(actions, "b t a -> b t n a", n=n),
            ],
            dim=-1,
        )

    # ------------------------------------------------------------------ training
    def encode_window(self, batch: Mapping[str, Tensor]) -> Tensor:
        """Fused tokens ``(B, T, N, C)`` of a batch of clips.

        ``batch``: ``frames`` ``(B, T, 3, S, S)`` through ``data.frame_transform``, ``actions``
        ``(B, T)`` int64 (executed from each frame), ``proprio`` ``(B, T, 4)`` float32 added to
        each clip by :attr:`sample_fn`.
        """
        if "proprio" not in batch:
            raise KeyError(
                "DINO-WM batches carry 'proprio', the z-scored pose features computed on the "
                "CPU: build the dataset with sample_fn=model.sample_fn"
            )
        frames = batch["frames"]
        visual = self.encode_visual(rearrange(frames, "b t c h w -> (b t) c h w"))
        visual = rearrange(visual, "(b t) n d -> b t n d", b=frames.shape[0])
        proprio = batch["proprio"].to(frames.device)
        return self.fuse(visual, self.embed_poses(proprio), self.embed_actions(batch["actions"]))

    def prediction_loss(self, z: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        """Teacher-forced loss of fused clips ``(B, history + 1, N, C)``.

        Returns the mean squared error over the visual and pose channels of the ``history``
        predicted frames, and its visual and pose parts (detached) to log.
        """
        predicted = self.predict(z[:, :-1])
        target = z[:, 1:].detach()
        visual = self.visual_dim
        scored = visual + self.proprio_dim
        loss = F.mse_loss(predicted[..., :scored], target[..., :scored])
        loss_latent = F.mse_loss(predicted[..., :visual], target[..., :visual])
        loss_proprio = F.mse_loss(predicted[..., visual:scored], target[..., visual:scored])
        return loss, {"loss_latent": loss_latent.detach(), "loss_proprio": loss_proprio.detach()}

    def training_step(self, batch: Mapping[str, Tensor]) -> tuple[Tensor, dict[str, Tensor]]:
        """Loss of a batch of clips of ``history + 1`` frames (see :meth:`encode_window`)."""
        return self.prediction_loss(self.encode_window(batch))

    # ------------------------------------------------------------------ planning
    @torch.no_grad()
    def encode_frames(self, frames: np.ndarray) -> Tensor:
        """``(B, H, W, 3)`` uint8 observations -> ``(B, N, visual_dim)`` tokens on the device."""
        pixels = rearrange(torch.from_numpy(np.ascontiguousarray(frames)), "b h w c -> b c h w")
        # Scaled to [0, 1] on the CPU as in the paper's runs: CUDA divides by a scalar through its
        # reciprocal, one bit away for 126 of the 256 levels. The rest runs on the device.
        unit = (pixels.float() / 255.0).to(self.device)
        # Kept in the channels-last layout of the screen buffer, which the paper's runs kept for
        # any number of frames: the encoder's patch convolution takes another kernel on another
        # layout (1e-4 apart).
        transformed = self.frame_transform(unit).contiguous(memory_format=torch.channels_last)
        return self.encode_visual(transformed)

    @torch.no_grad()
    def encode_context(self, ctx: Context) -> DinoWMContext:
        """Encode the ``K`` context frames in one batch and z-score their true poses."""
        if ctx.poses is None:
            raise ValueError("DINO-WM reads the pose of every context frame: ctx.poses is missing")
        if len(ctx.actions) != len(ctx.frames) - 1 or len(ctx.poses) != len(ctx.frames):
            raise ValueError(
                f"{len(ctx.frames)} context frames need as many poses and one action less"
            )
        poses = torch.as_tensor(np.asarray(ctx.poses, dtype=np.float32), device=self.device)
        return DinoWMContext(
            visual=self.encode_frames(ctx.frames),
            proprio=self.pose_to_proprio(poses),
            actions=torch.as_tensor(ctx.actions, dtype=torch.long, device=self.device),
        )

    @torch.no_grad()
    def rollout(self, state: DinoWMContext, actions: Tensor, want: frozenset[str]) -> Rollout:
        """Imagine ``actions`` ``(S, H)`` int64 from ``state``, in eval mode.

        The ``K``-th context frame is fused with the first planned action; each of the next
        ``H - 1`` predictor calls predicts from the last ``history`` frames, keeps the newest
        frame and writes the next action's embedding into its action channels; a last call
        closes the rollout.

        Returns:
            ``Rollout.latents`` ``(S, 1 + H, N, visual_dim)`` and ``Rollout.proprio``
            ``(S, 1 + H, proprio_dim)``: the last context frame, then the imagined ones. The pose
            channels of a frame are read on its first token (they are tiled on the context
            frames, predicted per token on the imagined ones).
        """
        if self.training:
            raise RuntimeError("DINO-WM plans in eval mode (no dropout): call .eval() first")
        if not want <= self.provides:
            raise ValueError(f"DINO-WM provides {sorted(self.provides)}, not {sorted(want)}")
        candidates, horizon = actions.shape
        if horizon < 1:
            raise ValueError("a rollout needs at least one action")
        num_context = state.visual.shape[0]
        actions = torch.cat([state.actions.expand(candidates, -1), actions], dim=1)
        # The context is embedded for every candidate (batch S), as the paper's planner did:
        # the embedding kernels then see the shapes they saw there.
        proprio = state.proprio.expand(candidates, -1, -1).contiguous()
        z = self.fuse(
            state.visual.expand(candidates, -1, -1, -1),
            self.embed_poses(proprio),
            self.embed_actions(actions[:, :num_context]),
        )
        action_start = self.visual_dim + self.proprio_dim
        for step in range(num_context, num_context + horizon - 1):
            new = self.predict(z[:, -self.history :])[:, -1:]
            action = self.embed_actions(actions[:, step : step + 1])
            n = new.shape[2]
            new = torch.cat(
                [new[..., :action_start], repeat(action, "s 1 a -> s 1 n a", n=n)], dim=-1
            )
            z = torch.cat([z, new], dim=1)
        z = torch.cat([z, self.predict(z[:, -self.history :])[:, -1:]], dim=1)

        imagined = z[:, num_context - 1 :]
        rollout = Rollout()
        if "latents" in want:
            rollout.latents = imagined[..., : self.visual_dim]
        if "proprio" in want:
            rollout.proprio = imagined[:, :, 0, self.visual_dim : action_start]
        return rollout

    @torch.no_grad()
    def encode_goal(
        self, frame: Optional[np.ndarray], pose: tuple[float, float, float], want: frozenset[str]
    ) -> Goal:
        """Goal tokens ``(1, N, visual_dim)`` of the goal frame, encoded alone (image cost), and
        the embedding ``(1, 1, proprio_dim)`` of the goal pose (proprio cost)."""
        goal = Goal(pose=tuple(float(v) for v in pose))
        if "latents" in want:
            if frame is None:
                raise ValueError("the image cost needs the observation at the goal pose")
            goal.latents = self.encode_frames(np.asarray(frame)[None])
        if "proprio" in want:
            pose_t = torch.tensor(goal.pose, dtype=torch.float32, device=self.device)
            goal.proprio = self.embed_poses(self.pose_to_proprio(pose_t)[None, None])
        return goal
