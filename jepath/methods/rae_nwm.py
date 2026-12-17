"""RAE-NWM: a navigation world model in the latent space of a representation autoencoder.

The Table 1 baseline of RAE-NWM (20robo/raenwm) trained on our data. A frozen DINOv2-B encoder
with registers maps a 224 x 224 frame to 16 x 16 tokens of 768 channels (its final LayerNorm
without affine parameters, each value divided by a fixed per-channel-and-position scale from the
RAE statistics file). A CDiT with a DDT head (``jepath.third_party.rae_nwm``) generates the
latent of the next frame by flow matching, conditioned on the latents of the 4 previous frames,
the action executed from the last one and the elapsed time. Training regresses the velocity of
the linear path from data to noise, with every target drawn four times (four noises and times),
and keeps an exponential moving average of the weights; the EMA weights are the ones planned
with and released.

Planning imagines one latent per action with 49 Euler steps of the flow (a 50-point time grid)
under bfloat16 autocast, appended to the latent context without ever being decoded. The image
cost is the mean squared error between the last imagined latent and the goal frame's latent.

Checked at model level against the co-authors' adapter of the original code
(``jepath/third_party/README.md``).
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Optional

import numpy as np
import torch
from einops import rearrange
from torch import Tensor, nn

from jepath.data.transforms import IMAGENET_MEAN, IMAGENET_STD, unit_square_resize
from jepath.methods.base import Context, Goal, Rollout, WorldModel
from jepath.nn.ema import make_ema, update_ema
from jepath.optim import build_optimizer
from jepath.third_party.rae_nwm.cdit_dh import CDiT_models
from jepath.third_party.rae_nwm.flow import euler_grid, euler_sample, flow_matching_loss, time_shift


class RAEEncoder(nn.Module):
    """Frozen encoder of the representation autoencoder: ``(N, 3, 224, 224)`` in [-1, 1] ->
    ``(N, 768, 16, 16)``.

    DINOv2-B with 4 registers (Hugging Face ``transformers``) on ImageNet-normalised pixels; the
    patch tokens of the last layer after its LayerNorm, whose affine parameters are removed; each
    value divided by ``sqrt(var + 1e-5)`` with the ``(768, 16, 16)`` variance of the RAE
    statistics file (the file stores no mean, so nothing is subtracted). Deterministic.
    """

    downsample_factor = 14
    eps = 1e-5

    def __init__(
        self, name: str, revision: str, stats_repo: str, stats_file: str, stats_revision: str
    ) -> None:
        super().__init__()
        from huggingface_hub import hf_hub_download
        from transformers import Dinov2WithRegistersModel

        self.encoder = Dinov2WithRegistersModel.from_pretrained(name, revision=revision)
        self.encoder.requires_grad_(False)
        self.encoder.layernorm.elementwise_affine = False
        self.encoder.layernorm.weight = None
        self.encoder.layernorm.bias = None
        self.latent_channels = int(self.encoder.config.hidden_size)
        self.prefix_tokens = 1 + int(self.encoder.config.num_register_tokens)
        stats = torch.load(
            hf_hub_download(stats_repo, stats_file, revision=stats_revision),
            map_location="cpu",
            weights_only=True,
        )
        if stats["mean"] is not None:
            raise ValueError("the RAE statistics file of the paper stores no latent mean")
        self.register_buffer("latent_var", stats["var"].float())
        self.register_buffer("pixel_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("pixel_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        self.eval()

    def train(self, mode: bool = True) -> "RAEEncoder":
        return super().train(False)

    def encode(self, x: Tensor) -> Tensor:
        x = x * 0.5 + 0.5
        x = (x - self.pixel_mean) / self.pixel_std
        tokens = self.encoder(x).last_hidden_state[:, self.prefix_tokens :]
        b, n, c = tokens.shape
        side = int(n**0.5)
        # transpose + view (not a copy): the memory layout of the original, which the
        # convolution of the denoiser's patch embedding sees.
        z = tokens.transpose(1, 2).view(b, c, side, side)
        return z / torch.sqrt(self.latent_var + self.eps)


def build_tokenizer(cfg: Mapping[str, Any]) -> nn.Module:
    """The frozen encoder of a ``model.tokenizer`` configuration block."""
    return RAEEncoder(
        cfg["name"], cfg["revision"], cfg["stats_repo"], cfg["stats_file"], cfg["stats_revision"]
    )


class RAENWM(WorldModel):
    """RAE-NWM (``method: rae_nwm``).

    Rollout streams: ``latents`` ``(S, 1 + H, 256, 768)``, index 0 being the last context frame.
    """

    name = "rae_nwm"
    frozen_modules = ("tokenizer",)
    provides = frozenset({"latents"})

    def __init__(self, cfg: Mapping[str, Any], stats: Optional[Mapping[str, Any]] = None) -> None:
        super().__init__(cfg, stats)
        model = cfg["model"]
        self.image_size = int(model["image_size"])
        self.context_size = int(model["context_frames"])
        self.context_frames = int(cfg["planning"]["context_frames"])
        if self.context_frames != self.context_size:
            raise ValueError(
                f"RAE-NWM was built for {self.context_size} context frames, the planning block "
                f"asks for {self.context_frames}"
            )
        self.num_actions = int(model["num_actions"])
        #: Elapsed time of one frame, as fed to the time embedding (``rel_t = 1 / time_unit``).
        self.time_unit = float(model["time_unit"])
        self.targets_per_clip = int(cfg["loss"]["targets_per_clip"])
        self.ema_decay = float(cfg["optim"]["ema_decay"])

        self.tokenizer = build_tokenizer(model["tokenizer"])
        self.latent_side = self.image_size // self.tokenizer.downsample_factor
        channels = self.tokenizer.latent_channels
        head = model["head"]
        self.denoiser = CDiT_models[model["size"]](
            context_size=self.context_size,
            input_size=self.latent_side,
            in_channels=channels,
            head_width=int(head["width"]),
            head_depth=int(head["depth"]),
            head_num_heads=int(head["heads"]),
            num_actions=self.num_actions,
            max_action_horizon=1,
        )
        # Two projections the original builds but never uses in forward: they get no gradient,
        # and freezing them keeps a multi-device run from stopping on parameters without one.
        self.denoiser.head_cond_projector.requires_grad_(False)
        self.denoiser.final_cond_proj.requires_grad_(False)
        self.ema = make_ema(self.denoiser)

        #: Shift of the flow time towards the noise end, sqrt(768 * 16 * 16 / 4096) = 6.93.
        self.shift = time_shift(channels * self.latent_side**2, int(cfg["loss"]["time_shift_base"]))
        sampler = cfg["planning"]["sampler"]
        self.grid = euler_grid(int(sampler["grid_points"]), self.shift)
        self.compile_mode: Optional[str] = sampler["compile"]
        # Planning-time helpers built on first use; a plain dict keeps them out of the state dict.
        self._lazy: dict[str, Any] = {}
        self.train()

    @property
    def device(self) -> torch.device:
        return self.denoiser.pos_embed.device

    def train(self, mode: bool = True) -> "RAENWM":
        """Train or eval mode for the trained network; the frozen modules always evaluate."""
        super().train(mode)
        self.tokenizer.eval()
        self.ema.eval()
        return self

    # ------------------------------------------------------------------ checkpoints
    def checkpoint_state(self) -> dict[str, Tensor]:
        """The EMA weights only (``ema.*``): what planning uses."""
        return {f"ema.{k}": v.detach().cpu() for k, v in self.ema.state_dict().items()}

    def load_checkpoint_state(self, state: Mapping[str, Tensor]) -> None:
        """Load EMA weights (strictly) into the EMA network and into the trained network."""
        weights = {k[len("ema.") :]: v for k, v in state.items() if k.startswith("ema.")}
        if len(weights) != len(state):
            raise RuntimeError(f"RAE-NWM checkpoint holds keys outside ema.*: {sorted(state)[:5]}")
        self.ema.load_state_dict(weights, strict=True)
        self.denoiser.load_state_dict(weights, strict=True)

    def checkpoint_stats(self) -> dict[str, Any]:
        return {}

    # ------------------------------------------------------------------ training
    def configure_optimizers(self, cfg: Mapping[str, Any]) -> list[torch.optim.Optimizer]:
        return [build_optimizer(self.denoiser.named_parameters(), cfg["optim"])]

    def on_after_optimizer_step(self) -> None:
        update_ema(self.ema, self.denoiser, self.ema_decay)

    def training_step(self, batch: Mapping[str, Tensor]) -> tuple[Tensor, dict[str, Tensor]]:
        """Flow-matching loss of a batch of ``K + 1``-frame windows (the last frame is the target).

        ``batch``: ``frames`` ``(B, K + 1, 3, S, S)`` in [-1, 1], ``actions`` ``(B, K + 1)`` int64.
        Every window gives ``targets_per_clip`` rows (the same target, context and action), in
        window-major order, each with its own noise and time. On CUDA the step runs under
        bfloat16 autocast with torch's weight cache on, as the paper's run (see
        :meth:`jepath.methods.nwm.NWM.training_step`).
        """
        frames, actions = batch["frames"], batch["actions"]
        b, t = frames.shape[:2]
        k, g = self.context_size, self.targets_per_clip
        if t != k + 1:
            raise ValueError(f"RAE-NWM trains on windows of {k + 1} frames, got {t}")
        with torch.autocast(frames.device.type, dtype=torch.bfloat16, enabled=frames.is_cuda):
            with torch.no_grad():
                z = self.tokenizer.encode(frames.flatten(0, 1)).unflatten(0, (b, t))
            # Rows made contiguous like the original's (the encoder returns a transposed view):
            # randn_like and the patch-embedding convolution follow the memory layout.
            kwargs = {
                "y": actions[:, k - 1 : k].repeat_interleave(g, dim=0),
                "x_cond": z[:, :k].repeat_interleave(g, dim=0).contiguous(),
                "rel_t": torch.full((b * g,), 1.0 / self.time_unit, device=z.device),
            }
            x_start = z[:, k].repeat_interleave(g, dim=0).contiguous()
            loss = flow_matching_loss(self.denoiser, x_start, self.shift, kwargs).mean()
        return loss, {}

    # ------------------------------------------------------------------ planning
    def _encode(self, frames: np.ndarray) -> Tensor:
        """``(N, H, W, 3)`` uint8 observations -> ``(N, 256, 768)`` float32 latent tokens.

        Divided by 255 on the CPU, squashed to 224 x 224 by an antialiased bilinear resize on the
        model's device (as the training frames), then encoded under bfloat16 autocast.
        """
        pixels = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2)
        unit = (pixels.float() / 255.0).to(self.device)
        size = (self.image_size, self.image_size)
        # Channels-last, the layout the paper's planner fed the encoder (it resized a channels-last
        # view of the observation): the encoder's convolution kernel depends on the layout, and a
        # last-bit difference there grows to about 0.1 through the network.
        x = unit_square_resize(unit, size, antialias=True)
        x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16):
            z = self.tokenizer.encode(x)
        return rearrange(z.float(), "n c h w -> n (h w) c")

    def _denoise_fn(self) -> Callable[..., Tensor]:
        """The EMA denoiser, compiled when ``planning.sampler.compile`` names a mode."""
        if "denoise" not in self._lazy:
            fn = self.ema
            if self.compile_mode is not None:
                fn = torch.compile(fn, mode=self.compile_mode, dynamic=False)
            self._lazy["denoise"] = fn
        return self._lazy["denoise"]

    @torch.no_grad()
    def encode_context(self, ctx: Context) -> Tensor:
        """``(1, K * 256, 768)`` latent tokens of the ``K`` context frames (one batch)."""
        if len(ctx.frames) != self.context_size:
            raise ValueError(
                f"RAE-NWM needs {self.context_size} context frames, got {len(ctx.frames)}"
            )
        return rearrange(self._encode(ctx.frames), "k n d -> 1 (k n) d")

    @torch.no_grad()
    def rollout(self, state: Tensor, actions: Tensor, want: frozenset[str]) -> Rollout:
        """Imagine ``actions`` ``(S, H)`` int64 from the context tokens ``state``.

        One Euler integration per action under bfloat16 autocast (the state of the integration in
        float32); the imagined latent replaces the oldest context latent. Random numbers: one
        ``randn`` of the starting noise per step, from torch's generator on the device.

        Returns:
            ``Rollout.latents`` ``(S, 1 + H, 256, 768)``: the last context frame, then the imagined
            ones.
        """
        if not want <= self.provides:
            raise ValueError(f"RAE-NWM provides {sorted(self.provides)}, not {sorted(want)}")
        if int(actions.max()) >= self.num_actions:
            raise ValueError(f"action index {int(actions.max())} >= {self.num_actions} actions")
        candidates, horizon = actions.shape
        k, side = self.context_size, self.latent_side
        tokens = side * side
        z0 = state.expand(candidates, -1, -1)
        context = rearrange(z0, "b (k h w) c -> b k c h w", k=k, h=side, w=side)
        rel_t = torch.full((candidates,), 1.0 / self.time_unit, device=z0.device)
        denoise = self._denoise_fn()
        predicted = []
        for step in range(horizon):
            noise = torch.randn(
                candidates, z0.shape[-1], side, side, device=z0.device, dtype=z0.dtype
            )
            kwargs = {"y": actions[:, step : step + 1].long(), "x_cond": context, "rel_t": rel_t}
            with torch.autocast(device_type=z0.device.type, dtype=torch.bfloat16):
                latent = euler_sample(denoise, noise, self.grid, kwargs)
            context = torch.cat([context[:, 1:], latent.unsqueeze(1)], dim=1)
            predicted.append(latent)
        last = rearrange(z0[:, (k - 1) * tokens :], "b n c -> b 1 n c")
        imagined = rearrange(torch.stack(predicted, dim=1), "b h c l m -> b h (l m) c")
        return Rollout(latents=torch.cat([last, imagined], dim=1))

    @torch.no_grad()
    def encode_goal(
        self, frame: Optional[np.ndarray], pose: tuple[float, float, float], want: frozenset[str]
    ) -> Goal:
        """The goal frame's latent tokens ``(1, 256, 768)``, encoded alone."""
        goal = Goal(pose=tuple(float(v) for v in pose))
        if "latents" in want:
            if frame is None:
                raise ValueError("RAE-NWM's image cost needs the observation at the goal pose")
            goal.latents = self._encode(frame[None])
        return goal
