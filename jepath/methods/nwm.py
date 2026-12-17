"""NWM: the Navigation World Model (Bar et al., CVPR 2025) trained on our data (Table 1 baseline).

A conditional diffusion transformer (CDiT, ``jepath.third_party.nwm``) generates the latent of
the next frame in the space of a frozen Stable Diffusion VAE (224 x 224 pixels -> 4 x 28 x 28),
conditioned on the latents of the 4 previous frames, the action executed from the last one and
the elapsed time. Training is the DDPM objective of the original (1000 steps, linear betas,
noise prediction plus the variational bound of the learned variance), with an exponential
moving average of the weights; the EMA weights are the ones planned with and released.

Planning imagines one frame per action: the context frames are VAE-encoded (a fresh posterior
sample for every candidate and every step), the next latent is sampled with 25 respaced
ancestral DDPM steps, decoded, clipped to [-1, 1] and appended to the pixel context. The image
cost is LPIPS-AlexNet between the last imagined frame and the goal frame, both 224 x 224 pixels
in [-1, 1] (the original planner's cost, not a latent distance).

Checked at model level against the co-authors' adapter of the original code
(``jepath/third_party/README.md``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional

import numpy as np
import torch
from einops import rearrange
from torch import Tensor, nn

from jepath.data.transforms import unit_square_resize
from jepath.methods.base import Context, Goal, Rollout, WorldModel
from jepath.nn.ema import make_ema, update_ema
from jepath.optim import build_optimizer
from jepath.third_party.nwm.cdit import CDiT_models
from jepath.third_party.nwm.diffusion import create_diffusion


class SDVAETokenizer(nn.Module):
    """Frozen Stable Diffusion VAE: ``(N, 3, H, W)`` images in [-1, 1] <-> ``(N, 4, H/8, W/8)``.

    ``encode`` draws a sample of the posterior (not its mean), from torch's generator on the
    device, and multiplies it by the latent scale 0.18215; ``decode`` undoes the scale.
    """

    latent_channels = 4
    downsample_factor = 8

    def __init__(self, name: str, revision: str, scale: float) -> None:
        super().__init__()
        from diffusers.models import AutoencoderKL

        self.vae = AutoencoderKL.from_pretrained(name, revision=revision)
        self.vae.requires_grad_(False)
        self.scale = float(scale)
        self.eval()

    def train(self, mode: bool = True) -> "SDVAETokenizer":
        return super().train(False)

    def encode(self, x: Tensor) -> Tensor:
        return self.vae.encode(x).latent_dist.sample().mul(self.scale)

    def decode(self, z: Tensor) -> Tensor:
        return self.vae.decode(z / self.scale).sample


def build_tokenizer(cfg: Mapping[str, Any]) -> nn.Module:
    """The frozen VAE of a ``model.tokenizer`` configuration block."""
    return SDVAETokenizer(cfg["name"], cfg["revision"], cfg["scale"])


@dataclass
class NWMContext:
    """What :meth:`NWM.rollout` starts from: ``frames`` ``(1, K, 3, S, S)`` in [-1, 1]."""

    frames: Tensor


class NWM(WorldModel):
    """The Navigation World Model (``method: nwm``).

    Rollout streams: ``latents`` holds the imagined FRAMES, one token per pixel:
    ``(S, 1 + H, side * side, 3)`` in [-1, 1], index 0 being the last context frame. The image
    cost of :meth:`image_cost` reads the last one.
    """

    name = "nwm"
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
                f"NWM was built for {self.context_size} context frames, the planning block asks "
                f"for {self.context_frames}"
            )
        self.num_actions = int(model["num_actions"])
        #: Elapsed time of one frame, as fed to the time embedding (``rel_t = 1 / time_unit``).
        self.time_unit = float(model["time_unit"])
        self.ema_decay = float(cfg["optim"]["ema_decay"])

        self.tokenizer = build_tokenizer(model["tokenizer"])
        self.denoiser = CDiT_models[model["size"]](
            context_size=self.context_size,
            input_size=self.image_size // self.tokenizer.downsample_factor,
            in_channels=self.tokenizer.latent_channels,
            num_actions=self.num_actions,
            max_action_horizon=1,
        )
        self.ema = make_ema(self.denoiser)

        loss = cfg["loss"]
        self.diffusion = create_diffusion(
            "", noise_schedule=loss["noise_schedule"], diffusion_steps=int(loss["diffusion_steps"])
        )
        sampler = cfg["planning"]["sampler"]
        self.sampler = create_diffusion(
            str(int(sampler["denoise_steps"])),
            noise_schedule=loss["noise_schedule"],
            diffusion_steps=int(loss["diffusion_steps"]),
        )
        self.compile_mode: Optional[str] = sampler["compile"]
        # Planning-time helpers built on first use; a plain dict keeps them out of the state dict.
        self._lazy: dict[str, Any] = {}
        self.train()

    @property
    def device(self) -> torch.device:
        return self.denoiser.pos_embed.device

    def train(self, mode: bool = True) -> "NWM":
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
            raise RuntimeError(f"NWM checkpoint holds keys outside ema.*: {sorted(state)[:5]}")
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
        """DDPM loss of a batch of ``K + 1``-frame windows (the last frame is the target).

        ``batch``: ``frames`` ``(B, K + 1, 3, S, S)`` in [-1, 1], ``actions`` ``(B, K + 1)`` int64;
        the target is generated from the context and ``actions[:, K - 1]``. Random numbers, in this
        order: the VAE posterior samples, the timesteps, the noise. On CUDA the step runs under
        bfloat16 autocast with torch's weight cache on, as the paper's run (the training loop's
        own autocast turns the cache off, which changes the gradients in the last bits, so the
        recipe sets ``train.precision: "32"``).
        """
        frames, actions = batch["frames"], batch["actions"]
        b, t = frames.shape[:2]
        k = self.context_size
        if t != k + 1:
            raise ValueError(f"NWM trains on windows of {k + 1} frames, got {t}")
        with torch.autocast(frames.device.type, dtype=torch.bfloat16, enabled=frames.is_cuda):
            with torch.no_grad():
                z = self.tokenizer.encode(frames.flatten(0, 1)).unflatten(0, (b, t))
            x_start = z[:, k:].flatten(0, 1)  # (B, C, L, L)
            x_cond = z[:, :k].unsqueeze(1).expand(b, 1, k, *z.shape[2:]).flatten(0, 1)
            kwargs = {
                "y": actions[:, k - 1 : k],
                "x_cond": x_cond,
                "rel_t": torch.full((b,), 1.0 / self.time_unit, device=z.device),
            }
            steps = torch.randint(0, self.diffusion.num_timesteps, (b,), device=z.device)
            terms = self.diffusion.training_losses(self.denoiser, x_start, steps, kwargs)
        return terms["loss"].mean(), {
            "mse": terms["mse"].detach().mean(),
            "vb": terms["vb"].detach().mean(),
        }

    # ------------------------------------------------------------------ planning
    def _pixels(self, frames: np.ndarray) -> Tensor:
        """``(N, H, W, 3)`` uint8 observations -> ``(N, 3, S, S)`` in [-1, 1] on the device.

        Squashed to ``S x S`` by a bilinear resize WITHOUT antialiasing, as the paper's planner
        did (the training frames were resized with antialiasing).
        """
        pixels = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2)
        # Divided by 255 on the device, as the paper's planner did: CUDA multiplies by the
        # reciprocal, one ulp away from a CPU division for some levels, which the rollout amplifies.
        unit = pixels.to(self.device).float() / 255.0
        size = (self.image_size, self.image_size)
        return unit_square_resize(unit, size, antialias=False)

    def _denoise_fn(self) -> Callable[..., Tensor]:
        """The EMA denoiser, compiled when ``planning.sampler.compile`` names a mode."""
        if "denoise" not in self._lazy:
            fn = self.ema.forward
            if self.compile_mode is not None:
                fn = torch.compile(fn, mode=self.compile_mode)
            self._lazy["denoise"] = fn
        return self._lazy["denoise"]

    @torch.no_grad()
    def encode_context(self, ctx: Context) -> NWMContext:
        if len(ctx.frames) != self.context_size:
            raise ValueError(f"NWM needs {self.context_size} context frames, got {len(ctx.frames)}")
        return NWMContext(frames=self._pixels(ctx.frames)[None])

    @torch.no_grad()
    def sample_next(self, context: Tensor, actions: Tensor) -> Tensor:
        """One imagined frame per row.

        Args:
            context: ``(B, K, 3, S, S)`` frames in [-1, 1].
            actions: ``(B, 1)`` int64, the action executed from the last context frame.

        Returns:
            ``(B, 3, S, S)`` in [-1, 1].

        Random numbers, in this order, all from torch's generator on the device: the VAE samples
        of the ``B * K`` context frames, the starting noise, then one draw per denoising step
        (the last one included, although it is multiplied by zero).
        """
        b, k = context.shape[:2]
        rel_t = torch.full((b,), 1.0 / self.time_unit, dtype=torch.float32, device=context.device)
        x_cond = self.tokenizer.encode(context.flatten(0, 1)).unflatten(0, (b, k))
        side = self.image_size // self.tokenizer.downsample_factor
        noise = torch.randn(b, self.tokenizer.latent_channels, side, side, device=context.device)
        samples = self.sampler.p_sample_loop(
            self._denoise_fn(),
            noise.shape,
            noise,
            clip_denoised=False,
            model_kwargs={"y": actions, "x_cond": x_cond, "rel_t": rel_t},
            progress=False,
            device=context.device,
        )
        return torch.clip(self.tokenizer.decode(samples), -1.0, 1.0)

    @torch.no_grad()
    def rollout(self, state: NWMContext, actions: Tensor, want: frozenset[str]) -> Rollout:
        """Imagine ``actions`` ``(S, H)`` int64 from ``state``, one frame per action.

        Each imagined frame is decoded and appended to the pixel context, whose oldest frame
        is dropped. Runs in float32 (no autocast) with the EMA weights.

        Returns:
            ``Rollout.latents`` ``(S, 1 + H, side * side, 3)``: the last context frame, then the
            imagined ones, as pixel tokens in [-1, 1].
        """
        if not want <= self.provides:
            raise ValueError(f"NWM provides {sorted(self.provides)}, not {sorted(want)}")
        if int(actions.max()) >= self.num_actions:
            raise ValueError(f"action index {int(actions.max())} >= {self.num_actions} actions")
        candidates, horizon = actions.shape
        context = state.frames.expand(candidates, -1, -1, -1, -1)
        frames = [context[:, -1]]
        for step in range(horizon):
            predicted = self.sample_next(context, actions[:, step : step + 1].long())
            frames.append(predicted)
            context = torch.cat([context, predicted.unsqueeze(1)], dim=1)[:, 1:]
        latents = rearrange(torch.stack(frames, dim=1), "s t c h w -> s t (h w) c")
        return Rollout(latents=latents)

    @torch.no_grad()
    def encode_goal(
        self, frame: Optional[np.ndarray], pose: tuple[float, float, float], want: frozenset[str]
    ) -> Goal:
        """The goal frame as pixel tokens ``(1, side * side, 3)``, preprocessed like the context."""
        goal = Goal(pose=tuple(float(v) for v in pose))
        if "latents" in want:
            if frame is None:
                raise ValueError("NWM's image cost needs the observation at the goal pose")
            pixels = self._pixels(frame[None])
            goal.latents = rearrange(pixels, "n c h w -> n (h w) c")
        return goal

    def _lpips(self) -> nn.Module:
        """LPIPS with AlexNet features (``lpips`` package), built on first use."""
        if "lpips" not in self._lazy:
            import lpips

            self._lazy["lpips"] = lpips.LPIPS(net="alex", verbose=False).to(self.device).eval()
        return self._lazy["lpips"]

    @torch.no_grad()
    def image_cost(self, rollout: Rollout, goal: Goal) -> Tensor:
        """LPIPS-AlexNet ``(S,)`` between the last imagined frame and the goal frame."""
        side = self.image_size
        # The memory layouts of the paper's planner select LPIPS's convolution kernels (results
        # differ in the last bits otherwise): the decoded frame contiguous, the goal frame
        # channels-last (its resize ran on a channels-last view of the H x W x 3 observation).
        last = rearrange(rollout.latents[:, -1], "s (h w) c -> s c h w", h=side, w=side)
        last = last.contiguous()
        target = rearrange(goal.latents, "n (h w) c -> n c h w", h=side, w=side)
        target = target.to(last.device, last.dtype).contiguous(memory_format=torch.channels_last)
        return self._lpips()(last, target.expand_as(last)).flatten()
