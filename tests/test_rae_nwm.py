"""RAE-NWM: the CDiT with a DDT head, flow matching, the Euler sampler and the adapter (CPU).

The frozen DINOv2 encoder is replaced by a small deterministic stand-in so that the fast tests
download nothing; the test marked ``weights`` loads the real encoder and statistics file.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import Tensor, nn

import jepath.methods.rae_nwm as rae_module
from conftest import load_config
from jepath.checkpoint import read_checkpoint, save_checkpoint
from jepath.config import to_plain
from jepath.methods import build_method, load_method
from jepath.methods.base import Context
from jepath.optim import schedule_factor
from jepath.planning.cem import CEMConfig, DiscreteCEM
from jepath.planning.costs import CostWeights
from jepath.planning.evaluate import CEMAgent
from jepath.third_party.rae_nwm.cdit_dh import CDiT, CDiT_models, RMSNorm
from jepath.third_party.rae_nwm.flow import (
    euler_grid,
    euler_sample,
    flow_matching_loss,
    shift_time,
    time_shift,
)

SHIFT = math.sqrt(768 * 16 * 16 / 4096)


class StubEncoder(nn.Module):
    """Deterministic stand-in for the DINOv2 encoder: 14 x 14 average pooling, 768 channels."""

    latent_channels = 768
    downsample_factor = 14

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("mix", torch.linspace(-1, 1, 768 * 3).view(768, 3))

    def encode(self, x: Tensor) -> Tensor:
        return torch.einsum("cd,nd...->nc...", self.mix, F.avg_pool2d(x, 14))


@pytest.fixture
def stub_encoder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rae_module, "build_tokenizer", lambda cfg: StubEncoder())


#: The paper recipe with the test-size denoiser and head, and a 3-point Euler grid.
SMALL = (
    "model.size=CDiT-Ti/2",
    "model.head.width=64",
    "model.head.depth=1",
    "model.head.heads=2",
    "planning.sampler.grid_points=3",
)


def rae_config(*overrides: str) -> dict[str, Any]:
    return to_plain(load_config("rae_nwm", [*SMALL, *overrides]))


def redraw(module: nn.Module, std: float = 0.02, seed: int = 0) -> None:
    """Every trainable parameter ~ N(0, std) (at initialisation the output is exactly 0)."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in module.parameters():
            if p.requires_grad:
                p.copy_(torch.randn(p.shape, generator=generator) * std)


def tiny_cdit(seed: int = 0) -> CDiT:
    torch.manual_seed(seed)
    return CDiT(
        input_size=4,
        context_size=2,
        in_channels=8,
        hidden_size=32,
        depth=2,
        num_heads=2,
        head_width=64,
        head_depth=1,
        head_num_heads=2,
        num_actions=19,
        max_action_horizon=1,
    )


def cdit_inputs(n: int = 2, seed: int = 0) -> dict[str, Tensor]:
    generator = torch.Generator().manual_seed(seed)
    return {
        "x": torch.randn(n, 8, 4, 4, generator=generator),
        "t": torch.tensor([0.3, 0.9][:n]),
        "y": torch.tensor([[3], [7]][:n]),
        "x_cond": torch.randn(n, 2, 8, 4, 4, generator=generator),
        "rel_t": torch.full((n,), 1 / 128),
    }


# --------------------------------------------------------------------------- the denoiser
def test_cdit_m2_size_and_names() -> None:
    torch.manual_seed(0)
    model = CDiT_models["CDiT-M/2"](
        context_size=4,
        input_size=16,
        in_channels=768,
        head_width=2048,
        head_depth=2,
        head_num_heads=16,
        num_actions=19,
        max_action_horizon=1,
    )
    state = model.state_dict()
    assert sum(p.numel() for p in model.parameters()) == 254_041_164
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 253_385_292
    assert len(state) == 301
    frozen = {name for name, p in model.named_parameters() if not p.requires_grad}
    assert frozen == {"pos_embed", "t_embedder.W", "time_embedder.W"}
    assert state["feat_rope.freqs_cos"].shape == (256, 64)
    assert state["head_feat_rope.freqs_cos"].shape == (256, 128)
    assert state["final_layer.linear.weight"].shape == (768, 2048)


def test_cdit_output_is_zero_at_initialisation_and_conditioned() -> None:
    model = tiny_cdit()
    inputs = cdit_inputs()
    out = model(**inputs)
    assert out.shape == (2, 8, 4, 4) and torch.count_nonzero(out) == 0
    redraw(model)
    with torch.no_grad():  # strong conditioning paths, so that the action visibly matters
        for name, p in model.named_parameters():
            if p.requires_grad and any(
                key in name for key in ("y_embedder", "dyn_fuse", "dyn_gate", "adaLN_modulation")
            ):
                p.mul_(25.0)
    base = model(**inputs)
    assert torch.equal(model.train()(**inputs), model.eval()(**inputs))
    moved = model(**{**inputs, "y": torch.tensor([[5], [7]])})
    assert (moved - base)[0].abs().max() > 1e-3 and torch.equal(moved[1], base[1])


def test_rmsnorm_runs_in_float32() -> None:
    norm = RMSNorm(16)
    x = torch.randn(3, 16).bfloat16()
    expected = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)).bfloat16()
    assert torch.equal(norm(x), expected * norm.weight)


# --------------------------------------------------------------------------- flow matching
def test_time_shift_and_grid() -> None:
    assert time_shift(768 * 16 * 16) == pytest.approx(6.928203230, rel=1e-9)
    grid = euler_grid(50, SHIFT)
    assert grid.dtype == torch.float32 and grid.shape == (50,)
    assert grid[0] == 1.0 and bool((grid[1:] < grid[:-1]).all())
    assert float(grid[-2]) == pytest.approx(0.131505, abs=1e-6)
    assert float(grid[-1]) == pytest.approx(0.0068873, abs=1e-7)
    assert torch.equal(shift_time(torch.tensor([0.0, 1.0]), SHIFT), torch.tensor([0.0, 1.0]))


def test_euler_sample_steps() -> None:
    grid = euler_grid(50, SHIFT)
    seen: list[float] = []

    def velocity(x: Tensor, t: Tensor, scale: float) -> Tensor:
        seen.append(float(t[0]))
        return torch.full_like(x, scale)

    x = euler_sample(velocity, torch.zeros(2, 3), grid, {"scale": 2.0})
    assert len(seen) == 49 and seen[0] == 1.0 and seen[-1] == float(grid[-2])
    torch.testing.assert_close(x, torch.full((2, 3), 2.0 * float(grid[-1] - grid[0])))


def test_flow_matching_loss_draws_noise_then_cpu_times() -> None:
    x1 = torch.randn(4, 2, 3)
    captured: dict[str, Tensor] = {}

    def model(xt: Tensor, t: Tensor) -> Tensor:
        captured.update(xt=xt, t=t)
        return torch.zeros_like(xt)

    torch.manual_seed(3)
    loss = flow_matching_loss(model, x1, SHIFT, {})
    torch.manual_seed(3)
    x0 = torch.randn_like(x1)
    t = torch.rand(4) * (1 - 1 / 1000)
    t = SHIFT * t / (1 + (SHIFT - 1) * t)
    assert torch.equal(captured["t"], t)
    assert torch.equal(captured["xt"], (1 - t[:, None, None]) * x1 + t[:, None, None] * x0)
    assert torch.equal(loss, ((x0 - x1) ** 2).mean(dim=(1, 2)))


def test_linear_learning_rate_schedule() -> None:
    schedule = load_config("rae_nwm")["schedule"]
    assert schedule_factor(0, schedule) == 1.0
    for step in (1, 58500, 116999):
        alpha = step / 117000
        original = (1e-6 / 1e-4) * alpha + (1 - alpha)  # the original LambdaLR multiplier
        assert schedule_factor(step, schedule) == pytest.approx(original, rel=1e-12)
    assert 1e-4 * schedule_factor(116999, schedule) == pytest.approx(1.00085e-6, rel=1e-5)


# --------------------------------------------------------------------------- the method
def test_recipe_is_the_paper_run() -> None:
    """The settings of the paper's RAE-NWM run, as its configuration file and launcher gave them."""
    cfg = load_config("rae_nwm")
    model = cfg["model"]
    assert model["size"] == "CDiT-M/2" and model["context_frames"] == 4
    assert model["head"] == {"width": 2048, "depth": 2, "heads": 16}
    assert cfg["loss"] == {"targets_per_clip": 4, "time_shift_base": 4096}
    optim, train = cfg["optim"], cfg["train"]
    assert (optim["lr"], tuple(optim["betas"]), optim["weight_decay"]) == (1e-4, (0.9, 0.95), 0.0)
    assert (optim["grad_clip_norm"], optim["ema_decay"]) == (1.0, 0.9999)
    assert (train["batch_size"], train["per_device_batch_size"], train["devices"]) == (64, 32, 1)
    assert (train["total_steps"], train["seed"]) == (117000, 0)
    assert (train["precision"], train["matmul_precision"]) == ("32", "high")
    planning = cfg["planning"]
    assert planning["cem"] == {"num_samples": 128, "num_elites": 32, "iterations": 5}
    assert planning["sampler"]["grid_points"] == 50 and planning["sampler"]["compile"] is None
    assert planning["cost"] == {"image": 1.0} and planning["context_frames"] == 4


def test_rae_nwm_training_step_layout(stub_encoder: None) -> None:
    torch.manual_seed(0)
    model = build_method(rae_config(), stats={})
    assert not model.denoiser.head_cond_projector.weight.requires_grad
    captured: dict[str, Tensor] = {}
    forward = model.denoiser.forward

    def recording(x: Tensor, t: Tensor, y: Tensor, x_cond: Tensor, rel_t: Tensor) -> Tensor:
        captured.update(t=t, y=y, x_cond=x_cond, rel_t=rel_t)
        return forward(x, t, y, x_cond, rel_t)

    model.denoiser.forward = recording  # type: ignore[method-assign]
    frames = torch.rand(2, 5, 3, 224, 224) * 2 - 1
    actions = torch.tensor([[0, 0, 0, 4, 0], [0, 0, 0, 9, 0]])
    loss, _ = model.training_step({"frames": frames, "actions": actions})
    assert torch.isfinite(loss)
    assert captured["y"].tolist() == [[4]] * 4 + [[9]] * 4  # 4 rows per window, window-major
    latents = model.tokenizer.encode(frames.flatten(0, 1)).unflatten(0, (2, 5))
    assert torch.equal(captured["x_cond"][5], latents[1, :4])
    assert captured["t"].unique().numel() == 8  # every row has its own time
    torch.testing.assert_close(captured["rel_t"], torch.full((8,), 1 / 128))


def test_rae_nwm_checkpoint_holds_the_ema_weights(stub_encoder: None, tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = build_method(rae_config(), stats={})
    redraw(model.ema, seed=1)
    ckpt = read_checkpoint(save_checkpoint(tmp_path / "rae.pt", model, step=1))
    assert all(k.startswith("ema.") for k in ckpt["state_dict"]) and len(ckpt["state_dict"]) == len(
        model.ema.state_dict()
    )
    loaded = load_method(tmp_path / "rae.pt")
    for k, v in model.ema.state_dict().items():
        assert torch.equal(loaded.ema.state_dict()[k], v)


def test_rae_nwm_plans_with_one_rollout_per_iteration(stub_encoder: None) -> None:
    torch.manual_seed(0)
    model = build_method(rae_config(), stats={}).eval()
    redraw(model.ema)
    rng = np.random.default_rng(0)
    ctx = Context(
        frames=rng.integers(0, 256, (4, 240, 320, 3), dtype=np.uint8),
        actions=np.array([1, 2, 3]),
        anchor=(0.0, 0.0, 0.0),
    )
    state = model.encode_context(ctx)
    assert state.shape == (1, 4 * 256, 768) and state.dtype == torch.float32
    torch.manual_seed(1)
    rollout = model.rollout(state, torch.randint(0, 19, (3, 2)), frozenset({"latents"}))
    assert rollout.latents.shape == (3, 3, 256, 768)
    assert torch.equal(rollout.latents[2, 0], state[0, 3 * 256 :])

    calls: list[tuple[int, int]] = []
    original = model.rollout

    def counted(state: Any, actions: Tensor, want: frozenset[str]) -> Any:
        calls.append(tuple(actions.shape))
        return original(state, actions, want)

    model.rollout = counted  # type: ignore[method-assign]
    cem = CEMConfig(num_samples=4, num_elites=2, iterations=2, horizon=2)
    agent = CEMAgent(
        model, DiscreteCEM(cem, 19, "cpu"), CostWeights(image=1.0), matmul_precision="highest"
    )
    goal = agent.encode_goal((0.0, 0.0, 0.0), ctx.frames[0])
    assert goal.latents.shape == (1, 256, 768)
    with pytest.raises(ValueError):
        model.encode_goal(None, (0.0, 0.0, 0.0), frozenset({"latents"}))
    agent.reset(goal)
    torch.manual_seed(42)
    planned = agent.act(ctx)
    torch.manual_seed(42)
    assert agent.act(ctx) == planned and calls == [(4, 2)] * 4


# --------------------------------------------------------------------------- pretrained parts
@pytest.mark.weights
def test_rae_encoder_shapes_and_statistics() -> None:
    cfg = load_config("rae_nwm")["model"]["tokenizer"]
    try:
        encoder = rae_module.build_tokenizer(cfg)
    except OSError as error:  # no network and no cache
        pytest.skip(f"cannot load {cfg['name']}: {error}")
    assert encoder.latent_var.shape == (768, 16, 16)
    assert encoder.encoder.layernorm.weight is None and encoder.encoder.layernorm.bias is None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = encoder.to(device)
    x = torch.rand(2, 3, 224, 224, device=device) * 2 - 1
    with torch.no_grad():
        z = encoder.encode(x)
        assert torch.equal(encoder.encode(x), z)  # deterministic
        if device == "cuda":  # the final LayerNorm returns float32 under bfloat16 autocast
            with torch.autocast("cuda", dtype=torch.bfloat16):
                assert encoder.encode(x).dtype == torch.float32
    assert z.shape == (2, 768, 16, 16) and z.dtype == torch.float32
