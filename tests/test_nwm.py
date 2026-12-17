"""NWM: the CDiT denoiser, the shared diffusion pieces and the method adapter (CPU).

The frozen Stable Diffusion VAE is replaced by a small deterministic stand-in so that the fast
tests download nothing; the tests marked ``weights`` load the real VAE and LPIPS.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import Tensor, nn

import jepath.methods.nwm as nwm_module
from conftest import load_config
from jepath.checkpoint import read_checkpoint, save_checkpoint
from jepath.config import to_plain
from jepath.methods import build_method, load_method
from jepath.methods.base import Context, Goal
from jepath.nn.action_embed import DiscreteActionEmbedder
from jepath.nn.ema import make_ema, update_ema
from jepath.planning.cem import CEMConfig, DiscreteCEM
from jepath.planning.costs import CostWeights
from jepath.planning.evaluate import CEMAgent
from jepath.third_party.nwm.cdit import CDiT, CDiT_models
from jepath.third_party.nwm.diffusion import create_diffusion

# `space_timesteps(1000, "25")`: the original timesteps the 25 respaced sampling steps visit.
TIMESTEP_MAP_25 = [
    0, 42, 83, 125, 166, 208, 250, 291, 333, 375, 416, 458, 500,
    541, 583, 624, 666, 708, 749, 791, 832, 874, 916, 957, 999,
]  # fmt: skip


class StubTokenizer(nn.Module):
    """Deterministic stand-in for the VAE: 8 x 8 average pooling, plus a fourth channel."""

    latent_channels = 4
    downsample_factor = 8

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("gain", torch.ones(1))

    def encode(self, x: Tensor) -> Tensor:
        pooled = F.avg_pool2d(x, 8)
        return torch.cat([pooled, pooled.mean(1, keepdim=True)], dim=1) * self.gain

    def decode(self, z: Tensor) -> Tensor:
        return F.interpolate(z[:, :3], scale_factor=8, mode="nearest")


@pytest.fixture
def stub_tokenizer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(nwm_module, "build_tokenizer", lambda cfg: StubTokenizer())


#: The paper recipe with the test-size denoiser and a 2-step sampler.
SMALL = ("model.size=CDiT-Ti/2", "planning.sampler.denoise_steps=2")


def nwm_config(*overrides: str) -> dict[str, Any]:
    return to_plain(load_config("nwm", [*SMALL, *overrides]))


def redraw(module: nn.Module, std: float = 0.02, seed: int = 0) -> None:
    """Every parameter ~ N(0, std): at its initialisation the denoiser's output is exactly 0."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in module.parameters():
            p.copy_(torch.randn(p.shape, generator=generator) * std)


def tiny_cdit(seed: int = 0) -> CDiT:
    torch.manual_seed(seed)
    return CDiT(
        input_size=8,
        context_size=2,
        patch_size=2,
        in_channels=4,
        hidden_size=32,
        depth=2,
        num_heads=2,
        num_actions=19,
        max_action_horizon=1,
    )


def cdit_inputs(n: int = 2, seed: int = 0) -> dict[str, Tensor]:
    generator = torch.Generator().manual_seed(seed)
    return {
        "x": torch.randn(n, 4, 8, 8, generator=generator),
        "t": torch.tensor([10, 500][:n]),
        "y": torch.tensor([[3], [7]][:n]),
        "x_cond": torch.randn(n, 2, 4, 8, 8, generator=generator),
        "rel_t": torch.full((n,), 1 / 128),
    }


# --------------------------------------------------------------------------- building blocks
def test_action_embedder_masks_padding_and_keeps_order() -> None:
    torch.manual_seed(0)
    embed = DiscreteActionEmbedder(8, num_actions=19, max_horizon=3)
    with torch.no_grad():
        embed.step_emb.normal_(std=0.5)
    single = embed(torch.tensor([[4]]))
    padded = embed(torch.tensor([[4, 19, 19]]))
    torch.testing.assert_close(
        single, padded, rtol=0, atol=0
    )  # padding: neither summed nor counted
    forward, backward = embed(torch.tensor([[3, 7]])), embed(torch.tensor([[7, 3]]))
    assert (forward - backward).abs().max() > 1e-2  # the per-position gain keeps the order
    assert torch.equal(embed.action_emb.weight[19], torch.zeros(8))
    with pytest.raises(ValueError):
        embed(torch.tensor([[1.0]]))
    with pytest.raises(ValueError):
        embed(torch.zeros(1, 4, dtype=torch.long))


def test_ema_update_and_copy() -> None:
    model = nn.Sequential(nn.Linear(3, 3), nn.BatchNorm1d(3))
    model[0].bias.requires_grad_(False)
    ema = make_ema(model)
    assert not ema.training and not any(p.requires_grad for p in ema.parameters())
    before = {k: v.clone() for k, v in ema.state_dict().items()}
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
        model[1].running_mean.add_(5.0)
    update_ema(ema, model, decay=0.75)
    for name, p in model.named_parameters():  # frozen parameters are averaged too
        torch.testing.assert_close(
            dict(ema.named_parameters())[name], 0.75 * before[name] + 0.25 * p
        )
    assert torch.equal(ema[1].running_mean, before["1.running_mean"])  # buffers are not averaged
    update_ema(ema, model, decay=0.0)
    for name, p in model.named_parameters():
        assert torch.equal(dict(ema.named_parameters())[name], p)


def test_cdit_m2_size_and_names() -> None:
    torch.manual_seed(0)
    model = CDiT_models["CDiT-M/2"](
        context_size=4, input_size=28, in_channels=4, num_actions=19, max_action_horizon=1
    )
    state = model.state_dict()
    assert sum(p.numel() for p in model.parameters()) == 86_945_824
    assert len(state) == 209
    assert state["pos_embed"].shape == (5, 196, 512)
    assert state["y_embedder.action_emb.weight"].shape == (20, 512)
    assert state["final_layer.linear.weight"].shape == (32, 512)
    assert "blocks.0.cttn.bias_k" in state


def test_cdit_output_is_zero_at_initialisation() -> None:
    out = tiny_cdit()(**cdit_inputs())
    assert out.shape == (2, 8, 8, 8)  # learned variance: twice the latent channels
    assert torch.count_nonzero(out) == 0


def test_cdit_train_and_eval_forwards_agree() -> None:
    model = tiny_cdit()
    redraw(model)
    inputs = cdit_inputs()
    out_eval = model.eval()(**inputs)
    out_train = model.train()(**inputs)
    assert torch.equal(out_eval, out_train)
    moved = model.eval()(**{**inputs, "y": torch.tensor([[5], [7]])})
    assert (moved - out_eval)[0].abs().max() > 1e-3  # the action reaches the output


def test_respaced_sampler_visits_the_original_timesteps() -> None:
    sampler = create_diffusion("25")
    assert sampler.timestep_map == TIMESTEP_MAP_25
    assert create_diffusion("").num_timesteps == 1000


# --------------------------------------------------------------------------- the method
def test_recipe_is_the_paper_run() -> None:
    """The settings of the paper's NWM run, as its configuration file and launcher gave them."""
    cfg = load_config("nwm")
    assert cfg["model"]["size"] == "CDiT-M/2" and cfg["model"]["context_frames"] == 4
    assert cfg["loss"] == {"diffusion_steps": 1000, "noise_schedule": "linear"}
    optim, train = cfg["optim"], cfg["train"]
    assert (optim["lr"], tuple(optim["betas"]), optim["weight_decay"]) == (8e-5, (0.9, 0.999), 0.0)
    assert (optim["grad_clip_norm"], optim["ema_decay"], cfg["schedule"]) == (10.0, 0.9999, None)
    assert (train["batch_size"], train["total_steps"], train["seed"]) == (128, 117000, 0)
    assert (train["precision"], train["matmul_precision"]) == ("32", "high")
    planning = cfg["planning"]
    assert planning["cem"] == {"num_samples": 128, "num_elites": 26, "iterations": 5}
    assert planning["sampler"]["denoise_steps"] == 25 and planning["sampler"]["compile"] is None
    assert planning["cost"] == {"image": 1.0} and planning["context_frames"] == 4


def test_nwm_training_step_and_ema(stub_tokenizer: None) -> None:
    torch.manual_seed(0)
    model = build_method(nwm_config(), stats={})
    assert model.data.clip_len == 5 and model.data.frame_transform == "unit_square_resize"
    redraw(model.denoiser)
    model.ema.load_state_dict(model.denoiser.state_dict())
    batch = {
        "frames": torch.rand(2, 5, 3, 224, 224) * 2 - 1,
        "actions": torch.randint(0, 19, (2, 5)),
    }
    (optimizer,) = model.configure_optimizers(model.cfg)
    assert len(optimizer.param_groups) == 1 and optimizer.param_groups[0]["lr"] == 8e-5
    loss, logs = model.training_step(batch)
    assert torch.isfinite(loss) and set(logs) == {"mse", "vb"}
    torch.testing.assert_close(loss, logs["mse"] + logs["vb"])
    loss.backward()
    before = {k: v.clone() for k, v in model.ema.state_dict().items()}
    optimizer.step()
    model.on_after_optimizer_step()
    name = "final_layer.linear.weight"
    expected = 0.9999 * before[name] + 0.0001 * model.denoiser.state_dict()[name]
    torch.testing.assert_close(model.ema.state_dict()[name], expected)
    assert not model.ema.training and not model.tokenizer.training


def test_nwm_checkpoint_holds_the_ema_weights(stub_tokenizer: None, tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = build_method(nwm_config(), stats={"pose_minmax": {"min": [0, 0], "max": [1, 1]}})
    redraw(model.ema, seed=1)
    path = save_checkpoint(tmp_path / "nwm.pt", model, step=3)
    ckpt = read_checkpoint(path)
    assert all(k.startswith("ema.") for k in ckpt["state_dict"]) and len(ckpt["state_dict"]) == len(
        model.ema.state_dict()
    )
    assert ckpt["stats"] == {} and set(ckpt["frozen"]) == {"tokenizer"}
    loaded = load_method(path)
    for k, v in model.ema.state_dict().items():
        assert torch.equal(loaded.ema.state_dict()[k], v)
        assert torch.equal(loaded.denoiser.state_dict()[k], v)
    with pytest.raises(RuntimeError):
        loaded.load_checkpoint_state({"denoiser.pos_embed": torch.zeros(1)})


def context(seed: int = 0) -> Context:
    rng = np.random.default_rng(seed)
    frames = rng.integers(0, 256, size=(4, 240, 320, 3), dtype=np.uint8)
    return Context(frames=frames, actions=np.array([1, 2, 3]), anchor=(0.0, 0.0, 0.0))


def test_nwm_rollout_contract(stub_tokenizer: None) -> None:
    torch.manual_seed(0)
    model = build_method(nwm_config(), stats={}).eval()
    redraw(model.ema)
    ctx = context()
    state = model.encode_context(ctx)
    assert state.frames.shape == (1, 4, 3, 224, 224)
    actions = torch.randint(0, 19, (3, 2))
    torch.manual_seed(5)
    rollout = model.rollout(state, actions, frozenset({"latents"}))
    assert rollout.latents.shape == (3, 3, 224 * 224, 3)
    assert rollout.poses is None and rollout.proprio is None
    last_context = state.frames[0, -1].permute(1, 2, 0).reshape(-1, 3)
    assert torch.equal(rollout.latents[1, 0], last_context)
    assert rollout.latents.abs().max() <= 1.0
    torch.manual_seed(5)
    again = model.rollout(state, actions, frozenset({"latents"}))
    assert torch.equal(rollout.latents, again.latents)  # reseeding reproduces a rollout
    torch.manual_seed(6)
    other = model.rollout(state, actions, frozenset({"latents"}))
    assert not torch.equal(rollout.latents[:, 1:], other.latents[:, 1:])  # a stochastic model
    goal = model.encode_goal(ctx.frames[-1], (1.0, 2.0, 3.0), frozenset({"latents"}))
    assert torch.equal(goal.latents[0], last_context)
    with pytest.raises(ValueError):
        model.rollout(state, torch.full((1, 2), 19), frozenset({"latents"}))
    with pytest.raises(ValueError):
        model.rollout(state, actions, frozenset({"poses"}))
    with pytest.raises(ValueError):
        model.encode_goal(None, (1.0, 2.0, 3.0), frozenset({"latents"}))
    assert model.encode_goal(None, (1.0, 2.0, 3.0), frozenset()).latents is None


class MeanAbsDistance(nn.Module):
    """Stand-in for LPIPS: ``(N, 1, 1, 1)`` mean absolute difference of two images."""

    def forward(self, a: Tensor, b: Tensor) -> Tensor:
        return (a - b).abs().mean(dim=(1, 2, 3), keepdim=True)


def test_nwm_plans_with_one_rollout_per_iteration(stub_tokenizer: None) -> None:
    torch.manual_seed(0)
    model = build_method(nwm_config(), stats={}).eval()
    redraw(model.ema)
    model._lazy["lpips"] = MeanAbsDistance()
    calls: list[tuple[int, int]] = []
    rollout = model.rollout

    def counted(state: Any, actions: Tensor, want: frozenset[str]) -> Any:
        calls.append(tuple(actions.shape))
        return rollout(state, actions, want)

    model.rollout = counted  # type: ignore[method-assign]
    cem = CEMConfig(num_samples=4, num_elites=2, iterations=2, horizon=2)
    agent = CEMAgent(
        model, DiscreteCEM(cem, 19, "cpu"), CostWeights(image=1.0), matmul_precision="highest"
    )
    ctx = context()
    goal = agent.encode_goal((0.0, 0.0, 0.0), ctx.frames[-1])
    assert isinstance(goal, Goal) and goal.latents.shape == (1, 224 * 224, 3)
    agent.reset(goal)
    torch.manual_seed(42)
    planned = agent.act(ctx)
    assert len(planned) == 2 and calls == [(4, 2), (4, 2)]
    torch.manual_seed(42)
    assert agent.act(ctx) == planned  # the same seed plans the same actions


# --------------------------------------------------------------------------- pretrained parts
@pytest.mark.weights
def test_sd_vae_tokenizer_shapes() -> None:
    cfg = load_config("nwm")["model"]["tokenizer"]
    try:
        tokenizer = nwm_module.build_tokenizer(cfg)
    except OSError as error:  # no network and no cache
        pytest.skip(f"cannot load {cfg['name']}: {error}")
    assert not tokenizer.training and not any(p.requires_grad for p in tokenizer.parameters())
    x = torch.rand(2, 3, 224, 224) * 2 - 1
    with torch.no_grad():
        torch.manual_seed(0)
        z = tokenizer.encode(x)
        torch.manual_seed(0)
        assert torch.equal(z, tokenizer.encode(x))  # the posterior sample follows the seed
        decoded = tokenizer.decode(z)
    assert z.shape == (2, 4, 28, 28) and decoded.shape == (2, 3, 224, 224)


@pytest.mark.weights
def test_lpips_cost_orders_images(stub_tokenizer: None) -> None:
    model = build_method(nwm_config(), stats={}).eval()
    try:
        model._lpips()
    except (OSError, RuntimeError) as error:  # no network and no cache
        pytest.skip(f"cannot load LPIPS-AlexNet: {error}")
    torch.manual_seed(0)
    goal_image = torch.rand(1, 3, 224, 224) * 2 - 1
    images = torch.cat([goal_image, goal_image * 0.5, -goal_image])
    tokens = images.permute(0, 2, 3, 1).reshape(3, 1, 224 * 224, 3)
    goal = Goal(pose=(0.0, 0.0, 0.0), latents=tokens[:1, 0])
    cost = model.image_cost(nwm_module.Rollout(latents=tokens), goal)
    assert cost.shape == (3,) and cost[0] < 1e-6 and cost[0] < cost[1] < cost[2]
