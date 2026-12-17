"""JEPath: training step, optimizer, planning rollout and checkpoints (tiny random models, CPU)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from conftest import load_config
from jepath.checkpoint import read_checkpoint, save_checkpoint
from jepath.config import REPO_ROOT, load_yaml, to_plain
from jepath.data.dataloader import build_dataset
from jepath.data.spec import DataSpec
from jepath.data.stats import training_stats
from jepath.geometry import integrate_ego_motion
from jepath.methods import build_method, load_method
from jepath.methods.base import Context

STATS = {"ego_motion": {"sigma": [21.12, 23.33]}}
TINY = [
    "model.encoder.pretrained=false",
    "model.encoder.image_size=[28,42]",  # 2 x 3 patches
    "model.predictor.width=32",
    "model.predictor.depth=2",
    "model.predictor.heads=4",
]


def tiny(seed: int = 0):
    torch.manual_seed(seed)
    return build_method(load_config("jepath", TINY), STATS)


def batch(model, clips: int = 2, frames: int = 5, seed: int = 0) -> dict:
    generator = torch.Generator().manual_seed(seed)
    height, width = model.encoder.image_size
    poses = torch.cumsum(torch.randn(clips, frames, 3, generator=generator) * 10.0, dim=1)
    return {
        "frames": torch.randn(clips, frames, 3, height, width, generator=generator),
        "actions": torch.randint(0, 19, (clips, frames), generator=generator),
        "poses": poses.float(),
    }


def context(frames: int = 4, seed: int = 0) -> Context:
    rng = np.random.default_rng(seed)
    return Context(
        frames=rng.integers(0, 256, (frames, 240, 320, 3), dtype=np.uint8),
        actions=rng.integers(0, 19, frames - 1),
        anchor=(120.5, -40.25, 33.0),
    )


def test_paper_configuration():
    torch.manual_seed(0)
    model = build_method(load_config("jepath", ["model.encoder.pretrained=false"]), STATS)
    state = model.checkpoint_state()
    assert all(key.startswith("predictor.") for key in state)  # the frozen encoder is not stored
    assert len(state) == 94 and sum(v.numel() for v in state.values()) == 114_177_412
    assert model.encoder.tokens_per_frame == 353 and model.context_frames == 4
    assert model.data.clip_len == 10 and model.data.regime == "random_window"


def test_training_step_and_gradients():
    model = tiny().train()
    loss, logs = model.training_step(batch(model))
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert set(logs) == {"loss_latent", "loss_motion"} and not logs["loss_latent"].requires_grad
    torch.testing.assert_close(loss, logs["loss_latent"] + logs["loss_motion"])
    loss.backward()
    predictor = dict(model.predictor.named_parameters())
    assert all(p.grad is not None for p in predictor.values())  # every trained tensor gets one
    assert all(p.grad is None for p in model.encoder.parameters())


def test_optimizer_and_a_few_steps():
    model = tiny().train()
    cfg = load_config("jepath", TINY)
    (optimizer,) = model.configure_optimizers(cfg)
    (group,) = optimizer.param_groups
    assert len(group["params"]) == len(list(model.predictor.parameters()))
    assert group["weight_decay"] == 0.05 and group["betas"] == (0.9, 0.95) and group["lr"] == 5e-4
    for g in optimizer.param_groups:
        g["lr"] = 1e-3
    data, losses = batch(model), []
    for _ in range(4):
        loss, _ = model.training_step(data)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_encode_frames_ignores_the_memory_layout(device):
    """A channels-last batch (what a dataloader without worker processes returns) is encoded as
    the contiguous one: on a GPU the encoder alone would differ in the last bits."""
    model = tiny().to(device).eval()
    frames = batch(model)["frames"].to(device)
    channels_last = frames.permute(0, 1, 3, 4, 2).contiguous().permute(0, 1, 4, 2, 3)
    assert frames.is_contiguous() and not channels_last.is_contiguous()
    with torch.no_grad():
        assert torch.equal(model.encode_frames(channels_last), model.encode_frames(frames))


def test_refuses_bad_inputs():
    with pytest.raises(KeyError, match="ego_motion"):
        build_method(load_config("jepath", TINY), {})
    model = tiny()
    data = batch(model)
    data["poses"] = data["poses"].bfloat16()
    with pytest.raises(TypeError, match="float32"):
        model.training_step(data)


def test_rollout():
    model = tiny().eval()
    state = model.encode_context(context())
    assert state.latents.shape == (1, 4, 7, model.encoder.embed_dim)
    actions = torch.randint(0, 19, (5, 3))
    with torch.inference_mode():
        out = model.rollout(state, actions, frozenset({"poses", "latents"}))
    assert out.poses.shape == (5, 4, 3) and out.latents.shape == (5, 4, 7, model.encoder.embed_dim)
    assert out.proprio is None
    assert torch.equal(out.poses[:, 0], torch.tensor([120.5, -40.25, 33.0]).expand(5, 3))
    assert torch.equal(out.latents[:, 0], state.latents[0, -1].expand(5, -1, -1))
    only_poses = model.rollout(state, actions, frozenset({"poses"}))
    assert only_poses.latents is None and torch.equal(only_poses.poses, out.poses)
    with pytest.raises(ValueError, match="provides"):
        model.rollout(state, actions, frozenset({"proprio"}))


def test_rollout_continues_teacher_forcing():
    """The first imagined frame and motion are the teacher-forced prediction from the context."""
    model = tiny().eval()
    state = model.encode_context(context())
    actions = torch.randint(0, 19, (3, 2))
    with torch.inference_mode():
        out = model.rollout(state, actions, frozenset({"poses", "latents"}))
        full = torch.cat([state.actions.expand(3, -1), actions[:, :1]], dim=1)
        tokens, motions = model.predict(state.latents.expand(3, -1, -1, -1), full)
    torch.testing.assert_close(out.latents[:, 1], tokens[:, -1], rtol=1e-5, atol=1e-5)
    first = integrate_ego_motion(state.anchor.expand(3, 3), motions[:, -1:], model.motion_sigma)
    torch.testing.assert_close(out.poses[:, 1], first[:, 1], rtol=1e-5, atol=1e-4)


def test_rollout_needs_eval_mode():
    model = tiny().train()
    state = model.encode_context(context())
    with pytest.raises(RuntimeError, match="eval"):
        model.rollout(state, torch.zeros(2, 2, dtype=torch.long), frozenset({"poses"}))


def test_encode_goal():
    model = tiny().eval()
    frame = context().frames[0]
    assert model.encode_goal(None, (1.0, 2.0, 3.0), frozenset({"poses"})).latents is None
    goal = model.encode_goal(frame, (1.0, 2.0, 3.0), frozenset({"latents"}))
    assert goal.pose == (1.0, 2.0, 3.0) and goal.latents.shape == (1, 7, model.encoder.embed_dim)


def test_checkpoint_round_trip(tmp_path: Path):
    model = tiny(seed=3).eval()
    path = save_checkpoint(tmp_path / "jepath.pt", model, step=7)
    payload = read_checkpoint(path)
    assert payload["method"] == "jepath" and payload["step"] == 7
    assert payload["stats"] == STATS and set(payload["frozen"]) == {"encoder"}
    # The toy encoder is random, not pretrained: another draw is refused by its fingerprint,
    # the same draw (same seed, same build order) is accepted.
    torch.manual_seed(4)
    with pytest.raises(RuntimeError, match="frozen module 'encoder'"):
        load_method(path)
    torch.manual_seed(3)
    reloaded = load_method(path)
    state = model.encode_context(context())
    actions = torch.randint(0, 19, (2, 3))
    with torch.inference_mode():
        a = model.rollout(state, actions, frozenset({"poses"})).poses
        again = reloaded.encode_context(context())
        b = reloaded.rollout(again, actions, frozenset({"poses"})).poses
    assert torch.equal(a, b)


def test_a_few_steps_on_the_sample(sample_root: Path):
    """Real PADoom clips through the release dataloader (frames cropped to 28 x 42 for speed)."""
    cfg = load_config("jepath", TINY + ["data.frame_size=[28,42]"])
    dataset_cfg = to_plain(load_yaml("data", "pdoom"))
    dataset_cfg["root"] = str(sample_root)
    stats = training_stats(dataset_cfg, DataSpec.from_config(cfg["data"]))
    torch.manual_seed(0)
    model = build_method(cfg, stats).train()
    assert model.motion_sigma == (25.05, 25.68)  # the sample's own statistics
    dataset = build_dataset(dataset_cfg, model.data, "train")
    data = torch.utils.data.default_collate([dataset[i] for i in range(4)])
    assert data["frames"].shape == (4, 10, 3, 28, 42) and data["poses"].dtype == torch.float32
    (optimizer,) = model.configure_optimizers(cfg)
    losses = []
    for _ in range(4):
        loss, _ = model.training_step(data)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]


@pytest.mark.weights
def test_converted_paper_checkpoint():
    """The converted PDoom checkpoint (not in git: see checkpoints/README.md) plans."""
    path = REPO_ROOT / "checkpoints" / "jepath_pdoom.pt"
    if not path.exists():
        pytest.skip(f"{path} is not present")
    model = load_method(path, "cuda" if torch.cuda.is_available() else "cpu")
    assert model.motion_sigma == (21.12, 23.33)
    with torch.inference_mode():
        actions = torch.randint(0, 19, (2, 2), device=model.device)
        out = model.rollout(model.encode_context(context()), actions, frozenset({"poses"}))
    assert out.poses.shape == (2, 3, 3) and torch.isfinite(out.poses).all()
