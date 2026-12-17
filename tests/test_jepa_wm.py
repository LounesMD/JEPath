"""JEPA-WM_prop: pose input, detached proprio target, closed-loop rollout, goal (tiny, CPU)."""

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
from jepath.data.stats import pose_to_state, training_stats
from jepath.methods import build_method, load_method
from jepath.methods.base import Context

STATS = {"pose_minmax": {"min": [-1440.0, -1599.996109008789], "max": [1512.0, 1535.9974517822266]}}
TINY = [
    "model.encoder.pretrained=false",
    "model.encoder.image_size=[28,42]",  # 2 x 3 patches
    "model.predictor.width=32",
    "model.predictor.depth=2",
    "model.predictor.heads=4",
]


def tiny(seed: int = 0):
    torch.manual_seed(seed)
    return build_method(load_config("jepa_wm", TINY), STATS)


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
        poses=np.array([[100.0 + 20 * i, -50.0, 10.0 * i] for i in range(frames)], np.float32),
        anchor=(160.0, -50.0, 30.0),
    )


def test_paper_configuration():
    torch.manual_seed(0)
    model = build_method(load_config("jepa_wm", ["model.encoder.pretrained=false"]), STATS)
    state = model.checkpoint_state()
    assert all(key.startswith("predictor.") for key in state)
    assert len(state) == 96 and sum(v.numel() for v in state.values()) == 115_228_032
    assert model.encoder.tokens_per_frame == 352 and model.predictor.stride == 353
    assert model.needs_context_poses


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


def test_pose_normalisation():
    model = tiny()
    poses = torch.tensor([[-1440.0, -1599.996109008789, 0.0], [1512.0, 1535.9974517822266, 90.0]])
    states = model.normalize_poses(poses)
    torch.testing.assert_close(states, pose_to_state(poses, STATS))
    torch.testing.assert_close(states[:, :2], torch.tensor([[-1.0, -1.0], [1.0, 1.0]]))
    torch.testing.assert_close(states[1, 2:], torch.tensor([1.0, 0.0]), atol=1e-7, rtol=0)


def test_training_step_and_gradients():
    model = tiny().train()
    loss, logs = model.training_step(batch(model))
    assert set(logs) == {"loss_latent", "loss_proprio"} and torch.isfinite(loss)
    torch.testing.assert_close(loss, logs["loss_latent"] + logs["loss_proprio"])
    loss.backward()
    assert all(p.grad is not None for p in model.predictor.parameters())
    assert all(p.grad is None for p in model.encoder.parameters())


def test_proprio_target_is_detached(monkeypatch):
    """The pose embedding learns through its input token only: the target carries no gradient."""
    model = tiny().train()
    calls = []
    mse = torch.nn.functional.mse_loss

    def record(prediction, target):
        calls.append((prediction, target))
        return mse(prediction, target)

    monkeypatch.setattr(torch.nn.functional, "mse_loss", record)
    model.training_step(batch(model))
    (latent_pred, latent_target), (proprio_pred, proprio_target) = calls
    assert latent_pred.requires_grad and not latent_target.requires_grad  # frozen encoder
    assert proprio_pred.requires_grad and not proprio_target.requires_grad
    assert proprio_pred.dtype == proprio_target.dtype == torch.float32


def test_rollout():
    model = tiny().eval()
    ctx = context()
    state = model.encode_context(ctx)
    assert state.states.shape == (1, 4, 4)
    actions = torch.randint(0, 19, (5, 3))
    with torch.inference_mode():
        out = model.rollout(state, actions, frozenset({"latents", "proprio"}))
    width = model.predictor.width
    assert out.latents.shape == (5, 4, 6, model.encoder.embed_dim)
    assert out.proprio.shape == (5, 4, width)
    assert out.poses is None
    # Row 0: the last context frame and the pose embedding it was fed.
    fed = model.predictor.embed_poses(state.states)[0, -1, 0]
    torch.testing.assert_close(out.proprio[:, 0], fed.expand(5, -1))
    assert torch.equal(out.latents[:, 0], state.latents[0, -1].expand(5, -1, -1))
    with pytest.raises(ValueError, match="provides"):
        model.rollout(state, actions, frozenset({"poses"}))
    with pytest.raises(ValueError, match="poses"):
        model.encode_context(Context(frames=ctx.frames, actions=ctx.actions))


def test_rollout_continues_teacher_forcing():
    """The first imagined frame and embedding are the teacher-forced prediction from the context."""
    model = tiny().eval()
    ctx = context()
    state = model.encode_context(ctx)
    actions = torch.randint(0, 19, (3, 2))
    with torch.inference_mode():
        out = model.rollout(state, actions, frozenset({"latents", "proprio"}))
        full = torch.cat([state.actions.expand(3, -1), actions[:, :1]], dim=1)
        poses = torch.from_numpy(ctx.poses).expand(3, -1, -1)
        tokens, proprio = model.predict(state.latents.expand(3, -1, -1, -1), full, poses)
    torch.testing.assert_close(out.latents[:, 1], tokens[:, -1], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(out.proprio[:, 1], proprio[:, -1], rtol=1e-5, atol=1e-5)


def test_goal():
    model = tiny().eval()
    pose = (812.25, -1033.5, 137.0)
    goal = model.encode_goal(context().frames[0], pose, frozenset({"latents", "proprio"}))
    assert goal.latents.shape == (1, 6, model.encoder.embed_dim)
    assert goal.proprio.shape == (1, 1, model.predictor.width)
    # The goal pose goes through the same affine and embedding as the context poses.
    state = model.normalize_poses(torch.tensor([pose]))
    expected = model.predictor.embed_poses(state[None])[:, :, 0]
    torch.testing.assert_close(goal.proprio, expected, rtol=0, atol=1e-6)
    assert model.encode_goal(None, pose, frozenset({"proprio"})).latents is None


def test_checkpoint_round_trip(tmp_path: Path):
    model = tiny(seed=5).eval()
    path = save_checkpoint(tmp_path / "jepa_wm.pt", model, step=3)
    assert read_checkpoint(path)["stats"] == STATS
    # The toy encoder is random, not pretrained: another draw is refused by its fingerprint,
    # the same draw (same seed, same build order) is accepted.
    torch.manual_seed(6)
    with pytest.raises(RuntimeError, match="frozen module 'encoder'"):
        load_method(path)
    torch.manual_seed(5)
    reloaded = load_method(path)
    actions = torch.randint(0, 19, (2, 3))
    with torch.inference_mode():
        a = model.rollout(model.encode_context(context()), actions, frozenset({"proprio"})).proprio
        b = reloaded.rollout(reloaded.encode_context(context()), actions, frozenset({"proprio"}))
    assert torch.equal(a, b.proprio)
    with pytest.raises(KeyError, match="pose_minmax"):
        build_method(load_config("jepa_wm", TINY), {"ego_motion": {"sigma": [1.0, 1.0]}})


def test_a_few_steps_on_the_sample(sample_root: Path):
    """Real PADoom clips through the release dataloader (frames cropped to 28 x 42 for speed)."""
    cfg = load_config("jepa_wm", TINY + ["data.frame_size=[28,42]"])
    dataset_cfg = to_plain(load_yaml("data", "pdoom"))
    dataset_cfg["root"] = str(sample_root)
    stats = training_stats(dataset_cfg, DataSpec.from_config(cfg["data"]))
    torch.manual_seed(0)
    model = build_method(cfg, stats).train()
    assert model.checkpoint_stats()["pose_minmax"] == stats["pose_minmax"]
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
    path = REPO_ROOT / "checkpoints" / "jepa_wm_pdoom.pt"
    if not path.exists():
        pytest.skip(f"{path} is not present")
    model = load_method(path, "cuda" if torch.cuda.is_available() else "cpu")
    assert model.stats == STATS
    with torch.inference_mode():
        actions = torch.randint(0, 19, (2, 2), device=model.device)
        out = model.rollout(model.encode_context(context()), actions, frozenset({"proprio"}))
    assert out.proprio.shape == (2, 3, 1024) and torch.isfinite(out.proprio).all()
