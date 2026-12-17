"""The goal-conditioned policies (GCIQL, Blind-GCIQL, GCBC): networks, observation, losses."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from jepath.checkpoint import read_checkpoint, save_checkpoint
from jepath.config import load_yaml, to_plain
from jepath.methods import build_method, load_method
from jepath.methods.gcbc import GCBC, goal_vectors, observation_vector, pose_affine
from jepath.methods.gciql import GCIQL, progress_reward
from jepath.nn.goal_net import GoalNet, PixelEncoder, RandomShift, frames_to_float

#: The pose box of the PADoom training split.
STATS = {"pose_minmax": {"min": [-1440.0, -1599.996109008789], "max": [1512.0, 1535.9974517822266]}}


def config(method: str, **loss: float) -> dict:
    cfg = to_plain(load_yaml("methods", method))
    cfg["loss"].update(loss)
    return cfg


def fake_batch(n: int = 8, seed: int = 0, device: str = "cpu") -> dict:
    """A batch in the layout of TransitionSampler.sample."""
    rng = np.random.default_rng(seed)
    frames = torch.from_numpy(rng.integers(0, 256, (n, 48, 64, 3), dtype=np.uint8)).to(device)
    next_frames = torch.from_numpy(rng.integers(0, 256, (n, 48, 64, 3), dtype=np.uint8)).to(device)

    def poses() -> np.ndarray:
        xy = rng.uniform(-1400.0, 1500.0, (n, 2))
        return np.concatenate([xy, rng.uniform(0.0, 360.0, (n, 1))], axis=1).astype(np.float32)

    pose = poses()
    next_pose = pose + rng.normal(0.0, 30.0, (n, 3)).astype(np.float32)
    return {
        "frames": frames,
        "next_frames": next_frames,
        "pose": pose,
        "next_pose": next_pose,
        "goal_pose": poses(),
        "action": rng.integers(0, 19, n).astype(np.int64),
    }


# ---------------------------------------------------------------------------------- networks
def test_parameter_counts_and_names() -> None:
    gciql = build_method(config("gciql"), STATS)
    assert isinstance(gciql, GCIQL)

    def count(module: torch.nn.Module) -> int:
        return sum(p.numel() for p in module.parameters())

    assert count(gciql.actor) == count(gciql.q1) == count(gciql.q2) == 1_582_675
    assert count(gciql.v) == 1_573_441
    assert sum(p.numel() for p in gciql.parameters() if p.requires_grad) == 6_321_466
    state = gciql.checkpoint_state()
    assert {k.split(".")[0] for k in state} == {"actor", "q1", "v", "q2", "q1_target", "q2_target"}
    assert len(state) == 6 * 18
    assert "actor.encoder.norm.weight" in state and "actor.mlp.4.bias" in state
    gcbc = build_method(config("gcbc"), STATS)
    assert type(gcbc) is GCBC and set(gcbc.checkpoint_state()) == {
        k for k in state if k.startswith("actor.")
    }


def test_targets_start_as_copies_and_take_no_gradient() -> None:
    policy = build_method(config("gciql"), STATS)
    for online, target in ((policy.q1, policy.q1_target), (policy.q2, policy.q2_target)):
        for p, t in zip(online.parameters(), target.parameters()):
            assert torch.equal(p, t) and p.requires_grad and not t.requires_grad
    assert not torch.equal(policy.q1.mlp[4].weight, policy.q2.mlp[4].weight)


def test_encoder_and_goal_net_shapes() -> None:
    torch.manual_seed(0)
    encoder = PixelEncoder((48, 64), width=32, feature_dim=256)
    feature = encoder(torch.rand(5, 3, 48, 64))
    assert feature.shape == (5, 256) and feature.abs().max() < 1
    net = GoalNet(19, 6, (48, 64), 32, 256, 512)
    assert net(torch.rand(5, 3, 48, 64), torch.rand(5, 6)).shape == (5, 19)


def test_frames_to_float_keeps_the_channels_last_layout() -> None:
    frames = torch.randint(0, 256, (2, 48, 64, 3), dtype=torch.uint8)
    out = frames_to_float(frames)
    assert out.shape == (2, 3, 48, 64) and out.dtype == torch.float32
    assert out.is_contiguous(memory_format=torch.channels_last)
    assert torch.equal(out, frames.permute(0, 3, 1, 2).float() / 255.0)


def test_random_shift_is_a_whole_pixel_translation_up_to_interpolation() -> None:
    torch.manual_seed(3)
    images = torch.rand(16, 3, 48, 64)
    shift = RandomShift(4)
    torch.manual_seed(7)
    out = shift(images)
    torch.manual_seed(7)
    dx, dy = torch.randint(-4, 5, (16, 1, 1, 2))[:, 0, 0].unbind(-1)
    padded = F.pad(images, (4, 4, 4, 4), mode="replicate")
    crops = torch.stack(
        [
            padded[i, :, 4 + y : 4 + y + 48, 4 + x : 4 + x + 64]
            for i, (x, y) in enumerate(zip(dx, dy))
        ]
    )
    assert out.shape == images.shape
    assert (out - crops).abs().max() < 1e-4
    torch.manual_seed(7)
    assert torch.equal(shift(images), out)


# ------------------------------------------------------------------------------ observation
def test_pose_affine_maps_the_box_to_unit_range() -> None:
    offset, scale = pose_affine(STATS)
    assert offset.dtype == scale.dtype == np.float32
    box = np.array([STATS["pose_minmax"]["min"], STATS["pose_minmax"]["max"]], dtype=np.float32)
    assert np.allclose((box - offset) / scale, [[-1, -1], [1, 1]], atol=1e-6)


def test_goal_vectors_layout() -> None:
    offset, scale = pose_affine(STATS)
    poses = np.array([[36.0, -32.0, 90.0], [1512.0, 1536.0, 0.0]], dtype=np.float32)
    goals = np.array([[1512.0, -1600.0], [36.0, -32.0]], dtype=np.float32)
    vectors = goal_vectors(poses, goals, offset, scale)
    assert vectors.shape == (2, 6) and vectors.dtype == np.float32
    assert np.allclose(vectors[0], [0, 0, 1, 0, 1, -1], atol=1e-6)
    assert np.allclose(vectors[1], [1, 1, 0, 1, 0, 0], atol=1e-6)


def test_live_vector_rounds_the_heading_from_float64() -> None:
    offset, scale = pose_affine(STATS)
    rng = np.random.default_rng(1)
    for _ in range(200):
        pose = (
            float(rng.uniform(-1400, 1500)),
            float(rng.uniform(-1500, 1500)),
            float(rng.uniform(0, 360)),
        )
        goal = (float(rng.uniform(-1400, 1500)), float(rng.uniform(-1500, 1500)))
        live = observation_vector(pose, goal, offset, scale)
        assert live.shape == (6,) and live.dtype == np.float32
        yaw = np.deg2rad(pose[2])
        assert live[2] == np.float32(np.sin(yaw)) and live[3] == np.float32(np.cos(yaw))
        batch = goal_vectors(
            np.array([pose], np.float32), np.array([goal], np.float32), offset, scale
        )
        assert np.array_equal(live[[0, 1, 4, 5]], batch[0, [0, 1, 4, 5]])
        assert np.abs(live - batch[0]).max() <= 1e-6


def test_observation_downsamples_by_box_mean_and_blinds() -> None:
    policy = build_method(config("gciql"), STATS)
    rng = np.random.default_rng(2)
    frame = rng.integers(0, 256, (240, 320, 3), dtype=np.uint8)
    pixels, vector = policy.observation(frame, (10.0, 20.0, 30.0), (100.0, -50.0))
    sums = frame.reshape(48, 5, 64, 5, 3).astype(np.int64).sum(axis=(1, 3))
    assert pixels.shape == (1, 48, 64, 3) and pixels.dtype == torch.uint8
    assert pixels.is_contiguous()
    assert np.array_equal(pixels[0].numpy(), ((sums + 12) // 25).astype(np.uint8))
    assert vector.shape == (1, 6) and vector.dtype == torch.float32
    policy.blind = True
    blind_pixels, blind_vector = policy.observation(frame, (10.0, 20.0, 30.0), (100.0, -50.0))
    assert not blind_pixels.any() and torch.equal(blind_vector, vector)


def test_act_is_greedy_and_blind_ignores_the_frame() -> None:
    torch.manual_seed(0)
    policy = build_method(config("gcbc"), STATS).eval()
    rng = np.random.default_rng(3)
    frames = [rng.integers(0, 256, (240, 320, 3), dtype=np.uint8) for _ in range(4)]
    pose, goal = (100.0, 200.0, 45.0), (-300.0, 50.0)
    for frame in frames:
        pixels, vector = policy.observation(frame, pose, goal)
        logits = policy.actor(frames_to_float(pixels), vector)
        assert policy.act(frame, pose, goal) == int(logits.argmax())
    policy.blind = True
    actions = {policy.act(frame, pose, goal) for frame in frames}
    assert len(actions) == 1 and 0 <= actions.pop() < 19


# ---------------------------------------------------------------------------------- training
def test_progress_reward_and_done() -> None:
    poses = np.array([[0, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=np.float32)
    next_poses = np.array([[30, 0, 0], [0, 40, 0], [-10, 0, 0]], dtype=np.float32)
    goals = np.array([[100, 0], [0, 89.9], [100, 0]], dtype=np.float32)
    reward, done = progress_reward(poses, next_poses, goals, 100.0, 50.0)
    assert reward.dtype == np.float32 and done.dtype == bool
    assert np.allclose(reward, [0.3, 0.4, -0.1], atol=1e-6)
    assert done.tolist() == [False, True, False]
    # Strictly closer than the radius.
    _, done = progress_reward(poses, next_poses[:1], np.array([[80, 0]], np.float32), 100.0, 50.0)
    assert done.tolist() == [False]


def test_losses_touch_disjoint_parameters() -> None:
    torch.manual_seed(0)
    policy = build_method(config("gciql"), STATS)
    losses = policy.losses(fake_batch())
    assert list(losses) == ["actor", "q", "v"]
    owners = {"actor": [policy.actor], "q": [policy.q1, policy.q2], "v": [policy.v]}
    for name, loss in losses.items():
        assert torch.isfinite(loss)
        policy.zero_grad(set_to_none=True)
        loss.backward(retain_graph=True)
        for module in (policy.actor, policy.q1, policy.q2, policy.v):
            has_grad = any(
                p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters()
            )
            assert has_grad == (module in owners[name]), (name, module)
        assert all(p.grad is None for p in policy.q1_target.parameters())


def test_gciql_losses_restate_the_iql_objective() -> None:
    torch.manual_seed(1)
    policy = build_method(config("gciql", augment_pad=0), STATS)
    batch = fake_batch(seed=4)
    losses = policy.losses(batch)
    x = policy.transition_inputs(batch)
    a = x["action"][:, None]
    with torch.no_grad():
        frames, vector = x["frames"], x["vector"]
        qt = torch.min(policy.q1_target(frames, vector), policy.q2_target(frames, vector)).gather(
            1, a
        )[:, 0]
        v = policy.v(frames, vector)[:, 0]
        logp = torch.log_softmax(policy.actor(frames, vector), -1).gather(1, a)[:, 0]
        actor = -(torch.clamp(torch.exp(3.0 * (qt - v)), max=100.0) * logp).mean()
        u = qt - v
        value = (torch.where(u > 0, 0.9, 0.1) * u * u).mean()
        y = (
            x["reward"]
            + 0.97 * (~x["done"]).float() * policy.v(x["next_frames"], x["next_vector"])[:, 0]
        )
        q = sum(
            ((net(frames, vector).gather(1, a)[:, 0] - y) ** 2).mean()
            for net in (policy.q1, policy.q2)
        )
    assert torch.allclose(losses["actor"], actor, rtol=1e-5)
    assert torch.allclose(losses["v"], value, rtol=1e-5)
    assert torch.allclose(losses["q"], q, rtol=1e-5)


def test_gcbc_loss_is_cross_entropy() -> None:
    torch.manual_seed(2)
    policy = build_method(config("gcbc", augment_pad=0), STATS)
    batch = fake_batch(seed=5)
    loss = policy.losses(batch)
    x = policy.transition_inputs(batch)
    expected = F.cross_entropy(policy.actor(x["frames"], x["vector"]), x["action"])
    assert list(loss) == ["actor"] and torch.equal(loss["actor"], expected)


def test_augmentation_switch_and_random_stream() -> None:
    batch = fake_batch(seed=6)
    for method in ("gciql", "gcbc"):
        policy = build_method(config(method, augment_pad=0), STATS)
        state = torch.get_rng_state()
        x = policy.transition_inputs(batch)
        assert torch.equal(torch.get_rng_state(), state)
        assert torch.equal(x["frames"], frames_to_float(batch["frames"]))
        # With the shift on, both frames are shifted, the current one first (GCBC included).
        policy = build_method(config(method), STATS)
        torch.manual_seed(9)
        x = policy.transition_inputs(batch)
        torch.manual_seed(9)
        shift = RandomShift(4)
        frames = shift(frames_to_float(batch["frames"]))
        next_frames = shift(frames_to_float(batch["next_frames"]))
        assert torch.equal(x["frames"], frames) and torch.equal(x["next_frames"], next_frames)


def test_optimizers_and_polyak_update() -> None:
    torch.manual_seed(0)
    cfg = config("gciql")
    policy = build_method(cfg, STATS)
    optimizers = policy.configure_optimizers(cfg)
    assert list(optimizers) == ["actor", "q", "v"]
    groups = {
        name: {id(p) for g in opt.param_groups for p in g["params"]}
        for name, opt in optimizers.items()
    }
    assert groups["actor"] == {id(p) for p in policy.actor.parameters()}
    assert groups["q"] == {id(p) for m in (policy.q1, policy.q2) for p in m.parameters()}
    assert groups["v"] == {id(p) for p in policy.v.parameters()}
    for opt in optimizers.values():
        assert isinstance(opt, torch.optim.Adam) and opt.defaults["lr"] == 3e-4
        assert opt.defaults["betas"] == (0.9, 0.999) and opt.defaults["weight_decay"] == 0
    with torch.no_grad():
        for p in policy.q1.parameters():
            p.add_(1.0)
    before = [t.clone() for t in policy.q1_target.parameters()]
    policy.post_step()
    for t0, t1, p in zip(before, policy.q1_target.parameters(), policy.q1.parameters()):
        assert torch.equal(t1, t0.lerp(p, 0.005))
    gcbc = build_method(config("gcbc"), STATS)
    assert list(gcbc.configure_optimizers(config("gcbc"))) == ["actor"]


def test_validation_metrics() -> None:
    policy = build_method(config("gciql"), STATS)
    metrics = policy.validation_metrics(fake_batch(n=32))
    assert set(metrics) == {"action_agreement", "value_mean"}
    assert 0.0 <= metrics["action_agreement"] <= 1.0


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_one_training_step_on_device(device: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    torch.manual_seed(0)
    cfg = config("gciql")
    policy = build_method(cfg, STATS).to(device)
    optimizers = policy.configure_optimizers(cfg)
    before = copy.deepcopy(policy.state_dict())
    losses = policy.losses(fake_batch(n=16, device=device))
    sum(losses.values()).backward()
    for opt in optimizers.values():
        opt.step()
    policy.post_step()
    after = policy.state_dict()
    for key in before:
        assert not torch.equal(before[key], after[key]), key


# ------------------------------------------------------------------------------ checkpoints
def test_checkpoint_round_trip(tmp_path: Path) -> None:
    torch.manual_seed(0)
    cfg = config("blind_gciql")
    full_stats = {**STATS, "ego_motion": {"sigma": [1.0, 1.0]}}
    policy = build_method(cfg, full_stats)
    path = save_checkpoint(tmp_path / "policy.pt", policy, step=7)
    ckpt = read_checkpoint(path)
    assert ckpt["method"] == "gciql" and ckpt["step"] == 7 and ckpt["frozen"] is None
    assert ckpt["stats"] == STATS
    assert ckpt["config"]["model"]["blind"] is True
    loaded = load_method(path)
    assert isinstance(loaded, GCIQL) and loaded.blind
    for key, tensor in policy.checkpoint_state().items():
        assert torch.equal(loaded.checkpoint_state()[key], tensor)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    assert loaded.act(frame, (0.0, 0.0, 0.0), (500.0, 0.0)) == policy.act(
        frame, (0.0, 0.0, 0.0), (500.0, 0.0)
    )


def test_policy_needs_the_pose_box() -> None:
    with pytest.raises(KeyError, match="pose_minmax"):
        build_method(config("gcbc"), {})

