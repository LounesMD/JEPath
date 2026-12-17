"""DINO-WM: the block-causal predictor, the frozen encoder and the method (training + planning).

Most tests build a tiny DINO-WM (random ViT-S weights at 28 pixels, a 1-layer predictor) on the
CPU; one trains it for a few steps on the shipped PADoom sample. Tests marked ``weights`` load the
public DINOv2 weights (and the converted paper checkpoints when they are present).
"""

from __future__ import annotations

import copy
import math
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from jepath.checkpoint import read_checkpoint, save_checkpoint
from jepath.config import REPO_ROOT, load_yaml, to_plain
from jepath.data.dataloader import build_dataloader, build_dataset
from jepath.data.spec import DataSpec
from jepath.data.stats import pose_features, training_stats
from jepath.methods import build_method, load_method
from jepath.methods.base import Context
from jepath.methods.dino_wm import DinoWM
from jepath.nn.causal_vit import CausalViTPredictor, block_causal_mask
from jepath.planning.costs import CostWeights, total_cost

STATS = {
    "pose_zscore": {
        "mean": [46.89457321166992, -118.5557861328125, -0.004943826701492071,
                 0.007696741726249456],
        "std": [430.6769104003906, 442.92999267578125, 0.7107260227203369, 0.7034099102020264],
    }
}


def tiny_config(**data: object) -> dict:
    """The paper recipe shrunk to run in a second on the CPU (4 tokens per frame, 1 layer)."""
    cfg = to_plain(load_yaml("methods", "dino_wm"))
    cfg["model"]["encoder"].update(image_size=28, pretrained=False)
    cfg["model"]["predictor"].update(depth=1, heads=2, dim_head=8, mlp_dim=32)
    cfg["data"]["frame_size"] = [32, 32]
    cfg["data"].update(data)
    return cfg


@pytest.fixture(scope="module")
def model() -> DinoWM:
    torch.manual_seed(0)
    return DinoWM(tiny_config(), STATS).eval()


def frames_u8(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(n, 240, 320, 3), dtype=np.uint8)


def poses(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.stack(
        [rng.uniform(-700, 700, n), rng.uniform(-700, 700, n), rng.uniform(0, 360, n)], axis=1
    ).astype(np.float32)


def batch(model: DinoWM, b: int = 2, seed: int = 0) -> dict[str, torch.Tensor]:
    """A batch of ``b`` clips as the dataloader delivers it (frames through the transform,
    ``proprio`` added by the model's ``sample_fn``)."""
    t = model.history + 1
    pixels = torch.from_numpy(frames_u8(b * t, seed)).permute(0, 3, 1, 2)
    frames = model.frame_transform(pixels).reshape(b, t, 3, 32, 32)
    generator = torch.Generator().manual_seed(seed)
    actions = torch.randint(0, 19, (b, t), generator=generator)
    pose = torch.from_numpy(poses(b * t, seed)).reshape(b, t, 3)
    clips = [
        model.sample_fn({"frames": frames[i], "actions": actions[i], "poses": pose[i]})
        for i in range(b)
    ]
    return torch.utils.data.default_collate(clips)


# ----------------------------------------------------------------------------- predictor
def test_block_causal_mask() -> None:
    mask = block_causal_mask(num_patches=196, num_frames=3)
    allowed = (~mask).sum(dim=1)
    assert mask.dtype == torch.bool and mask.shape == (588, 588)
    assert allowed[:196].eq(196).all() and allowed[196:392].eq(392).all()
    assert allowed[392:].eq(588).all()


def test_predictor_is_block_causal_and_keeps_upstream_names() -> None:
    torch.manual_seed(0)
    net = CausalViTPredictor(num_patches=4, num_frames=3, dim=12, depth=2, heads=2, mlp_dim=16)
    net.eval()
    x = torch.randn(2, 12, 12)
    y = net(x)
    x2 = x.clone()
    x2[:, 8:] += 1.0  # change frame 2 only
    y2 = net(x2)
    assert torch.equal(y[:, :8], y2[:, :8]) and not torch.equal(y[:, 8:], y2[:, 8:])
    names = set(net.state_dict())
    assert {"pos_embedding", "transformer.norm.weight", "transformer.layers.0.0.to_qkv.weight",
            "transformer.layers.0.0.to_out.0.bias", "transformer.layers.1.1.net.4.weight"} <= names
    assert not any("blocked" in name for name in names)
    assert "to_qkv.bias" not in " ".join(names)


def test_predictor_window_and_dropout() -> None:
    torch.manual_seed(0)
    net = CausalViTPredictor(
        num_patches=4, num_frames=3, dim=12, depth=1, heads=2, mlp_dim=16, dropout=0.1
    )
    x = torch.randn(1, 12, 12)
    net.eval()
    assert torch.equal(net(x[:, :8]), net(x)[:, :8])  # a shorter window = the same first frames
    with pytest.raises(ValueError):
        net(torch.randn(1, 16, 12))
    net.train()
    assert not torch.equal(net(x), net(x))
    assert sum(isinstance(m, torch.nn.Dropout) and m.p == 0.1 for m in net.modules()) == 4


def test_predictor_same_seed_same_weights() -> None:
    def build() -> CausalViTPredictor:
        torch.manual_seed(3)
        return CausalViTPredictor(num_patches=4, num_frames=3, dim=12, depth=2, heads=2, mlp_dim=8)

    a, b = build().state_dict(), build().state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)


# ----------------------------------------------------------------------------- the method
def test_paper_recipe_size() -> None:
    """The paper configuration: 404-channel tokens, 20,122,850 trained parameters."""
    cfg = to_plain(load_yaml("methods", "dino_wm"))
    cfg["model"]["encoder"]["pretrained"] = False
    m = DinoWM(cfg, STATS)
    trained = sum(p.numel() for p in m.parameters() if p.requires_grad)
    assert trained == 20_122_850
    assert m.predictor.pos_embedding.shape == (1, 588, 404)
    assert m.encoder.num_patches == 196 and m.visual_dim == 384
    assert all(not p.requires_grad for p in m.encoder.parameters())
    assert len(m.checkpoint_state()) == 73
    assert DataSpec.from_config(cfg["data"]).regime == "sliding_windows"


def test_prop_variant_differs_only_by_cost() -> None:
    base = to_plain(load_yaml("methods", "dino_wm"))
    prop = to_plain(load_yaml("methods", "dino_wm_prop"))
    assert prop["planning"]["cost"] == {"image": 1.0, "proprio": 1.0}
    assert base["planning"]["cost"] == {"image": 1.0}
    assert {k: v for k, v in prop.items() if k != "planning"} == {
        k: v for k, v in base.items() if k != "planning"
    }
    assert prop["planning"]["context_frames"] == 3


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"clip_len": 5}, ValueError),
        ({"frame_transform": "imagenet_center_crop"}, ValueError),
    ],
)
def test_refuses_inconsistent_config(change: dict, error: type) -> None:
    with pytest.raises(error):
        DinoWM(tiny_config(**change), STATS)


def test_refuses_missing_stats_and_wrong_action_table() -> None:
    with pytest.raises(KeyError):
        DinoWM(tiny_config(), {})
    cfg = tiny_config()
    cfg["dataset"] = {"action_dim": 18}
    with pytest.raises(ValueError):
        DinoWM(cfg, STATS)


def test_pose_to_proprio(model: DinoWM) -> None:
    p = torch.tensor([[100.0, -50.0, 90.0], [0.0, 0.0, 180.0]])
    mean = torch.tensor(STATS["pose_zscore"]["mean"])
    std = torch.tensor(STATS["pose_zscore"]["std"])
    expected = (pose_features(p) - mean) / std
    assert torch.equal(model.pose_to_proprio(p), expected)
    assert torch.allclose(pose_features(p)[0, 2:], torch.tensor([1.0, 0.0]), atol=1e-7)


def test_training_step_loss_and_gradients(model: DinoWM) -> None:
    m = copy.deepcopy(model).train()
    for module in m.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    data = batch(m)
    loss, logs = m.training_step(data)
    assert set(logs) == {"loss_latent", "loss_proprio"} and torch.isfinite(loss)

    z = m.encode_window(data)
    assert z.shape == (2, 4, 4, 384 + 20)
    # The pose and action channels are tiled: the same on every token of a frame.
    assert torch.equal(z[:, :, :1, 384:].expand(-1, -1, 4, -1), z[..., 384:])
    pred = m.predict(z[:, :3])
    target = z[:, 1:]
    expected = ((pred - target)[..., :394] ** 2).mean()
    assert torch.allclose(loss, expected, rtol=1e-6)
    assert torch.allclose(logs["loss_latent"], ((pred - target)[..., :384] ** 2).mean(), rtol=1e-6)

    loss.backward()
    assert all(p.grad is None for p in m.encoder.parameters())
    for module in (m.predictor, m.action_encoder, m.proprio_encoder):
        assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())


def test_action_channels_are_not_scored(model: DinoWM) -> None:
    """Changing only what the predictor writes into the action channels leaves the loss."""
    m = copy.deepcopy(model).eval()
    data = batch(m)
    loss, _ = m.training_step(data)
    z = m.encode_window(data)
    pred = m.predict(z[:, :3])
    pred_changed = pred.clone()
    pred_changed[..., 394:] += 5.0
    assert torch.allclose(F.mse_loss(pred_changed[..., :394], z[:, 1:, ..., :394]), loss)


def test_sample_fn_adds_the_cpu_pose_features(model: DinoWM) -> None:
    """The data-worker hook: z-scored pose features on the CPU, picklable, the clip untouched."""
    pose = torch.from_numpy(poses(4, seed=3))
    clip = {"actions": torch.arange(4), "poses": pose, "episode": 2}
    out = model.sample_fn(clip)
    assert set(out) == {"actions", "poses", "episode", "proprio"} and "proprio" not in clip
    assert out["proprio"].device.type == "cpu" and out["proprio"].dtype == torch.float32
    assert torch.equal(out["proprio"], model.pose_to_proprio(pose))
    worker_copy = pickle.loads(pickle.dumps(model.sample_fn))
    assert torch.equal(worker_copy(clip)["proprio"], out["proprio"])
    with pytest.raises(TypeError):
        model.sample_fn({"poses": pose.double()})


def test_training_step_needs_the_worker_pose_features(model: DinoWM) -> None:
    data = batch(model)
    del data["proprio"]
    with pytest.raises(KeyError, match="sample_fn"):
        model.training_step(data)


def test_optimizer_is_one_adamw_over_the_trained_tensors(model: DinoWM) -> None:
    (opt,) = model.configure_optimizers(model.cfg)
    assert isinstance(opt, torch.optim.AdamW) and len(opt.param_groups) == 1
    group = opt.param_groups[0]
    assert group["lr"] == 5e-4 and group["weight_decay"] == 0.01
    assert group["betas"] == (0.9, 0.999) and group["eps"] == 1e-8
    trained = [p for p in model.parameters() if p.requires_grad]
    assert len(group["params"]) == len(trained) == len(model.checkpoint_state())
    assert {id(p) for p in group["params"]} == {id(p) for p in trained}


def context(model: DinoWM, k: int = 3, seed: int = 0) -> Context:
    return Context(
        frames=frames_u8(k, seed),
        actions=np.arange(1, k, dtype=np.int64),
        poses=poses(k, seed),
    )


def test_rollout_shapes_and_streams(model: DinoWM) -> None:
    ctx = context(model)
    state = model.encode_context(ctx)
    assert state.visual.shape == (3, 4, 384) and state.proprio.shape == (3, 4)
    actions = torch.randint(0, 19, (5, 10), generator=torch.Generator().manual_seed(0))
    out = model.rollout(state, actions, frozenset({"latents", "proprio"}))
    assert out.latents.shape == (5, 11, 4, 384) and out.proprio.shape == (5, 11, 10)
    assert out.poses is None
    # Index 0 is the last context frame: its tokens, and the embedding of its true pose.
    assert torch.equal(out.latents[:, 0], state.visual[-1].expand(5, -1, -1))
    fed = model.embed_poses(state.proprio[None])[0, -1]
    assert torch.allclose(out.proprio[:, 0], fed.expand(5, -1), atol=1e-6)
    only = model.rollout(state, actions, frozenset({"latents"}))
    assert only.proprio is None and torch.equal(only.latents, out.latents)
    with pytest.raises(ValueError):
        model.rollout(state, actions, frozenset({"poses"}))
    with pytest.raises(ValueError):
        model.rollout(state, actions[:, :0], frozenset({"latents"}))
    with pytest.raises(RuntimeError, match="eval"):
        copy.deepcopy(model).train().rollout(state, actions, frozenset({"latents"}))


def test_rollout_first_step_is_one_prediction(model: DinoWM) -> None:
    """With one action the imagined frame is the predictor's output after the context."""
    state = model.encode_context(context(model))
    action = torch.tensor([[7]])
    out = model.rollout(state, action, frozenset({"latents", "proprio"}))
    acts = torch.cat([state.actions, action[0]])[None]
    z = model.fuse(
        state.visual[None], model.embed_poses(state.proprio[None]), model.embed_actions(acts)
    )
    expected = model.predict(z)[:, -1]
    assert torch.allclose(out.latents[:, 1], expected[..., :384], atol=1e-6)
    assert torch.allclose(out.proprio[:, 1], expected[:, 0, 384:394], atol=1e-6)


def test_rollout_candidates_are_independent(model: DinoWM) -> None:
    state = model.encode_context(context(model))
    actions = torch.randint(0, 19, (4, 6), generator=torch.Generator().manual_seed(1))
    together = model.rollout(state, actions, frozenset({"latents", "proprio"}))
    for s in range(4):
        alone = model.rollout(state, actions[s : s + 1], frozenset({"latents", "proprio"}))
        assert torch.allclose(alone.latents[0], together.latents[s], atol=1e-5)
        assert torch.allclose(alone.proprio[0], together.proprio[s], atol=1e-5)


def test_goal_and_costs(model: DinoWM) -> None:
    frame = frames_u8(1, seed=5)[0]
    goal = model.encode_goal(frame, (10.0, 20.0, 370.0), frozenset({"latents", "proprio"}))
    assert goal.latents.shape == (1, 4, 384) and goal.proprio.shape == (1, 1, 10)
    assert torch.equal(goal.latents, model.encode_frames(frame[None]))
    goal_pose = torch.tensor([10.0, 20.0, 370.0])
    expected = model.embed_poses(model.pose_to_proprio(goal_pose)[None, None])
    assert torch.equal(goal.proprio, expected)
    with pytest.raises(ValueError):
        model.encode_goal(None, (0.0, 0.0, 0.0), frozenset({"latents"}))

    state = model.encode_context(context(model))
    actions = torch.randint(0, 19, (3, 10), generator=torch.Generator().manual_seed(2))
    rollout = model.rollout(state, actions, frozenset({"latents", "proprio"}))
    image = total_cost(CostWeights(image=1.0), rollout, goal)
    both = total_cost(CostWeights(image=1.0, proprio=1.0), rollout, goal)
    manual_image = ((goal.latents - rollout.latents[:, -1]) ** 2).mean(dim=(1, 2))
    manual_prop = ((goal.proprio[:, 0] - rollout.proprio[:, -1]) ** 2).mean(dim=1)
    assert torch.allclose(image, manual_image, rtol=1e-6)
    assert torch.allclose(both, manual_image + manual_prop, rtol=1e-6)


@pytest.mark.parametrize("count", [1, 3])
def test_planning_frames_reach_the_encoder_channels_last(
    model: DinoWM, monkeypatch, count: int
) -> None:
    """Planning frames keep the screen buffer's channels-last layout, one frame or several."""
    layouts = []
    original = DinoWM.encode_visual

    def spy(self, frames: torch.Tensor) -> torch.Tensor:
        layouts.append(frames.is_contiguous(memory_format=torch.channels_last))
        return original(self, frames)

    monkeypatch.setattr(DinoWM, "encode_visual", spy)
    model.encode_frames(frames_u8(count))
    assert layouts == [True]


def test_frame_transform_follows_the_config() -> None:
    torch.manual_seed(0)
    square = DinoWM(tiny_config(frame_transform="unit_square_resize"), STATS).eval()
    pixels = torch.from_numpy(frames_u8(1)).permute(0, 3, 1, 2)
    unit = pixels.float() / 255.0
    expected = F.interpolate(unit, size=(32, 32), mode="bilinear", antialias=True)
    assert torch.equal(square.frame_transform(unit), (expected - 0.5) / 0.5)


def test_checkpoint_round_trip(model: DinoWM, tmp_path: Path) -> None:
    path = save_checkpoint(tmp_path / "dino_wm.pt", model, step=7)
    ckpt = read_checkpoint(path)
    assert ckpt["method"] == "dino_wm" and ckpt["step"] == 7
    assert set(ckpt["frozen"]) == {"encoder"}
    assert ckpt["stats"]["pose_zscore"]["mean"] == STATS["pose_zscore"]["mean"]
    assert not any(k.startswith("encoder.") for k in ckpt["state_dict"])
    # The random test encoder is rebuilt from the same seed, so its fingerprint matches.
    torch.manual_seed(0)
    loaded = load_method(path)
    for key, value in model.checkpoint_state().items():
        assert torch.equal(loaded.state_dict()[key], value)
    assert torch.equal(loaded.pose_std, model.pose_std)
    torch.manual_seed(1)
    with pytest.raises(RuntimeError, match="frozen module"):
        load_method(path)


@pytest.mark.weights
def test_pretrained_encoder_position_embedding() -> None:
    """The DINOv2-style resampled grid (checksums of the paper's encoder)."""
    from jepath.nn.dinov2_patch import FrozenDinoV2Patches

    try:
        encoder = FrozenDinoV2Patches()
    except Exception as error:  # no network and no local copy of the weights
        pytest.skip(f"DINOv2 weights unavailable: {error}")
    pos = encoder.model.pos_embed.detach().double()
    assert math.isclose(pos.sum().item(), 6.579097506656879, rel_tol=0, abs_tol=1e-12)
    assert math.isclose(pos.abs().sum().item(), 309.6965856702861, rel_tol=0, abs_tol=1e-10)
    assert encoder.num_patches == 196 and encoder.embed_dim == 384
    assert sum(p.numel() for p in encoder.parameters()) == 21_605_760


def test_a_few_steps_on_the_sample(sample_root: Path) -> None:
    """Real PADoom clips through the release dataloader and its workers (frames at 32 x 32)."""
    cfg = tiny_config()
    dataset_cfg = to_plain(load_yaml("data", "pdoom"))
    dataset_cfg["root"] = str(sample_root)
    cfg["dataset"] = dataset_cfg
    stats = training_stats(dataset_cfg, DataSpec.from_config(cfg["data"]))
    torch.manual_seed(0)
    m = build_method(cfg, stats).train()
    assert m.checkpoint_stats()["pose_zscore"]["mean"] == stats["pose_zscore"]["mean"]
    dataset = build_dataset(dataset_cfg, m.data, "train", sample_fn=m.sample_fn)
    loader = build_dataloader(dataset, batch_size=4, num_workers=2)
    data = next(iter(loader))
    assert data["frames"].shape == (4, 4, 3, 32, 32) and data["proprio"].shape == (4, 4, 4)
    # Per clip in the workers vs per batch here: CPU kernels may take another vector width.
    torch.testing.assert_close(data["proprio"], m.pose_to_proprio(data["poses"]), rtol=0, atol=1e-6)
    (optimizer,) = m.configure_optimizers(cfg)
    losses = []
    for _ in range(4):
        loss, _ = m.training_step(data)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]


@pytest.mark.weights
@pytest.mark.parametrize(
    ("name", "transform"),
    [("pdoom", "unit_resize_crop"), ("adoom", "unit_square_resize"),
     ("procthor", "unit_resize_crop")],
)
def test_converted_paper_checkpoint(name: str, transform: str) -> None:
    """A converted checkpoint loads strictly, with the public encoder its fingerprint names."""
    path = REPO_ROOT / "checkpoints" / f"dino_wm_{name}.pt"
    if not path.exists():
        pytest.skip(f"{path} is not present")
    ckpt = read_checkpoint(path)
    assert ckpt["method"] == "dino_wm" and ckpt["step"] == 234_000
    assert len(ckpt["state_dict"]) == 73
    assert sum(v.numel() for v in ckpt["state_dict"].values()) == 20_122_850
    m = load_method(path)  # raises if the rebuilt encoder differs from the fingerprinted one
    assert m.cfg["data"]["frame_transform"] == transform and not m.training
    assert m.context_frames == 3 and m.cfg["planning"]["cost"] == {"image": 1.0}
