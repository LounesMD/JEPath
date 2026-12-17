"""Temporal Straightening: its heads, the curvature, the bf16 policy, training and planning.

Most tests build a tiny TS (random ViT-S weights at 28 pixels: 4 tokens per frame, a 1-layer
predictor) on the CPU; one trains it for a few steps on the shipped PADoom sample. Tests marked
``weights`` load the public DINOv2 weights and the converted paper checkpoints when present.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from jepath.checkpoint import read_checkpoint, save_checkpoint
from jepath.config import REPO_ROOT, load_yaml, to_plain
from jepath.data.dataloader import EpisodeIndex, build_dataloader, build_dataset, holdout_split
from jepath.data.spec import DataSpec
from jepath.data.stats import compute_pose_zscore, training_stats
from jepath.methods import build_method, load_method
from jepath.methods.base import Context
from jepath.methods.ts import AggregationHead, ChannelProjector, TemporalStraightening
from jepath.planning.costs import CostWeights, total_cost

STATS = {
    "pose_zscore": {
        "mean": [46.599998474121094, -118.6977767944336, -0.004479746334254742,
                 0.007910412736237049],
        "std": [430.8106079101562, 442.6471252441406, 0.7105000019073486, 0.7036390900611877],
    }
}


def tiny_config(**train: object) -> dict:
    """The paper recipe shrunk to run in a second on the CPU (4 tokens per frame, 1 layer)."""
    cfg = to_plain(load_yaml("methods", "ts"))
    cfg["model"]["encoder"].update(image_size=28, pretrained=False)
    cfg["model"]["projector"]["hidden_dim"] = 16
    cfg["model"]["aggregation_head"].update(hidden_dim=16, out_dim=8)
    cfg["model"]["predictor"].update(depth=1, heads=2, dim_head=8, mlp_dim=32)
    cfg["data"]["frame_size"] = [32, 32]
    cfg["train"].update(train)
    return cfg


@pytest.fixture(scope="module")
def model() -> TemporalStraightening:
    torch.manual_seed(0)
    return TemporalStraightening(tiny_config(), STATS).eval()


def frames_u8(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(n, 240, 320, 3), dtype=np.uint8)


def poses(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.stack(
        [rng.uniform(-700, 700, n), rng.uniform(-700, 700, n), rng.uniform(0, 360, n)], axis=1
    ).astype(np.float32)


def batch(model: TemporalStraightening, b: int = 2, seed: int = 0) -> dict[str, torch.Tensor]:
    """A batch of ``b`` clips as the dataloader delivers it (frames through the transform,
    ``proprio`` added by the model's ``sample_fn``)."""
    t = model.history + 1
    pixels = torch.from_numpy(frames_u8(b * t, seed)).permute(0, 3, 1, 2)
    frames = model.frame_transform(pixels).reshape(b, t, 3, 32, 32)
    actions = torch.randint(0, 19, (b, t), generator=torch.Generator().manual_seed(seed))
    pose = torch.from_numpy(poses(b * t, seed)).reshape(b, t, 3)
    clips = [
        model.sample_fn({"frames": frames[i], "actions": actions[i], "poses": pose[i]})
        for i in range(b)
    ]
    return torch.utils.data.default_collate(clips)


def without_dropout(model: TemporalStraightening) -> TemporalStraightening:
    m = copy.deepcopy(model).train()
    for module in m.modules():
        if isinstance(module, nn.Dropout):
            module.p = 0.0
    return m


# ----------------------------------------------------------------------------- the recipe
def test_paper_recipe_size() -> None:
    """The paper configuration: 28-channel tokens, 3,216,242 trained parameters in 93 tensors."""
    cfg = to_plain(load_yaml("methods", "ts"))
    cfg["model"]["encoder"]["pretrained"] = False
    torch.manual_seed(0)
    m = TemporalStraightening(cfg, STATS)
    sizes = {
        name: sum(p.numel() for p in getattr(m, name).parameters())
        for name in ("projector", "agg_head", "predictor", "proprio_encoder", "action_encoder")
    }
    assert sizes == {"projector": 677_976, "agg_head": 1_131_904, "predictor": 1_406_072,
                     "proprio_encoder": 70, "action_encoder": 220}
    assert sum(p.numel() for p in m.parameters() if p.requires_grad) == 3_216_242
    assert len(m.checkpoint_state()) == 93
    assert all(not p.requires_grad for p in m.encoder.parameters())
    assert m.visual_dim == 8 and m.predictor.pos_embedding.shape == (1, 588, 28)
    assert 0.9 <= m.predictor.pos_embedding.std().item() <= 1.1  # torch.randn, not 0.02
    drops = [d.p for d in m.predictor.modules() if isinstance(d, nn.Dropout)]
    assert len(drops) == 24 and set(drops) == {0.1}
    assert m.curvature_weight == 0.1 and m.bf16_autocast and m.context_frames == 3
    assert m.needs_context_poses  # the image cost plans with a pose-fed model
    assert m.provides == frozenset({"latents"}) and cfg["planning"]["cost"] == {"image": 1.0}
    assert m.data.val == {"source": "train_holdout", "fraction": 0.05, "seed": 42}
    assert isinstance(m.proprio_encoder.norm, nn.LayerNorm)
    assert isinstance(m.action_encoder.norm, nn.LayerNorm)


def test_recipe_is_dino_wm_plus_the_ts_parts() -> None:
    """Same backbone, predictor, embeddings, window and data order as DINO-WM."""
    ts = to_plain(load_yaml("methods", "ts"))
    dino = to_plain(load_yaml("methods", "dino_wm"))
    for key in ("encoder", "num_actions", "history", "proprio_embed_dim", "action_embed_dim",
                "predictor"):
        assert ts["model"][key] == dino["model"][key]
    assert {k: v for k, v in ts["data"].items() if k != "val"} == {
        k: v for k, v in dino["data"].items() if k != "val"
    }
    assert ts["planning"] == dino["planning"]
    assert (ts["optim"]["lr"], ts["optim"]["weight_decay"]) == (5e-4, 0.01)
    assert (ts["optim"]["head_lr"], ts["optim"]["head_weight_decay"]) == (1e-5, 0.0)
    assert ts["train"]["precision"] == "32"  # TS applies its own bf16 autocast
    assert ts["train"]["total_steps"] == 234_000 and ts["train"]["batch_size"] == 32


# ----------------------------------------------------------------------------- the heads
def test_projector_matches_a_manual_computation() -> None:
    torch.manual_seed(0)
    projector = ChannelProjector(in_dim=6, hidden_dim=5, out_dim=3)
    tokens = torch.randn(2, 9, 6)  # a 3 x 3 grid, tokens row by row
    grid = tokens.reshape(2, 3, 3, 6).permute(0, 3, 1, 2)
    convs, norms = projector.conv_layers, projector.layer_norm_layers
    x = norms[0](convs[0](grid).permute(0, 2, 3, 1)).permute(0, 3, 1, 2).relu()
    x = norms[1](convs[1](x).permute(0, 2, 3, 1))
    torch.testing.assert_close(projector(tokens), x.reshape(2, 9, 3), rtol=0, atol=1e-6)
    assert set(projector.state_dict()) == {
        f"{layer}.{i}.{p}" for layer in ("conv_layers", "layer_norm_layers") for i in (0, 1)
        for p in ("weight", "bias")
    }


def test_aggregation_head_flattens_token_after_token() -> None:
    head = AggregationHead(in_dim=4 * 3, hidden_dim=12, out_dim=2)
    with torch.no_grad():
        first = head.mlp[0]
        first.weight.copy_(torch.eye(12))
        first.bias.zero_()
    tokens = torch.arange(12.0).reshape(1, 4, 3)
    hidden = head.mlp[1](head.mlp[0](tokens.flatten(1)))
    assert torch.equal(hidden[0], torch.arange(12.0))  # index p * 3 + d
    assert head(tokens).shape == (1, 2)


class FirstToken(nn.Module):
    """Stand-in aggregation head: the first token of each frame, unchanged."""

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return tokens[:, 0]


def curvature_of(model: TemporalStraightening, points: list[list[list[float]]]) -> torch.Tensor:
    """Curvature of pooled trajectories given directly as points ``(B, T, E)``."""
    m = copy.deepcopy(model)
    m.agg_head = FirstToken()
    visual = torch.tensor(points, requires_grad=True)[:, :, None, :]
    return m.curvature(visual)


def test_curvature_values(model: TemporalStraightening) -> None:
    straight = [[[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]]
    assert curvature_of(model, straight).item() == pytest.approx(0.0, abs=1e-6)
    back_and_forth = [[[0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [1.0, 0.0]]]
    assert curvature_of(model, back_and_forth).item() == pytest.approx(2.0)
    right_angle = [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [1.0, 2.0]]]
    assert curvature_of(model, right_angle).item() == pytest.approx(0.5)  # pairs: 1 and 0


def test_curvature_skips_static_steps(model: TemporalStraightening) -> None:
    """Step pairs with a step of length <= 1e-6 are left out of the mean, over the batch."""
    clips = [
        [[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 0.0]],  # pair 1 static; pair 2 reverses: 2
        [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],  # fully static
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [1.0, 1.0]],  # pair 1: 1; pair 2 static
    ]
    assert curvature_of(model, clips).item() == pytest.approx(1.5)


def test_static_clips_give_a_connected_zero(model: TemporalStraightening) -> None:
    curvature = curvature_of(model, [[[2.0, 1.0]] * 4, [[0.0, 3.0]] * 4])
    assert curvature.item() == 0.0 and curvature.requires_grad
    m = without_dropout(model)
    data = batch(m)
    data["frames"] = data["frames"][:, :1].expand(-1, 4, -1, -1, -1).contiguous()
    z = m.encode_window(data)
    loss = m.curvature(z[..., : m.visual_dim])
    loss.backward()
    assert loss.item() == 0.0
    assert all(p.grad is not None and not p.grad.any() for p in m.agg_head.parameters())


# ----------------------------------------------------------------------------- training
def test_training_step_terms_and_gradient_routing(model: TemporalStraightening) -> None:
    m = without_dropout(model)
    m.bf16_autocast = False
    data = batch(m)
    loss, logs = m.training_step(data)
    assert set(logs) == {"loss_latent", "loss_proprio", "loss_prediction", "curvature"}
    expected = logs["loss_prediction"] + 0.1 * logs["curvature"]
    assert torch.isfinite(loss) and torch.allclose(loss, expected, rtol=1e-6)

    z = m.encode_window(data)
    assert z.shape == (2, 4, 4, 8 + 20)
    m.curvature(z[..., :8]).backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in m.agg_head.parameters())
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in m.projector.parameters())
    assert all(p.grad is None for p in m.predictor.parameters())
    for embedding in (m.proprio_encoder, m.action_encoder):  # sliced out of the fused tokens
        assert all(p.grad is not None and not p.grad.any() for p in embedding.parameters())

    m.zero_grad(set_to_none=True)
    m.prediction_loss(m.encode_window(data))[0].backward()
    assert all(p.grad is None for p in m.agg_head.parameters())
    for module in (m.projector, m.predictor, m.proprio_encoder, m.action_encoder):
        assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
    assert all(p.grad is None for p in m.encoder.parameters())


def dtype_spy(m: TemporalStraightening) -> dict[str, set]:
    """Output dtypes of one layer of each network, recorded at every call."""
    seen: dict[str, set] = {}

    def spy(name: str):
        return lambda module, args, out: seen.setdefault(name, set()).add(out.dtype)

    for name, module in (("qkv", m.predictor.transformer.layers[0][0].to_qkv),
                         ("projector", m.projector.conv_layers[0]),
                         ("pose", m.proprio_encoder.patch_embed),
                         ("agg", m.agg_head.mlp[0])):
        module.register_forward_hook(spy(name))
    return seen


@pytest.mark.gpu
def test_bf16_in_training_float32_in_planning(model: TemporalStraightening) -> None:
    """On CUDA: the networks under bf16 autocast inside training_step, the aggregation head in
    float32; the planning calls stay float32."""
    m = without_dropout(model).cuda()
    assert m.bf16_autocast
    seen = dtype_spy(m)
    loss, _ = m.training_step({k: v.cuda() for k, v in batch(m).items()})
    assert seen == {"qkv": {torch.bfloat16}, "projector": {torch.bfloat16},
                    "pose": {torch.bfloat16}, "agg": {torch.float32}}
    assert loss.dtype == torch.float32 and torch.isfinite(loss)

    seen.clear()
    m.eval()
    state = m.encode_context(context(m))
    m.rollout(state, torch.zeros(3, 2, dtype=torch.long, device="cuda"), frozenset({"latents"}))
    assert seen == {"qkv": {torch.float32}, "projector": {torch.float32},
                    "pose": {torch.float32}}


def test_float32_training_on_the_cpu(model: TemporalStraightening) -> None:
    m = without_dropout(model)
    assert m.bf16_autocast
    seen = dtype_spy(m)
    m.training_step(batch(m))
    assert all(dtypes == {torch.float32} for dtypes in seen.values()) and len(seen) == 4


def test_optimizer_groups(model: TemporalStraightening) -> None:
    """One AdamW, three groups: predictor; action + pose embeddings; projector + head."""
    (opt,) = model.configure_optimizers(model.cfg)
    assert isinstance(opt, torch.optim.AdamW) and len(opt.param_groups) == 3
    predictor, embeddings, heads = opt.param_groups

    def ids(module: nn.Module) -> list[int]:
        return [id(p) for p in module.parameters()]

    assert [id(p) for p in predictor["params"]] == ids(model.predictor)
    assert [id(p) for p in embeddings["params"]] == ids(model.action_encoder) + ids(
        model.proprio_encoder
    )
    assert [id(p) for p in heads["params"]] == ids(model.projector) + ids(model.agg_head)
    assert (predictor["lr"], predictor["weight_decay"]) == (5e-4, 0.01)
    assert (embeddings["lr"], embeddings["weight_decay"]) == (5e-4, 0.01)
    assert (heads["lr"], heads["weight_decay"]) == (1e-5, 0.0)
    assert all(g["betas"] == (0.9, 0.999) and g["eps"] == 1e-8 for g in opt.param_groups)
    trained = {id(p) for p in model.parameters() if p.requires_grad}
    assert {id(p) for g in opt.param_groups for p in g["params"]} == trained


# ----------------------------------------------------------------------------- planning
def context(model: TemporalStraightening, k: int = 3, seed: int = 0) -> Context:
    return Context(
        frames=frames_u8(k, seed),
        actions=np.arange(k - 1, dtype=np.int64),
        poses=poses(k, seed),
    )


def test_rollout_goal_and_cost(model: TemporalStraightening) -> None:
    state = model.encode_context(context(model))
    assert state.visual.shape == (3, 4, 8) and state.proprio.shape == (3, 4)
    actions = torch.randint(0, 19, (5, 4), generator=torch.Generator().manual_seed(1))
    out = model.rollout(state, actions, frozenset({"latents"}))
    assert out.latents.shape == (5, 5, 4, 8) and out.proprio is None
    with pytest.raises(ValueError):
        model.rollout(state, actions, frozenset({"latents", "proprio"}))
    goal = model.encode_goal(frames_u8(1, 5)[0], (0.0, 0.0, 90.0), frozenset({"latents"}))
    assert goal.latents.shape == (1, 4, 8)
    cost = total_cost(CostWeights(image=1.0), out, goal)
    expected = ((out.latents[:, -1] - goal.latents) ** 2).mean(dim=(1, 2))
    assert cost.shape == (5,) and torch.allclose(cost, expected)


def test_checkpoint_round_trip(model: TemporalStraightening, tmp_path: Path) -> None:
    path = save_checkpoint(tmp_path / "ts.pt", model, step=11)
    ckpt = read_checkpoint(path)
    assert ckpt["method"] == "ts" and ckpt["step"] == 11 and set(ckpt["frozen"]) == {"encoder"}
    assert ckpt["stats"]["pose_zscore"]["mean"] == STATS["pose_zscore"]["mean"]
    assert not any(k.startswith("encoder.") for k in ckpt["state_dict"])
    assert any(k.startswith("agg_head.") for k in ckpt["state_dict"])
    torch.manual_seed(0)  # the random test encoder is rebuilt from the same seed
    loaded = load_method(path)
    assert isinstance(loaded, TemporalStraightening) and not loaded.training
    for key, value in model.checkpoint_state().items():
        assert torch.equal(loaded.state_dict()[key], value)


def test_a_few_steps_on_the_sample(sample_root: Path) -> None:
    """Real PADoom clips through the release dataloader and its workers (frames at 32 x 32):
    the 95% episode holdout, its own pose z-score, and a decreasing loss under bf16."""
    cfg = tiny_config()
    dataset_cfg = to_plain(load_yaml("data", "pdoom"))
    dataset_cfg["root"] = str(sample_root)
    cfg["dataset"] = dataset_cfg
    spec = DataSpec.from_config(cfg["data"])
    stats = training_stats(dataset_cfg, spec)
    index = EpisodeIndex.load(sample_root / "perspective_train")
    train_eps, _ = holdout_split(index.num_episodes, 0.05, 42)
    assert stats["pose_zscore"]["mean"] == compute_pose_zscore(index, train_eps)["mean"]
    torch.manual_seed(0)
    m = build_method(cfg, stats).train()
    dataset = build_dataset(dataset_cfg, m.data, "train", sample_fn=m.sample_fn)
    assert sorted({int(e) for e in dataset.windows[:, 0]}) == sorted(train_eps)
    data = next(iter(build_dataloader(dataset, batch_size=4, num_workers=2)))
    assert data["frames"].shape == (4, 4, 3, 32, 32) and data["proprio"].shape == (4, 4, 4)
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
    ("name", "transform", "step"),
    [("pdoom", "unit_resize_crop", 234_001), ("adoom", "unit_square_resize", 234_000)],
)
def test_converted_paper_checkpoint(name: str, transform: str, step: int) -> None:
    """A converted checkpoint loads strictly, with the public encoder its fingerprint names."""
    path = REPO_ROOT / "checkpoints" / f"ts_{name}.pt"
    if not path.exists():
        pytest.skip(f"{path} is not present")
    ckpt = read_checkpoint(path)
    assert ckpt["method"] == "ts" and ckpt["step"] == step and len(ckpt["state_dict"]) == 93
    assert sum(v.numel() for v in ckpt["state_dict"].values()) == 3_216_242
    m = load_method(path)  # raises if the rebuilt encoder differs from the fingerprinted one
    assert m.cfg["data"]["frame_transform"] == transform and not m.training
    assert m.context_frames == 3 and m.cfg["planning"]["cost"] == {"image": 1.0}
    goal = m.encode_goal(frames_u8(1)[0], (0.0, 0.0, 0.0), frozenset({"latents"}))
    assert goal.latents.shape == (1, 196, 8) and torch.isfinite(goal.latents).all()
