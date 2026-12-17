"""The causal AdaLN-Zero predictor and its key / value cache (tiny random models, CPU)."""

from __future__ import annotations

import math

import pytest
import torch

from jepath.nn.kv_cache import KVCache
from jepath.nn.predictor import CausalAdaLNPredictor, block_causal_mask

INPUT_DIM, WIDTH, ACTIONS = 16, 32, 5


def make(slot: str, seed: int = 0, randomize: bool = True) -> CausalAdaLNPredictor:
    """A 2-block predictor; ``randomize`` moves the zero-initialised modulation off zero."""
    torch.manual_seed(seed)
    model = CausalAdaLNPredictor(
        input_dim=INPUT_DIM,
        width=WIDTH,
        depth=2,
        heads=4,
        frame_tokens=7 if slot == "cls" else 6,
        num_actions=ACTIONS,
        slot=slot,
        head_dim=4 if slot == "cls" else WIDTH,
        pose_dim=None if slot == "cls" else 4,
        fp32_head=slot == "pose",
    )
    if randomize:
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.add_(0.05 * torch.randn_like(parameter))
    return model.eval()


def inputs(model: CausalAdaLNPredictor, batch: int = 2, frames: int = 4, seed: int = 1) -> dict:
    generator = torch.Generator().manual_seed(seed)
    tokens = torch.randn(batch, frames * model.frame_tokens, INPUT_DIM, generator=generator)
    actions = torch.randint(0, ACTIONS, (batch, frames), generator=generator)
    out = {"tokens": tokens, "actions": actions}
    if model.slot == "pose":
        poses = torch.randn(batch, frames, 4, generator=generator)
        out["pose_tokens"] = model.embed_poses(poses)
    return out


def run(model: CausalAdaLNPredictor, data: dict, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
    return model(data["tokens"], data["actions"], pose_tokens=data.get("pose_tokens"), **kwargs)


def test_block_causal_mask():
    mask = block_causal_mask(3, 2, torch.device("cpu"))
    expected = torch.tensor([[1, 1, 0, 0, 0, 0]] * 2 + [[1, 1, 1, 1, 0, 0]] * 2 + [[1] * 6] * 2)
    assert torch.equal(mask, expected.bool())


@pytest.mark.parametrize("slot", ["cls", "pose"])
def test_shapes(slot):
    model = make(slot)
    data = inputs(model, batch=3, frames=5)
    tokens, head = run(model, data)
    assert tokens.shape == (3, 5 * model.frame_tokens, INPUT_DIM)
    assert head.shape == (3, 5, 4 if slot == "cls" else WIDTH)
    assert model.stride == 7


@pytest.mark.parametrize("slot", ["cls", "pose"])
def test_fresh_predictor_ignores_the_actions(slot):
    """AdaLN-Zero: every freshly initialised block is the identity, whatever the action."""
    model = make(slot, randomize=False)
    data = inputs(model)
    other = dict(data, actions=(data["actions"] + 1) % ACTIONS)
    first, second = run(model, data), run(model, other)
    assert torch.equal(first[0], second[0]) and torch.equal(first[1], second[1])
    for block in model.blocks:
        assert not block.modulation.weight.any() and not block.modulation.bias.any()


def test_initialisation():
    model = make("cls", randomize=False)
    for linear in [m for m in model.modules() if isinstance(m, torch.nn.Linear)]:
        assert not linear.bias.any()
    for depth, block in enumerate(model.blocks, start=1):
        for weight in (block.attn.proj.weight.detach(), block.mlp.fc2.weight.detach()):
            assert weight.abs().max() <= 2.0 / math.sqrt(2.0 * depth)  # truncated at 2, rescaled
            assert weight.std().item() == pytest.approx(0.02 / math.sqrt(2.0 * depth), rel=0.15)
    assert model.embed.weight.detach().std().item() == pytest.approx(0.02, rel=0.1)
    again = make("cls", randomize=False)
    pairs = zip(model.state_dict().values(), again.state_dict().values())
    assert all(torch.equal(a, b) for a, b in pairs)


@pytest.mark.parametrize("slot", ["cls", "pose"])
def test_block_causality(slot):
    """A frame or an action at time t changes the predictions of frames >= t only."""
    model = make(slot)
    data = inputs(model, frames=4)
    tokens, head = run(model, data)
    n = model.frame_tokens
    changed_frame = dict(data, tokens=data["tokens"].clone())
    changed_frame["tokens"][:, 2 * n : 3 * n] += 1.0
    changed_action = dict(data, actions=data["actions"].clone())
    changed_action["actions"][:, 2] = (changed_action["actions"][:, 2] + 1) % ACTIONS
    for changed in (changed_frame, changed_action):
        tokens2, head2 = run(model, changed)
        assert torch.equal(tokens[:, : 2 * n], tokens2[:, : 2 * n])
        assert torch.equal(head[:, :2], head2[:, :2])
        assert not torch.equal(tokens[:, 2 * n :], tokens2[:, 2 * n :])


@pytest.mark.parametrize("slot", ["cls", "pose"])
def test_cache_matches_full_recomputation(slot):
    """Prefill the context, then one frame per call: same outputs as running the whole sequence."""
    model = make(slot)
    context, total = 3, 7  # longer than any training clip of this toy: no positional embedding
    data = inputs(model, frames=total)
    n = model.frame_tokens
    full_tokens, full_head = run(model, data)
    cache = model.make_cache()
    with torch.no_grad():
        prefix = {
            "tokens": data["tokens"][:, : context * n],
            "actions": data["actions"][:, :context],
        }
        if slot == "pose":
            prefix["pose_tokens"] = data["pose_tokens"][:, :context]
        pieces = [run(model, prefix, cache=cache)]
        for t in range(context, total):
            step = {
                "tokens": data["tokens"][:, t * n : (t + 1) * n],
                "actions": data["actions"][:, t : t + 1],
            }
            if slot == "pose":
                step["pose_tokens"] = data["pose_tokens"][:, t : t + 1]
            pieces.append(run(model, step, cache=cache))
    assert cache.frames == total
    tokens = torch.cat([p[0] for p in pieces], dim=1)
    head = torch.cat([p[1] for p in pieces], dim=1)
    torch.testing.assert_close(tokens, full_tokens, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(head, full_head, rtol=1e-5, atol=1e-5)


def test_cache_refuses_training():
    model = make("cls").train()
    data = inputs(model)
    with pytest.raises(RuntimeError, match="eval"):
        run(model, data, cache=model.make_cache())
    model.eval()
    with pytest.raises(RuntimeError, match="inference only"):
        run(model, data, cache=model.make_cache())  # gradients enabled, parameters require grad


def test_inconsistent_cache_is_refused():
    cache = KVCache(num_layers=2, frame_tokens=3)
    cache.update(0, torch.zeros(1, 1, 3, 2), torch.zeros(1, 1, 3, 2))
    with pytest.raises(RuntimeError, match="inconsistent"):
        cache.frames
    with pytest.raises(ValueError):
        KVCache(num_layers=0, frame_tokens=3)


def test_pose_tokens_are_checked():
    pose = make("pose")
    data = inputs(pose)
    with pytest.raises(ValueError, match="pose_tokens"):
        pose(data["tokens"], data["actions"])
    cls = make("cls")
    data = inputs(cls)
    with pytest.raises(ValueError, match="no pose token"):
        cls(data["tokens"], data["actions"], pose_tokens=torch.zeros(2, 4, 1, WIDTH))
    with pytest.raises(ValueError, match="actions"):
        cls(data["tokens"], data["actions"][:, :-1])
    with pytest.raises(ValueError, match="only a predictor"):
        cls.embed_poses(torch.zeros(1, 1, 4))


@pytest.mark.parametrize("slot", ["cls", "pose"])
def test_head_precision_under_autocast(slot):
    """The JEPath head follows the autocast (bf16); the JEPA-WM head stays float32."""
    model = make(slot)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        data = inputs(model)  # pose tokens embedded inside the autocast region, as in training
        tokens, head = run(model, data)
    assert tokens.dtype == torch.bfloat16
    assert head.dtype == (torch.bfloat16 if slot == "cls" else torch.float32)
    if slot == "pose":
        assert data["pose_tokens"].dtype == torch.bfloat16
