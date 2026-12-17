"""The training loop of ``train_world_model.py`` on a toy world model and synthetic clips (CPU).

The toy model, the in-memory dataset and the plain ``DataLoader`` stand in for a method of
``jepath/methods`` and for ``jepath/data``: they replace the names the loop calls
(``build_method``, ``training_stats``, ``build_dataset``, ``build_dataloader``).
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any, Mapping, Optional

import pytest
import torch
import torch.nn.functional as F
import yaml
from lightning.fabric import Fabric
from lightning.fabric.wrappers import _FabricModule
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset, DistributedSampler

import train_world_model as twm
from jepath.checkpoint import read_checkpoint
from jepath.methods.base import WorldModel

REPO = Path(__file__).resolve().parents[1]
DIM, ACTIONS, CLIP = 6, 19, 4


class ToyWorldModel(WorldModel):
    """Predicts the next frame vector from the current one and the action; reads the poses."""

    name = "toy"
    frozen_modules = ("encoder",)

    def __init__(self, cfg: Mapping[str, Any], stats: Optional[Mapping[str, Any]] = None) -> None:
        super().__init__(cfg, stats)
        self.encoder = nn.Linear(DIM, DIM)
        self.encoder.requires_grad_(False)
        self.predictor = nn.Linear(DIM + ACTIONS, DIM)
        self.motion = nn.Linear(DIM, 3)
        self.seen: list[int] = []
        self.pose_dtypes: list[torch.dtype] = []
        self.optimizer_steps = 0

    def training_step(self, batch: Mapping[str, Tensor]) -> tuple[Tensor, dict[str, Tensor]]:
        if self.training:
            self.seen += batch["index" if "index" in batch else "episode"].tolist()
            self.pose_dtypes.append(batch["poses"].dtype)
        latents = self.encoder(self.features(batch["frames"]))
        actions = F.one_hot(batch["actions"][:, :-1], ACTIONS).float()
        predicted = self.predictor(torch.cat([latents[:, :-1], actions], dim=-1))
        loss_latent = F.mse_loss(predicted, latents[:, 1:])
        motion = (batch["poses"][:, 1:] - batch["poses"][:, :-1]) / 100.0
        loss_motion = F.mse_loss(self.motion(predicted), motion)
        loss = loss_latent + loss_motion
        return loss, {"loss_latent": loss_latent.detach(), "loss_motion": loss_motion.detach()}

    def features(self, frames: Tensor) -> Tensor:
        return frames

    def on_after_optimizer_step(self) -> None:
        self.optimizer_steps += 1


class PixelToyWorldModel(ToyWorldModel):
    """The toy on real uint8 clips ``(B, T, 3, H, W)``: a frame is pooled into ``DIM`` values."""

    def features(self, frames: Tensor) -> Tensor:
        pooled = F.adaptive_avg_pool2d(frames.flatten(0, 1).float() / 255.0, (1, 2))
        return pooled.reshape(*frames.shape[:2], DIM)


class ToyClips(Dataset):
    """``size`` fixed clips; item ``i`` is a pure function of ``i``."""

    def __init__(self, size: int, offset: int = 0) -> None:
        self.size, self.offset = size, offset

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, i: int) -> dict[str, Tensor]:
        g = torch.Generator().manual_seed(1000 + self.offset + i)
        frames = torch.randn(CLIP, DIM, generator=g)
        frames = frames.cumsum(0) * 0.3
        return {
            "frames": frames,
            "actions": torch.randint(0, ACTIONS, (CLIP,), generator=g),
            "poses": (1437.27 + torch.randn(CLIP, 3, generator=g) * 50).float(),
            "index": torch.tensor(self.offset + i),
        }


def toy_config(tmp: Path, **train: Any) -> dict[str, Any]:
    cfg = {
        "method": "toy",
        "model": {},
        "data": {"regime": "random_window", "clip_len": CLIP},
        "optim": {
            "lr": 0.05,
            "betas": [0.9, 0.95],
            "eps": 1e-8,
            "weight_decay": 0.01,
            "grad_clip_norm": 1.0,
        },
        "schedule": {
            "warmup_steps": 3,
            "decay_start_step": 8,
            "decay_steps": 6,
            "final_factor": 0.1,
        },
        "train": {
            "accelerator": "cpu",
            "devices": 1,
            "seed": 7,
            "precision": "32",
            "matmul_precision": "highest",
            "total_steps": 12,
            "batch_size": 8,
            "per_device_batch_size": 4,
            "num_workers": 0,
            "log_every_steps": 1,
            "val_every_steps": 0,
            "val_every_epoch": False,
            "val_reduction": "clip",
            "save_steps": [],
            "resume_every_steps": 0,
        },
        "dataset": {"root": str(tmp), "stats_file": "stats.json", "size": 40, "val_size": 0},
    }
    cfg["train"].update(train)
    return cfg


class Hooks:
    """Install the toy in place of the method registry and of the data stack."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.models: list[ToyWorldModel] = []

        def build_method(cfg: Mapping[str, Any], stats: Any) -> ToyWorldModel:
            self.models.append(ToyWorldModel(cfg, stats))
            return self.models[-1]

        monkeypatch.setattr(twm, "build_method", build_method)
        monkeypatch.setattr(twm, "training_stats", lambda cfg, spec: {})
        monkeypatch.setattr(twm, "build_dataset", toy_dataset)
        monkeypatch.setattr(twm, "build_dataloader", toy_loader)

    @property
    def model(self) -> ToyWorldModel:
        return self.models[-1]


def toy_dataset(dataset_cfg, spec, split, *, sample_fn=None):  # noqa: ANN001, ANN201
    if split == "val":
        return ToyClips(dataset_cfg["val_size"], offset=10_000)
    return ToyClips(dataset_cfg["size"])


def toy_loader(
    dataset, *, batch_size, num_workers, sampler=None, drop_last=False
):  # noqa: ANN001, ANN201
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        drop_last=drop_last,
        num_workers=num_workers,
    )


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def trained_state(model: nn.Module) -> dict[str, Tensor]:
    return {k: v.clone() for k, v in model.state_dict().items() if not k.startswith("encoder.")}


# --------------------------------------------------------------------------- configuration
def test_check_config_refusals(tmp_path: Path) -> None:
    cfg = toy_config(tmp_path)
    twm.check_config(cfg)
    bad = toy_config(tmp_path)
    del bad["train"]["resume_every_steps"]
    with pytest.raises(KeyError, match="resume_every_steps"):
        twm.check_config(bad)
    with pytest.raises(ValueError, match="precision"):
        twm.check_config(toy_config(tmp_path, precision="16-mixed"))
    twm.check_config(toy_config(tmp_path, precision=32))  # what `train.precision=32` parses to
    with pytest.raises(ValueError, match="multiple"):
        twm.check_config(toy_config(tmp_path, batch_size=10, per_device_batch_size=4))
    assert twm.accumulation(64, 16, 1) == 4 and twm.accumulation(64, 16, 4) == 1
    assert not twm.every(5, 0) and twm.every(10, 5) and not twm.every(11, 5)


def test_load_run_config_merges_dataset_and_refuses_unknown_keys(tmp_path: Path) -> None:
    cfg = toy_config(tmp_path)
    dataset = cfg.pop("dataset")
    (tmp_path / "m.yaml").write_text(yaml.safe_dump(cfg))
    (tmp_path / "d.yaml").write_text(yaml.safe_dump(dataset))
    merged = twm.load_run_config(
        str(tmp_path / "m.yaml"),
        str(tmp_path / "d.yaml"),
        ["train.devices=2", "dataset.root=/elsewhere"],
    )
    assert merged["train"]["devices"] == 2 and merged["dataset"]["root"] == "/elsewhere"
    assert merged["train"]["batch_size"] == 8 and isinstance(merged, dict)
    with pytest.raises(Exception, match="trian"):
        twm.load_run_config(str(tmp_path / "m.yaml"), str(tmp_path / "d.yaml"), ["trian.devices=2"])


def test_a_training_set_smaller_than_one_step_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without the check the loop would run empty epochs forever."""
    Hooks(monkeypatch)
    cfg = toy_config(tmp_path, batch_size=16, per_device_batch_size=8)
    cfg["dataset"]["size"] = 12  # one micro-batch of 8 per epoch, two needed per step
    with pytest.raises(ValueError, match="do not fill one optimizer step of 16"):
        twm.train(cfg, tmp_path / "run")


def test_command_line_takes_overrides_around_the_flags() -> None:
    args = twm.parse_args(["--method", "jepath", "--dataset", "pdoom", "dataset.root=/data",
                           "--out", "runs/x", "train.devices=1", "train.total_steps=20"])
    assert args.method == "jepath" and args.dataset == "pdoom" and args.out == Path("runs/x")
    assert args.overrides == ["dataset.root=/data", "train.devices=1", "train.total_steps=20"]


def test_command_line_defaults_and_the_top_down_crop() -> None:
    from jepath.config import load_run_config

    cfg = load_run_config("jepath", "adoom", ["dataset.root=/data"])
    assert twm.default_out("jepath", cfg) == Path("runs/jepath_adoom_s84925")
    for method in ("dino_wm", "ts"):  # the paper's top-down recipe squashes the map, never crops
        with pytest.raises(SystemExit, match="unit_square_resize"):
            twm.main(["--method", method, "--dataset", "adoom", "dataset.root=/nonexistent"])


# --------------------------------------------------------------------------- sampling (E9)
def test_epoch_order_is_the_distributed_sampler_order() -> None:
    n, world, seed = 29250, 4, 84925
    for epoch in (0, 1):
        ranks = []
        for rank in range(world):
            ours = twm.EpochOrder(n, shuffle=True, seed=seed, rank=rank, world_size=world)
            ours.epoch = epoch
            ref = DistributedSampler(
                range(n), num_replicas=world, rank=rank, shuffle=True, seed=seed
            )
            ref.set_epoch(epoch)
            assert list(ours) == list(ref) and len(ours) == 7313
            assert len(ours) // 16 == 457  # batches of 16 per rank, last one dropped
            ranks.append(list(ours))
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed + epoch)).tolist()
        padded = perm + perm[:2]
        assert ranks[2] == padded[2::4]
        # One device, 16 x accumulate 4: same SET of episodes per optimizer step as 4 x 16.
        single = twm.EpochOrder(n, shuffle=True, seed=seed, rank=0, world_size=1)
        single.epoch = epoch
        alone = list(single)
        assert len(alone) // 16 == 1828 and len(alone) // 16 // 4 == 457
        for k in (0, 1, 456):
            together = {i for r in ranks for i in r[16 * k : 16 * k + 16]}
            assert set(alone[64 * k : 64 * k + 64]) == together


def test_epoch_order_without_shuffle_and_resume_offset() -> None:
    order = twm.EpochOrder(10, shuffle=False, seed=0, rank=1, world_size=4)
    assert list(order) == [1, 5, 9] and len(order) == 3  # padded with items 0 and 1
    order = twm.EpochOrder(10, shuffle=True, seed=3, rank=0, world_size=1)
    order.epoch = 2
    full = list(order)
    order.start = 4
    assert list(order) == full[4:] and len(order) == 6
    assert not hasattr(order, "set_epoch")  # Fabric would overwrite the epoch otherwise
    order.start = 12  # 3 batches of 4 read, the last one partial: the epoch is over
    assert list(order) == [] and len(order) == 0


# --------------------------------------------------------------------------- the loop
def test_loss_decreases_and_steps_are_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hooks = Hooks(monkeypatch)
    cfg = toy_config(tmp_path, total_steps=40)
    cfg["schedule"] = None
    final = twm.train(cfg, tmp_path / "run")
    rows = read_csv(tmp_path / "run" / "train.csv")
    assert [int(r["step"]) for r in rows] == list(range(40))
    # The latent target is learnable; the toy motion target is mostly noise.
    latent = [float(r["loss_latent"]) for r in rows]
    assert sum(latent[-5:]) < 0.7 * sum(latent[:5])
    # 40 clips, 4 per micro-batch, 2 micro-batches per step: 5 steps per epoch.
    assert hooks.model.optimizer_steps == 40
    assert len(hooks.model.seen) == 40 * 8
    assert [int(r["epoch"]) for r in rows[::5]] == list(range(8))
    for epoch in range(8):
        assert sorted(hooks.model.seen[epoch * 40 : epoch * 40 + 40]) == list(range(40))
    assert final.exists() and read_checkpoint(final)["step"] == 40


def test_schedule_is_applied_per_optimizer_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    Hooks(monkeypatch)
    cfg = toy_config(tmp_path)
    twm.train(cfg, tmp_path / "run")
    lrs = [float(r["lr"]) for r in read_csv(tmp_path / "run" / "train.csv")]
    expected = [0.05 * twm.schedule_factor(g, cfg["schedule"]) for g in range(12)]
    assert lrs == expected and lrs[0] == 0.0


def manual_reference(cfg: dict[str, Any], items: int, steps: int) -> dict[str, Tensor]:
    """The update rule by hand: per-step item sets, loss / accumulate, leftovers dropped."""
    torch.manual_seed(cfg["train"]["seed"])
    model = ToyWorldModel(cfg)
    opt = model.configure_optimizers(cfg)[0]
    data = ToyClips(items)
    t = cfg["train"]
    per, acc = t["per_device_batch_size"], t["batch_size"] // t["per_device_batch_size"]
    step, epoch = 0, 0
    while step < steps:
        order = twm.EpochOrder(items, shuffle=True, seed=t["seed"], rank=0, world_size=1)
        order.epoch = epoch
        idx = list(order)
        micro = [idx[i : i + per] for i in range(0, len(idx) - per + 1, per)]
        for w in range(len(micro) // acc):
            if step == steps:
                break
            opt.zero_grad(set_to_none=True)
            for m in micro[w * acc : (w + 1) * acc]:
                batch = torch.utils.data.default_collate([data[i] for i in m])
                (model.training_step(batch)[0] / acc).backward()
            for group in opt.param_groups:
                group["lr"] = 0.05 * twm.schedule_factor(step, cfg["schedule"])
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            step += 1
        epoch += 1
    return trained_state(model)


def test_accumulation_and_dropped_leftovers_match_the_hand_written_rule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 10 clips, 1 per micro-batch, 4 micro-batches per step: 2 steps per epoch, 2 clips left over.
    hooks = Hooks(monkeypatch)
    cfg = toy_config(tmp_path, batch_size=4, per_device_batch_size=1, total_steps=5)
    cfg["dataset"]["size"] = 10
    twm.train(cfg, tmp_path / "run")
    assert hooks.model.optimizer_steps == 5
    assert len(hooks.model.seen) == 10 + 10 + 4  # epochs 0 and 1 read every clip, epoch 2 four
    reference = manual_reference(cfg, items=10, steps=5)
    got = trained_state(hooks.model)
    assert all(torch.equal(got[k], reference[k]) for k in reference)


def test_effective_batch_is_independent_of_the_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hooks = Hooks(monkeypatch)
    twm.train(toy_config(tmp_path, per_device_batch_size=8, total_steps=6), tmp_path / "a")
    whole = trained_state(hooks.model)
    twm.train(toy_config(tmp_path, per_device_batch_size=2, total_steps=6), tmp_path / "b")
    split = trained_state(hooks.model)
    for k in whole:
        torch.testing.assert_close(split[k], whole[k], rtol=1e-5, atol=1e-6)


def test_checkpoints_are_plain_and_reloadable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hooks = Hooks(monkeypatch)
    cfg = toy_config(tmp_path, save_steps=[5], total_steps=8)
    final = twm.train(cfg, tmp_path / "run")
    ckpts = sorted((tmp_path / "run" / "checkpoints").glob("*.pt"))
    assert [p.name for p in ckpts] == ["step_0000005.pt", "step_0000008.pt"] and final == ckpts[-1]
    ckpt = torch.load(final, map_location="cpu", weights_only=True)
    assert ckpt["format"] == 1 and ckpt["method"] == "toy" and ckpt["step"] == 8
    assert not any(k.startswith("encoder.") for k in ckpt["state_dict"])
    assert ckpt["config"]["train"]["total_steps"] == 8 and ckpt["frozen"]["encoder"]
    fresh = ToyWorldModel(ckpt["config"], ckpt["stats"])
    fresh.load_checkpoint_state(ckpt["state_dict"])
    assert all(
        torch.equal(v, trained_state(hooks.model)[k]) for k, v in trained_state(fresh).items()
    )
    resume = torch.load(tmp_path / "run" / "last.pt", map_location="cpu", weights_only=True)
    assert resume["step"] == 8 and len(resume["optimizers"]) == 1


@pytest.mark.parametrize("stop", [5, 7])  # 5 = end of epoch 0, 7 = in the middle of epoch 1
def test_resume_continues_the_run_exactly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop: int
) -> None:
    hooks = Hooks(monkeypatch)
    twm.train(toy_config(tmp_path), tmp_path / "straight")
    straight = trained_state(hooks.model)
    twm.train(toy_config(tmp_path, total_steps=stop), tmp_path / "split")
    twm.train(toy_config(tmp_path), tmp_path / "split")
    resumed = trained_state(hooks.model)
    assert all(torch.equal(resumed[k], straight[k]) for k in straight)
    rows = {name: read_csv(tmp_path / name / "train.csv") for name in ("straight", "split")}
    assert [r["lr"] for r in rows["split"]] == [r["lr"] for r in rows["straight"]]
    assert [r["step"] for r in rows["split"]] == [str(g) for g in range(12)]
    state = torch.load(tmp_path / "split" / "last.pt", map_location="cpu", weights_only=True)
    adam_steps = {float(s["step"]) for s in state["optimizers"][0]["state"].values()}
    assert adam_steps == {12.0}
    assert sorted(hooks.model.seen) == sorted(hooks.models[0].seen[(stop * 8) :])


@pytest.mark.parametrize("stop", [3, 4])  # 3 = the step that reads the partial last batch
def test_resume_in_the_fixed_order_regime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop: int
) -> None:
    # 10 clips in a fixed order, 4 per step, the last partial batch kept: 3 steps per epoch.
    def config(total_steps: int) -> dict[str, Any]:
        cfg = toy_config(
            tmp_path, batch_size=4, per_device_batch_size=4, total_steps=total_steps,
            val_every_epoch=True,
        )
        cfg["dataset"].update(size=10, val_size=3)
        cfg["data"] = {"regime": "sliding_windows", "clip_len": CLIP, "order_seed": 0}
        return cfg

    hooks = Hooks(monkeypatch)
    twm.train(config(8), tmp_path / "straight")
    straight = trained_state(hooks.model)
    twm.train(config(stop), tmp_path / "split")
    twm.train(config(8), tmp_path / "split")
    resumed = trained_state(hooks.model)
    assert all(torch.equal(resumed[k], straight[k]) for k in straight)
    assert hooks.models[0].seen == list(range(10)) * 2 + list(range(8))
    already_read = {3: 10, 4: 14}[stop]
    assert hooks.model.seen == hooks.models[0].seen[already_read:]
    val = {name: read_csv(tmp_path / name / "val.csv") for name in ("straight", "split")}
    assert [int(r["step"]) for r in val["straight"]] == [3, 6, 8]  # each epoch end + the stop
    assert [int(r["step"]) for r in val["split"]][-2:] == [6, 8]


def test_validation_is_a_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hooks = Hooks(monkeypatch)
    cfg = toy_config(tmp_path, val_every_steps=5, total_steps=12)
    cfg["dataset"]["val_size"] = 5
    twm.train(cfg, tmp_path / "run")
    rows = read_csv(tmp_path / "run" / "val.csv")
    assert [int(r["step"]) for r in rows] == [5, 10, 12]  # and once more at the end
    model = hooks.model
    loader = DataLoader(ToyClips(5, offset=10_000), batch_size=2)
    clip = twm.validate(model, loader, twm.nullcontext, "clip")
    per_batch = twm.validate(model, loader, twm.nullcontext, "batch")
    with torch.no_grad():
        losses = [model.training_step(b)[0].item() for b in loader]
    assert clip["loss"] == pytest.approx((2 * losses[0] + 2 * losses[1] + losses[2]) / 5, rel=1e-6)
    assert per_batch["loss"] == pytest.approx(sum(losses) / 3, rel=1e-6)
    assert float(rows[-1]["loss"]) == pytest.approx(clip["loss"], rel=1e-6)
    assert model.training


def test_epoch_validation_cadence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    Hooks(monkeypatch)
    cfg = toy_config(tmp_path, val_every_epoch=True, total_steps=12)
    cfg["dataset"]["val_size"] = 3
    cfg["data"] = {"regime": "sliding_windows", "clip_len": CLIP, "order_seed": 0}
    twm.train(cfg, tmp_path / "run")
    # Fixed order, last partial batch kept: 40 clips / 4 = 10 micro-batches = 5 steps per epoch.
    assert [int(r["step"]) for r in read_csv(tmp_path / "run" / "val.csv")] == [5, 10, 12]


def test_loop_on_the_real_data_stack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, toy_split: Any
) -> None:
    """Stats, datasets and loaders of ``jepath/data`` (two workers) under the loop."""
    from conftest import write_episode

    from jepath.data.stats import compute_stats, save_stats

    root = tmp_path
    for e in range(8):
        write_episode(root / "perspective_train", f"MAP001_episode_{e:05d}", 9 + e, size=(24, 32))
    for e in range(3):
        write_episode(root / "perspective_test", f"MAP001_episode_{e:05d}", 10, size=(24, 32))
    save_stats(compute_stats(root / "perspective_train", action_dim=19), root / "stats.json")
    models: list[ToyWorldModel] = []

    def build_method(cfg: Mapping[str, Any], stats: Any) -> ToyWorldModel:
        assert stats["num_episodes"] == 8
        models.append(PixelToyWorldModel(cfg, stats))
        return models[-1]

    monkeypatch.setattr(twm, "build_method", build_method)
    cfg = toy_config(
        tmp_path,
        batch_size=4,
        per_device_batch_size=2,
        num_workers=2,
        total_steps=6,
        val_every_steps=3,
    )
    cfg["data"] = {
        "regime": "random_window",
        "clip_len": CLIP,
        "val": {"source": "test", "window_seed": 0},
    }
    cfg["dataset"] = {
        "root": str(root),
        "train_dir": "perspective_train",
        "test_dir": "perspective_test",
        "action_dim": 19,
        "stats_file": "stats.json",
    }
    final = twm.train(cfg, tmp_path / "run")
    model = models[-1]
    assert model.optimizer_steps == 6 and model.pose_dtypes[0] == torch.float32
    for epoch in range(3):  # 8 episodes, 2 per micro-batch, 2 micro-batches per step
        assert sorted(model.seen[8 * epoch : 8 * epoch + 8]) == list(range(8))
    val = read_csv(tmp_path / "run" / "val.csv")
    assert [int(r["step"]) for r in val] == [3, 6]
    assert read_checkpoint(final)["config"]["dataset"]["root"] == str(root)


# --------------------------------------------------------------------------- precision (E7)
class _DDPLike(nn.Module):
    """Stands for DistributedDataParallel: its forward calls the inner module's forward."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.module = inner

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.module(*args, **kwargs)


def _pose_dtype_inside_training_step(precision: str) -> tuple[torch.dtype, float]:
    fabric = Fabric(accelerator="cpu", devices=1, precision=precision)
    model = ToyWorldModel(toy_config(Path(".")))
    wrapped = _FabricModule(_DDPLike(model), fabric.strategy, original_module=model)
    batch = torch.utils.data.default_collate([ToyClips(2)[i] for i in range(2)])
    batch["poses"] = torch.full_like(batch["poses"], 1437.27)
    seen: list[Tensor] = []
    original = model.training_step

    def spy(b: Mapping[str, Tensor]) -> Any:
        seen.append(b["poses"])
        return original(b)

    model.training_step = spy  # type: ignore[method-assign]
    wrapped.training_step(batch)
    return seen[0].dtype, float(seen[0][0, 0, 0])


def test_poses_stay_float32_through_a_strategy_wrapper() -> None:
    dtype, value = _pose_dtype_inside_training_step("32-true")
    assert dtype == torch.float32 and value == pytest.approx(1437.27)


@pytest.mark.xfail(
    strict=True, reason="Fabric's bf16-mixed plugin rounds the poses: why the loop uses 32-true"
)
def test_fabric_bf16_plugin_would_round_the_poses() -> None:
    dtype, value = _pose_dtype_inside_training_step("bf16-mixed")
    assert dtype == torch.float32 and value == pytest.approx(1437.27)


# --------------------------------------------------------------------------- two processes (DDP)
RUNNER = """
import importlib.util, json, sys
from pathlib import Path
import torch
sys.path.insert(0, {repo!r})
spec = importlib.util.spec_from_file_location("toy_tests", {test_file!r})
toy = importlib.util.module_from_spec(spec); spec.loader.exec_module(toy)
import train_world_model as twm
models = []
def build_method(cfg, stats):
    models.append(toy.ToyWorldModel(cfg, stats)); return models[-1]
twm.build_method = build_method
twm.training_stats = lambda cfg, spec: {{}}
twm.build_dataset = toy.toy_dataset
twm.build_dataloader = toy.toy_loader
twm.main(sys.argv[1:])
rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
m = models[-1]
torch.save({{k: v for k, v in m.state_dict().items()}}, {out!r} + f"/state_{{rank}}.pt")
Path({out!r} + f"/seen_{{rank}}.json").write_text(json.dumps(
    {{"seen": m.seen, "dtypes": sorted({{str(d) for d in m.pose_dtypes}})}}))
"""


def _run_cli(tmp: Path, name: str, devices: int, per_device: int) -> Path:
    cfg = toy_config(tmp, devices=devices, per_device_batch_size=per_device, total_steps=6)
    dataset = cfg.pop("dataset")
    (tmp / "m.yaml").write_text(yaml.safe_dump(cfg))
    (tmp / "d.yaml").write_text(yaml.safe_dump(dataset))
    out = tmp / name
    out.mkdir()
    runner = tmp / f"runner_{name}.py"
    runner.write_text(
        textwrap.dedent(RUNNER.format(repo=str(REPO), test_file=__file__, out=str(out)))
    )
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(REPO))
    proc = subprocess.run(
        [
            sys.executable,
            str(runner),
            "--method",
            str(tmp / "m.yaml"),
            "--dataset",
            str(tmp / "d.yaml"),
            "--out",
            str(out),
        ],
        cwd=tmp,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    return out


def test_two_process_ddp_matches_one_process(tmp_path: Path) -> None:
    ddp = _run_cli(tmp_path, "ddp", devices=2, per_device=4)
    one = _run_cli(tmp_path, "one", devices=1, per_device=4)  # accumulate 2
    seen = [json.loads((ddp / f"seen_{r}.json").read_text()) for r in (0, 1)]
    assert all(s["dtypes"] == ["torch.float32"] for s in seen)
    for epoch in range(1):  # 40 clips / (2 x 4) = 5 steps per epoch; 6 steps run
        r0, r1 = (set(s["seen"][epoch * 20 : epoch * 20 + 20]) for s in seen)
        assert not r0 & r1 and r0 | r1 == set(range(40))
    states = [torch.load(ddp / f"state_{r}.pt", weights_only=True) for r in (0, 1)]
    single = torch.load(one / "state_0.pt", weights_only=True)
    for k in states[0]:
        assert torch.equal(states[0][k], states[1][k])
        torch.testing.assert_close(states[0][k], single[k], rtol=1e-5, atol=1e-6)
    assert read_checkpoint(ddp / "checkpoints" / "step_0000006.pt")["step"] == 6


def test_a_run_folder_belongs_to_one_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another seed or dataset is refused; a finished run is returned, not validated again."""
    hooks = Hooks(monkeypatch)
    cfg = toy_config(tmp_path, total_steps=4, val_every_epoch=True)
    cfg["dataset"]["val_size"] = 3
    final = twm.train(cfg, tmp_path / "run")
    before = (tmp_path / "run" / "val.csv").read_text(), final.read_bytes()
    assert twm.train(cfg, tmp_path / "run") == final
    assert ((tmp_path / "run" / "val.csv").read_text(), final.read_bytes()) == before
    assert hooks.model.optimizer_steps == 4  # the second call built no model
    for key, value in (("seed", 8), ("dataset", 41)):
        other = toy_config(tmp_path, total_steps=4, val_every_epoch=True)
        other["dataset"]["val_size"] = 3
        if key == "seed":
            other["train"]["seed"] = value
        else:
            other["dataset"]["size"] = value
        with pytest.raises(SystemExit, match=f"differs in .*{key}"):
            twm.train(other, tmp_path / "run")
    moved = toy_config(tmp_path, total_steps=5, val_every_epoch=True)
    moved["dataset"].update(val_size=3, root=str(tmp_path / "elsewhere"))
    assert twm.train(moved, tmp_path / "run").name == "step_0000005.pt"  # a moved folder resumes
