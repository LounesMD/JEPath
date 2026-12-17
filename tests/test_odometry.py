"""Odometry evaluation: the rows, the CLI and the clip list (toy data, tiny models, CPU)."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf.errors import ConfigKeyError
from torch.utils.data import DataLoader, Dataset

import eval_odometry
from conftest import load_config
from jepath.checkpoint import save_checkpoint
from jepath.config import REPO_ROOT, load_yaml, to_plain
from jepath.data.dataloader import EpisodeDataset
from jepath.data.transforms import make_frame_transform
from jepath.geometry import ego_motion, integrate_ego_motion
from jepath.methods import build_method
from jepath.methods.base import Rollout, WorldModel
from jepath.odometry import ROWS, run_odometry

STATS = {"ego_motion": {"sigma": [21.12, 23.33]}}
TINY = [
    "model.encoder.pretrained=false",
    "model.encoder.image_size=[28,42]",
    "data.frame_size=[28,42]",
    "model.predictor.width=32",
    "model.predictor.depth=2",
    "model.predictor.heads=4",
]


def tiny_jepath(seed: int = 0):
    """A random tiny JEPath whose predictor reads its actions (at init AdaLN-Zero ignores them)."""
    torch.manual_seed(seed)
    model = build_method(load_config("jepath", TINY), STATS)
    with torch.no_grad():
        for parameter in model.predictor.parameters():
            parameter.add_(0.05 * torch.randn_like(parameter))
    return model


def clips_of(directory: Path, windows, clip_len: int, size=(28, 42)) -> EpisodeDataset:
    return EpisodeDataset(
        directory,
        regime="windows",
        clip_len=clip_len,
        frame_transform=make_frame_transform("imagenet_center_crop", size),
        windows=windows,
    )


class TrueMotion(WorldModel):
    """A model that predicts the true ego-motion of the clips it is given (one batch), plus a
    constant forward ``bias`` (world units per step)."""

    name = "true_motion"
    motion_sigma = (2.0, 3.0)

    def __init__(self, poses: torch.Tensor, bias: float = 0.0) -> None:
        super().__init__({}, {})
        self.poses = poses  # (B, T, 3) true poses of the clips, in order
        self.bias = bias
        self.device = torch.device("cpu")

    def motions(self, poses):
        motions = ego_motion(poses, self.motion_sigma)
        motions[..., 0] += self.bias / self.motion_sigma[0]
        return motions

    def encode_frames(self, frames):
        return frames.new_zeros(frames.shape[0], frames.shape[1], 1, 1)

    def predict(self, latents, actions):
        return latents, self.motions(self.poses[:, : latents.shape[1] + 1])

    def rollout(self, state, actions, want):
        k, horizon = state.latents.shape[1], actions.shape[1]
        motions = self.motions(self.poses[:, k - 1 : k + horizon])
        return Rollout(poses=integrate_ego_motion(state.anchor, motions, self.motion_sigma))


def test_true_motions_give_the_true_poses(toy_split):
    """Exact motions in, exact poses out: checks which motion each row applies to which pose."""
    directory = toy_split({"MAP001_episode_00000": 20, "MAP002_episode_00001": 14})
    clips = clips_of(directory, [("MAP001_episode_00000", 3), ("MAP002_episode_00001", 0)], 14)
    poses = torch.stack([clips[i]["poses"] for i in range(len(clips))])
    result = run_odometry(TrueMotion(poses), clips, 4, batch_size=8)
    assert result.episodes == ["MAP001_episode_00000", "MAP002_episode_00001"]
    assert result.start_frames.tolist() == [3, 0]
    np.testing.assert_array_equal(result.context, poses[:, :4].numpy())
    np.testing.assert_array_equal(result.truth, poses[:, 4:].numpy())
    # The 14-frame episode fills its clip: its last pose is end-clamped (repeated) and scored.
    np.testing.assert_array_equal(result.truth[1, -1], result.truth[1, -2])
    assert list(result.predictions) == list(ROWS)
    for row in ROWS:
        assert result.predictions[row].shape == (2, 10, 3)
        assert result.errors(row).max() < 1e-3, row
        assert result.summary()[row]["FDE"] < 1e-3

    # Every predicted step 1 unit too long: the one-step error stays 1, the chained ones grow.
    biased = run_odometry(TrueMotion(poses, bias=1.0), clips, 4, batch_size=8)
    np.testing.assert_allclose(biased.errors("one_step"), 1.0, atol=1e-4)
    for row in ("visual_odometry", "dreamed"):
        errors = biased.errors(row)
        np.testing.assert_allclose(errors[:, 0], 1.0, atol=1e-4)
        assert (np.diff(errors, axis=1) > 0.3).all() and (errors[:, -1] > 7).all()


def test_rows_of_a_tiny_jepath(toy_split):
    directory = toy_split({"MAP001_episode_00000": 12, "MAP001_episode_00001": 9})
    windows = [("MAP001_episode_00000", 0), ("MAP001_episode_00000", 6)]
    clips = clips_of(directory, windows + [("MAP001_episode_00001", 3)], 6)
    model = tiny_jepath().train()
    torch.set_float32_matmul_precision("highest")
    result = run_odometry(model, clips, 3, batch_size=2)
    assert not model.training
    assert torch.get_float32_matmul_precision() == "highest"
    assert list(result.predictions) == list(ROWS)
    assert result.context.shape == (3, 3, 3) and result.truth.shape == (3, 3, 3)
    first = {row: result.predictions[row][:, 0] for row in ROWS}
    # The three rows make the same first prediction (cached prefill vs one teacher-forced pass).
    np.testing.assert_allclose(first["one_step"], first["visual_odometry"], atol=0, rtol=0)
    np.testing.assert_allclose(first["dreamed"], first["visual_odometry"], atol=1e-4)

    again = run_odometry(model, clips, 3, batch_size=3)
    for row in ROWS:  # independent of the batching
        np.testing.assert_allclose(again.predictions[row], result.predictions[row], atol=1e-4)


def test_longer_clips_than_in_training():
    """The teacher-forced pass reads 13 frames where training clips have 10: with no position
    embedding, the first 9 predictions equal those of a 9-frame clip (block-causal attention)."""
    model = tiny_jepath().eval()
    latents = torch.randn(2, 13, model.predictor.frame_tokens, model.encoder.embed_dim)
    actions = torch.randint(0, 19, (2, 13))
    with torch.inference_mode():
        tokens, motions = model.predict(latents, actions)
        tokens_9, motions_9 = model.predict(latents[:, :9], actions[:, :9])
    torch.testing.assert_close(motions[:, :9], motions_9, atol=1e-5, rtol=0)
    torch.testing.assert_close(tokens[:, :9], tokens_9, atol=1e-5, rtol=0)


def test_refusals(toy_split):
    directory = toy_split({"MAP001_episode_00000": 12})
    clips = clips_of(directory, [("MAP001_episode_00000", 0)], 6)
    with pytest.raises(ValueError, match="nothing to predict"):
        run_odometry(tiny_jepath(), clips, 6)
    no_motion = TrueMotion(torch.zeros(1, 6, 3))
    no_motion.motion_sigma = None
    with pytest.raises(ValueError, match="no ego-motion"):
        run_odometry(no_motion, clips, 3)
    with pytest.raises(IndexError, match="outside episode"):  # a window past the episode's end
        clips_of(directory, [("MAP001_episode_00000", 0)], 13)


def test_cli_on_the_sample(sample_root: Path, tmp_path: Path):
    cfg = to_plain(load_config("jepath", TINY))
    cfg["dataset"] = to_plain(load_yaml("data", "pdoom"))
    torch.manual_seed(5)
    checkpoint = save_checkpoint(tmp_path / "tiny.pt", build_method(cfg, STATS), step=1)
    clip_file = tmp_path / "clips.csv"
    clip_file.write_text("episode,start_frame\nMAP001_episode_19390,5\nMAP002_episode_16633,0\n")
    out = tmp_path / "out"
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(5)  # rebuilds the same random toy encoder (checked by its fingerprint)
    argv = ["--checkpoint", str(checkpoint), "--clips", str(clip_file), "--out", str(out),
            "--device", "cpu", f"dataset.root={sample_root}"]  # fmt: skip
    assert eval_odometry.main(argv) == 0
    assert torch.get_float32_matmul_precision() == "highest"

    report = json.loads((out / "odometry.json").read_text())
    assert report["matmul_precision"] == "highest" and report["clips"]["count"] == 2
    assert list(report["rows"]) == list(ROWS)
    with open(out / "per_horizon.csv") as file:
        per_horizon = list(csv.DictReader(file))
    assert [int(r["h"]) for r in per_horizon] == list(range(1, 11))
    assert float(per_horizon[-1]["visual_odometry_FDE"]) == pytest.approx(
        report["rows"]["visual_odometry"]["FDE"], abs=1e-4
    )
    with open(out / "per_clip.csv") as file:
        per_clip = list(csv.DictReader(file))
    assert [r["episode"] for r in per_clip] == ["MAP001_episode_19390", "MAP002_episode_16633"]
    trajectories = np.load(out / "trajectories.npz")
    assert trajectories["truth"].shape == (2, 10, 3) and trajectories["dreamed"].shape == (2, 10, 3)
    # MAP002_episode_16633 has 14 frames: its last true pose is the end-clamped one.
    np.testing.assert_array_equal(trajectories["truth"][1, -1], trajectories["truth"][1, -2])


def test_dataset_overrides():
    cfg = eval_odometry.dataset_config("pdoom", ["dataset.root=/data/PADoom"])
    assert cfg["root"] == "/data/PADoom" and cfg["test_dir"] == "perspective_test"
    with pytest.raises(ConfigKeyError):  # a misspelled key is refused, not added
        eval_odometry.dataset_config("pdoom", ["dataset.roots=/data/PADoom"])


def test_shipped_clip_list():
    clips = eval_odometry.read_clips(eval_odometry.DEFAULT_CLIPS)
    episodes = [episode for episode, _ in clips]
    assert len(clips) == 1000 and len(set(episodes)) == 1000 and episodes == sorted(episodes)
    maps = {}
    for episode in episodes:
        maps[episode.split("_")[0]] = maps.get(episode.split("_")[0], 0) + 1
    assert len(maps) == 50 and set(maps.values()) == {20}
    assert all(start >= 0 for _, start in clips)
    assert ("MAP008_episode_19351", 0) in clips  # the 14-frame episode (end-clamped last pose)
    assert eval_odometry.read_clips(eval_odometry.DEFAULT_CLIPS, limit=64) == clips[:64]


def load_build_script():
    path = REPO_ROOT / "scripts" / "build_odometry_clips.py"
    spec = importlib.util.spec_from_file_location("build_odometry_clips", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class WindowDraw(Dataset):
    """What the paper's loader drew per item: a window start, from the worker's global RNG."""

    def __init__(self, lengths):
        self.lengths = lengths

    def __len__(self):
        return len(self.lengths)

    def __getitem__(self, i):
        return torch.randint(0, max(1, self.lengths[i] - 14), (1,))


def test_window_starts_replay_the_data_loader():
    build = load_build_script()
    lengths = [int(n) for n in np.random.default_rng(0).integers(14, 80, size=75)]
    loader = DataLoader(WindowDraw(lengths), batch_size=32, num_workers=2,
                        generator=torch.Generator().manual_seed(84925))  # fmt: skip
    drawn = torch.cat([batch[:, 0] for batch in loader]).tolist()
    assert build.draw_starts(lengths, 84925, 32, 2) == drawn
    assert all(0 <= s <= max(0, n - 15) for s, n in zip(drawn, lengths))


def test_episode_draw():
    build = load_build_script()
    stems = [f"MAP00{m}_episode_{e:05d}" for m in (1, 2, 3) for e in range(5)]
    lengths = [14, 13, 30, 20, 50] * 3  # the second episode of each map is too short
    picks = build.draw_episodes(stems, lengths, 2, 7)
    assert picks == sorted(picks) and len(picks) == 6
    assert not any(stem.endswith("00001") for stem in picks)
    assert [stem[:6] for stem in picks] == ["MAP001"] * 2 + ["MAP002"] * 2 + ["MAP003"] * 2
    assert build.draw_episodes(stems, lengths, 2, 7) == picks


def test_sample_clip_list(sample_root: Path):
    """The sample's list: its test episodes of at least 14 frames, starts drawn as the paper's."""
    from jepath.data.dataloader import EpisodeIndex

    build = load_build_script()
    index = EpisodeIndex.load(sample_root / "perspective_test")
    episodes = [s for s, n in zip(index.stems, index.lengths.tolist()) if n >= 14]
    lengths = [int(index.lengths[index.episode_id(s)]) for s in episodes]
    starts = build.draw_starts(lengths, build.SEED, build.BATCH_SIZE, build.WORKERS)
    clips = eval_odometry.read_clips(sample_root / "odometry_clips.csv")
    assert clips == list(zip(episodes, starts)) and len(clips) == 3
    with pytest.raises(SystemExit, match="fewer"):  # too small for the paper's 20 per map
        build.build_clips(index)


def test_cli_refusals_before_loading(tmp_path: Path):
    """No dataset folder, or no clip list for a dataset without one: refused before the model."""
    cfg = to_plain(load_config("jepath", TINY))
    cfg["dataset"] = to_plain(load_yaml("data", "dmlab"))
    checkpoint = save_checkpoint(tmp_path / "tiny.pt", build_method(cfg, STATS), step=1)
    with pytest.raises(SystemExit, match="dataset.root"):
        eval_odometry.main(["--checkpoint", str(checkpoint), "--device", "cpu"])
    (tmp_path / "perspective_test").mkdir()
    with pytest.raises(SystemExit, match="pass --clips"):
        eval_odometry.main(
            ["--checkpoint", str(checkpoint), "--device", "cpu", f"dataset.root={tmp_path}"]
        )


def test_cli_refuses_a_missing_test_folder_and_a_foreign_checkpoint(tmp_path: Path):
    """A wrong dataset folder, or the PADoom list for a non-PADoom checkpoint: refused early."""
    cfg = to_plain(load_config("jepath", TINY))
    cfg["dataset"] = to_plain(load_yaml("data", "dmlab"))
    checkpoint = save_checkpoint(tmp_path / "tiny.pt", build_method(cfg, STATS), step=1)
    base = ["--checkpoint", str(checkpoint), "--device", "cpu"]
    with pytest.raises(SystemExit, match="no test folder"):
        eval_odometry.main(base + [f"dataset.root={tmp_path}", "--clips", "x.csv"])
    (tmp_path / "perspective_test").mkdir()
    # Same first-person view, so the view check passes: the clip list is what refuses.
    with pytest.raises(SystemExit, match="pass --clips"):
        eval_odometry.main(base + ["--dataset", "pdoom", f"dataset.root={tmp_path}"])
