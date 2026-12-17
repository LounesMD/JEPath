"""Odometry evaluation: how far the poses a world model predicts drift from the true ones.

A clip is ``K`` context frames followed by ``H`` frames whose poses are predicted. The model's
motion head gives the ego-motion of each step (``jepath.geometry``); chained from the TRUE pose
of the last context frame (the anchor), the motions give a pose for every predicted frame. Rows:

* ``visual_odometry`` (the JEPath row of the paper's odometry table): one teacher-forced pass over
  the real frames predicts every step, and the motions are chained from the anchor (dead
  reckoning over real frames). The motion into frame ``K + h - 1`` is predicted from the real
  frames ``0 .. K + h - 2`` only (block-causal attention).
* ``one_step``: the same motions, each applied to the true pose of the frame it leaves: the error
  of a single step, a floor for the chained rows.
* ``dreamed``: the model imagines the ``H`` frames itself from the ``K`` real ones under the true
  actions (the rollout a planner scores), and its motions are chained from the anchor.

The three rows make the same prediction at ``h = 1``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor

from jepath.data.dataloader import EpisodeDataset, build_dataloader
from jepath.geometry import integrate_ego_motion
from jepath.methods.jepath import JEPath, JEPathContext
from jepath.metrics import displacement, odometry_summary

ROWS = ("visual_odometry", "one_step", "dreamed")


@dataclass
class OdometryResult:
    """True and predicted poses of ``N`` clips, ``(x, y, yaw)`` in world units and degrees.

    Attributes:
        episodes: episode stem of each clip.
        start_frames: ``(N,)`` first frame of each clip in its episode.
        context: ``(N, K, 3)`` true poses of the context frames; ``context[:, -1]`` is the anchor.
        truth: ``(N, H, 3)`` true poses of the predicted frames.
        predictions: row name -> ``(N, H, 3)`` predicted poses (yaw not wrapped).
    """

    episodes: list[str]
    start_frames: np.ndarray
    context: np.ndarray
    truth: np.ndarray
    predictions: dict[str, np.ndarray]

    def errors(self, row: str) -> np.ndarray:
        """``(N, H)`` position error of a row; ``[n, h - 1]`` is clip ``n`` after ``h`` steps."""
        return displacement(self.predictions[row], self.truth)

    def summary(self) -> dict[str, dict[str, Any]]:
        """ADE / FDE of every row (:func:`jepath.metrics.odometry_summary`)."""
        return {row: odometry_summary(self.errors(row)) for row in self.predictions}


@torch.inference_mode()
def run_odometry(
    model: JEPath,
    clips: EpisodeDataset,
    context_frames: int,
    *,
    batch_size: int = 32,
    num_workers: int = 0,
) -> OdometryResult:
    """Predict the poses of every clip of ``clips`` (in order) with every row.

    Args:
        model: a model whose head predicts its ego-motion in units of ``model.motion_sigma``
            (JEPath), on the device it runs on. It is put in eval mode.
        clips: the clips, ``clip_len = K + H`` frames each, transformed for the model.
        context_frames: ``K``.
        batch_size: clips per model call (it changes the last bits of the floats only).
        num_workers: dataloader worker processes.
    """
    if getattr(model, "motion_sigma", None) is None:
        raise ValueError(f"{model.name} predicts no ego-motion: the odometry needs JEPath")
    k = int(context_frames)
    if not 1 <= k < clips.clip_len:
        raise ValueError(f"{k} context frames leave nothing to predict in {clips.clip_len} frames")
    model.eval()
    device = model.device
    sigma = model.motion_sigma

    predictions: dict[str, list[Tensor]] = {row: [] for row in ROWS}
    true_poses, episodes, starts = [], [], []
    for batch in build_dataloader(clips, batch_size=batch_size, num_workers=num_workers):
        frames = batch["frames"].to(device)
        actions = batch["actions"].to(device)
        poses = batch["poses"].to(device)
        anchor = poses[:, k - 1]

        latents = model.encode_frames(frames)
        # The frames after the K-th imagined from the K real ones under the true actions.
        context = JEPathContext(latents=latents[:, :k], actions=actions[:, : k - 1], anchor=anchor)
        dreamed = model.rollout(context, actions[:, k - 1 : -1], frozenset({"poses"})).poses
        # One teacher-forced pass: entry t of `motions` is the step from frame t to frame t + 1.
        _, motions = model.predict(latents[:, :-1], actions[:, :-1])
        motions = motions[:, k - 1 :].float()  # the steps into frames K .. T - 1
        departures = poses[:, k - 1 : -1].reshape(-1, 3)
        one_step = integrate_ego_motion(departures, motions.reshape(-1, 1, 4), sigma)[:, 1]
        out = {
            "visual_odometry": integrate_ego_motion(anchor, motions, sigma)[:, 1:],
            "one_step": one_step.reshape(motions.shape[0], -1, 3),
            "dreamed": dreamed[:, 1:],
        }
        for row in ROWS:
            predictions[row].append(out[row].cpu())
        true_poses.append(batch["poses"])
        episodes += [clips.stems[int(e)] for e in batch["episode"]]
        starts.append(batch["start"])

    poses = torch.cat(true_poses).numpy()
    return OdometryResult(
        episodes=episodes,
        start_frames=torch.cat(starts).numpy(),
        context=poses[:, :k],
        truth=poses[:, k:],
        predictions={row: torch.cat(chunks).numpy() for row, chunks in predictions.items()},
    )
