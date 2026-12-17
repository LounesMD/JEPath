"""GCIQL: goal-conditioned implicit Q-learning (the GCIQL and Blind-GCIQL rows of the paper).

Offline, discrete-action IQL (Kostrikov et al., 2021) on the hindsight-relabelled transitions and
the observation of :mod:`jepath.methods.gcbc` (whose class this one extends). The objective is the
one of TorchRL 0.11's ``DiscreteIQLLoss`` with twin critics, restated in plain PyTorch. The paper's
runs evaluated the two critics through ``torch.vmap`` (batched convolutions); here they run one
after the other, which equals TorchRL's loop mode bit for bit and its vmap mode up to the rounding
of the convolutions.

Networks, all :class:`~jepath.nn.goal_net.GoalNet` with their own encoder: the actor ``pi``
(logits over the actions), two critics ``Q1``, ``Q2`` (one value per action), their slowly
updated copies ``Q1'``, ``Q2'`` (no gradient, no optimizer), and a state value ``V``. For a batch
of transitions ``(o, a, r, o', done)`` toward the goal ``g`` (every term a batch mean):

* actor: ``-min(exp(beta (Q'(o, g)[a] - V(o, g))), c) log pi(a | o, g)`` with
  ``Q' = min(Q1', Q2')``, ``beta`` = ``temperature`` and ``c`` = ``awr_clip``;
* value (expectile regression): ``|tau - 1[u < 0]| u^2`` with ``u = Q'(o, g)[a] - V(o, g)``;
* critics: ``(Q1(o, g)[a] - y)^2 + (Q2(o, g)[a] - y)^2`` with the one-step target
  ``y = r + gamma (1 - done) V(o', g)`` computed from the ONLINE value function, without gradient.

Rewards come from the relabelled goal: ``r = (d_t - d_t+1) / reward_scale`` with ``d`` the world
distance to the goal, and ``done = d_t+1 < done_radius``. The three losses touch disjoint
parameters; one backward of their sum, then the optimizers of the actor, of both critics and of
the value function step in that order, then :meth:`post_step` moves the target critics by
``polyak``.

Blind-GCIQL is this class with ``model.blind: true`` (``configs/methods/blind_gciql.yaml``): the
same network, shown all-black frames when it acts.
"""

from __future__ import annotations

import copy
from typing import Any, Mapping, Optional

import numpy as np
import torch
from torch import Tensor, nn

from jepath.methods.gcbc import GCBC, adam, chosen, goal_vectors
from jepath.nn.goal_net import frames_to_float


def progress_reward(
    poses: np.ndarray,
    next_poses: np.ndarray,
    goal_xy: np.ndarray,
    reward_scale: float,
    done_radius: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Reward and termination of a batch of relabelled transitions.

    Args:
        poses, next_poses: ``(B, 3)`` float32 poses of the state and of the next state.
        goal_xy: ``(B, 2)`` float32 goal positions.
        reward_scale: world units per unit of reward.
        done_radius: the transition terminates when the next state is closer than this.

    Returns:
        ``reward`` ``(B,)`` float32, the decrease of the goal distance over ``reward_scale``,
        and ``done`` ``(B,)`` bool.
    """
    distance = np.linalg.norm(poses[:, :2] - goal_xy, axis=1)
    next_distance = np.linalg.norm(next_poses[:, :2] - goal_xy, axis=1)
    reward = ((distance - next_distance) / float(reward_scale)).astype(np.float32)
    return reward, next_distance < float(done_radius)


def frozen_copy(module: nn.Module) -> nn.Module:
    """A copy of ``module`` whose parameters take no gradient."""
    return copy.deepcopy(module).requires_grad_(False)


class GCIQL(GCBC):
    """Goal-conditioned discrete IQL: actor, twin critics with target copies, value function.

    Configuration (``configs/methods/gciql.yaml``): as :class:`~jepath.methods.gcbc.GCBC`, plus
    ``loss`` ``expectile``, ``temperature``, ``awr_clip``, ``gamma``, ``polyak``,
    ``reward_scale``, ``done_radius``.
    """

    name = "gciql"

    def __init__(self, cfg: Mapping[str, Any], stats: Optional[Mapping[str, Any]] = None) -> None:
        super().__init__(cfg, stats)
        loss = cfg["loss"]
        self.expectile = float(loss["expectile"])
        self.temperature = float(loss["temperature"])
        self.awr_clip = float(loss["awr_clip"])
        self.gamma = float(loss["gamma"])
        self.polyak = float(loss["polyak"])
        self.reward_scale = float(loss["reward_scale"])
        self.done_radius = float(loss["done_radius"])
        # Built after the actor in the order of the paper's trainer (critic, value, then the
        # second critic), so that a seed gives the actor and the value function the same
        # initial weights as there.
        self.q1 = self.goal_net(self.num_actions)
        self.v = self.goal_net(1)
        self.q2 = self.goal_net(self.num_actions)
        self.q1_target = frozen_copy(self.q1)
        self.q2_target = frozen_copy(self.q2)

    def transition_inputs(self, batch: Mapping[str, Any]) -> dict[str, Tensor]:
        """:meth:`GCBC.transition_inputs` plus ``next_vector`` ``(B, 6)``, ``reward`` ``(B,)``
        float32 and ``done`` ``(B,)`` bool."""
        inputs = super().transition_inputs(batch)
        device = inputs["frames"].device
        goal_xy = batch["goal_pose"][:, :2]
        next_vector = goal_vectors(batch["next_pose"], goal_xy, self.offset, self.scale)
        reward, done = progress_reward(
            batch["pose"], batch["next_pose"], goal_xy, self.reward_scale, self.done_radius
        )
        inputs["next_vector"] = torch.from_numpy(next_vector).to(device)
        inputs["reward"] = torch.from_numpy(reward).to(device)
        inputs["done"] = torch.from_numpy(done).to(device)
        return inputs

    def losses(self, batch: Mapping[str, Any]) -> dict[str, Tensor]:
        """``{"actor": ..., "q": ..., "v": ...}``, the three IQL losses of one batch."""
        inputs = self.transition_inputs(batch)
        frames, vector = inputs["frames"], inputs["vector"]
        action = inputs["action"][:, None]
        with torch.no_grad():
            q_target = torch.min(
                chosen(self.q1_target(frames, vector), action),
                chosen(self.q2_target(frames, vector), action),
            )
            next_value = self.v(inputs["next_frames"], inputs["next_vector"]).squeeze(-1)
        value = self.v(frames, vector).squeeze(-1)

        logits = self.actor(frames, vector)
        # The normalisation of torch.distributions.Categorical, which the paper's loss used.
        log_prob = chosen(logits - logits.logsumexp(dim=-1, keepdim=True), action)
        weight = torch.exp((q_target - value.detach()) * self.temperature).clamp_max(self.awr_clip)
        actor_loss = -(weight * log_prob).mean()

        diff = q_target - value
        expectile_weight = torch.where(diff > 0, self.expectile, 1 - self.expectile)
        value_loss = (expectile_weight * diff**2).mean()

        target = inputs["reward"] + self.gamma * (~inputs["done"]).int() * next_value
        q_loss = (
            (chosen(self.q1(frames, vector), action) - target) ** 2
            + (chosen(self.q2(frames, vector), action) - target) ** 2
        ).mean()
        return {"actor": actor_loss, "q": q_loss, "v": value_loss}

    def configure_optimizers(self, cfg: Mapping[str, Any]) -> dict[str, torch.optim.Optimizer]:
        """One Adam for the actor, one for both critics, one for the value function."""
        optim = cfg["optim"]
        critics = [*self.q1.parameters(), *self.q2.parameters()]
        return {
            "actor": adam(self.actor.parameters(), optim),
            "q": adam(critics, optim),
            "v": adam(self.v.parameters(), optim),
        }

    @torch.no_grad()
    def post_step(self) -> None:
        """Polyak update of the target critics: ``target += polyak * (online - target)``."""
        for online, target in ((self.q1, self.q1_target), (self.q2, self.q2_target)):
            for p, p_target in zip(online.parameters(), target.parameters(), strict=True):
                p_target.lerp_(p, self.polyak)

    @torch.no_grad()
    def validation_metrics(self, batch: Mapping[str, Any]) -> dict[str, float]:
        """:meth:`GCBC.validation_metrics` plus the mean of ``V`` over the batch."""
        metrics = super().validation_metrics(batch)
        pixels = frames_to_float(batch["frames"])
        vector = goal_vectors(batch["pose"], batch["goal_pose"][:, :2], self.offset, self.scale)
        value = self.v(pixels, torch.from_numpy(vector).to(pixels.device))
        metrics["value_mean"] = float(value.mean())
        return metrics
