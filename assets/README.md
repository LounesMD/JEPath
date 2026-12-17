# Media

## `jepath_planning.gif`

A real JEPath planning run, shown at the top of the repository's README, in the layout of the
paper's planning figure: observe (the first-person frames), imagine (the predicted ego-motion of
every step of 16 candidates, then their cost J and the sort by J), plan (the same imagined paths
on the map, the closest one executed, the true trajectory).

* The run: PADoom MAP008 (a training map), the nested pair 30 actions from its start, planner seed
  42, the paper's JEPath checkpoint and planner settings (CEM 150 x 5 rounds, 30 elites, horizon 10,
  replan every 10 actions, cost = distance of the imagined endpoint to the goal). 4 plans, 39
  actions, within 13.6 units of the goal. It was recorded on an RTX 2080 Ti; the paper's own run of
  this pair (on an H100) drew other CEM samples and reached it after 29 actions, so this episode is
  not one of the paper's table entries.
* Everything shown comes from that run: the first-person frames are re-rendered in ViZDoom from the
  executed actions (one per engine tic, every second tic shown) and checked against the run's
  recorded poses and observations; the table rows are the 16 lowest-cost candidates of the CEM
  round the executed sequence came from, first in sampling order, then sorted by their cost J (the
  distance of the imagined endpoint to the goal); each arrow is the ego-motion the world model
  predicted for that step, in the agent's frame (up = forward, longer = further, a curl = a turn in
  place, a red x = a move predicted blocked by a wall); the action names are the executed actions.
  A predicted step can point away from its action's direction: the agent keeps momentum.
* The world-model diagram in the middle column is static (taken from the authors' illustrative
  animation of the paper).
* 1120 x 600 pixels, 368 frames at 70 ms per frame (25.8 s), md5
  `60257bb54b60a6050f4cd7fe6d90ab7d`.
* The first-person panels show PADoom maps rendered by ViZDoom with the Freedoom 2 game data it
  bundles (BSD 3-clause licence, `LICENSES/BSD-3-Clause-Freedoom.txt`, see
  `THIRD_PARTY_NOTICES.md`).
* Licence: that of this repository (MIT, `LICENSE`).
