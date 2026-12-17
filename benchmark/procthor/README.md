# ProcTHOR: 50 houses for long-horizon navigation in AI2-THOR

The ProcTHOR benchmark of the paper's long-horizon experiments: 50 houses of the ProcTHOR-10k
training split, run in AI2-THOR, with the walkable mask of every house and two evaluation pair
sets of 171 routes each. The training dataset of the paper was collected in the same 50 houses.
Installing AI2-THOR, its Unity player and a headless display is described in
[docs/PROCTHOR.md](../../docs/PROCTHOR.md).

The files of `scenarios/`, `masks/` and `pairs/` are stored in `benchmark/archives/`: run
`python scripts/benchmark_files.py unpack` once after cloning (`pack` after changing one).

* `scenarios/<house>.yaml`: scenario of a house (`jepath.envs.procthor.scenario`): house file and
  its md5, units, move length, turn angle, camera;
* `scenarios/houses/<house>.json`: the house, exactly as ProcTHOR-10k distributes it;
* `scenarios/house_set1.json`: how the 50 houses were selected: criteria, houses with their position
  and room-count bin, reserves, rejected houses and why;
* `masks/<house>.npz`: walkable mask (`jepath.envs.masks.load_mask`); see "Masks" below;
* `masks/<house>.json`: build record of the mask: the scenario it was built for and build
  statistics;
* `pairs/<set>/<house>.txt`: evaluation pairs of the two pair sets of `benchmark.yaml`;
* `geodesics.json`: shortest-path length of every pair on its mask (`scripts/compute_geodesics.py
  --benchmark procthor`);
* `render_check/pth_train_03338_long_horizon_p000.npz`: the start view of pair 0 of
  `pth_train_03338` (long horizon), rendered by the renderer behind the training data; see
  docs/PROCTHOR.md;
* `benchmark.yaml`: engine, file patterns, houses, room-count groups, pair sets and their action
  budget;
* `MANIFEST.sha256`: SHA-256 of the data files: `scenarios/`, `masks/`, `pairs/`, `render_check/`
  and `geodesics.json` (`sha256sum -c MANIFEST.sha256`).

```python
from jepath.envs import make_env

env = make_env("benchmark/procthor/scenarios/pth_train_03338.yaml")  # starts AI2-THOR (~30-70 s)
env.reset()                          # the house's own spawn
env.restore(448.0, 212.0, 201.911)   # teleport (x, y in world units, heading in degrees)
env.step(10)                         # MOVE_FORWARD: 0.5 m = 40 units along the heading
first_person = env.frame()           # (240, 320, 3) uint8
env.close()
```

## Houses

ProcTHOR-10k training houses with 3 to 10 rooms, 50 to 250 m² of floor and a floor bounding-box
diagonal of at least 12 m, drawn with a fixed seed, 10 per room-count bin (3, 4, 5, 6-7, 8-10
rooms); the `groups` of `benchmark.yaml` are these bins. Five drawn houses failed a check of the
mask builder and were replaced by a reserve of the same bin (`house_set1.json`, `rejected`). The
final houses have 51.3 to 234.1 m² of floor. The dataset's episodes of the house at position `p`
of `house_set1.json` are named `MAP<301 + p>_<house>_episode_<n>`.

## Units and actions

World units are 80 per metre, so AI2-THOR's 0.20 m body radius is the 16-unit body radius of
the Doom maps: `x = 80 * thor_x`, `y = 80 * thor_z`, heading `= (90 - rotation_y) mod 360`,
counter-clockwise from +x. The 19 actions are the navigation table of `jepath.envs.actions`, with
the same indices as on PADoom. One action is one composite of native AI2-THOR moves of 0.5 m and
turns of 30 degrees (a turn combined with a move is split around it); a blocked move leaves the
pose unchanged and walls are not slid along (`jepath.envs.procthor.kinematics`).

## Masks

A ProcTHOR mask is AI2-THOR's **configuration space**, not the free floor: the positions the
agent's centre can take (AI2-THOR's reachable lattice at 0.1 m), each lattice point painted as its
own cell at 0.25 pixels per unit and the result dilated by 6 units, keeping the largest connected
region. AI2-THOR's interior walls are zero-thickness planes and the lattice stops about 0.2 m
from each side, so dilating by the full body radius would merge the two sides of a wall. The
mask is therefore 8 to 16 units (0.1 to 0.2 m) narrower than the free floor next to walls and
furniture, and it already accounts for the body: no clearance is added when testing a straight
line or a path on it. The geodesics of `geodesics.json` (the `l` of SPL) are 8-connected shortest
paths on these masks.

## Pair sets

Rows have the 15 columns of every pairs file of this repository
(`jepath.planning.results.read_pairs`): `pair_idx`, start pose, goal pose, `start_idx`,
`goal_idx`, the route origin, `spawn_idx`, the recorded `history_actions` from the origin to the
start, and the source route.

* **`long_horizon`** ("Full length", 171 pairs): whole routes of a greedy shortest-path expert,
  20 or more per house. The start is the route's pose after its first 4 actions (they are
  replayed to give the agent a real context), the goal its last pose. A route is kept when its
  start-to-goal geodesic is at least 688 units (8.6 m), out of reach of a single 10-action plan;
  per house, at most 4 routes are kept, chosen to be at least 160 units apart (start to start,
  goal to goal, or start to goal of the reverse trip). 36 houses have 4 pairs, 4 have 3, 5 have
  2 and 5 have 1. Geodesics 689 to 2285 units (median 891); the expert needed 16 to 62 actions
  (median 24).
* **`medium_length`** ("Medium length", 171 pairs): the same rows with the goal moved back to
  the route's pose after `round(3/4 x a)` of its `a` expert actions. Geodesics 479 to 1742 units
  (median 657).

Both sets are evaluated with 12 plans of 10 actions, i.e. 120 actions per episode, from a start
reached by replaying the recorded approach; replaying a route is exact in AI2-THOR, so a start
missed by more than 1 unit or 1 degree stops the run.

## Licences and credits

The 50 house files are taken unchanged from **ProcTHOR-10k** (Deitke et al., "ProcTHOR:
Large-Scale Embodied AI Using Procedural Generation", NeurIPS 2022), distributed by the Allen
Institute for AI under the Apache License 2.0 (https://github.com/allenai/procthor-10k). They are
run with **AI2-THOR** (Kolve et al., 2017; Apache License 2.0), which is installed separately and
is not redistributed here. The scenario files, masks, pair sets and the geodesic table were made
for this benchmark.
