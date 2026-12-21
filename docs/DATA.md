# Datasets and evaluation pairs

This page describes the training datasets of the paper (PADoom, DMLab, ProcTHOR), how to
download them (`python scripts/download.py dataset <padoom|dmlab|procthor> --root <folder>`: the
recorded files, from the v1.0 release, AGENTS.md section Datasets), how to regenerate them from
the shipped maps with `scripts/collect_dataset.py` and
`scripts/render_adoom.py`, and how the evaluation pairs of `benchmark/*/pairs/` were built
(`scripts/build_eval_pairs.py`). The collector itself is `jepath/data/collect.py`.

## 1. The datasets

| Dataset | Maps | Episodes (train / test) | Frames (train / test) |
|---|---|---|---|
| PADoom | MAP001-MAP050 of `benchmark/padoom` | 29,250 / 3,650 | 1,508,169 / 189,441 |
| DMLab | the 50 mazes of `benchmark/dmlab` | 29,250 / 3,650 | 617,069 / 76,790 |
| ProcTHOR | the 50 houses of `benchmark/procthor` | 29,250 / 3,650 | 1,126,072 / 139,571 |

Every episode is recorded in two views, first person and top-down (for PADoom: PDoom and ADoom).
Every map contributes 585 training and 73 test episodes. An episode has at least 12 frames (PADoom:
12 to 212). Folder sizes (videos and tables, decimal units):

| Dataset | `perspective_train` | `perspective_test` | `bev_train` | `bev_test` |
|---|---|---|---|---|
| PADoom | 20.0 GB | 2.5 GB | 0.82 GB | 0.10 GB |
| DMLab | 6.7 GB | 0.83 GB | 0.60 GB | 0.07 GB |
| ProcTHOR | 7.7 GB | 0.95 GB | 0.89 GB | 0.11 GB |

### Layout

```
<root>/perspective_train/<stem>.mp4   first-person video, 320 x 240, H.264 (yuv420p, crf 23)
<root>/perspective_train/<stem>.parquet
<root>/perspective_test/...
<root>/bev_train/<stem>.mp4           top-down video of the same episode (ADoom), same table
<root>/bev_test/...
<root>/stats.json                     scripts/compute_stats.py (training statistics)
<root>/routes/<stem>.txt              route records (written by scripts/collect_dataset.py)
```

`configs/data/{pdoom,adoom,dmlab,procthor}.yaml` point the trainers at these folders.

### Alignment

An episode of `T` actions has `T` frames and `T` table rows:

* frame `t` is the view **after** action `t`;
* row `t` holds `frame_id = t`, the action `t` (index into the 19-action table of
  `jepath/envs/actions.py`) and the state read **before** it: `health, armor, ammo2` (int64),
  `position_x, position_y, position_z, angle, pitch, roll` (float64, world units and degrees), and
  seven reward columns that are always 0.

So the pose shown by frame `t` and the action taken from it are row `t + 1`. The pose after the
last action is not in the table: the loader repeats row `T - 1` for the last frame
(`jepath/data/dataloader.py`), and the route record (`jepath/data/routes.py`) keeps the exact one.

## 2. Regenerating the training data

One command per map; collection is sequential (every episode depends on the earlier ones of its
run, through one random generator and a usage histogram of the actions), so maps run in parallel
processes, not episodes.

```
python scripts/collect_dataset.py --scenario benchmark/padoom/maps/MAP001.cfg --root PADoom
python scripts/collect_dataset.py --scenario benchmark/dmlab/scenarios/dmu9x9_01.yaml \
    --root DMLab --seed 100
python scripts/collect_dataset.py --scenario benchmark/procthor/scenarios/pth_train_03338.yaml \
    --root ProcTHOR --seed 100
python scripts/compute_stats.py --root PADoom --view perspective
```

Seeds: PADoom 42 on every map; DMLab and ProcTHOR `100 + p`, `p` the position of the map in the
`seen` list of its `benchmark.yaml`. DMLab needs `zip` on `PATH` (docs/DMLAB.md); ProcTHOR runs
under an X server (`scripts/procthor_with_xvfb.sh`, docs/PROCTHOR.md).

What a run does (the paper's recipe; `jepath/data/collect.py`):

1. Draw a start uniformly over the walkable cells whose 15 x 15-cell surroundings are free, then
   a goal at least 1000 units away (DMLab 600, ProcTHOR 400; best effort: a start with no cell that
   far gets the farthest), and plan the 8-connected shortest path on the walkable mask, pushed
   away from walls up to 45 units.
2. Follow it in the engine with the exploration controller: a random facing target held for 8
   steps, and among the moves that follow the path within 30 degrees of the best one, an action
   drawn with weights favouring rarely used actions and moves away from walls (120 units). Idle
   bursts (probability 0.05 per step, 1 to 3 actions; 2 idle actions at the start of half the
   episodes) show the agent standing and coasting. An agent that moves less than 8 units in 8
   actions turns in place; 7 such recoveries, or an exhausted step budget, reject the attempt.
3. An attempt that reaches the goal (within 100 units; ProcTHOR 60) is an episode. Episodes
   shorter than 12 actions are dropped; the first 585 others go to `train`, the next 73 to `test`.

The stem of an episode is `<map>_episode_<n>`, `n` counting the accepted episodes of the run.
The ViZDoom engine runs without camera bob (`view_bob=0.0`), as the datasets were rendered.

Time measured on one host (64 cores, shared with other jobs), one process per map, both views:
PADoom MAP001 18 min for its 658 kept episodes, DMLab dmu9x9_01 15 min; ProcTHOR -- per house
(0.3 s per action on 2 episodes, AI2-THOR's software renderer).

**What is reproduced exactly.** The collector reproduces the paper's collections episode for
episode: same routes, same tables (parquet bytes), same first-person videos (mp4 bytes) on
ViZDoom and DMLab, same top-down videos. Checked here: the full MAP001 run (658 episodes) equals
the paper's MAP001 collection file for file, and the 74 of them in the PADoom dataset in both
views; the full dmu9x9_01 run equals the maze's 658 DMLab episodes (both views, same split);
MAP021 (28 episodes, 372 rejected attempts) and 2 ProcTHOR episodes as well, except that
ProcTHOR's first-person frames carry the software renderer's run-to-run noise (decoded mean
|difference| 0 to 0.5 / 255). Byte identity of the files needs the versions they were written
with: vizdoom 1.2.4, numpy 1.26.4 (random streams), pandas 2.3.3 + pyarrow 22.0.0 (parquet),
imageio-ffmpeg 0.6.0 (H.264, default thread count).

**What differs from the released files.** The DMLab and ProcTHOR datasets were selected exactly by
the rule above; their files are named `MAP2nn_<maze>_episode_<n>` / `MAP3nn_<house>_episode_<n>`
(`nn` = 01 + position). The PADoom dataset was selected otherwise: 20,000 episodes were collected
per map (a second run with seed 43 on MAP002, MAP010, MAP015, MAP044, whose episodes are
renumbered), episodes shorter than 12 actions were dropped, the last 5% of each collection formed
the test pool, and 585 training and 73 test episodes per map were drawn at random from the pools.
Its file list, `benchmark/padoom/dataset_episodes.csv`, is therefore the definition of the PADoom
dataset: one row per episode with its `stem`, its `split`, and the `map`, `seed` and `n` of the
collection it comes from (seed 43 for 501 episodes of MAP002, MAP010, MAP015 and MAP044, seed 42
otherwise). `collect_dataset.py` gives the same recipe and, for the same `(map, seed, n)`, the same
episode: the list says which episodes of a long enough run of each `(map, seed)` form the dataset.

## 3. The top-down view (ADoom)

```
python scripts/render_adoom.py --root PADoom --masks benchmark/padoom/masks
```

draws `bev_<split>/<stem>.mp4` for every `perspective_<split>/<stem>.parquet`: the walkable mask
of the map stretched to 320 x 240 (white free space, black walls) with a red dot of radius 4.5
pixels at the pose after each action: rows `1 .. T-1` of the table, then the last pose of
`routes/<stem>.txt`. It reproduces the ADoom videos of PADoom byte for byte.
`collect_dataset.py` draws the same frames while collecting.

## 4. Evaluation pairs

```
python scripts/build_eval_pairs.py --benchmark padoom --pairs seen_hard --out pairs
python scripts/build_eval_pairs.py --benchmark padoom --pairs seen_hard --out pairs \
    --maps MAP001 --routes <folder with MAP001/ route records>
```

writes `pairs/<set>/<map>.txt` (+ `.random.tsv`, `.heuristic.tsv` for certified sets), the
format of `benchmark/padoom/pairs/README.md`. On DeepMind Lab, whose motion depends on the engine
calls made before in the same process, the paper built each maze in its own process: run one
`--maps <maze>` per command (the script refuses several DMLab mazes in one call). Without
`--routes`, the routes are collected first into `pairs/routes/`. Every pair set starts from
**expert routes**: the same collector, greedy (it turns to face its path, then always takes the
best move), between a start and a goal whose straight line is blocked (a point of it off the mask
or closer than 16 units to a wall).

| Pair sets | Routes per map | Route seed | Min. start-goal | Cut |
|---|---|---|---|---|
| PADoom Normal | 20 | 42 | 200 | windows |
| PADoom Hard | 200 (+200 while < 10 pairs) | 42 (43, 44) | 1200 | windows + random + controller |
| DMLab Normal | 600 (9 x 9), 160 (11 x 11) | 7000 + p | 600 | windows + random |
| DMLab Hard | the Normal routes | | | windows + random + controller |
| ProcTHOR | 20 (+ extra routes, see below) | 7000 + p | 400 | whole routes |

The sets are `seen_normal`, `unseen_normal`, `seen_hard`, `unseen_hard` (PADoom), `normal`, `hard`
(DMLab), `long_horizon`, `medium_length` (ProcTHOR). A PADoom Hard map that holds fewer than 10
pairs after its 200 routes receives 200 more with seed 43, then 44.

**Windows.** Routes are read in file-name order; each gives at most one pair, at most 10 per map.
A window of 10 actions starting at step 4 or later qualifies when its start and goal are at least
150 units apart, its straight line is blocked, and the 8-connected shortest path on the mask is at
least 1.05 times the straight line. The qualifying window with the largest ratio is kept; with
certificates, the windows are tried in decreasing ratio and the first that both baselines fail
is kept:

* **random**: from a teleport to the start at rest, a uniform policy over the 19 actions drawn
  from `numpy.random.default_rng([seed, pair_idx])`, for each seed of 0, 1, 2, 42, 43, 44, must
  stay at least 50 units from the goal for 60 actions;
* **controller**: a blind goal-bearing controller (walk, walk and turn, strafe and turn, or turn
  toward the goal) must stay at least 50 units from the goal for 60 actions, and the point of its
  closest approach must not have a clear straight line to the goal.

`pair_idx` keys the random stream: a certified file is never renumbered.

**Whole routes (ProcTHOR).** The start of a pair is the route's pose after 4 actions, its goal the
route's last pose; a route qualifies with 15 or more actions after the start and a shortest path
of 688 units or more. The largest set of at most 4 qualifying routes whose starts, goals and
reversed trips are pairwise 160 units apart or more is kept (ties: the earliest routes).
`medium_length` takes the same pairs with the goal after `round(3/4 a)` of the `a` actions.

**Paper-specific facts.** MAP021's 200-route collection stopped at its attempt limit after 125
routes and its top-ups gave 3 Hard pairs: the builder writes them, the paper's `seen_hard` set
leaves the map out (49 files). Of the other maps only MAP083 needed a top-up (its 10th Hard pair
comes from a seed-43 route).
`seen_normal/MAP037.txt` holds 9 pairs. The paper's ProcTHOR houses received extra routes by hand
(10 per chunk, seed `8000 + 100 c + p`, start-goal at least 600 units) until they held 4 pairs; the
process was stopped before every house did, so the shipped ProcTHOR pairs are reproduced from the
paper's route records, not from a fresh collection.

Verified: cut from the paper's route records, the release builder writes data rows identical to
the shipped files (PADoom Normal: 6 maps; Hard: MAP001 and MAP083, certificate tables included;
DMLab Normal and Hard: dmu9x9_09; ProcTHOR: all 100 files), and the greedy collector reproduces
the paper's route records (PADoom MAP001, MAP051, Hard MAP001; DMLab dmu9x9_09). Time here:
a Normal map in seconds (MAP001 from scratch, its 20 routes included: 8 to 16 s); the Hard pairs
of MAP001 from its 200 routes 3 to 7 min depending on the load (the engine rolls the baselines on
770 windows), MAP083 from its 600 routes 15 min; the 100 ProcTHOR files 3 min.
