# AGENTS.md

Setup and usage guide for coding agents (Claude Code, Codex, Gemini CLI, ...) and for anyone who
wants every detail. [README.md](README.md) is the overview for people. `CLAUDE.md` and
`GEMINI.md` point here.

## Setup, in order

1. Create the environment and install the package from the clone (section Install).
2. Extract the benchmark files: `python scripts/benchmark_files.py unpack`.
3. Download the checkpoints into `checkpoints/` (section Checkpoints), or load one with
   `torch.hub` (`hubconf.py`).
4. Check the install with the four commands of section Quickstart; the planning run must print
   `SR 100.0 | SPL 97.7`.
5. Only for training or for the full evaluation: download a dataset (section Datasets) and run
   `python scripts/compute_stats.py --root <folder> --view perspective` once.

Ask the user before starting anything that costs GPU hours: the scripts of section Reproduce the
paper take from minutes to hundreds of GPU-hours, and their cost is listed.

## Install

From a clone of this repository (the code reads `configs/` and `benchmark/` from the clone, so
install it in editable mode):

```bash
conda env create -f environment.yml && conda activate jepath   # Python 3.11, FFmpeg 6.1.1
# or, in a Python 3.11 environment with FFmpeg's shared libraries (major version 4 to 8):
pip install -e ".[vizdoom]"
python -c "from torchcodec.decoders import VideoDecoder"   # checks that FFmpeg is found
python scripts/benchmark_files.py unpack                   # extracts the maps, masks and pairs
```

The maps, scenarios, walkable masks and evaluation pairs of `benchmark/` are stored as archives
(`benchmark/archives/*.tar.gz`, 1,350 files in 9 archives): the last command extracts and verifies
them, once per clone.

`environment.yml` installs the exact versions of `requirements-lock.txt`. Extras: `vizdoom` (the
PADoom engine), `dmlab` and `procthor` (what the data collector needs on those engines),
`diffusion` (NWM, RAE-NWM), `dev` (tests: `pytest tests -q`). DeepMind Lab is built from source
([docs/DMLAB.md](docs/DMLAB.md)); AI2-THOR runs in its own Python under a headless X server
([docs/PROCTHOR.md](docs/PROCTHOR.md)). The frozen encoders are downloaded from the Hugging Face
Hub on first use, and the episode index of a dataset folder is written to `$JEPATH_CACHE`
(default `~/.cache/jepath`) the first time it is read. `pytest tests -q` takes about 9 minutes on
one H100 machine with every dataset and engine present; a test whose dataset, engine or GPU is
missing is skipped.

GPU, measured on one H100 (95 GB): planning with the paper's 150 candidates peaks at about 38 GiB
allocated and 80 GiB reserved by PyTorch (JEPath, JEPA-WM_prop); smaller GPUs were not tested.
Training JEPath takes 22.7 GiB at 16 clips per GPU.

## Quickstart

On the PADoom sample shipped in `tests/data/padoom_sample` (8 training and 4 test episodes) and the
released JEPath checkpoint: train for 20 steps, plan one evaluation pair, score it, and measure
the odometry on the sample's 3 test clips.

```bash
python train_world_model.py --method jepath --dataset pdoom dataset.root=tests/data/padoom_sample \
    train.devices=1 train.batch_size=4 train.per_device_batch_size=4 train.total_steps=20 \
    --out runs/quickstart
python eval_planning.py --checkpoint checkpoints/jepath_pdoom.pt --pairs seen_hard \
    --maps MAP001 --pair-idx 0 --seed 42
python scripts/score.py results/jepath/pdoom/seen_hard/seed42 --allow-missing
python eval_odometry.py --checkpoint checkpoints/jepath_pdoom.pt \
    dataset.root=tests/data/padoom_sample --clips tests/data/padoom_sample/odometry_clips.csv
```

On one H100 the four commands take about 1 min, 1.5 min, 1 s and 15 s. The planning run reaches
the goal (`SR 100.0 | SPL 97.7` for its one episode); the scorer prints the same cell, for 1 of
the 490 pairs of the set. The training run writes 1.8 GB to `runs/quickstart` (its checkpoint,
and `last.pt`, which also holds the optimizer state). Its checkpoint plans the same way, under
its own row name:

```bash
python eval_planning.py --checkpoint runs/quickstart/checkpoints/step_0000020.pt \
    --pairs seen_hard name=quickstart --maps MAP001 --pair-idx 0 --seed 42
```

## Datasets

| Dataset | Episodes per map (train / test) | Size: first person, top-down | Download |
|---|---|---|---|
| PADoom: 50 seen Doom maps | 585 / 73 | 22.5 GB, 0.93 GB | -- |
| DMLab: 50 DeepMind Lab mazes | 585 / 73 | 7.5 GB, 0.67 GB | -- |
| ProcTHOR: 50 ProcTHOR-10k houses | 585 / 73 | 8.6 GB, 1.0 GB | -- |

A dataset folder holds `perspective_{train,test}/` (first person), `bev_{train,test}/` (top-down),
one `.mp4` + `.parquet` (actions and poses) per episode, and `stats.json`, written by
`python scripts/compute_stats.py --root <folder> --view perspective`. Sizes are in decimal units,
videos and tables of both splits. The maps, walkable masks and evaluation pairs are in
`benchmark/` (extracted by `python scripts/benchmark_files.py unpack`), and the episodes of
PADoom are listed in `benchmark/padoom/dataset_episodes.csv`.
[docs/DATA.md](docs/DATA.md) gives the layout, the frame counts and the commands that regenerate
the datasets and the pairs.

## Checkpoints

Download: the [v1.0 release](https://github.com/LounesMD/JEPath/releases/tag/v1.0) of this repository. Put the files in `checkpoints/`.
`torch.hub.load("LounesMD/JEPath", "jepath_pdoom", weights="checkpoints/jepath_pdoom.pt")` loads a
JEPath file without the scripts ([hubconf.py](hubconf.py)). Sizes, md5 sums, training steps and the
appendix results of each file: [checkpoints/README.md](checkpoints/README.md).

| File | Method, benchmark | Paper results |
|---|---|---|
| `jepath_pdoom.pt` | JEPath, PDoom | every JEPath result on PDoom |
| `jepath_adoom.pt` | JEPath, ADoom | PADoom evaluation (ADoom) |
| `jepath_dmlab.pt` | JEPath, DMLab | DMLab evaluation |
| `jepath_procthor.pt` | JEPath, ProcTHOR | ProcTHOR evaluation |
| `jepa_wm_pdoom.pt` | JEPA-WM_prop, PDoom | Planning; planning time |
| `dino_wm_pdoom.pt` | DINO-WM and DINO-WM_prop, PDoom | Planning; PADoom evaluation; time |
| `dino_wm_adoom.pt` | DINO-WM and DINO-WM_prop, ADoom | PADoom evaluation |
| `dino_wm_procthor.pt` | DINO-WM_prop, ProcTHOR | ProcTHOR evaluation |
| `ts_pdoom.pt`, `ts_adoom.pt` | TS, PDoom and ADoom | PADoom evaluation; time (PDoom) |
| `gciql_pdoom_s{42,43,44}.pt` | GCIQL, PDoom, one per training seed | Planning |
| `blind_gciql_pdoom_s{42,43,44}.pt` | Blind-GCIQL, PDoom | Planning |
| `gcbc_pdoom_s{42,43,44}.pt` | GCBC, PDoom | Planning |

One DINO-WM file gives two rows: DINO-WM as is, DINO-WM_prop with `eval_planning.py --planning
dino_wm_prop` (the pose term added to the cost). Not released: NWM, RAE-NWM, JEPath_small, the
DMLab baselines and the ProcTHOR JEPA-WM_prop.

## Reproduce the paper

The paper's Table 1 is printed in [README.md](README.md#results). One script per paper result. Each
runs `eval_planning.py` (or `eval_odometry.py`) for every row, pair set and seed, writing to
`results/` in the current folder (a rerun resumes), then prints the cells with `scripts/score.py`.
Its header lists the variables that run a slice (`MAPS`, `SEEDS`, `PAIR_IDX`, ...). Costs are
estimates: measured time per plan on one H100 x number of plans.

| Paper result | Script: `bash scripts/reproduce/<script>` | Cost |
|---|---|---|
| Planning (Table 1), all rows but NWM and RAE-NWM | `planning.sh` | 390 GPU-h |
| PADoom evaluation (ADoom vs PDoom) | `adoom_vs_pdoom.sh` | 150 GPU-h |
| DMLab evaluation, JEPath row | `dmlab.sh` | 58 GPU-h |
| ProcTHOR evaluation, JEPath and DINO-WM_prop rows | `procthor.sh` | 39 GPU-h |
| Noise on the pose | `pose_noise.sh` | 130 GPU-h |
| Balancing planning costs (figure, cost weight omega) | `cost_weight.sh` | 196 GPU-h |
| Odometry (accuracy of the ego-motion head), JEPath row | `odometry.sh` | 2 GPU-min |
| Planning time, the five released world models | `planning_time.sh` | 1 GPU-h |
| Blind-JEPath (black frames), not printed in the paper | `black_frames.sh` | 32 GPU-h |

A cost counts every run of its script, but a run another script has made is resumed, not redone:
the PDoom runs of JEPath, DINO-WM and DINO-WM_prop on the seen Hard pairs are shared by
`planning.sh`, `adoom_vs_pdoom.sh`, `pose_noise.sh` and `cost_weight.sh`. `odometry.sh` needs
`PADOOM=<PADoom folder>`. NWM and RAE-NWM need retraining (no weights are released): their numbers
are not reproduced here.

## Train

`train_world_model.py` trains every world model and `train_policy.py` every policy, from the
recipe in `configs/methods/<method>.yaml`; `key=value` overrides either the recipe or the dataset
description `configs/data/<dataset>.yaml`.

```bash
python scripts/compute_stats.py --root /data/PADoom --view perspective   # once per dataset
python train_world_model.py --method jepath --dataset pdoom dataset.root=/data/PADoom
python train_world_model.py --method jepa_wm --dataset pdoom dataset.root=/data/PADoom
python train_world_model.py --method dino_wm --dataset pdoom dataset.root=/data/PADoom
python train_world_model.py --method ts --dataset pdoom dataset.root=/data/PADoom
python train_world_model.py --method nwm --dataset pdoom dataset.root=/data/PADoom
python train_world_model.py --method rae_nwm --dataset pdoom dataset.root=/data/PADoom
python train_policy.py --method gciql --dataset pdoom dataset.root=/data/PADoom train.seed=42
python train_policy.py --method gcbc --dataset pdoom dataset.root=/data/PADoom train.seed=42
python train_world_model.py --method dino_wm --dataset adoom dataset.root=/data/PADoom \
    data.frame_transform=unit_square_resize    # top-down: the same for ts
```

`--dataset adoom`, `dmlab` or `procthor` selects another dataset. On the top-down ADoom view,
DINO-WM and TS squash the frame to a square instead of centre-cropping it, which would cut the
map: the trainer refuses the crop there. A run writes to `runs/<method>_<dataset>_s<seed>` (or
`--out`) and resumes from it; a folder of another method, dataset or seed is refused. The policy
recipes call their keys `train.steps` and `train.device` (`cuda` or `cpu`), where the world models
have `train.total_steps` and `train.accelerator`. The paper trained JEPath on 4 H100 GPUs (16
clips each, 116,992 optimizer steps); `train.devices=1` keeps a recipe's batch by accumulating
gradients, and one JEPath optimizer step then takes 1.2 s on one H100.
[docs/TRAINING.md](docs/TRAINING.md) gives every recipe (devices, batch, steps), the measured cost
of each method, and what was checked against the paper's training runs.

## Repository layout

```
jepath/              geometry.py (ego-motion), metrics.py (SR, SPL), odometry.py, checkpoint.py,
                     config.py, optim.py, and:
jepath/methods/      one file per model: jepath, jepa_wm, dino_wm, ts, nwm, rae_nwm, gciql, gcbc
jepath/nn/           encoders, predictors, embeddings
jepath/data/         the dataloader, the dataset statistics, the data collector
jepath/envs/         ViZDoom, DeepMind Lab and AI2-THOR behind one interface; masks, top-down view
jepath/planning/     the CEM planner, the planning costs, the evaluation loop, the result files
jepath/third_party/  the NWM and RAE-NWM code the diffusion baselines build on
configs/             methods/ (training recipes), data/ (datasets), eval/planning.yaml (protocol)
benchmark/           padoom/, dmlab/, procthor/: maps, walkable masks, evaluation pairs
                     (stored in archives/, extracted by scripts/benchmark_files.py unpack)
train_world_model.py, train_policy.py, eval_planning.py, eval_odometry.py
hubconf.py           torch.hub entry points (jepath_pdoom, jepath_adoom, jepath_dmlab, jepath_procthor)
scripts/             score.py, compute_stats.py, compute_geodesics.py, collect_dataset.py,
                     render_adoom.py, build_eval_pairs.py, build_odometry_clips.py,
                     benchmark_files.py, procthor_with_xvfb.sh, reproduce/
docs/                DATA.md, TRAINING.md, DMLAB.md, PROCTHOR.md
tests/               unit and end-to-end tests, a PADoom sample (tests/data/padoom_sample)
```

## Reproducibility notes

* **Metric.** An episode succeeds when any pose it occupies lies within 25 world units of the goal;
  the budget is 60 actions (PADoom, DMLab) or 120 (ProcTHOR). SPL charges the path walked up to
  the first such pose against the shortest path on the walkable mask.
* **Standard deviation.** Sample standard deviation over the 3 runs of a cell (planner seeds
  42, 43, 44; for the policies, three training seeds). The paper printed the unseen-Hard cells of
  DINO-WM, DINO-WM_prop and JEPA-WM_prop with the population one (`score.py --ddof 0`, as
  `planning.sh` does). DMLab: which one the paper printed is not recorded (`dmlab.sh`).
* **Camera bob.** The training videos have none. The paper's first-person ViZDoom planning runs
  used the engine default (`view_bob` 0.25, `configs/eval/planning.yaml`), except the PDoom TS
  cell, planned without: `adoom_vs_pdoom.sh` sets `engine.vizdoom.view_bob=0` for it.
* **What was checked.** On the pairs compared (one pair to one whole map per row), the shipped
  commands execute the same actions through the same poses as the paper's runs, bit for bit, and
  the scorer gives the paper's per-pair results; the odometry row is reproduced to every printed
  digit. This was measured on one H100 with the versions of `requirements-lock.txt`; another GPU or
  library version can change floating-point results, and with them some plans (not tested).
* **ProcTHOR.** AI2-THOR's software renderer gives frames that differ by one grey level from one
  engine start to the next, which changes some plans: a rerun does not repeat the paper's
  trajectories, and is compared with it on success rates.
* **Policies.** The paper's policy runs drew their training episodes from a larger pool than the
  released split, and Blind-GCIQL's checkpoints were picked by an evaluation during training that
  is not released: a policy trained here is a new sample of the same recipe.
* **NWM, RAE-NWM.** Checked at model level only: from the same weights and batch, the release and
  the original code give the same training loss and gradient norm.

## Not covered

The readout ablations and the absolute-pose model; reading the true pose less often; the three
pathological arenas and their engine-rollout planner; the MCTS planner; the action-only and
two-frame visual-odometry rows of the odometry table; JEPath_small (capacity-matched baselines);
the re-rendered ADoom agents; the scaling and distance-to-target figures; the figure of motion
prediction against a wall; the training-data table.

## Tests and conventions

* `pytest tests -q` (needs the `dev` extra). A test whose dataset, engine or GPU is missing is
  skipped; with all of them it takes about 9 minutes on one H100 machine.
* After editing a file of `benchmark/<name>/{maps,masks,pairs,scenarios}/`, run
  `python scripts/benchmark_files.py pack` and commit the archives and `benchmark/archives.sha256`:
  `tests/test_benchmark_files.py` fails otherwise.
* Conventions shared by every method are at the top of `jepath/methods/base.py`: a pose is
  `(x, y, yaw)` in world units and degrees counter-clockwise from +x, an action is an index into
  the environment's action table, `actions[t]` is executed from `frames[t]`.
* A new method is one file of `jepath/methods/` that subclasses `WorldModel` or `Policy`, plus its
  recipe in `configs/methods/`.
