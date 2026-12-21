# AGENTS.md

Setup and usage guide for coding agents (Claude Code, Codex, Gemini CLI, ...) and for anyone who
wants every detail. [README.md](README.md) is the overview for people. `CLAUDE.md` and
`GEMINI.md` point here.

## Setup, in order

1. Create the environment and install the package from the clone (section Install).
2. Extract the benchmark files: `python scripts/benchmark_files.py unpack`.
3. Download the checkpoints: `python scripts/download.py checkpoints` (section Checkpoints).
4. Check the install with the four commands of section Quickstart; the planning run must print
   `SR 100.0 | SPL 97.7`.
5. Only for training, odometry or a full reproduction: download the datasets
   (`python scripts/download.py dataset padoom --root <folder>`, section Datasets) and run
   `python scripts/compute_stats.py --root <folder> --view perspective` once per dataset.
6. Then follow section Full reproduction: evaluate the released checkpoints, retrain every model,
   evaluate the retrained ones.

Ask the user before starting anything that costs GPU hours: the scripts of section Reproduce the
paper take from minutes to hundreds of GPU-hours, the trainings of section Full reproduction
from minutes to two GPU-days each, and their cost is listed. Downloads are 3.2 GB (checkpoints) and
41 GB (the three datasets): ask before those too when disk or bandwidth may be short.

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

`environment.yml` installs the exact versions of `requirements-lock.txt`, every extra included.
Extras of `pip install -e`: `vizdoom` (the PADoom engine), `dmlab` and `procthor` (what the data
collector needs on those engines), `diffusion` (NWM, RAE-NWM), `dev` (tests: `pytest tests -q`).
DeepMind Lab is built from source ([docs/DMLAB.md](docs/DMLAB.md)); AI2-THOR runs in its own
Python under a headless X server ([docs/PROCTHOR.md](docs/PROCTHOR.md)): only the DMLab and
ProcTHOR planning evaluations and data collection need them, training on their datasets does not.
The frozen encoders are downloaded from the Hugging Face Hub on first use, and the episode index of
a dataset folder is written to `$JEPATH_CACHE` (default `~/.cache/jepath`) the first time it is
read. `pytest tests -q` takes about 9 minutes on one H100 machine with every dataset and engine
present; a test whose dataset, engine or GPU is missing is skipped.

### GPU memory

Measured on one H100 (95 GB): planning with the paper's 150 candidates peaks at about 38 GiB
allocated and 80 GiB reserved by PyTorch (JEPath, JEPA-WM_prop). Training JEPath takes 22.7 GiB at
16 clips per GPU; the other methods are in [docs/TRAINING.md](docs/TRAINING.md) (RAE-NWM: 45.5 GiB
at 32 per GPU).

On a 40 GB GPU (measured: one A100-PCIE-40GB) the JEPath planning run of the Quickstart stops with
`CUDA out of memory` (about 13 GiB reserved but unallocated). Let PyTorch's allocator grow its
segments instead, for every planning command and `scripts/reproduce/` script:

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

Use this name, not `PYTORCH_ALLOC_CONF`: torch 2.9.1 prints that the first is deprecated in favour
of the second, but did not apply the second here (the run stopped the same way). With it the Quickstart planning run gives the same `SR 100.0 | SPL 97.7`, the GPU is full (nothing
else can run on it), and a plan takes 32 s instead of 13.3 s: multiply the planning costs below by
about 2.4. Lowering `planner.cem.num_samples` would also fit, but it changes the plans: do not do it
to reproduce the paper. A training run that does not fit lowers `train.per_device_batch_size`: the
effective batch `train.batch_size` is kept by accumulating gradients.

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

On one H100 the four commands take about 1 min, 1.5 min, 1 s and 15 s (on an A100 40 GB: 1.8 min,
3.8 min, 1 s, 20 s, with the allocator setting of section GPU memory). The planning run reaches
the goal (`SR 100.0 | SPL 97.7` for its one episode); the scorer prints the same cell, for 1 of
the 490 pairs of the set. The training run writes 1.8 GB to `runs/quickstart` (its checkpoint,
and `last.pt`, which also holds the optimizer state). Its checkpoint plans the same way, under
its own row name:

```bash
python eval_planning.py --checkpoint runs/quickstart/checkpoints/step_0000020.pt \
    --pairs seen_hard name=quickstart --maps MAP001 --pair-idx 0 --seed 42
```

## Datasets

The three training datasets of the paper, as recorded for it, are files of the
[v1.0 release](https://github.com/LounesMD/JEPath/releases/tag/v1.0), in tar shards of at most
1.9 GB. `scripts/download.py` downloads the shards of a dataset, checks each against the SHA-256
of `scripts/release_assets.tsv`, extracts it into the dataset folder and deletes it (so the disk
needs the dataset plus one shard); run again, it resumes where it stopped.

```bash
python scripts/download.py dataset padoom --root /data/PADoom
python scripts/download.py dataset dmlab --root /data/DMLab
python scripts/download.py dataset procthor --root /data/ProcTHOR
python scripts/compute_stats.py --root /data/PADoom --view perspective   # once per folder
python scripts/download.py list                                          # every release file
```

| Dataset | Episodes per map (train / test) | Size: first person, top-down | Used by |
|---|---|---|---|
| PADoom: 50 seen Doom maps | 585 / 73 | 22.5 GB, 0.93 GB | every PDoom and ADoom model, odometry |
| DMLab: 50 DeepMind Lab mazes | 585 / 73 | 7.5 GB, 0.67 GB | `jepath_dmlab.pt` |
| ProcTHOR: 50 ProcTHOR-10k houses | 585 / 73 | 8.6 GB, 1.0 GB | `jepath_procthor.pt`, `dino_wm_procthor.pt` |

`--views perspective` or `--views bev` and `--splits train` or `--splits test` download a part:
the first-person methods read `perspective_{train,test}/`, the ADoom ones `bev_{train,test}/`,
the odometry evaluation `perspective_test/` only. Evaluation by planning reads no dataset: it runs
the engine on the pairs of `benchmark/`.

A dataset folder holds `perspective_{train,test}/` (first person), `bev_{train,test}/` (top-down),
one `.mp4` + `.parquet` (actions and poses) per episode, and `stats.json`, written by
`python scripts/compute_stats.py --root <folder> --view perspective` (it serves both views).
Sizes are in decimal units, videos and tables of both splits. Check of a download: the statistics
give the motion scales stored in the JEPath checkpoints, `ego_motion.sigma` = [21.12, 23.33]
(PADoom), [28.03, 36.08] (DMLab), [20.55, 25.12] (ProcTHOR), and 1,508,169 / 617,069 / 1,126,072
training frames. The episodes of PADoom are listed in `benchmark/padoom/dataset_episodes.csv`.
[docs/DATA.md](docs/DATA.md) gives the layout, the frame counts and the commands that regenerate
the datasets and the pairs from the maps.

## Checkpoints

```bash
python scripts/download.py checkpoints                 # the 20 files below into checkpoints/ (3.2 GB)
python scripts/download.py checkpoints jepath_pdoom    # one of them
```

The files are those of the [v1.0 release](https://github.com/LounesMD/JEPath/releases/tag/v1.0),
verified against `scripts/release_assets.tsv` (a file already present and correct is not
downloaded again). By hand: `curl -LO https://github.com/LounesMD/JEPath/releases/download/v1.0/<file>`
into `checkpoints/`, and compare with the md5 sums of [checkpoints/README.md](checkpoints/README.md).
`torch.hub.load("LounesMD/JEPath", "jepath_pdoom", weights="checkpoints/jepath_pdoom.pt")` loads a
JEPath file without the scripts ([hubconf.py](hubconf.py)). Sizes, md5 sums, training steps and
the appendix results of each file: [checkpoints/README.md](checkpoints/README.md).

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
| `nwm_pdoom.pt` | NWM, PDoom | Planning (one planner seed) |
| `gciql_pdoom_s{42,43,44}.pt` | GCIQL, PDoom, one per training seed | Planning |
| `blind_gciql_pdoom_s{42,43,44}.pt` | Blind-GCIQL, PDoom | Planning |
| `gcbc_pdoom_s{42,43,44}.pt` | GCBC, PDoom | Planning |

One DINO-WM file gives two rows: DINO-WM as is, DINO-WM_prop with `eval_planning.py --planning
dino_wm_prop` (the pose term added to the cost). Not released, because their weights were not
kept after the paper's runs: RAE-NWM, the DMLab baselines and the ProcTHOR JEPA-WM_prop (RAE-NWM
can be retrained: section Full reproduction). JEPath_small is not released either.

## Reproduce the paper

The paper's Table 1 is printed in [README.md](README.md#results). One script per paper result. Each
runs `eval_planning.py` (or `eval_odometry.py`) for every row, pair set and seed, writing to
`results/` in the current folder (a rerun resumes), then prints the cells with `scripts/score.py`.
Its header lists the variables that run a slice (`MAPS`, `SEEDS`, `PAIR_IDX`, ...) and
`CHECKPOINTS=<folder>`, the folder its `.pt` files are read from (default `checkpoints/`). Costs
are estimates: measured time per plan on one H100 x number of plans.

| Paper result | Script: `bash scripts/reproduce/<script>` | Cost |
|---|---|---|
| Planning (Table 1), all rows but NWM and RAE-NWM | `planning.sh` | 390 GPU-h |
| Planning (Table 1), NWM row (one seed, as the paper) | `ROWS=nwm SEEDS=42 planning.sh` | not measured |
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
`planning.sh`, `adoom_vs_pdoom.sh`, `pose_noise.sh` and `cost_weight.sh`, so the nine scripts
together cost about 870 H100-hours, not their sum (1,000). `odometry.sh` needs `PADOOM=<PADoom folder>`;
`dmlab.sh` and `procthor.sh` need the engines of docs/DMLAB.md and docs/PROCTHOR.md. Every script
runs a slice in minutes, which is the check to make before a full run, e.g.
`MAPS=MAP001 PAIR_IDX=0 SEEDS=42 bash scripts/reproduce/planning.sh`.

The episodes are independent: to spread a script over several GPUs, start it once per GPU, each
in its own folder (two processes must not append to the same run), with its own `MAPS` (or `SEEDS`)
and `CUDA_VISIBLE_DEVICES`, the slices together covering every map. The shards of a run carry the
same `run.json` and merge by concatenating their `episodes.jsonl`; the script run once more in the
merged folder, without `MAPS`, finds every episode done and scores the full cells:

```bash
mkdir -p all
for d in gpu*/results/*/*/*/seed*; do
  r=${d#*/}; mkdir -p all/$r; cp $d/run.json all/$r/; cat $d/episodes.jsonl >> all/$r/episodes.jsonl
done
cd all && bash ../scripts/reproduce/planning.sh
```

## Full reproduction

Everything the paper prints that this release covers, from nothing. Three stages; each needs the
one before, and the third is the only one that tests the training code.

**1. The released checkpoints.** Setup steps 1 to 5, then every script of section Reproduce the
paper, in one results folder (about 870 H100-hours). This reproduces the paper's runs: the same
actions through the same poses, bit for bit on an H100 with the locked versions (section
Reproducibility notes).

**2. Retrain every model.** The datasets of section Datasets and their `stats.json`, then one
command per released file. A world-model run uses `train.devices` GPUs of one machine (Fabric
starts one process per GPU: JEPath and JEPA-WM_prop default to 4, the others to 1);
`train.devices=1` keeps the recipe's batch by accumulating gradients. An interrupted run resumes
from its `last.pt` when the same command is run again; a policy run does not resume.

```bash
PADOOM=/data/PADoom DMLAB=/data/DMLab PROCTHOR=/data/ProcTHOR
python train_world_model.py --method jepath --dataset pdoom dataset.root=$PADOOM
python train_world_model.py --method jepath --dataset adoom dataset.root=$PADOOM
python train_world_model.py --method jepath --dataset dmlab dataset.root=$DMLAB
python train_world_model.py --method jepath --dataset procthor dataset.root=$PROCTHOR
python train_world_model.py --method jepa_wm --dataset pdoom dataset.root=$PADOOM
python train_world_model.py --method dino_wm --dataset pdoom dataset.root=$PADOOM
python train_world_model.py --method dino_wm --dataset adoom dataset.root=$PADOOM \
    data.frame_transform=unit_square_resize
python train_world_model.py --method dino_wm --dataset procthor dataset.root=$PROCTHOR
python train_world_model.py --method ts --dataset pdoom dataset.root=$PADOOM
python train_world_model.py --method ts --dataset adoom dataset.root=$PADOOM \
    data.frame_transform=unit_square_resize
python train_world_model.py --method nwm --dataset pdoom dataset.root=$PADOOM
python train_world_model.py --method rae_nwm --dataset pdoom dataset.root=$PADOOM
for seed in 42 43 44; do
  python train_policy.py --method gciql --dataset pdoom dataset.root=$PADOOM train.seed=$seed \
      train.frame_cache=/data/padoom_frames
  python train_policy.py --method gcbc --dataset pdoom dataset.root=$PADOOM train.seed=$seed \
      train.frame_cache=/data/padoom_frames
done
```

| Release file | The file the run writes | Cost on one H100 |
|---|---|---|
| `jepath_pdoom.pt`, `jepath_adoom.pt`, `jepath_dmlab.pt`, `jepath_procthor.pt` | `runs/jepath_<dataset>_s84925/checkpoints/step_0116992.pt` | 39 GPU-h each |
| `jepa_wm_pdoom.pt` | `runs/jepa_wm_pdoom_s84925/checkpoints/step_0116992.pt` | 45 GPU-h |
| `dino_wm_pdoom.pt`, `dino_wm_adoom.pt`, `dino_wm_procthor.pt` | `runs/dino_wm_<dataset>_s0/checkpoints/step_0234000.pt` | 13 GPU-h each |
| `ts_pdoom.pt`, `ts_adoom.pt` | `runs/ts_<dataset>_s0/checkpoints/step_0234000.pt` | 6 GPU-h each |
| `nwm_pdoom.pt` | `runs/nwm_pdoom_s0/checkpoints/step_0117000.pt` | 47 GPU-h |
| `rae_nwm_pdoom.pt` (not released) | `runs/rae_nwm_pdoom_s0/checkpoints/step_0117000.pt` | 36 GPU-h |
| `gciql_pdoom_s<seed>.pt` (and Blind-GCIQL) | `runs/gciql_pdoom_s<seed>/checkpoints/step_0060000.pt` | 0.6 GPU-h each |
| `gcbc_pdoom_s<seed>.pt` | `runs/gcbc_pdoom_s<seed>/checkpoints/step_0060000.pt` | 0.2 GPU-h each |

Costs: optimizer steps x the seconds per step measured in docs/TRAINING.md, validation passes and
the policies' frame decoding not counted; about 340 H100-hours for the 18 runs. The policies decode
every frame into GPU memory (15.3 GB for PADoom); `train.frame_cache` keeps the decoded frames on
disk for the next five runs. Recipes, memory and what was checked against the paper's training
runs: [docs/TRAINING.md](docs/TRAINING.md).

**3. Evaluate the retrained models.** Give the run files their release names in one folder, then
run the scripts of section Reproduce the paper on it, in a new results folder (the rows are named
after the method, so a folder that holds the released runs would resume them instead):

```bash
mkdir -p retrained
link() { ln -sf "$PWD/runs/$2" "retrained/$1.pt"; }
for d in pdoom adoom dmlab procthor; do link jepath_$d jepath_${d}_s84925/checkpoints/step_0116992.pt; done
link jepa_wm_pdoom jepa_wm_pdoom_s84925/checkpoints/step_0116992.pt
for d in pdoom adoom procthor; do link dino_wm_$d dino_wm_${d}_s0/checkpoints/step_0234000.pt; done
for d in pdoom adoom; do link ts_$d ts_${d}_s0/checkpoints/step_0234000.pt; done
link nwm_pdoom nwm_pdoom_s0/checkpoints/step_0117000.pt
link rae_nwm_pdoom rae_nwm_pdoom_s0/checkpoints/step_0117000.pt
for s in 42 43 44; do
  link gciql_pdoom_s$s gciql_pdoom_s$s/checkpoints/step_0060000.pt
  link gcbc_pdoom_s$s gcbc_pdoom_s$s/checkpoints/step_0060000.pt
done

mkdir -p eval_retrained && cd eval_retrained
export CHECKPOINTS=$PWD/../retrained
bash ../scripts/reproduce/planning.sh                         # every Table 1 row but NWM, RAE-NWM
ROWS="nwm rae_nwm" SEEDS=42 bash ../scripts/reproduce/planning.sh   # the paper ran them once
bash ../scripts/reproduce/adoom_vs_pdoom.sh
PADOOM=/data/PADoom bash ../scripts/reproduce/odometry.sh
# ... and the other scripts of section Reproduce the paper
```

With no `blind_gciql_pdoom_s<seed>.pt` in `CHECKPOINTS`, `planning.sh` evaluates the GCIQL file
with black frames (`options.black_frames=true`), which is what Blind-GCIQL is. NWM and RAE-NWM
planning time was not measured for this release: run a slice first. NWM planning decodes the 128
candidates of an iteration in one batch and does not fit on a 40 GB GPU. A retrained model is a new
sample of its recipe, not the paper's weights (docs/TRAINING.md, section 6): compare its cells with
the paper's within the spread over seeds, not digit for digit.

Regenerating the datasets and the evaluation pairs themselves from the maps is in
[docs/DATA.md](docs/DATA.md) (the collector reproduces the recorded episodes file for file).

## Train

`train_world_model.py` trains every world model and `train_policy.py` every policy, from the
recipe in `configs/methods/<method>.yaml`; `key=value` overrides either the recipe or the dataset
description `configs/data/<dataset>.yaml`. Section Full reproduction lists the command of every
released file.

```bash
python scripts/compute_stats.py --root /data/PADoom --view perspective   # once per dataset
python train_world_model.py --method jepath --dataset pdoom dataset.root=/data/PADoom
python train_policy.py --method gciql --dataset pdoom dataset.root=/data/PADoom train.seed=42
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
scripts/             download.py (checkpoints, datasets; release_assets.tsv), score.py,
                     compute_stats.py, compute_geodesics.py, collect_dataset.py, render_adoom.py,
                     build_eval_pairs.py, build_odometry_clips.py, benchmark_files.py,
                     pack_datasets.py (maintainers), procthor_with_xvfb.sh, reproduce/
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
  library version can change floating-point results, and with them some plans. On an A100 40 GB
  the Quickstart pair gives the same result (`SR 100.0 | SPL 97.7`); whole maps were not compared.
* **Datasets.** The released datasets are the files the paper's models were trained on: the
  statistics computed from them equal those stored in every checkpoint (motion scales, pose boxes
  and z-scores), and the PADoom sample of `tests/data` is byte-identical to its episodes.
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
prediction against a wall; the training-data table; the DMLab rows of TS, DINO-WM_prop and
JEPA-WM_prop and the ProcTHOR JEPA-WM_prop row (no checkpoint, and their recipes on those datasets
were not checked here).

## Tests and conventions

* `pytest tests -q` (needs the `dev` extra). A test whose dataset, engine or GPU is missing is
  skipped; with all of them it takes about 9 minutes on one H100 machine.
* After editing a file of `benchmark/<name>/{maps,masks,pairs,scenarios}/`, run
  `python scripts/benchmark_files.py pack` and commit the archives and `benchmark/archives.sha256`:
  `tests/test_benchmark_files.py` fails otherwise.
* Release files: `scripts/pack_datasets.py` writes the dataset shards and their rows of
  `scripts/release_assets.tsv`; a file added to the release is listed there, or `download.py`
  does not know it.
* Conventions shared by every method are at the top of `jepath/methods/base.py`: a pose is
  `(x, y, yaw)` in world units and degrees counter-clockwise from +x, an action is an index into
  the environment's action table, `actions[t]` is executed from `frames[t]`.
* A new method is one file of `jepath/methods/` that subclasses `WorldModel` or `Policy`, plus its
  recipe in `configs/methods/`.
