# Training

Every model of the paper is trained by one of two scripts, with one command per method. The
recipe of a method is its file `configs/methods/<method>.yaml`: model, loss, data regime,
optimiser, learning-rate schedule, devices, batch, number of steps and the steps at which the
checkpoint is written. Nothing else changes the recipe: a command adds the dataset folder and,
where wanted, `key=value` overrides of that file (`train.devices=1`, `train.total_steps=20`, ...).

| Script | Methods |
|---|---|
| `train_world_model.py` | `jepath`, `jepa_wm`, `dino_wm`, `ts`, `nwm`, `rae_nwm` |
| `train_policy.py` | `gciql`, `gcbc` |

DINO-WM_prop and Blind-GCIQL are not trained separately: they are the weights of `dino_wm` and
`gciql`, evaluated differently (`configs/methods/dino_wm_prop.yaml`, `blind_gciql.yaml`):
`eval_planning.py --planning dino_wm_prop` for the first, `options.black_frames=true` on a GCIQL
checkpoint for the second. JEPA-WM_prop is `jepa_wm`.

## 1. Before the first run: the dataset statistics

```bash
python scripts/compute_stats.py --root /data/PADoom --view perspective
```

writes `/data/PADoom/stats.json` from the training split (the poses do not depend on the view, so
one file serves PDoom and ADoom). Each method copies the statistics it uses into its checkpoint,
and evaluation reads them from there: JEPath the scale of its motion targets, JEPA-WM_prop and the
policies the pose box, DINO-WM and TS the pose z-score (TS recomputes it on the 95% of the training
episodes it trains on). Run it once per dataset (`--root /data/DMLab`, `--root /data/ProcTHOR`).

## 2. The commands that reproduce the paper's checkpoints

`dataset.root` is the folder holding `<view>_train/`, `<view>_test/` and `stats.json`. Devices,
batch and steps below are those of the yaml files; the effective batch is always
`devices x per_device_batch_size x accumulation`, so a run on fewer GPUs keeps the recipe's batch by
accumulating gradients (`train.devices=1` turns JEPath's 4 x 16 into 1 x 16 x 4).

```bash
python train_world_model.py --method <method> --dataset <dataset> dataset.root=<folder> [key=value]
python train_policy.py --method <method> --dataset pdoom dataset.root=<folder> train.seed=<seed>
```

| Paper row | `--method` | `--dataset` | Devices x per device (x accum.) | Steps | Precision |
|---|---|---|---|---|---|
| JEPath | `jepath` | `pdoom`, `adoom`, `dmlab`, `procthor` | 4 x 16 | 116,992 | bf16 autocast |
| JEPA-WM_prop | `jepa_wm` | `pdoom` | 4 x 16 | 116,992 | bf16 autocast |
| DINO-WM, DINO-WM_prop | `dino_wm` | `pdoom`, `adoom` (a) | 1 x 32 | 234,000 | float32 |
| DINO-WM_prop | `dino_wm` | `procthor` | 1 x 32 | 234,000 | float32 |
| TS | `ts` | `pdoom`, `adoom` (a) | 1 x 32 | 234,000 | bf16 autocast (b) |
| NWM | `nwm` | `pdoom` | 1 x 32 x 4 | 117,000 | bf16 autocast |
| RAE-NWM | `rae_nwm` | `pdoom` | 1 x 32 x 2 | 117,000 | bf16 autocast |
| GCIQL, Blind-GCIQL | `gciql`, seeds 42, 43, 44 | `pdoom` | 1 GPU, batch 256 | 60,000 | float32 |
| GCBC | `gcbc`, seeds 42, 43, 44 | `pdoom` | 1 GPU, batch 256 | 60,000 | float32 |

(a) With `data.frame_transform=unit_square_resize`: the top-down frame is squashed to a square
instead of centre-cropped, which would cut the map. (b) On the networks only.

Checkpoints: `<out>/checkpoints/step_<step>.pt` at the steps listed in `train.save_steps` (JEPath
and JEPA-WM_prop: 102,825, the end of the constant learning rate, and 116,992, the evaluated
weights) and at the last step; `--out` defaults to `runs/<method>_<dataset>_s<seed>`. They load
with `jepath.methods.load_method` and are what `eval_planning.py --checkpoint` takes. A
world-model run also writes `<out>/train.csv` (`step` is the number of updates made before the
logged one, from 0), `<out>/val.csv` (validation is a log, never a checkpoint selector) and
`<out>/last.pt`; a policy run writes `<out>/train_log.jsonl`.

**Resuming.** An interrupted world-model run resumes from `<out>/last.pt` (written every
`train.resume_every_steps` steps and at every checkpoint) when the same command is run again: same
step, learning rate and position in the epoch. A folder of another method, dataset, model, data
regime or seed is refused, and a finished run is not run again. A policy run has no resume file:
`train_policy.py` refuses a folder that already holds a run.

**Key names.** The policy recipes call their training length and device `train.steps` and
`train.device` (`cuda` or `cpu`); the world-model recipes call them `train.total_steps` and
`train.accelerator` (`gpu` or `cpu`).

**Policies.** `train_policy.py` decodes every frame of the training and test splits into memory
(PADoom: 1,478,919 + 185,791 frames at 48 x 64, 13.6 GB + 1.7 GB on the GPU).
`train.frame_cache=/some/prefix` keeps the decoded frames on disk and reuses them in later runs
(the three seeds of both methods read the same frames).

## 3. Cost on one GPU

Measured on one H100 (95 GB, shared with other jobs) with the commands above on PADoom, one GPU,
the recipe's per-device batch: world models over 20 optimizer steps (median of steps 5 to 19, or
the range seen), policies over 30 steps with their frames already decoded. Full runs were not
timed here. Peak memory is PyTorch's (allocated / reserved).

| Method | Per device (acc.) | Steps per epoch | Seconds per step | Peak memory | Validation pass |
|---|---|---|---|---|---|
| JEPath | 16 (4) | 457 | 1.18 to 1.20 | 22.7 GiB / -- | 35 s (3,650 test clips) |
| JEPA-WM_prop | 16 (4) | 457 | 1.34 to 1.44 | 22.8 GiB / -- | 49 s (3,650 test clips) |
| DINO-WM | 32 (1) | 44,389 | 0.20 | 14.6 / 15.7 GiB | 48 to 85 s (12,971 windows) |
| TS | 32 (1) | 42,159 | 0.086 to 0.090 | 10.5 / 11.8 GiB | 4.5 to 5.6 min (71,347 windows) |
| NWM | 32 (4) | 10,868 | 1.44 | 17.4 / 22.4 GiB | none |
| NWM, 16 per device (paper) | 16 (8) | 10,868 | 1.7 (steps 2 to 4 of 5) | 9.7 / 11.8 GiB | none |
| RAE-NWM | 32 (2) | 21,737 | 1.11 | 45.5 / 46.9 GiB | none |
| GCIQL | batch 256 | not used | 0.033 (steps 11 to 30) | 15.1 / 15.2 GiB | diagnostics only |
| GCBC | batch 256 | not used | 0.011 (steps 11 to 30) | 15.0 / 15.0 GiB | diagnostics only |

"Epoch" is one pass over the training items: JEPath and JEPA-WM_prop draw one 10-frame window per
episode, DINO-WM and TS read every 4-frame window in a fixed order, NWM and RAE-NWM every 5-frame
window in a new order each epoch.

## 4. A quick run on the shipped sample

`tests/data/padoom_sample` holds 8 training and 4 test episodes of PADoom in the dataset layout,
with their `stats.json`. The same command trains any world model for two steps, at its full size
and with its pretrained frozen encoder (downloaded on first use):

```bash
python train_world_model.py --method jepath --dataset pdoom dataset.root=tests/data/padoom_sample \
    train.devices=1 train.batch_size=4 train.per_device_batch_size=4 train.total_steps=2 \
    --out runs/sample_jepath
python train_policy.py --method gciql --dataset pdoom dataset.root=tests/data/padoom_sample \
    train.steps=20 train.log_every_steps=10 --out runs/sample_gciql
```

(`--method` any of the six world models, or `gcbc`). Without a GPU add
`train.accelerator=cpu train.precision=32` to the first command and `train.device=cpu` to the
second. Wall time of one command, process start and the validation at the end included, pretrained
weights already downloaded, measured on one H100 and on the CPU of the same machine (64 cores,
8 threads per process, other jobs running):

| Method | GPU | CPU |
|---|---|---|
| `jepath` | 48 s | 196 s |
| `jepa_wm` | 33 s | 140 s |
| `dino_wm` | 21 s | 39 s |
| `ts` | 18 s | 27 s |
| `nwm` | 48 s | 63 s |
| `rae_nwm` | 75 s | 108 s |
| `gciql` (20 steps) | 12 s | 10 s |
| `gcbc` (20 steps) | 9 s | 6 s |

`tests/test_train_smoke.py` runs these commands (and resumes each world model for a third step).

## 5. What was checked

Against the code and the logs of the paper's runs, on this machine:

* **Statistics.** `scripts/compute_stats.py` gives the motion scales stored in the JEPath
  checkpoints (PADoom [21.12, 23.33], DMLab [28.03, 36.08], ProcTHOR [20.55, 25.12]) and, bit for
  bit, the pose box JEPA-WM_prop and the policies were trained with on PADoom (and the boxes the
  paper's code computed for DMLab and ProcTHOR) and the pose z-scores of the DINO-WM runs (PADoom,
  ProcTHOR). The z-score TS computes at training time on its 95% of the episodes equals the TS
  runs', bit for bit.
* **Learning rate.** The schedule of `jepath.optim` equals the learning rate of the paper's
  JEPath / JEPA-WM_prop runs at every one of the 117,826 steps of the schedule, bit for bit
  (3.2489e-05 at step 116,992, the value stored in both paper checkpoints); RAE-NWM's linear decay
  within 6e-15 relative.
* **JEPath and JEPA-WM_prop.** From the paper weights and the same batch, one training step of
  `train_world_model.py` gives the original trainer's losses; with deterministic attention
  kernels, every gradient and the weights after the step are bit-identical too (for JEPath when
  both sides are given the same motion targets: the original code derived them from normalised
  poses, this code from the raw ones). From the same initial weights and the same 80
  micro-batches, 20 optimizer steps (1 GPU x 16 x accumulation 4) track the original trainer:
  per-step loss within 1.1e-7 relative over the first 5 steps and 3e-5 over the 20.
  This script's validation of the paper checkpoints, on the share of the test split the paper's
  runs logged (rank 0 of 4 GPUs), gives the logged validation losses: JEPath PDoom 0.148748
  (logged 0.148748), ADoom 0.022098 (0.0221), DMLab 0.106764 (0.1068), ProcTHOR 0.124515 (0.1245).
  The commands of section 2 run as written on PADoom, ADoom, DMLab and ProcTHOR (`train.devices=1`,
  5 or 20 steps, the statistics given with `dataset.stats_file`), and a run resumes from
  `last.pt`.
* **DINO-WM.** With the paper weights, the first 4 windows of this script's training order give
  the loss of the original code, read through its own loader: 1.5501729 on both sides (both
  loaders collate in data workers; collated in the main process the frames keep another memory
  layout and the loss is 1.5501722 on both sides). This script's validation of the paper
  checkpoint gives 1.530416 (mean of the 406 batch means over the first 300 test episodes), the
  original code's 1.530416 (its log prints 1.5304). Two 20-step runs of the command gave the same
  losses at every step (so did two TS runs).
* **TS.** With the paper weights, the first 32 windows of this script's training order give the
  loss of the original model, five loss terms equal, in float32 and under the recipe's bf16
  autocast. This script's validation of the paper checkpoints (5% of the training episodes held
  out, 71,347 windows, bf16 autocast) gives the last validation loss each run logged: PDoom
  0.126371 (logged 0.1264), ADoom 0.022198 (logged 0.0222).
* **NWM and RAE-NWM.** No trained checkpoint was available. From the same random weights, on the
  first micro-batch of the PADoom command (32 windows), the original training code and this one
  give the same loss (NWM 1.2734134, RAE-NWM 3.1146517), the same gradient norm and, for NWM, the
  same weights and weight average after the step (deterministic attention kernels).
* **GCIQL and GCBC.** From the same initial weights, on the same batches of two maps, with the
  same random shifts, 30 steps of `train_policy.py` and of the original training loop give the
  same losses at every step, bit for bit (GCIQL: actor, critics and value function), when the
  original loop evaluates its two critics one after the other. The paper's runs evaluated them
  together (`torch.vmap`, batched convolutions in TF32): then the first losses differ by 4e-6
  relative and the difference reaches 1e-2 within the 30 steps.

## 6. What a retraining does not reproduce

* **The weights.** A run reproduces the recipe, not the paper's weights: initialisation, data
  order and dropout streams depend on the library versions and on the process history of the
  paper's runs (several of them were interrupted and resumed). Here the order of the training
  items within an epoch is a pure function of `(train.seed, epoch)`, the same on one or several
  GPUs.
* **The policies' episodes.** Each paper policy run drew its own 585 training episodes per map
  from a larger pool of collected episodes; a policy trained on the released PADoom split is a new
  sample of the same recipe. Blind-GCIQL's checkpoints are the GCIQL runs at the steps an
  in-training evaluation picked (58,000, 13,000 and 15,000); that selection is not part of this
  release, which keeps the weights after the last step.
* **NWM's devices.** The paper's NWM run used 8 GPUs x 16 windows; the recipe here reaches the
  same batch of 128 on one GPU (32 x 4).
