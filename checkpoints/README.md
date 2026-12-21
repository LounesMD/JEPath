# Checkpoints

The trained weights behind the paper's results, one file per trained model. Download:
the [v1.0 release](https://github.com/LounesMD/JEPath/releases/tag/v1.0) of this repository.
The `.pt` files are not stored in git: `python scripts/download.py checkpoints` puts them in this
folder and checks them against the SHA-256 of `scripts/release_assets.tsv`.

A file is a plain `torch.save` of tensors and python containers, readable with
`torch.load(path, weights_only=True)`. `jepath.methods.load_method(path)` rebuilds the model, and
`python eval_planning.py --checkpoint checkpoints/<file> ...` plans with it.

| File | Size | md5 | Training step |
|---|---|---|---|
| `jepath_pdoom.pt` | 456.7 MB | `906976b47de970abd2dc79c29171d49e` | 116,992 |
| `jepath_adoom.pt` | 456.7 MB | `c8fa53ec4d88b9a80e46159d55ff5206` | 116,992 |
| `jepath_dmlab.pt` | 456.7 MB | `b134f33409470fc6eb536f04fa81e412` | 116,991 |
| `jepath_procthor.pt` | 456.7 MB | `8b58be8de998669125e4f58d6d50efcf` | 116,990 |
| `jepa_wm_pdoom.pt` | 460.9 MB | `22caf625aa51005b7589b9114d3a64f7` | 116,992 |
| `dino_wm_pdoom.pt` | 80.5 MB | `30fd79d7118947e86fd42b0bad74b2cc` | 234,000 |
| `dino_wm_adoom.pt` | 80.5 MB | `9d2366c6934a978e9cf7fea464ce3ee4` | 234,000 |
| `dino_wm_procthor.pt` | 80.5 MB | `b5602411678731a96f8b3bded971fd19` | 234,000 |
| `nwm_pdoom.pt` | 347.9 MB | `796816c92fe8d1e04d2a775fd0ca1cc5` | 117,000 |
| `ts_pdoom.pt` | 12.9 MB | `48414f9d5128a49409e88b9fb7861972` | 234,001 |
| `ts_adoom.pt` | 12.9 MB | `23c9ab90e7660ab1fb62bc8da448d1f1` | 234,000 |
| `gciql_pdoom_s42.pt` | 38.0 MB | `5da6036cfc7baa1d83b464dcfc628162` | 60,000 |
| `gciql_pdoom_s43.pt` | 38.0 MB | `a32a68a1103d40144e151d2f636bb7be` | 60,000 |
| `gciql_pdoom_s44.pt` | 38.0 MB | `5ede2bcfc4415162e3f193ad22f7017b` | 60,000 |
| `blind_gciql_pdoom_s42.pt` | 38.0 MB | `af062746ba7c2ddd89a634aa30886f3b` | 58,000 |
| `blind_gciql_pdoom_s43.pt` | 38.0 MB | `63bdb64938864b1123851fbdd4935a3c` | 13,000 |
| `blind_gciql_pdoom_s44.pt` | 38.0 MB | `f36264b71ec3462d8f540fa038806fae` | 15,000 |
| `gcbc_pdoom_s42.pt` | 6.3 MB | `f0df54564a93ed23d12545e76e97a80c` | 60,000 |
| `gcbc_pdoom_s43.pt` | 6.3 MB | `a06cf7ea20901f67fef3e8b2211ec52e` | 60,000 |
| `gcbc_pdoom_s44.pt` | 6.3 MB | `efb45be92ca95270719a80a5b2a1672d` | 60,000 |

What each file is, and the paper results it backs (by the titles of the paper's tables and
figures):

* `jepath_pdoom.pt`, JEPath on PDoom: Planning; PADoom evaluation (PDoom); Noise on the pose;
  Balancing planning costs (figure); Distance to target (figure); appendix: Capacity-matched
  baselines; Training data, planning (Hybrid, planner seed 42); Aggregating tokens for the motion
  head (CLS token); Accuracy of the ego-motion head; Reading the true pose less often; CEM vs.
  MCTS (CEM row); Planning time.
* `jepath_adoom.pt`, JEPath on ADoom: PADoom evaluation (ADoom); appendix: Re-rendering the ADoom
  agent (JEPath, red dot).
* `jepath_dmlab.pt`, JEPath on DMLab: DMLab evaluation.
* `jepath_procthor.pt`, JEPath on ProcTHOR: ProcTHOR evaluation.
* `jepa_wm_pdoom.pt`, JEPA-WM_prop on PDoom: Planning; appendix: Capacity-matched baselines;
  Planning time.
* `dino_wm_pdoom.pt`, DINO-WM and DINO-WM_prop on PDoom (one file, two rows): Planning; PADoom
  evaluation (PDoom); appendix: Capacity-matched baselines (DINO-WM_prop); Training data,
  planning (Hybrid, planner seed 42); Planning time (DINO-WM and DINO-WM_prop).
* `dino_wm_adoom.pt`, DINO-WM and DINO-WM_prop on ADoom: PADoom evaluation (ADoom); appendix:
  Re-rendering the ADoom agent (DINO-WM_prop, red dot).
* `dino_wm_procthor.pt`, DINO-WM_prop on ProcTHOR: ProcTHOR evaluation.
* `nwm_pdoom.pt`, NWM on PDoom: Planning (one planner seed, 42).
* `ts_pdoom.pt`, TS on PDoom: PADoom evaluation (PDoom); appendix: Planning time.
* `ts_adoom.pt`, TS on ADoom: PADoom evaluation (ADoom).
* `gciql_pdoom_s*.pt`, `blind_gciql_pdoom_s*.pt`, `gcbc_pdoom_s*.pt`: GCIQL, Blind-GCIQL and GCBC
  on PDoom, one file per training seed: Planning.

How they were obtained:

* Converted from the checkpoints of the paper's training runs (the original DINO-WM and Temporal
  Straightening code for those rows). Every trained tensor is bit-equal to its source; the
  source file's md5 and epoch are stored under `source`.
* NWM: converted from the paper's run of the co-authors' code (CDiT-M/2, one action per step,
  global batch 128, 117,000 steps). Only the EMA weights are stored, the ones it plans with; the
  frozen Stable Diffusion VAE (`stabilityai/sd-vae-ft-ema`) is rebuilt from the Hugging Face Hub
  and checked against `frozen` like the encoders below.
* The frozen DINOv2 encoder is not stored. `load_method` rebuilds it from the public timm weights
  (`timm/vit_small_patch14_reg4_dinov2.lvd142m` for JEPath and JEPA-WM_prop,
  `vit_small_patch14_dinov2.lvd142m` for DINO-WM and TS) and refuses it when its fingerprint
  differs from `frozen` (sha256 of its state dict).
* `config` is the release recipe of the row: `configs/methods/<method>.yaml` with
  `configs/data/<dataset>.yaml` under `dataset` (`root` empty), plus the training seed of a
  policy and `data.frame_transform=unit_square_resize` for the ADoom DINO-WM and TS models.

Notes:

* One DINO-WM file gives two rows: DINO-WM as is, DINO-WM_prop with `--planning dino_wm_prop`.
* `stats` is normative: evaluation reads the pose and motion normalisation from the checkpoint
  and from nowhere else.
* GCIQL, Blind-GCIQL, GCBC: one file per training seed (42, 43, 44). Blind-GCIQL is the GCIQL
  network of the same runs shown all-black frames, at the steps an evaluation on training maps
  selected during training; that selection is not part of this release.
* TS on PDoom: the paper's runs had no camera bob; plan with `engine.vizdoom.view_bob=0`.
* Every JEPath and JEPA-WM_prop file holds the weights after epoch 255, the epoch of every row;
  on DMLab and ProcTHOR that is step 116,991 and 116,990, while their `config` keeps the
  recipe's `train.total_steps` (116,992).
* The option that re-reads the true pose during planning (Reading the true pose less often) is
  not part of this release.
* NWM: planning decodes the 128 candidates of a CEM iteration in one batch, which does not fit
  on a 40 GB GPU (measured on an A100 40 GB).
* Not included: RAE-NWM, the DMLab models of DINO-WM_prop, TS and JEPA-WM_prop and the ProcTHOR
  model of JEPA-WM_prop (their weights were not kept after the paper's runs: retrain them, see
  AGENTS.md), JEPath_small and the two re-rendered ADoom DINO-WM_prop models.
