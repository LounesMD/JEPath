# Third-party notices

This repository contains code adapted from other projects, data made with other projects' tools,
and it downloads pretrained weights at run time. Each entry says what was taken, where it lives
here and under which licence. The full licence texts are in `LICENSES/` (and, for the vendored
diffusion code, beside that code in `jepath/third_party/`).

This repository's own code is under the MIT licence (`LICENSE`). **Files derived from CC BY-NC 4.0
work (JEPA-WMs, NWM) keep that licence and may be used for non-commercial purposes only.**

## Code

### JEPA-WMs (CC BY-NC 4.0)

* Source: https://github.com/facebookresearch/jepa-wms, `evals/simu_env_planning/planning/planning`
  (the planner and the planning objectives). Copyright (c) Facebook, Inc. and its affiliates.
* Here: `jepath/planning/cem.py` (the cross-entropy-method planner) and `jepath/planning/costs.py`
  (the planning costs). The changes are listed in each file's header.
* Licence: `LICENSES/CC-BY-NC-4.0-JEPA-WMs.txt`. The planner of `cem.py` plans every
  world-model row of the paper, JEPath included.

### V-JEPA 2 (MIT)

* Source: https://github.com/facebookresearch/vjepa2, the action-conditioned predictor (the
  block-causal attention mask, the attention and MLP layers, the transformer block, the weight
  initialisation). Copyright (c) Meta Platforms, Inc. and affiliates.
* Here: portions of `jepath/nn/predictor.py`. The adaptive layer norm conditioning follows the idea
  of DiT (Peebles and Xie, 2023); no DiT code is copied.
* Licence: `LICENSES/MIT-V-JEPA-2.txt`.

### DINO-WM (MIT)

* Source: https://github.com/gaoyuezhou/dino_wm. Copyright (c) 2025 gaoyuezhou.
* Here: `jepath/methods/dino_wm.py` (the model, from `models/visual_world_model.py` and
  `models/proprio.py`), `jepath/nn/causal_vit.py` (the predictor, `models/vit.py`),
  `jepath/nn/dinov2_patch.py` (the encoder wrapper, `models/dino.py`), `jepath/data/transforms.py`
  (`default_transform` of `datasets/img_transforms.py`), `jepath/data/dataloader.py` (the sliding
  windows and the train / validation split of `datasets/traj_dset.py`), and the image + pose cost
  of `jepath/planning/costs.py`.
* Licence: `LICENSES/MIT-DINO-WM.txt`.

### vit-pytorch (MIT)

* Source: https://github.com/lucidrains/vit-pytorch, through DINO-WM's `models/vit.py`.
  Copyright (c) 2020 Phil Wang.
* Here: `jepath/nn/causal_vit.py`.
* Licence: `LICENSES/MIT-vit-pytorch.txt`.

### Temporal Straightening (MIT)

* Source: https://github.com/agentic-learning-ai-lab/temporal-straightening (a fork of DINO-WM;
  its licence file carries DINO-WM's copyright line, Copyright (c) 2025 gaoyuezhou).
* Here: `jepath/methods/ts.py` (the projector, the curvature loss, the aggregation head) and the
  whole-episode validation split of `jepath/data/dataloader.py`.
* Licence: `LICENSES/MIT-Temporal-Straightening.txt`.

### DINOv2 (Apache-2.0)

* Source: https://github.com/facebookresearch/dinov2. Copyright (c) Meta Platforms, Inc. and
  affiliates.
* Here: `jepath/nn/dinov2_patch.py` restates DINOv2's `interpolate_pos_encoding`. The pretrained
  weights are not redistributed: they are downloaded at run time (see "Pretrained weights").
* Licence: `LICENSES/Apache-2.0-DINOv2.txt`.

### NWM (CC BY-NC 4.0)

* Source: https://github.com/facebookresearch/nwm, commit `3f6cd8e`. Copyright (c) Meta
  Platforms, Inc. and affiliates. Its diffusion utilities name the OpenAI GLIDE / ADM / IDDPM code
  they derive from (next entry).
* Here: `jepath/third_party/nwm/` (the CDiT model, the diffusion schedule and sampler) and
  `jepath/third_party/rae_nwm/cdit_dh.py`, whose model derives from NWM's. File by file origin
  and changes: `jepath/third_party/README.md`.
* Licence: `jepath/third_party/nwm/LICENSE`.

### OpenAI GLIDE, ADM and IDDPM (MIT)

* Sources: https://github.com/openai/glide-text2im, https://github.com/openai/guided-diffusion
  and https://github.com/openai/improved-diffusion. Copyright (c) 2021 OpenAI.
* Here: through NWM, the diffusion schedule and sampler of `jepath/third_party/nwm/diffusion/`
  (byte-identical copies of NWM's files, whose headers name these repositories).
* Licence: `LICENSES/MIT-OpenAI-diffusion.txt` (the three repositories ship the same text).

### RAE-NWM, RAE and SiT (MIT)

* Sources: https://github.com/20robo/raenwm, commit `0219ce4`, Copyright (c) 2026 Zhang
  Mingkun; https://github.com/bytetriper/RAE, Copyright (c) 2025 Boyang Zheng;
  https://github.com/willisma/SiT, Copyright (c) Meta Platforms, Inc. and affiliates.
* Here: `jepath/third_party/rae_nwm/` (`cdit_dh.py`, which also falls under NWM's licence above,
  and `flow.py`, the flow-matching sampler).
* Licences: `jepath/third_party/rae_nwm/LICENSE`, `LICENSE-RAE` and `LICENSE-SiT`.

### LightningDiT and EVA (MIT)

* Sources: https://github.com/hustvl/LightningDiT, Copyright (c) 2024 HUST Vision Lab;
  https://github.com/baaivision/EVA, Copyright (c) 2022 BAAI-Vision.
* Here: through RAE, the RMSNorm, the rotary-embedding attention, the SwiGLU MLP and the rotary
  embedding of `jepath/third_party/rae_nwm/cdit_dh.py`.
* Licences: `LICENSES/MIT-LightningDiT.txt`, `LICENSES/MIT-EVA.txt`.

### DrQ-v2 (MIT)

* Source: https://github.com/facebookresearch/drqv2, `RandomShiftsAug` in `drqv2.py`.
  Copyright (c) Facebook, Inc. and its affiliates.
* Here: `RandomShift` in `jepath/nn/goal_net.py`.
* Licence: `LICENSES/MIT-DrQ-v2.txt`.

### Implicit Q-learning and TorchRL

`jepath/methods/gciql.py` implements the discrete implicit Q-learning objective of Kostrikov et
al. (2021) as TorchRL 0.11's `DiscreteIQLLoss` computes it (https://github.com/pytorch/rl, MIT),
restated in plain PyTorch. No TorchRL code is copied and TorchRL is not a dependency.

## Engines and data

### ViZDoom and Freedoom

* ViZDoom (https://github.com/Farama-Foundation/ViZDoom) is a dependency, installed by pip and
  not redistributed. Its wheel declares the MIT licence; the engine is based on ZDoom, whose
  licences were not reviewed for this release. `jepath/envs/vizdoom_default.ini` is the
  configuration file ViZDoom 1.2.4 writes on its first run, with the entries naming the working
  directory removed; its licence status was not established.
* Freedoom (https://freedoom.github.io), Copyright (c) 2001-2024 Contributors to the Freedoom
  project, BSD 3-clause licence: `LICENSES/BSD-3-Clause-Freedoom.txt`. Its game data
  (`freedoom2.wad`) comes with the ViZDoom wheel and is not redistributed here, but every
  first-person PADoom frame shows its textures, including the sample videos in
  `tests/data/padoom_sample/`.

### OBSIDIAN (GPL-2.0-or-later)

* The 100 maps in `benchmark/padoom/maps/` were generated with OBSIDIAN
  (https://github.com/obsidian-level-maker/Obsidian, continued at
  https://github.com/GTD-Carthage/Obsidian-Content), based on the OBLIGE Level Maker by Andrew
  Apted, and then edited for navigation. Each map keeps the generator's credits lump `OBSIDATA`
  and lumps provided by the generator; `benchmark/padoom/NOTICE` lists them.
* Licence of the generator: `LICENSES/GPL-2.0-or-later-OBSIDIAN.txt`. The licence under which
  the generated maps are redistributed has not been decided; nothing here grants one.
* Each map also holds the compiled bytecode of this project's three ACS scripts (`RESTORE`
  library), compiled with ZDoom's `acc` (https://github.com/ZDoom/acc), whose repository states
  no licence.

### DeepMind Lab (GPL-2.0 engine, CC BY 4.0 assets)

* DeepMind Lab (https://github.com/google-deepmind/lab; Beattie et al., 2016) is built from
  source by the user (`docs/DMLAB.md`) and not redistributed. Its licence file
  (`LICENSES/DeepMind-Lab.txt`, verbatim) gives the GPL-2.0 for the engine, the CC BY 4.0 for its
  assets, and the licences of further components.
* `jepath/envs/dmlab/levels/nav_maze_gen.lua` is this project's level script; it runs inside
  DeepMind Lab and requires the engine's Lua modules (`common.make_map`, `common.random`,
  `dmlab.system.maze_generation`, `themes.texture_sets`, `decorators.*`). Like the rest of
  this project's code it is under the MIT licence, which is compatible with the GPL-2.0.

### AI2-THOR and ProcTHOR-10k (Apache-2.0)

* AI2-THOR (https://github.com/allenai/ai2thor; Kolve et al., 2017), Copyright 2021 Allen
  Institute for AI, is a dependency, with its Unity player downloaded by the user; neither is
  redistributed. Licence: `LICENSES/Apache-2.0-AI2-THOR.txt`.
* The 50 house files in `benchmark/procthor/scenarios/houses/` are taken unchanged from
  ProcTHOR-10k (https://github.com/allenai/procthor-10k; Deitke et al., 2022). Licence:
  `LICENSES/Apache-2.0-ProcTHOR-10k.txt`.

## Pretrained weights downloaded at run time

None of these files is redistributed; each is fetched from the Hugging Face Hub or by its package
on first use, under its own licence.

| weights | used by | licence |
|---|---|---|
| `timm/vit_small_patch14_reg4_dinov2.lvd142m` | JEPath, JEPA-WM | Apache-2.0 |
| `timm/vit_small_patch14_dinov2.lvd142m` | DINO-WM, TS | Apache-2.0 |
| `stabilityai/sd-vae-ft-ema` (Stable Diffusion VAE) | NWM | MIT |
| `facebook/dinov2-with-registers-base` | RAE-NWM | Apache-2.0 |
| `nyu-visionx/RAE-collections` (latent statistics) | RAE-NWM | MIT |
| LPIPS layers (`lpips` package), torchvision's AlexNet | NWM | BSD-2-Clause, BSD-3-Clause |

The first two are DINOv2 ViT-S/14 weights (with and without registers). The licences in this
table are the ones the model repositories and packages declare. The revisions of the NWM and
RAE-NWM weights are pinned in `configs/methods/`; a checkpoint stores a fingerprint of the frozen
weights it was trained with, checked when it is loaded.

## Python packages

The packages listed in `pyproject.toml` are installed by pip and are not redistributed; each
comes with its own licence.
