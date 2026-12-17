# Third-party code: the NWM and RAE-NWM baselines

This directory holds the code of two diffusion world models that the paper compares against in
Table 1, NWM and RAE-NWM. Each sub-directory keeps the licence of the project it comes from.
**The NWM-derived files are licensed under CC BY-NC 4.0: non-commercial use only.**

## What these two baselines are

The NWM and RAE-NWM rows of the paper were produced by the co-authors' adaptation of the two
public code bases to our data (discrete actions, the PADoom episodes, our planning harness). The
files here are a port of that adaptation into this repository's interfaces
(`jepath/methods/nwm.py`, `jepath/methods/rae_nwm.py`).

**They are verified at model level only.** No trained NWM or RAE-NWM checkpoint is distributed
with this release, and the port was not checked against the trained weights or the per-pair
outputs behind the paper's numbers. What was checked, against the co-authors' code with the same
weights copied into both, on one GPU:

* the denoisers: identical parameter names, shapes and same-seed initialisation; identical
  outputs in float32 and under bfloat16 autocast;
* training: the loss, the gradient norm, the weights after an optimizer step and the moving
  average after it (NWM: one step with the real VAE; RAE-NWM, at a test size: two steps of two
  accumulated batches, including the learning-rate schedule and the order of the four copies of
  each target), with PyTorch's deterministic (math) attention kernel, since the backward of its
  fused kernels differs slightly between two runs of the same code; for RAE-NWM also the
  training rows and loss of a full 32-window batch through the real DINOv2 encoder, which
  encodes each target once where the original encoded it four times;
* the learning-rate schedule of RAE-NWM over all 117,000 steps: equal to the original to a
  relative 5.5e-15 (the two formulas round differently);
* the samplers: the 25-step respaced DDPM sampler of NWM, and the fixed-grid Euler integrator of
  RAE-NWM against the `torchdiffeq.odeint(method="euler")` call it replaces (49 velocity
  evaluations on a 50-point grid, identical results in float32 and in bfloat16);
* the frozen tokenizers (the Stable Diffusion VAE; DINOv2-B with registers and the RAE latent
  scale), the training windows read from the dataset, one planning rollout of several
  candidates with the random numbers they consume, and the two image costs (LPIPS-AlexNet on
  decoded frames for NWM, latent mean squared error for RAE-NWM).

Not checked: a whole planning episode against the co-authors' planning harness, training on
several GPUs, and the denoisers compiled with `torch.compile`.

Statistical, not bitwise, reproduction of the paper's rows is what to expect: both rows are
single-seed runs of stochastic models, and the paper's planning runs compiled the denoiser with
`torch.compile` (`planning.sampler.compile`), whose samples differ slightly from the eager ones.

## `nwm/` — Navigation World Models

Source: [facebookresearch/nwm](https://github.com/facebookresearch/nwm), commit `3f6cd8e`.
Licence: Creative Commons Attribution-NonCommercial 4.0 International (`nwm/LICENSE`),
Copyright (c) Meta Platforms, Inc. and affiliates.

* `nwm/cdit.py`, from `models.py`: the continuous action embedder is replaced by the discrete one
  of `jepath/nn/action_embed.py`; the CDiT-M/2 size (depth 12, width 512, 8 heads) is added,
  CDiT-Ti/2 kept for tests, the other sizes and unused helpers removed; type hints and
  docstrings. Attribute names, construction order and initialisation are upstream's.
* `nwm/diffusion/__init__.py`, `gaussian_diffusion.py`, `respace.py`, `diffusion_utils.py`, from
  `diffusion/`: none, byte-identical copies. Their headers name the OpenAI GLIDE / ADM / IDDPM
  code they derive from (MIT licence, `LICENSES/MIT-OpenAI-diffusion.txt`) and "the LICENSE file
  in the root directory": in this repository that is `nwm/LICENSE`. `timestep_sampler.py` is not
  used and not copied.

Not taken: upstream's training scripts, datasets, planner (a Gaussian CEM over continuous pose
deltas, not the planner of the paper), evaluation and notebooks.

## `rae_nwm/` — RAE-NWM

Source: [20robo/raenwm](https://github.com/20robo/raenwm), commit `0219ce4`, MIT licence
(`rae_nwm/LICENSE`, Copyright (c) 2026 Zhang Mingkun), which vendors parts of
[bytetriper/RAE](https://github.com/bytetriper/RAE) (MIT, `rae_nwm/LICENSE-RAE`, Copyright (c)
2025 Boyang Zheng), whose flow-matching code comes from [SiT](https://github.com/willisma/SiT)
(MIT, `rae_nwm/LICENSE-SiT`, Copyright (c) Meta Platforms, Inc. and affiliates).

* `rae_nwm/cdit_dh.py`, from `models.py` and `RAE/src/stage2/models/model_utils.py` (RMSNorm, the
  rotary-embedding attention, SwiGLU, the rotary embedding, which RAE took from LightningDiT and
  EVA, MIT: `LICENSES/MIT-LightningDiT.txt`, `LICENSES/MIT-EVA.txt`): the continuous action
  embedder is replaced by the discrete one; only patch size 1 and the CDiT-M/2 (and test-size
  CDiT-Ti/2) sizes are kept; unused options (low-rank adaLN, query-key normalisation, dropout,
  the unfused attention path, a learned variance) removed. Attribute names, construction order
  and initialisation are the original's. **raenwm's `models.py` derives from NWM's, so this file
  is distributed under CC BY-NC 4.0, like `nwm/`.**
* `rae_nwm/flow.py`, from `RAE/src/stage2/transport/{transport,path,integrators}.py`: only the
  configuration RAE-NWM uses (velocity prediction, linear path, shifted uniform time, unweighted
  loss), as two functions; the `torchdiffeq.odeint(method="euler")` call is replaced by a 15-line
  fixed-grid Euler integrator that reproduces it bit for bit, so `torchdiffeq` is not needed. MIT.

Not taken: the RAE decoder (planning never decodes a latent), the other encoders and transports,
upstream's training, planning and probing scripts.

## Code of this repository that goes with them

`jepath/methods/nwm.py` and `jepath/methods/rae_nwm.py` (the adapters: data, training step,
weight averaging, planning rollouts, costs), `jepath/nn/action_embed.py` (the discrete action
embedder written by the co-authors), `jepath/nn/ema.py`, and the recipes
`configs/methods/nwm.yaml` and `configs/methods/rae_nwm.yaml`. They are under the licence of this
repository.

## Pretrained weights downloaded at run time

Source and revision are pinned in the recipe.

* Stable Diffusion VAE, the NWM tokenizer: `stabilityai/sd-vae-ft-ema` @ `f04b2c4`,
  `diffusion_pytorch_model.safetensors` (334,643,276 B), MIT.
* DINOv2-B with registers, the RAE-NWM tokenizer: `facebook/dinov2-with-registers-base` @
  `a1d738c`, `model.safetensors` (346,358,296 B), Apache-2.0.
* RAE latent statistics, the RAE-NWM tokenizer: `nyu-visionx/RAE-collections` @ `1be4f03`,
  `stats/dinov2/wReg_base/imagenet1k/stat.pt` (787,533 B), MIT.
* LPIPS with AlexNet features, the NWM planning cost: the `lpips` package (its linear layers ship
  with it) and torchvision's ImageNet AlexNet, `alexnet-owt-7be5be79.pth` (244,408,911 B);
  BSD-2-Clause (lpips), BSD-3-Clause (torchvision).

The RAE decoder of the original (a ViT-XL, 1.66 GB) is not needed: planning never decodes a
latent.

## Python packages

The two baselines need packages the rest of the repository does not: `diffusers` (the VAE),
`lpips` (the NWM cost), `transformers` (DINOv2 with registers, version 4.48 or later) and
`huggingface_hub`. The equivalence tests ran with diffusers 0.36.0, lpips 0.1.4,
transformers 4.57.6, huggingface_hub 0.36.2 and timm 1.0.22; timm's `PatchEmbed`, `Attention`
and `Mlp` are part of both denoisers.

## Where the recipes differ from the paper's text

The recipes follow the code that produced the paper's rows:

* NWM's planning cost is LPIPS-AlexNet between the last imagined frame, decoded by the VAE, and
  the goal frame, not a distance between latents;
* both baselines are planned with 128 candidates and 5 iterations, keeping 26 (NWM) and 32
  (RAE-NWM) elites, instead of the 150 candidates and 30 elites of the other world models;
* RAE-NWM's backbone has patch size 1 (256 tokens per frame), RMSNorm, SwiGLU MLPs, rotary
  position embeddings, Gaussian Fourier time embeddings and gated conditioning; its learning rate
  decays linearly from 1e-4 to 1e-6; an optimizer step accumulates two batches of 32 windows and
  each target is used four times with independent noise and time;
* "50 Euler steps" of RAE-NWM's sampler are 50 time-grid points, i.e. 49 velocity evaluations;
* NWM's sampler runs in float32 (training used bfloat16 autocast), and its planning frames are
  resized without antialiasing while its training frames were resized with it.
