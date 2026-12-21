<div align="center">

# JEPath: a world model for first-person navigation

[Lounès Meddahi](https://lounesmd.github.io/)<sup>1,2</sup>, [Elias Ramzi](https://elias-ramzi.github.io/)<sup>2</sup>, [Yuan Yin](https://yuan-yin.github.io/)<sup>2</sup>, [Olivier Sigaud](https://scholar.google.com/citations?user=elLfDv0AAAAJ)<sup>1</sup>, [Nicolas Thome](https://thome.isir.upmc.fr/)<sup>4,3,1</sup>

<sup>1</sup>Sorbonne Université, CNRS, ISIR, Paris, France · <sup>2</sup>valeo.ai, Paris, France · <sup>3</sup>Institut universitaire de France · <sup>4</sup>ILLS, CNRS, Montreal, Canada

**ICLR 2027**

*JEPath plans first-person navigation by chaining the ego-motions its world model predicts.*

**[Paper](https://arxiv.org/abs/2612.29746)** · **[Project page](https://lounesmd.github.io/JEPath/)** · **[Checkpoints and datasets](https://github.com/LounesMD/JEPath/releases/tag/v1.0)** · **[Set up (for your coding agent)](AGENTS.md)** · **[Citation](#citation)**

<img src="assets/jepath_comparison.gif" width="96%" alt="Four approaches side by side, drawn as diagrams. GCIQL and GCBC, two model-free policies: the current image goes through a trained CNN, its feature is joined with the goal (distance and bearing), and an MLP scores the 19 actions; the best one is the action taken, with no world model. DINO-WM prop: images, the absolute pose (x, y, theta) and the action go in; the pose is embedded and joined to every image token, and a causal ViT predicts the next latents of both the image and the pose. NWM: images and the action go in through a frozen SD-VAE, and a diffusion transformer generates the next frame by denoising it over 25 steps. JEPath: only images and the action go in, through a frozen DINOv2, and a causal ViT predicts the next latents and the ego-motion.">

</div>

**TL;DR** JEPath is a JEPA world model that predicts, from visual observations and actions only,
both the next visual features and its own ego-motion. Because it predicts its own motion rather
than an absolute position, it plans as well on maps it has never seen.

<details>
<summary><b>Abstract</b></summary>

JEPA world models combined with test-time trajectory optimization have recently achieved strong
results on tasks conditioned on a single goal image. However, most of these results assume fully
observable environments, and their adaptation to first-person navigation raises specific
challenges. In this study, we introduce PADoom, a benchmark built on ViZDoom where the same
environments and trajectories can be observed either from a fully observable top-down view or from
a first-person view. We show that perceptual aliasing, where different locations produce nearly
identical observations, requires combining visual and spatial information, and that the spatial
signal must avoid absolute position encoding to generalize across maps. Based on these findings, we
propose JEPath, a new JEPA world model that jointly predicts future visual features and ego-motion
from observations and actions. Unlike models that predict absolute position, JEPath predicts motion
and integrates it along candidate paths. The planner scores paths by distance to the goal rather
than visual similarity, while still relying on vision to handle navigation-relevant scene structure
such as obstacles. On PADoom, JEPath outperforms recent world models and goal-conditioned policies
for first-person navigation. It also generalizes substantially better to unseen maps, where
competing methods experience a pronounced performance drop. With the same recipe, JEPath also
outperforms the world-model baselines in DMLab mazes and on long-horizon navigation in
photorealistic ProcTHOR environments.

</details>

## How it works

<div align="center">
<img src="assets/jepath_method.png" width="96%" alt="Method figure in three stages. Observe: past first-person frames. Imagine: a frozen DINOv2 encoder and the JEPath predictor roll out one candidate action sequence, predicting the next visual features and the ego-motion at each step. Plan: the predicted ego-motions chain into one path per candidate, and the candidate whose path ends nearest the goal is executed.">
</div>

**1 · Training.** A frozen DINOv2 encodes each first-person frame. From the latest features and an
action, a causal transformer predicts the next frame's features and the step's ego-motion: the
motion of the agent in its own frame (forward, sideways, turn). It never reads a pose: the recorded
poses only serve as targets for the motion.

**2 · Planning.** A cross-entropy-method (CEM) planner samples 150 sequences of 10 actions, and the
model rolls each one out. Chaining a sequence's predicted ego-motions from the current pose gives a
path, scored by the distance from its end to the goal. CEM refits on the best candidates, executes
the best plan, observes and replans every 10 actions.

The [project page](https://lounesmd.github.io/JEPath/#method) adds the model figure: what is
trained, from what, and against which targets.

The benchmark is **PADoom**: 100 Doom maps in ViZDoom, 50 for training and 50 never seen, where
the same episodes are seen from the first person (**PDoom**) or from a fully observable top-down
view (**ADoom**). The repository also covers DeepMind Lab mazes and ProcTHOR houses, and every
baseline of the tables below.

## Planning examples

<div align="center">
<a href="https://lounesmd.github.io/JEPath/#runs"><img src="assets/jepath_runs.jpg" width="96%" alt="Two real JEPath runs on a PADoom map, seen from above, from the same start pressed against a wall to two goals behind it. A bundle of light imagined paths fans out from the agent; its true path so far is drawn in black, and each goal is a red circle. Each panel has a small first-person view."></a>
</div>

Two real JEPath runs from the same start, pressed against a wall, to two goals behind it: JEPath
goes round the wall and reaches both. Light: the paths JEPath imagines at each CEM round that stay
in free space; black: the true path; red: the goal and its 25-unit success radius; inset: the
first-person view. The [project page](https://lounesmd.github.io/JEPath/#runs) plays these runs,
and [two more in ProcTHOR houses](https://lounesmd.github.io/JEPath/#env-procthor).

## Results

Success rate (SR) and success weighted by path length (SPL) on PADoom, in %, mean ± std over
3 seeds (NWM, RAE-NWM: one seed). [AGENTS.md](AGENTS.md#reproduce-the-paper) gives the script
behind each row.

| Seen maps | Normal SR | Normal SPL | Hard SR | Hard SPL |
|---|---|---|---|---|
| GCIQL | 75.8 ± 1.3 | 62.0 ± 1.3 | 50.0 ± 2.7 | 39.6 ± 3.1 |
| Blind-GCIQL | 42.4 ± 4.5 | 36.0 ± 3.6 | 20.7 ± 1.6 | 17.3 ± 0.8 |
| GCBC | 73.9 ± 3.0 | 60.8 ± 3.0 | 50.7 ± 0.7 | 41.1 ± 0.6 |
| DINO-WM | 38.9 ± 2.3 | 24.6 ± 1.4 | 27.5 ± 0.8 | 16.7 ± 0.3 |
| DINO-WM_prop | 48.7 ± 2.1 | 30.6 ± 2.1 | 37.6 ± 2.1 | 24.0 ± 1.3 |
| JEPA-WM_prop | 53.0 ± 3.1 | 34.9 ± 1.7 | 39.5 ± 1.3 | 25.4 ± 0.8 |
| NWM | 19.4 | 12.7 | 13.5 | 7.7 |
| RAE-NWM | 20.0 | 12.7 | 7.8 | 4.9 |
| **JEPath** | **88.2 ± 0.6** | **63.8 ± 0.3** | **73.9 ± 1.2** | **51.8 ± 1.1** |

| Unseen maps | Normal SR | Normal SPL | Hard SR | Hard SPL |
|---|---|---|---|---|
| GCIQL | 70.1 ± 0.8 | 56.4 ± 1.1 | 47.3 ± 0.3 | 38.0 ± 0.2 |
| Blind-GCIQL | 43.5 ± 5.4 | 36.9 ± 5.3 | 25.3 ± 1.3 | 20.7 ± 1.3 |
| GCBC | 70.0 ± 2.4 | 57.6 ± 2.7 | 48.4 ± 1.9 | 39.7 ± 2.8 |
| DINO-WM | 25.3 ± 1.7 | 16.3 ± 0.7 | 18.1 ± 1.2 | 10.8 ± 0.6 |
| DINO-WM_prop | 41.3 ± 2.3 | 26.4 ± 1.9 | 31.9 ± 0.7 | 19.8 ± 0.2 |
| JEPA-WM_prop | 36.6 ± 2.3 | 23.3 ± 2.0 | 27.1 ± 1.9 | 16.9 ± 1.3 |
| NWM | 16.6 | 10.4 | 18.0 | 10.6 |
| RAE-NWM | 19.4 | 12.8 | 8.8 | 5.7 |
| **JEPath** | **89.7 ± 0.3** | **63.5 ± 0.6** | **79.4 ± 1.6** | **55.5 ± 0.8** |

## Try it

Tell your coding agent:

> Set up https://github.com/LounesMD/JEPath

It follows [AGENTS.md](AGENTS.md): environment, benchmark files, checkpoints, and a four-command
check that plans one episode with the released model. You need Linux, Python 3.11 and an NVIDIA
GPU (planning with the paper's settings was measured at about 38 GiB on one H100; a 40 GB
A100 works with one allocator setting, [AGENTS.md](AGENTS.md#gpu-memory)).

By hand, the same thing starts with:

```bash
git clone https://github.com/LounesMD/JEPath && cd JEPath
conda env create -f environment.yml && conda activate jepath
python scripts/benchmark_files.py unpack
python scripts/download.py checkpoints            # 3.2 GB, verified
python scripts/download.py dataset padoom --root /data/PADoom   # for training: 23.4 GB
```

## Use the world model

```python
import torch
from jepath.methods.base import Context

model = torch.hub.load("LounesMD/JEPath", "jepath_pdoom", device="cuda")
# the last 4 first-person frames (4, 240, 320, 3) uint8, the 3 actions between them, the current pose
state = model.encode_context(Context(frames=frames, actions=actions, anchor=(x, y, yaw)))
out = model.rollout(state, torch.randint(0, 19, (150, 10), device="cuda"), want=frozenset({"poses"}))
out.poses   # (150, 11, 3): the imagined (x, y, yaw) of each candidate, out.poses[:, 0] = the current pose
```

`jepath_adoom`, `jepath_dmlab` and `jepath_procthor` load the models of the other benchmarks
([hubconf.py](hubconf.py)).

## Documentation

| Page | What it covers |
|---|---|
| [AGENTS.md](AGENTS.md) | Install, quickstart, downloads (datasets, checkpoints), full reproduction (evaluate, retrain, evaluate the retrained models), the script behind each paper result, reproducibility notes |
| [docs/DATA.md](docs/DATA.md) | Dataset layout, download, and the commands that regenerate the datasets and the evaluation pairs |
| [docs/TRAINING.md](docs/TRAINING.md) | Every training recipe, its cost, and what was checked against the paper's runs |
| [checkpoints/README.md](checkpoints/README.md) | Each released file: size, md5, training step, the results it backs |
| [docs/DMLAB.md](docs/DMLAB.md), [docs/PROCTHOR.md](docs/PROCTHOR.md) | Installing DeepMind Lab and AI2-THOR |

## Citation

```bibtex
@inproceedings{meddahi2027jepath,
  title     = {{JEPath}: a world model for first-person navigation},
  author    = {Meddahi, Loun{\`e}s and Ramzi, Elias and Yin, Yuan and Sigaud, Olivier and Thome, Nicolas},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://arxiv.org/abs/2612.29746}
}
```

## Licence

[MIT](LICENSE). Parts of the code derive from CC BY-NC 4.0 work (the CEM planner and the planning
costs, NWM): they keep that licence and are for non-commercial use only, see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and `LICENSES/`.
