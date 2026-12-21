<div align="center">

# JEPath: a world model for first-person navigation

Lounès Meddahi<sup>1,2</sup>, Elias Ramzi<sup>2</sup>, Yuan Yin<sup>2</sup>, Olivier Sigaud<sup>1</sup>, Nicolas Thome<sup>1,3,4</sup>

<sup>1</sup>Sorbonne Université, CNRS, ISIR &nbsp; <sup>2</sup>valeo.ai &nbsp; <sup>3</sup>Institut universitaire de France &nbsp; <sup>4</sup>ILLS, CNRS

**[Paper](https://arxiv.org/abs/XXXX.XXXXX)** · **[Checkpoints and datasets](https://github.com/LounesMD/JEPath/releases/tag/v1.0)** · **[Set up (for your coding agent)](AGENTS.md)** · **[Citation](#citation)**

![Planning with JEPath: observe, imagine candidate paths, execute the best](assets/jepath_teaser.png)

</div>

*A real JEPath planning run on a training map. The first-person frames are the ones the planner
saw; every arrow is an ego-motion the world model predicted for a candidate action sequence; the
candidate that ends closest to the goal is executed, then the planner looks again. The top-down
map is drawn for the reader: the planner never sees it.*

JEPath plans first-person navigation by chaining the ego-motions its world model predicts.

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

## How it works

JEPath is a JEPA world model. A frozen DINOv2 encodes each first-person frame; a transformer
predicts, for an action, the features of the next frame and the motion of the agent in its own
frame (forward, sideways, turn). To reach a goal position, a cross-entropy-method planner imagines
150 sequences of 10 actions, chains each sequence's predicted motions from the current pose into a
path, executes the sequence whose path ends closest to the goal, and replans every 10 actions.

The benchmark is **PADoom**: 100 Doom maps in ViZDoom, 50 for training and 50 never seen, where
the same episodes are seen from the first person (**PDoom**) or from a fully observable top-down
view (**ADoom**). The repository also covers DeepMind Lab mazes and ProcTHOR houses, and every
baseline of the table above.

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
python scripts/download.py checkpoints            # 2.8 GB, verified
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
@article{meddahi2026jepath,
  title   = {{JEPath}: a world model for first-person navigation},
  author  = {Meddahi, Lou{\`e}s and Ramzi, Elias and Yin, Yuan and Sigaud, Olivier and Thome, Nicolas},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```

## Licence

[MIT](LICENSE). Parts of the code derive from CC BY-NC 4.0 work (the CEM planner and the planning
costs, NWM): they keep that licence and are for non-commercial use only, see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and `LICENSES/`.
