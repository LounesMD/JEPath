# ProcTHOR (AI2-THOR) environment

`jepath.envs.procthor` runs the houses of [`benchmark/procthor`](../benchmark/procthor/README.md)
in AI2-THOR behind the same environment interface as ViZDoom (`jepath.envs.base.NavEnv`), so the
planning runner, the data collector and the pair builder drive it unchanged:

```python
from jepath.envs import make_env

env = make_env("benchmark/procthor/scenarios/pth_train_03338.yaml")
```

`make_env` returns a `ProcTHORNavEnv`. Nothing about AI2-THOR
is imported before an environment is built.

## Installation

Three pieces are needed besides this package.

**1. AI2-THOR 5.0.0.** The released frames and benchmark were made with `ai2thor==5.0.0`, run
from its own Python 3.10 environment, the only layout tested: the engine runs in a server process
whose interpreter is `$JEPATH_PROCTHOR_PYTHON` (default: the current Python), and that interpreter
needs `ai2thor` and its own dependencies only. Installing `ai2thor` beside this package was not
tested; resolving it there can replace the pinned numpy of `requirements-lock.txt`.

```bash
python3.10 -m venv ~/venvs/ai2thor && ~/venvs/ai2thor/bin/pip install ai2thor==5.0.0
export JEPATH_PROCTHOR_PYTHON=~/venvs/ai2thor/bin/python
```

**2. The Unity player** of AI2-THOR 5.0.0, build
`thor-Linux64-f0825767cd50d69f666c7f282e54abfe58f1e917`
(about 1 GB). Download it once, in the AI2-THOR interpreter:

```bash
${JEPATH_PROCTHOR_PYTHON:-python} -c "import os; from ai2thor.build import Build; \
from ai2thor.platform import Linux64; from ai2thor._builds import COMMIT_ID; \
Build(Linux64, COMMIT_ID, False, os.path.expanduser('~/.ai2thor/releases')).download()"
```

It lands in `~/.ai2thor/releases/`, where the environment looks for it (the `releases_dir`
argument is needed: without it this version of AI2-THOR fails before downloading anything). Set
`JEPATH_PROCTHOR_PLAYER` to the player executable to use one elsewhere.

**3. An X display.** The Linux player renders with OpenGL through an X server; no GPU is used.
On a headless machine, install Xvfb and Mesa's software OpenGL (Debian / Ubuntu:
`apt install xvfb libgl1-mesa-dri libglx-mesa0`) and run every process that builds an
environment under

```bash
scripts/procthor_with_xvfb.sh <command> [args...]
```

which starts `Xvfb :<n> -screen 0 1280x1024x24 -nolisten tcp`, runs the command with
`DISPLAY=:<n>` and stops the X server afterwards (`XVFB_DISPLAY=<n>` picks the display,
`XVFB=<path>` the Xvfb executable). The environment refuses an unset or empty `DISPLAY`, or one
naming an X server that is not running, at construction: AI2-THOR would otherwise use another
process's display, or wait until its start-up timeout.

### Renderer

The training data and the paper's runs were rendered by Mesa's `llvmpipe` software rasteriser of
Ubuntu 20.04 (Mesa 21.2.6, LLVM 12) under Xvfb, at render quality `Medium`. Frames depend on the
renderer: another Mesa version gives frames that differ from the training data by an amount that
was not measured. Even with the same renderer, a frame is not reproduced exactly from one run to
the next: over repeated runs of the same call sequence (same poses at every step), frames
differed by at most 1 grey level, on up to 8.3 % of their pixels, and the start view below came
out as one of three distinct frames, 0, 3.70 or 3.76 % of their pixels off the reference. To
check a machine, compare the start view of pair 0 of `pth_train_03338` with the reference
shipped in `benchmark/procthor/render_check/`:

```python
import numpy as np
from jepath.envs import make_env
from jepath.planning.results import read_pairs

pair = read_pairs("benchmark/procthor/pairs/long_horizon/pth_train_03338.txt")[0]
with make_env("benchmark/procthor/scenarios/pth_train_03338.yaml") as env:
    env.reset()
    env.restore(*pair.spawn)
    for action in pair.history:
        env.step(action)
    frame = env.frame()
reference_file = "benchmark/procthor/render_check/pth_train_03338_long_horizon_p000.npz"
reference = np.load(reference_file)["frame"]
diff = np.abs(frame.astype(int) - reference)
print(diff.max(), (diff.max(axis=-1) > 0).mean())   # this renderer: 1 (or 0), at most ~0.04
```

The same check is the `engine` test of `tests/test_procthor.py`.

### Environment variables

| Variable | Meaning |
|---|---|
| `JEPATH_PROCTHOR_PYTHON` | interpreter of the engine server (default: the current one) |
| `JEPATH_PROCTHOR_PLAYER` | Unity player executable (default: under `~/.ai2thor/releases`) |
| `JEPATH_PROCTHOR_SERVER_LOG` | file receiving the server's output (default: a private file) (1) |
| `JEPATH_PROCTHOR_LP_THREADS` | `LP_NUM_THREADS` of the software renderer |
| `JEPATH_PROCTHOR_CONNECT_TIMEOUT`, `_INIT_TIMEOUT`, `_STEP_TIMEOUT` | seconds (120, 1500, 600) |
| `TMPDIR` | where the server's private directory goes; keep the path short (2) |
| `JEPATH_PROCTHOR_SERVER` | engine server script (tests substitute `tests/fake_thor_server.py`) |

(1) The private file is removed on close; Unity's two logs are copied beside the server log when
the engine fails. (2) A Unix socket path holds about 107 bytes.

## How it works

**Client and server.** `ProcTHORNavEnv` starts `jepath/envs/procthor/server.py` in the AI2-THOR
interpreter and talks to it over an authenticated Unix socket (`multiprocessing.connection`).
Messages carry built-in Python types only (a frame is raw bytes plus its shape), so the two
interpreters never exchange numpy objects. The server imports only the standard library and
`kinematics.py` at start-up; `ai2thor` is imported once the client is connected. It gets a
private directory (socket, `HOME` for Unity's logs, its own `TMPDIR`) that is removed on close,
and its environment loses `LD_LIBRARY_PATH`, `LD_PRELOAD`, `PYTHONHOME`, `PYTHONPATH` and
`CUDA_VISIBLE_DEVICES`. The last one matters: with it set, AI2-THOR looks for a Vulkan device and
fails, while the Linux player renders on the CPU.

**Requests.** `init` (load the house, start the controller: 320x240, vertical field of view 90
degrees, grid 0.25 m, no grid snapping, 30-degree rotations, quality `Medium`; the house must be
built successfully), `nav` (one composite action, only its last call rendered), `teleport` (a
plain AI2-THOR `Teleport` at the agent's own standing height, camera level, not rendered: the
engine decides whether the pose is valid), `frame` (one rendered `Pass`), `reachable` (the
reachable lattice the masks are built from) and `close`.

**Engine calls of an episode.** `reset()` is one teleport to the house's spawn and needs no
warm-up (`reset(warmup=n)` and `idle(n)` send nothing); `restore()` is one teleport and the next
`frame()` renders once; `step()` sends its composite and caches the frame it rendered, so a
`frame()` after it sends nothing. AI2-THOR has no velocity: `restore()` accepts zero velocity
only and `velocity()` is always zero. Every move being a teleport, a recorded route replays to
the same poses, which is why a start missed by more than 1 unit or 1 degree stops a run
(`spawn_policy`).

**Failures.** A refused teleport, or a landing more than 0.5 units / 0.05 degrees from the
request, raises `RestoreError` (a `RuntimeError`): callers may try another pose. Any failure of
the engine itself (no display, player or interpreter, a timeout, the server's death, an error
reply) raises `ProcTHORServerError`, which is deliberately not a `RuntimeError`, so that a crash
is never mistaken for a refused pose. The server's process group (with the Unity player) is then
killed, the environment is dead (every later call raises the same error), and the message ends
with the last lines of the server log and of Unity's logs. The server also dies with its client,
including when the client is killed: build the environment in the main thread, since the kernel
ties the server's death signal to the thread that started it.

## Evaluation

```bash
scripts/procthor_with_xvfb.sh python eval_planning.py --checkpoint checkpoints/jepath_procthor.pt \
    --benchmark procthor --pairs long_horizon --seed 42
python scripts/score.py results/jepath/procthor/long_horizon/seed42
```

`--pairs medium_length` gives the Medium column; `scripts/reproduce/procthor.sh` runs both columns
of the paper's table for JEPath and DINO-WM_prop. The paper's ProcTHOR runs used planner seed 42
and the full budget of 120 actions per pair. An
episode starts with a teleport and AI2-THOR keeps no motion state, so the poses of an episode do
not depend on the episodes run before it: pairs can be run in any order or split across processes
(`--maps`, `--pair-idx`).

## What was verified

* The release environment and server against the original implementation, on the real engine,
  with the same call sequence (pair 0 of `pth_train_03338`: the recorded approach, then 20
  random actions; two call sequences): identical poses at every step and identical move
  counters, in every run. Frames were identical in some runs and differed by one grey level in
  others, by as much as two runs of the original implementation differ from each other (see
  "Renderer").
* The same comparison on the stand-in engine of the tests (200 random actions, 1,000 teleports):
  identical poses, frames, move counters, the float32 state vector, and the exception classes of a
  refused teleport and of a killed server. The tests also start the engine server script itself
  as the environment does (by file path, cleaned environment) in front of a stand-in `ai2thor`.
* The benchmark files: scenarios and house files byte for byte; masks cell for cell with the same
  transform; pair rows byte for byte (header comments rewritten); every geodesic equal to the one
  behind the paper's scores.
* A planning episode end to end: JEPath (the paper's ProcTHOR checkpoint, converted), seed 42,
  pair 0 of `pth_train_03338` (long horizon), the full 120-action budget. Because frames vary
  from one engine start to the next (see "Renderer"), a plan, and so the episode, varies too:
  the one-grey-level differences change the world model's latents enough to reorder the
  planner's candidates. Over 7 engine starts, 2 rendered the context that gives the paper's
  first plan; one of these then followed the paper's run for 90 of its 120 actions, and an
  earlier run for all 120 (actions and positions equal). ProcTHOR results are therefore
  compared with the paper's as success rates over the pairs, not action for action.
