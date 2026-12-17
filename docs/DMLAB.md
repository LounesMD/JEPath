# DeepMind Lab

This page covers the DeepMind Lab (DMLab) part of the release: installing the engine, the
environment adapter `jepath.envs.dmlab`, the benchmark `benchmark/dmlab` (paper table "DMLab
evaluation"), the dataset descriptor `configs/data/dmlab.yaml`, and what was checked against the
code that produced the paper's numbers.

## 1. Installing DeepMind Lab

DeepMind Lab has no wheel on PyPI: build its Python package from source. The release was made with
commit `b1db91af5b4d2f3a24466f4632a3e5e1b0829cca` of
[google-deepmind/lab](https://github.com/google-deepmind/lab), Bazel 6.4.0, gcc 9.4 on Ubuntu
20.04, CPython 3.11 and numpy 1.26.

1. Install the build dependencies listed in the repository's `docs/users/build.md` (on Ubuntu:
   `build-essential`, `libffi-dev`, `gettext`, `freeglut3-dev`, `libsdl2-dev`, `libosmesa6-dev`,
   `python3-dev`, `zip`, and numpy in the Python you build for).
2. The `WORKSPACE` of that commit points several archives at moving branches (`main`,
   `master`). Pin them to the versions the release was built with:

   | archive | `strip_prefix` | repository | tag |
   |---|---|---|---|
   | `com_google_googletest` | `googletest-1.14.0` | `google/googletest` | `v1.14.0` |
   | `bazel_skylib` | `bazel-skylib-1.4.2` | `bazelbuild/bazel-skylib` | `1.4.2` |
   | `com_google_absl` | `abseil-cpp-20230802.1` | `abseil/abseil-cpp` | `20230802.1` |
   | `com_google_absl_py` | `abseil-py-1.4.0` | `abseil/abseil-py` | `v1.4.0` |
   | `dm_env_archive` | `dm_env-1.6` | `google-deepmind/dm_env` | `v1.6` |
   | `tree_archive` | `tree-0.1.8` | `google-deepmind/tree` | `0.1.8` |
   | `pybind11_archive` | `pybind11-2.11.1` | `pybind/pybind11` | `v2.11.1` |

   Each archive's URL is `https://github.com/<repository>/archive/refs/tags/<tag>.tar.gz`. Add a
   `.bazelrc` with `build --cxxopt=-std=c++17 --host_cxxopt=-std=c++17 --python_version=PY3`
   (the pinned abseil needs C++17).
3. Build and install the package:

   ```bash
   bazel build -c opt //python/pip_package:build_pip_package
   ./bazel-bin/python/pip_package/build_pip_package /tmp/dmlab_pkg
   pip install /tmp/dmlab_pkg/deepmind_lab-1.0-py3-none-any.whl dm-env
   ```

   The wheel is tagged `py3-none-any` but its compiled libraries are bound to the CPython minor
   version and the numpy major version it was built with: build it with the interpreter and numpy
   of the environment you install it into. On Python 3.12 or later the package's `__init__.py`
   must be ported from the removed `imp` module to `importlib.machinery.ExtensionFileLoader`.

Two runtime rules, both checked by `DMLabNavEnv`:

* **`zip` must be on `PATH`.** The engine zips every map it compiles; without `zip` it fails with
  the misleading message `Failed to compile map`. The adapter refuses to start without it.
* **Do not put a conda environment's `lib/` folder on `LD_LIBRARY_PATH`** in a process that builds
  a DMLab environment: conda's `libffi` is not the one DeepMind Lab links against and the engine
  fails with `Failed to connect RL API`. `env -u LD_LIBRARY_PATH python ...` is enough; the data
  loader of this repository does not need the variable either.

The engine renders on the CPU (its software renderer, the one the datasets were made with): no GPU
or display is needed. Building a maze takes 10 to 50 seconds; frames from another OSMesa / LLVM
build may differ slightly from the training frames.

```bash
env -u LD_LIBRARY_PATH python -m pytest tests/test_dmlab.py   # engine tests skip without the engine
```

## 2. The environment

```python
from jepath.envs import make_env

env = make_env("benchmark/dmlab/scenarios/dmu9x9_01.yaml")  # a jepath.envs.dmlab.DMLabNavEnv
env.reset(warmup=16)                    # restart at the maze's spawn, then 16 idle ticks
env.restore(757.73, 650.72, 308.06)     # teleport at rest; returns the landed pose
env.step(10)                            # one action of the 19-action table: 12 engine ticks
frame, pose = env.frame(), env.pose()   # (240, 320, 3) uint8; (x, y, yaw) in world units / degrees
env.close()
```

`DMLabNavEnv` implements `jepath.envs.base.NavEnv`, the interface the data collector, the pair
builder and `eval_planning.py` use for every engine. Engine facts it is built on:

* **Actions.** The 19-action navigation table of PADoom, with ViZDoom's button semantics: an action
  holds its buttons for `frame_skip` = 12 engine ticks of 16 ms. A lone forward action covers about
  61.4 units at speed and 43.6-43.7 from rest, a turn action 27.9 degrees, within 6 % of a ViZDoom
  action at 4 tics.
* **Teleport = restart.** The level reads its spawn pose from three properties; `restore()` writes
  them and restarts the compiled map, with 48 idle ticks before and 90 after (a restart replays the
  last action for one tick, drops input for a few ticks and draws a fading flash; restarts closer
  than about 40 ticks apart change the next trajectory). The engine accepts a spawn inside a wall,
  so `restore()` first checks the player's box against the maze layout, and raises
  `jepath.envs.base.RestoreError` without touching the engine on a refusal. A restart zeroes the
  velocity: `restore()` accepts only `vx = vy = 0`.
* **Quantised poses.** The level writes the spawn position with 6 significant digits and the engine
  stores headings in units of 360 / 65536 degree: a restored pose is within 5e-4 units (5e-3 above
  1000 units) and 0.0055 degree of the request, not equal to it.
* **History dependence.** Two processes that issue the same engine calls see bit-identical poses
  and frames. But earlier turns change how later turns are rounded, and textures are animated in
  game time: the same teleport renders a different frame after another history, and replaying a
  recorded approach can land up to about a unit (more after scraping a wall) away from where it
  landed when recorded. Hence the spawn policy `SpawnPolicy(tol_units=2.0, tol_deg=1.0,
  on_miss="snap")`: past 2 units or 1 degree the runner teleports to the exact start instead of
  stopping, and one fresh engine runs the pairs of a maze in file order.
* `velocity()` is in world units per second of game time (320 at full forward speed), as the engine
  reports it; `state_row()` gives the nine dataset columns (`health` 100, `armor` and `ammo2` 0,
  `position_z` 25.125 when standing).

Beyond the interface, the class exposes the maze: `layout` (the engine's ASCII drawing), `free`
(floor cells), `default_spawn`, `is_walkable_pose(x, y)`, `walkable_mask()` and `check_mask(mask)`.
The data collector's settings on DMLab (reach radius 100, minimum start-goal distance 600, A* wall
clearance 40, pair-filter obstacle clearance 16, start heading along the route) are in
`engine_settings` of `jepath/data/collect.py`.

## 3. Benchmark and dataset

`benchmark/dmlab/README.md` describes the 50 mazes, the two pair sets (Normal: 481 pairs, Hard:
403), how they were selected and the evaluation protocol (history replay, 2-unit snap, 60 actions,
success within 25 units at any step). `configs/data/dmlab.yaml` describes the dataset (585 training
and 73 test episodes per maze, first-person view, 19 actions, 12 ticks per action).

```bash
python scripts/compute_stats.py --root /data/DMLab --view perspective
python train_world_model.py --method jepath --dataset dmlab dataset.root=/data/DMLab
for maze in $(ls benchmark/dmlab/pairs/normal | sed -n 's/\.txt$//p'); do
  env -u LD_LIBRARY_PATH python eval_planning.py --checkpoint checkpoints/jepath_dmlab.pt \
      --benchmark dmlab --pairs normal --seed 42 --maps "$maze"
done
python scripts/score.py results/jepath/dmlab/normal/seed42
```

`scripts/reproduce/dmlab.sh` runs the paper's JEPath row: both pair sets, seeds 42, 43 and 44, one
process per maze and seed (a fresh engine, the maze's pairs in file order, as the paper's runs; the
mazes of a seed share one run directory). `eval_planning.py` refuses several DeepMind Lab mazes in
one process; a resumed maze, or `--pair-idx` past the first pair, gives other episodes.

A new maze is a scenario file (`jepath.envs.dmlab.scenario.write_scenario`) with its mask, made
from the running engine: `save_mask(DMLabNavEnv(path).walkable_mask(), "masks/<maze>.npz")`.

## 4. What was verified against the paper's code

Measured on one machine (CPU engine), with the adapter that produced the paper's runs and the
release adapter driven through the same calls:

* the engine calls themselves, without the engine: both adapters, driven through the planning
  prelude of every pair of a maze, seeded actions, idle ticks, a refused teleport and the goal
  stage, issue the same DeepMind Lab calls in the same order with the same arguments (action
  vectors, property strings, tick counts);
* the adapter, in separate fresh processes: 145 poses, velocities, heights and frames (md5)
  identical over the planning prelude of pair 0 of `dmu9x9_01`, 60 actions, teleports, 50 seeded
  actions, a refused teleport and a goal-stage restart; 77 identical over a similar sequence on
  `dmu11x11_01`;
* the paper's JEPath run of that pair (seed 42): the prelude and its 60 executed actions replayed
  through the release adapter give its recorded spawn check (0.0009 units) and all 61 float32 poses
  bit for bit;
* end to end: `eval_planning.py` with the converted JEPath DMLab checkpoint on that pair (seed 42)
  plans and executes the same 60 actions as the paper's run, through the same 61 poses bit for bit;
* teleport quantisation and history dependence: the landed poses quoted above; the goal frame of
  pair 0 differs after another teleport at a bit-identical pose;
* a second engine of the same maze in the same process (what `eval_planning.py` builds to render
  the goal frames of the methods that encode a goal image) leaves the first engine's 145 records
  unchanged;
* assets: the 50 scenarios, masks and the 884 pair rows and certificates equal the files the
  paper's runs used; the 884 geodesics equal the paper scorer's, exactly;
* statistics: `scripts/compute_stats.py` on the training split gives the pose box [116.125,
  983.875] and the ego-motion scale [28.03, 36.08] stored in the paper's checkpoint.

The other rows of the DMLab table (DINO-WM_prop, TS, JEPA-WM_prop) use the same code path; their
checkpoints and per-pair outputs were not available to re-run here.
