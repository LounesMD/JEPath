# PADoom: 100 navigation maps for ViZDoom

PADoom is the map set of the paper's Doom experiments: 100 single-level Doom II maps, one ViZDoom
scenario each, with the walkable mask of every map and the evaluation pairs. The same maps serve
both observation regimes: **PDoom** (the first-person view rendered by the engine) and **ADoom**
(a top-down view drawn from the walkable mask, `jepath.envs.topdown.TopDownRenderer`).

The files of `maps/`, `masks/` and `pairs/` are stored in `benchmark/archives/`: run
`python scripts/benchmark_files.py unpack` once after cloning (`pack` after changing one).

* `maps/MAPnnn.wad`: the map (a PWAD played on Freedoom 2, which ViZDoom bundles);
* `maps/MAPnnn.cfg`: its ViZDoom scenario (320x240 RGB, no HUD / weapon / crosshair, the six
  navigation buttons);
* `masks/MAPnnn.npz`: its walkable mask (`jepath.envs.masks.load_mask`);
* `pairs/<set>/MAPnnn.txt`: the evaluation (start, goal) pairs of the four pair sets of
  `benchmark.yaml` (`pairs/README.md`);
* `odometry/test_1k_K4_H10.csv`: the 1,000 windows of 14 frames of the PADoom test episodes behind
  the odometry table (`eval_odometry.py`; rebuilt by `scripts/build_odometry_clips.py`);
* `dataset_episodes.csv`: the episodes of the PADoom training dataset (`stem`, `split`, and the
  `map`, collection `seed` and `episode` number `n` that `scripts/collect_dataset.py` gives it;
  docs/DATA.md);
* `benchmark.yaml`: engine, file patterns, seen / unseen split, pair sets and their action budget;
* `geodesics.json`: the shortest-path length of every pair (`scripts/compute_geodesics.py`);
* `MANIFEST.sha256`: SHA-256 of every file under `maps/` and `masks/` (`sha256sum -c
  MANIFEST.sha256`).

MAP001-MAP050 are the **seen** maps: the training datasets were collected on them. MAP051-MAP100
are the **unseen** maps, used for evaluation only.

```python
from jepath.envs import make_env
from jepath.envs.masks import load_mask
from jepath.envs.topdown import TopDownRenderer

env = make_env("benchmark/padoom/maps/MAP001.cfg", seed=0, view_bob=0.0)
env.reset()                         # new episode + 16 idle tics
env.restore(44.0, -100.0, 248.076)  # teleport (x, y, heading in degrees), zero velocity
env.step(10)                        # MOVE_FORWARD for 4 engine tics
first_person = env.frame()          # (240, 320, 3) uint8: PDoom
mask = load_mask("benchmark/padoom/masks/MAP001.npz")
top_down = TopDownRenderer(mask).render(env.pose())  # ADoom
env.close()
```

## Engine and actions

* ViZDoom 1.2.4 (`pip install "jepath[vizdoom]"`), whose wheel bundles the Freedoom 2 game data
  (`freedoom2.wad`, md5 `ca9a4159a7833544a89144c7f5053412`). Another ViZDoom version may bundle
  other Freedoom art under the same texture names; the environment logs a warning in that case.
* One action is 4 engine tics (35 tics per second). The 19 actions are the legal combinations of
  `MOVE_FORWARD, MOVE_BACKWARD, MOVE_LEFT, MOVE_RIGHT, TURN_RIGHT, TURN_LEFT`
  (`jepath.envs.actions`): index 0 is idle, 9 is backward alone; forward and the strafes combine
  with a turn.
* Each WAD carries a small ACS library, `RESTORE` (204 bytes, md5
  `b2478de77300e7b2bd60a7187f98e79c` in all 100 maps), with the scripts `RestorePose`,
  `RestoreVelocity` and `SetAngle`. `VizDoomNavEnv.restore` calls them through the console to
  teleport the agent: positions and velocities go through 16.16 fixed point and headings through
  16-bit angles, truncated toward zero, so a pose read from the engine is restored exactly. The
  teleport puts the body at height 0 and does not check the target against walls.
* Frames depend on the camera bob (`view_bob`, the engine's `movebob`). The released datasets were
  rendered with no bob (`view_bob=0.0`); the paper's first-person planning evaluation used the
  engine default (`view_bob=0.25`). Both values are set explicitly in the configuration files.
* Poses are a deterministic function of the actions. Frames are deterministic for a given engine
  seed and call sequence; maps with flickering-light sectors make them depend on the seed and on
  the number of episodes started in the process.
* MAP075 is the one map whose floor is at height -8 instead of 0. A teleport there leaves the body
  8 units in the air for 5 tics, so the first translation after a teleport barely moves the agent.
  This is how every pair of that map was recorded and evaluated.

## Walkable masks

A mask is a boolean grid at 4 world units per cell (`ppu = 0.25`), row 0 at the largest `y`. It
marks the free space reachable from the player start: the floor of the map minus the blocking
lines (one-sided walls, impassable lines, and floor steps higher than 24 units), rasterised with a
64-unit margin around the map and labelled with 4-connectivity, keeping the component of the
player start. It is the space the agent's centre can occupy, not eroded by the 16-unit body
radius. It is used for the top-down view, for the shortest-path geodesic behind SPL, for sampling
start and goal poses during data collection, and for building the pair sets.

The grid is stretched to the 320x240 top-down frame independently along each axis, so the scale of
the ADoom view differs per map and per axis.

## Provenance

The 100 source maps were generated by OBSIDIAN 21 "Tabs of Terror" (Build 2025.12.26), a level
generator based on the OBLIGE Level Maker, one map per run with 100 distinct seeds and the same
settings: `game = doom2`, `port = boom`, `length = single`, `theme = urban`, `float_size = 10.0`,
no outdoors, caves, liquids, hallways, teleporters or steepness, no monsters, and no health, ammo,
weapons, items or secrets. Every WAD keeps the generator's `OBSIDATA` lump, which records the full
settings and the seed of its map.

Each source map was then prepared for navigation with a single-player agent that has no USE
button. In order, the preparation:

1. takes the map's own palette from the untouched map: its six most used plain wall textures and
   its dominant plain floor and ceiling flats;
2. welds every door open (a door the agent cannot open would split the map);
3. clears the level-exit lines and the damaging floors (an exit or a death would end the episode
   and respawn the agent elsewhere);
4. re-textures the map one room at a time from its own palette, rooms being sectors of at least
   4096 square units, coloured so that adjacent rooms differ; sets the light level of every sector
   to 192;
5. deletes every thing but the player starts and disables teleport lines;
6. moves every standable floor to the most common floor height, so that the agent never meets a
   step it cannot climb;
7. moves the player-1 start into the map's main region;

then injects the `RESTORE` library and writes the scenario file with the navigation buttons, and
builds the walkable mask from the prepared map, with a 24-unit maximum step and 0.25 cells per
unit. The preparation tools are not part of this release.

## Credits and licences

See `NOTICE`. The licence under which the generated maps are redistributed has not been decided
yet; nothing in this folder grants one.
