"""ViZDoom navigation environment (PADoom).

A thin adapter over the plain ``vizdoom`` API. One environment drives one map: a scenario ``.cfg``
with its ``.wad`` beside it, as shipped in ``benchmark/padoom/maps/``. The maps carry three small
ACS scripts (``RestorePose``, ``RestoreVelocity``, ``SetAngle``) that :meth:`VizDoomNavEnv.restore`
calls to teleport the agent.

Engine facts worth knowing before reading the code:

* One action is :attr:`VizDoomNavEnv.frame_skip` engine tics (4; the engine runs 35 tics per
  second). After a new episode the engine ignores input for 7 tics, hence the idle warm-up of
  :meth:`VizDoomNavEnv.reset`.
* Motion has inertia and turning accelerates while a turn button is held. A state is therefore
  (pose, velocity, turn history): :meth:`VizDoomNavEnv.restore` sets the first two, and only a new
  episode clears the third.
* Rendering depends on the engine configuration file. ViZDoom normally reads and rewrites
  ``_vizdoom.ini`` in the working directory, and its default file also runs
  ``./_vizdoom/autoexec.cfg``; this adapter gives every engine a private copy of a packaged
  default file that names nothing in the working directory, and sets the one setting that
  reaches the pixels, the view bob, explicitly.
* Poses never depend on the engine seed. Frames do on maps with flickering lights: they are a
  function of the seed, of the number of episodes started and of the tic count.
"""

from __future__ import annotations

import functools
import hashlib
import logging
import math
import shutil
import tempfile
from pathlib import Path
from typing import Optional, Union

import numpy as np
import vizdoom
from vizdoom import GameVariable

from jepath.envs.actions import NAV_BUTTONS, NAV_TABLE
from jepath.envs.base import Pose, RestoreError, SpawnPolicy

logger = logging.getLogger(__name__)

#: Engine configuration copied to a private file for every environment.
DEFAULT_ENGINE_CONFIG = Path(__file__).with_name("vizdoom_default.ini")

#: Engine version and game data (Freedoom, bundled with ViZDoom) behind the released frames.
REFERENCE_VIZDOOM_VERSION = "1.2.4"
REFERENCE_IWAD_SHA256 = "729f100448d0b48e12ecc8004e096a9ea6df024467d962f002bb286805be3a8e"

#: The nine state variables recorded with every dataset frame, in recorder order.
STATE_VARIABLES: dict[str, GameVariable] = {
    "health": GameVariable.HEALTH,
    "armor": GameVariable.ARMOR,
    "ammo2": GameVariable.AMMO2,
    "position_x": GameVariable.POSITION_X,
    "position_y": GameVariable.POSITION_Y,
    "position_z": GameVariable.POSITION_Z,
    "angle": GameVariable.ANGLE,
    "pitch": GameVariable.PITCH,
    "roll": GameVariable.ROLL,
}
_INTEGER_STATE_VARIABLES = ("health", "armor", "ammo2")

#: Fixed-point scale of the engine's positions and velocities (16.16) and of its headings (BAM).
_FIXED_ONE = 65536


@functools.lru_cache(maxsize=None)
def _sha256(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _warn_if_not_reference_engine() -> None:
    """Warn when the engine or its game data differ from those behind the released frames."""
    if vizdoom.__version__ != REFERENCE_VIZDOOM_VERSION:
        logger.warning(
            "vizdoom %s is installed; the datasets and benchmark were made with %s",
            vizdoom.__version__,
            REFERENCE_VIZDOOM_VERSION,
        )
    iwad = Path(vizdoom.__file__).with_name("freedoom2.wad")
    if not iwad.is_file() or _sha256(str(iwad)) != REFERENCE_IWAD_SHA256:
        logger.warning(
            "%s is not the game data the datasets were rendered with: textures may differ", iwad
        )


class VizDoomNavEnv:
    """A PADoom map driven through the 19-action navigation table.

    Args:
        cfg: scenario file of the map (``MAPnnn.cfg``; its ``doom_scenario_path`` names the WAD).
        seed: engine seed; ``None`` lets the engine draw one.
        view_bob: amplitude of the camera bob while moving (the engine's ``movebob``). ``0.0``
            reproduces the frames of the released datasets; ``0.25``, the engine default, those of
            the paper's first-person planning evaluation.
        frame_skip: engine tics per action.

    Attributes:
        seed: the engine seed given at construction.
        episodes_started: number of :meth:`reset` calls so far. With the seed and the tic count it
            decides the phase of flickering lights, hence the frames on maps that have them.
    """

    engine = "vizdoom"
    #: Idle tics run by :meth:`reset` unless told otherwise.
    WARMUP_TICS = 16

    def __init__(
        self,
        cfg: Union[str, Path],
        *,
        seed: Optional[int] = None,
        view_bob: float = 0.0,
        frame_skip: int = 4,
    ) -> None:
        cfg = Path(cfg).resolve()
        if not cfg.is_file():
            raise FileNotFoundError(f"no ViZDoom scenario file at {cfg}")
        if not view_bob >= 0:
            raise ValueError(f"view_bob must be non-negative, got {view_bob!r}")
        if frame_skip < 1:
            raise ValueError(f"frame_skip must be at least 1, got {frame_skip!r}")

        self.scenario = cfg.stem
        self.seed = seed
        self.view_bob = float(view_bob)
        self.frame_skip = int(frame_skip)
        self.spawn_policy = SpawnPolicy(tol_units=1.0, tol_deg=1.0, on_miss="raise")
        self.episodes_started = 0
        self._game: Optional[vizdoom.DoomGame] = None

        # One configuration file per engine: ViZDoom rewrites it when the game closes. Starting
        # from a populated file also keeps ViZDoom from creating `_vizdoom/` in the working
        # directory, which it does when the file is new.
        self._private_dir = tempfile.TemporaryDirectory(prefix="jepath_vizdoom_")
        engine_config = Path(self._private_dir.name) / "engine.ini"
        shutil.copyfile(DEFAULT_ENGINE_CONFIG, engine_config)

        game = vizdoom.DoomGame()
        try:
            if not game.load_config(str(cfg)):
                raise ValueError(f"ViZDoom could not load {cfg}")
            game.set_doom_config_path(str(engine_config))
            game.set_window_visible(False)
            game.set_sound_enabled(False)
            # `viz_nocheat 0` enables the console commands that `restore` relies on.
            game.add_game_args("+cl_run 1 +viz_nocheat 0 -nomonsters -nosound")
            game.add_game_args(f"+movebob {self.view_bob:g} +stillbob 0")
            if seed is not None:
                game.set_seed(int(seed))
            game.init()
        except Exception:
            self._private_dir.cleanup()
            raise
        self._game = game

        try:
            # The engine lists the buttons in the scenario file's order and the action table is a
            # function of that ordered list: the same buttons in another order are other actions
            # (swapping the two turn buttons even gives the same 0/1 table with turns reversed),
            # so the NAMES must match, in order.
            self.buttons = tuple(button.name for button in game.get_available_buttons())
            if self.buttons != NAV_BUTTONS:
                raise ValueError(
                    f"{self.scenario}: available_buttons are {self.buttons}; the navigation "
                    f"table needs {NAV_BUTTONS}, in this order"
                )
            if game.get_screen_format() != vizdoom.ScreenFormat.RGB24:
                raise ValueError(f"{self.scenario}: screen_format must be RGB24")
        except Exception:
            self.close()
            raise
        self.action_table = NAV_TABLE
        self.num_actions = int(NAV_TABLE.shape[0])
        self.frame_size = (int(game.get_screen_height()), int(game.get_screen_width()))
        self._rows = NAV_TABLE.tolist()
        self._idle_row = [0] * len(NAV_BUTTONS)
        _warn_if_not_reference_engine()

    # ------------------------------------------------------------------ episode control

    def reset(self, warmup: Optional[int] = None) -> None:
        """Start a new episode at the map's player start, then idle for ``warmup`` tics.

        ``warmup=None`` means :attr:`WARMUP_TICS` (16), which is past the 7 tics during which the
        engine ignores input; ``0`` skips the warm-up. A new episode releases every button and
        resets the turn acceleration.
        """
        tics = self.WARMUP_TICS if warmup is None else int(warmup)
        if tics < 0:
            raise ValueError(f"warmup must be non-negative, got {warmup!r}")
        self._game.new_episode()
        self.episodes_started += 1
        if tics:
            self._game.advance_action(tics)

    def restore(self, x: float, y: float, yaw: float, vx: float = 0.0, vy: float = 0.0) -> Pose:
        """Teleport to a planar pose with a given velocity; costs one engine tic.

        The request is truncated toward zero to the engine's fixed-point formats (1 / 65536 of a
        unit, and 360 / 65536 of a degree), so a pose or velocity read from the engine is restored
        exactly and an arbitrary one to within those steps.

        The height and the turn history are not restored: the body is placed at height 0 and
        settles on the floor over the next tics, and only :meth:`reset` clears the turn
        acceleration. The engine does not validate the target either, a point inside a wall is
        accepted: checking it against the walkable mask is the caller's job. The tic spent here
        repeats the buttons of the last :meth:`step` of the episode, if any.

        Args:
            x, y: world position.
            yaw: heading in degrees.
            vx, vy: velocity in world units per tic.

        Returns:
            The landed pose, as read from the engine.

        Raises:
            RestoreError: the engine landed more than 1 unit or 0.01 degree away, or with another
                velocity than asked (the map lacks the restore scripts, or the velocity is not
                representable in fixed point).
        """
        if not all(math.isfinite(v) for v in (x, y, yaw, vx, vy)):
            raise ValueError(f"restore needs finite values, got {(x, y, yaw, vx, vy)!r}")
        game = self._game
        # Python int() truncates toward zero, as the poses of the datasets were restored.
        x_fixed, y_fixed = int(x * _FIXED_ONE), int(y * _FIXED_ONE)
        yaw_fixed = int(yaw / 360.0 * _FIXED_ONE) & 0xFFFF
        vx_fixed, vy_fixed = int(vx * _FIXED_ONE), int(vy * _FIXED_ONE)
        game.send_game_command(f"pukename RestorePose {x_fixed} {y_fixed} {yaw_fixed}")
        game.send_game_command(f"pukename RestoreVelocity {vx_fixed} {vy_fixed}")
        game.advance_action(1)

        landed = self.pose()
        landed_vx, landed_vy = self.velocity()
        yaw_error = abs((landed.yaw - yaw + 180.0) % 360.0 - 180.0)
        if abs(landed.x - x) > 1 or abs(landed.y - y) > 1:
            raise RestoreError(
                f"{self.scenario}: restore position mismatch: asked ({x:.2f}, {y:.2f}), "
                f"landed at ({landed.x:.2f}, {landed.y:.2f})"
            )
        if yaw_error > 1e-2:
            raise RestoreError(
                f"{self.scenario}: restore angle mismatch: asked {yaw:.2f} deg, "
                f"got {landed.yaw:.2f} deg"
            )
        if landed_vx != vx or landed_vy != vy:
            raise RestoreError(
                f"{self.scenario}: restore velocity mismatch: asked ({vx!r}, {vy!r}), "
                f"got ({landed_vx!r}, {landed_vy!r})"
            )
        return landed

    def step(self, action: int) -> None:
        """Hold the buttons of ``action`` for :attr:`frame_skip` tics."""
        if not 0 <= action < self.num_actions:
            raise IndexError(f"action {action} is outside [0, {self.num_actions})")
        self._game.make_action(self._rows[action], self.frame_skip)

    def idle(self, substeps: int) -> None:
        """Advance ``substeps`` tics with every button released."""
        if substeps < 0:
            raise ValueError(f"substeps must be non-negative, got {substeps!r}")
        if substeps:
            self._game.make_action(self._idle_row, int(substeps))

    def episode_finished(self) -> bool:
        """Whether the episode is over (never on the benchmark maps: nothing ends an episode)."""
        return bool(self._game.is_episode_finished())

    # ------------------------------------------------------------------ observations

    def pose(self) -> Pose:
        """Current ``(x, y, yaw)`` as the engine reports it.

        Python floats (float64), yaw in [0, 360). A pose fed to a network is cast to float32
        element by element, as the datasets' poses were.
        """
        game = self._game
        return Pose(
            float(game.get_game_variable(GameVariable.POSITION_X)),
            float(game.get_game_variable(GameVariable.POSITION_Y)),
            float(game.get_game_variable(GameVariable.ANGLE)),
        )

    def velocity(self) -> tuple[float, float]:
        """Current planar velocity ``(vx, vy)``, in world units per tic."""
        game = self._game
        return (
            float(game.get_game_variable(GameVariable.VELOCITY_X)),
            float(game.get_game_variable(GameVariable.VELOCITY_Y)),
        )

    def state_row(self) -> dict[str, Union[int, float]]:
        """The nine state variables stored with every dataset frame (see :data:`STATE_VARIABLES`).

        ``health``, ``armor`` and ``ammo2`` are ints, the pose variables Python floats (float64).
        A consumer that normalises these values for a network casts the raw values to float32
        first, as the datasets' loader does: normalising in float64 and casting afterwards gives
        other bits.
        """
        game = self._game
        row: dict[str, Union[int, float]] = {
            name: float(game.get_game_variable(variable))
            for name, variable in STATE_VARIABLES.items()
        }
        for name in _INTEGER_STATE_VARIABLES:
            row[name] = int(row[name])
        return row

    def frame(self) -> np.ndarray:
        """Current first-person view, ``(240, 320, 3)`` uint8 RGB (a copy)."""
        state = self._game.get_state()
        if state is None:
            raise RuntimeError(f"{self.scenario}: the episode is over, there is no frame to read")
        return state.screen_buffer.copy()

    # ------------------------------------------------------------------ lifetime

    def close(self) -> None:
        """Shut the engine down and delete its private configuration file."""
        if self._game is not None:
            self._game.close()
            self._game = None
        self._private_dir.cleanup()

    def __enter__(self) -> "VizDoomNavEnv":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
