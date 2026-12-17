"""AI2-THOR / ProcTHOR navigation environment: the client of an engine server process.

One environment drives one ProcTHOR-10k house, described by a scenario file
(``benchmark/procthor/scenarios/<house>.yaml``, see :mod:`jepath.envs.procthor.scenario`).

Client and server. AI2-THOR is often installed in an interpreter of its own (another Python,
another numpy), so the engine runs in a server process started by :class:`ProcTHORNavEnv` and
driven over an authenticated ``AF_UNIX`` socket; :mod:`jepath.envs.procthor.server` documents the
wire. The server leads its own process group, which the Unity player inherits, and dies with the
client, so a killed client leaves no Unity behind. Build the environment in the main thread: the
kernel ties the server's death signal to the thread that started it.

Environment variables (all optional):

=================================  =================================================================
``JEPATH_PROCTHOR_PYTHON``         interpreter of the server (default: this one, ``sys.executable``)
``JEPATH_PROCTHOR_PLAYER``         Unity player executable (default: the reference build that
                                   AI2-THOR 5.0.0 downloads into ``~/.ai2thor/releases``)
``JEPATH_PROCTHOR_SERVER``         server script (default: ``server.py`` beside this file)
``JEPATH_PROCTHOR_SERVER_LOG``     file receiving the server's output (default: a private file)
``JEPATH_PROCTHOR_LP_THREADS``     ``LP_NUM_THREADS`` of the Mesa software renderer
``JEPATH_PROCTHOR_*_TIMEOUT``      seconds: ``CONNECT`` (120), ``INIT`` (1500), ``STEP`` (600)
=================================  =================================================================

The server gets a private directory (under ``$TMPDIR``, which must be short: an ``AF_UNIX`` path
holds about 107 bytes) for its socket, its ``HOME`` (Unity's logs) and its own ``TMPDIR``, all
removed by :meth:`ProcTHORNavEnv.close`. ``LD_LIBRARY_PATH``, ``LD_PRELOAD``, ``PYTHONHOME``,
``PYTHONPATH`` and ``CUDA_VISIBLE_DEVICES`` are removed from its environment: the first four
belong to the client's interpreter, and with the last one set AI2-THOR maps a CUDA device to a
Vulkan one and fails without ``vulkaninfo``, while the Linux player renders on the CPU through an X
server. A usable ``DISPLAY`` is required (``scripts/procthor_with_xvfb.sh`` starts a headless
one) and is checked at once: AI2-THOR checks none of it and would otherwise either pick another
process's X server or wait for the full ``init`` timeout.

Failures. Any failure of the engine infrastructure (no display, player or interpreter, a timeout,
the server's death, an error reply) is a :class:`ProcTHORServerError`, deliberately not a
``RuntimeError``: callers treat ``RuntimeError`` (:class:`~jepath.envs.base.RestoreError`) as "this
teleport was refused, try another pose", and an engine crash must never be counted that way. The
server's process group is then killed, the environment is dead (every later call raises the same
error at once), and the message carries the last lines of the server log and of Unity's two logs.

Dynamics are native AI2-THOR, one action being one composite of all-or-nothing primitives
(:mod:`jepath.envs.procthor.kinematics`); a teleport is AI2-THOR's own ``Teleport``, validated by
the engine. Every move being a teleport, there is no velocity, no warm-up and no history: the
same calls from the same pose give the same poses, in any order.
"""

from __future__ import annotations

import atexit
import logging
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import weakref
from multiprocessing import AuthenticationError
from multiprocessing.connection import Client, Connection
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np

from jepath.envs.actions import NAV_BUTTONS, NAV_TABLE
from jepath.envs.base import Pose, RestoreError, SpawnPolicy
from jepath.envs.procthor import kinematics
from jepath.envs.procthor.scenario import ProcTHORScenario, house_json_path, load_scenario

logger = logging.getLogger(__name__)

#: AI2-THOR version and Unity player build behind the released frames.
REFERENCE_AI2THOR_VERSION = "5.0.0"
REFERENCE_PLAYER_BUILD = "thor-Linux64-f0825767cd50d69f666c7f282e54abfe58f1e917"
#: Where AI2-THOR 5.0.0 downloads that build (``ai2thor.build.Build(...).download()``).
DEFAULT_PLAYER = (
    Path.home() / ".ai2thor" / "releases" / REFERENCE_PLAYER_BUILD / REFERENCE_PLAYER_BUILD
)
#: Shell command that downloads the reference build to :data:`DEFAULT_PLAYER` (about 1 GB); run it
#: with the interpreter that has AI2-THOR 5.0.0. ``releases_dir`` must be given: without it
#: AI2-THOR 5.0.0's ``Build.download`` fails before downloading anything.
PLAYER_DOWNLOAD_COMMAND = (
    'python -c "import os; from ai2thor.build import Build; from ai2thor.platform import Linux64; '
    "from ai2thor._builds import COMMIT_ID; Build(Linux64, COMMIT_ID, False, "
    "os.path.expanduser('~/.ai2thor/releases')).download()\""
)
DEFAULT_SERVER = Path(__file__).with_name("server.py")

PYTHON_ENV = "JEPATH_PROCTHOR_PYTHON"
PLAYER_ENV = "JEPATH_PROCTHOR_PLAYER"
SERVER_ENV = "JEPATH_PROCTHOR_SERVER"
SERVER_LOG_ENV = "JEPATH_PROCTHOR_SERVER_LOG"
LP_THREADS_ENV = "JEPATH_PROCTHOR_LP_THREADS"
CONNECT_TIMEOUT_ENV = "JEPATH_PROCTHOR_CONNECT_TIMEOUT"
INIT_TIMEOUT_ENV = "JEPATH_PROCTHOR_INIT_TIMEOUT"
STEP_TIMEOUT_ENV = "JEPATH_PROCTHOR_STEP_TIMEOUT"
#: Variables the server reads (see :mod:`jepath.envs.procthor.server`).
AUTHKEY_ENV = "JEPATH_PROCTHOR_AUTHKEY"
PARENT_PID_ENV = "JEPATH_PROCTHOR_PARENT_PID"
#: Removed from the server's environment (module docstring).
SCRUBBED_ENV = ("LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONHOME", "PYTHONPATH", "CUDA_VISIBLE_DEVICES")

#: Where a local X server keeps its socket, and what a local ``DISPLAY`` looks like.
X11_SOCKET_DIR = "/tmp/.X11-unix"
_LOCAL_DISPLAY = re.compile(r":(\d+)(?:\.\d+)?")

CONNECT_TIMEOUT_S = 120.0
#: Stays above the server's own Unity start timeout (1200 s): before Unity opens its pipe, the
#: client's timeout is the only bound.
INIT_TIMEOUT_S = 1500.0
STEP_TIMEOUT_S = 600.0
CLOSE_WAIT_S = 30.0  # how long a server asked to close gets to exit on its own
KILL_GRACE_S = 5.0  # SIGTERM -> SIGKILL on the server's process group
REAP_TIMEOUT_S = 60.0  # after SIGKILL: how long to wait for the server to be gone
CONNECT_RETRY_S = 0.2
LOG_TAIL_LINES = 30
SOCKET_NAME = "thor.sock"
MAX_SOCKET_PATH_BYTES = 100  # sun_path holds 108 bytes including the NUL

#: Landed-pose tolerance of :meth:`ProcTHORNavEnv.restore` (world units, degrees).
POSITION_TOL = 0.5
ANGLE_TOL_DEG = 0.05

_PLAYER_LOG = ".config/unity3d/Allen Institute for Artificial Intelligence/AI2-THOR/Player.log"
_UNITY_LOG = ".ai2thor/log/unity.log"


class ProcTHORServerError(Exception):
    """The engine server failed (module docstring, "Failures").

    Not a ``RuntimeError``: a crashed engine must never be mistaken for a refused teleport.
    """


# ---------------------------------------------------------------------------------- preflight


def resolve_player() -> str:
    """Path of the Unity player executable.

    ``$JEPATH_PROCTHOR_PLAYER`` when set, else :data:`DEFAULT_PLAYER`. Raises
    :class:`ProcTHORServerError` when it is not an executable file.
    """
    explicit = os.environ.get(PLAYER_ENV)
    player = explicit or str(DEFAULT_PLAYER)
    if not (os.path.isfile(player) and os.access(player, os.X_OK)):
        source = f"{PLAYER_ENV}={explicit!r}" if explicit else f"the default player {player}"
        raise ProcTHORServerError(
            f"{source} is not an executable file. Download the reference build with "
            f"`{PLAYER_DOWNLOAD_COMMAND}` in the AI2-THOR environment, or set {PLAYER_ENV} "
            "(docs/PROCTHOR.md)"
        )
    if Path(player).name != REFERENCE_PLAYER_BUILD:
        logger.warning(
            "the AI2-THOR player %s is not the build behind the released frames (%s)",
            player,
            REFERENCE_PLAYER_BUILD,
        )
    return player


def check_display() -> str:
    """The ``DISPLAY`` the engine will render on; raises when it is not a usable one.

    AI2-THOR checks none of this. Unset, it picks another process's X server from
    ``/tmp/.X11-unix``; empty, or naming an X server that is gone, the player cannot open the
    display and AI2-THOR waits for it until the ``init`` timeout. A local ``:<n>[.<screen>]``
    whose socket does not exist is refused; any other form (``host:10.0``) is taken on trust.

    Raises:
        ProcTHORServerError: ``DISPLAY`` is unset, empty, or names no running local X server.
    """
    display = os.environ.get("DISPLAY")
    hint = "run the process under scripts/procthor_with_xvfb.sh (a headless X server)"
    if not display:
        raise ProcTHORServerError(
            f"DISPLAY is {'not set' if display is None else 'empty'}: the AI2-THOR player needs "
            f"an X server; {hint}"
        )
    local = _LOCAL_DISPLAY.fullmatch(display)
    if local is not None:
        socket_path = os.path.join(X11_SOCKET_DIR, f"X{local.group(1)}")
        if not os.path.exists(socket_path):
            raise ProcTHORServerError(
                f"DISPLAY={display} names no running X server ({socket_path} does not exist); "
                f"{hint}"
            )
    return display


# ---------------------------------------------------------------------------- process helpers


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    return float(value) if value else default


def _peek_exit(pid: int) -> Optional[str]:
    """``None`` while child ``pid`` runs, else how it ended, WITHOUT reaping it.

    Not reaping keeps its pid, and with it the process group it leads, reserved until
    :meth:`subprocess.Popen.wait`, so that a group signal can never reach a stranger.
    """
    try:
        info = os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
    except ChildProcessError:
        return "already reaped"
    if info is None:
        return None
    if info.si_code == os.CLD_EXITED:
        return f"exit code {info.si_status}"
    return f"killed by signal {info.si_status}"


def _wait_exit(pid: int, timeout: float) -> bool:
    """Wait up to ``timeout`` seconds for child ``pid`` to end (without reaping it)."""
    deadline = time.monotonic() + timeout
    while _peek_exit(pid) is None:
        if time.monotonic() > deadline:
            return False
        time.sleep(0.02)
    return True


def _signal_group(pgid: int, sig: int) -> None:
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def _brief(engine_error: Optional[str], limit: int = 240) -> str:
    """First line of an AI2-THOR error message, without the C# stack trace it carries."""
    first = (engine_error or "").split(" trace:")[0].strip().splitlines()
    text = first[0] if first else ""
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _tail(path: str, n: int = LOG_TAIL_LINES) -> Optional[str]:
    """Last ``n`` lines of a text file (``None`` when it does not exist)."""
    try:
        with open(path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            handle.seek(max(0, handle.tell() - 65536))
            text = handle.read().decode("utf-8", errors="replace")
    except OSError:
        return None
    return "\n".join(text.splitlines()[-n:])


class _ServerProcess:
    """The engine server subprocess and the connection to it.

    Owns every operating-system resource of an environment (process group, socket, private
    directory), so that :meth:`close` can be registered with ``atexit`` and ``weakref.finalize``
    without keeping the environment alive.
    """

    def __init__(self) -> None:
        self.owner_pid = os.getpid()
        self.proc: Optional[subprocess.Popen] = None
        self.pid: Optional[int] = None
        self.reaped = False
        self.conn: Optional[Connection] = None
        self.tmpdir: Optional[str] = None
        self.log_path: Optional[str] = None
        self.external_log: Optional[str] = os.environ.get(SERVER_LOG_ENV) or None
        self.failure: Optional[str] = None
        self.closed = False
        self.connect_timeout = _env_float(CONNECT_TIMEOUT_ENV, CONNECT_TIMEOUT_S)
        self.init_timeout = _env_float(INIT_TIMEOUT_ENV, INIT_TIMEOUT_S)
        self.step_timeout = _env_float(STEP_TIMEOUT_ENV, STEP_TIMEOUT_S)

    def start(self) -> None:
        python = os.environ.get(PYTHON_ENV) or sys.executable
        if not (os.path.isfile(python) and os.access(python, os.X_OK)):
            raise ProcTHORServerError(
                f"the engine server's interpreter {python!r} is not an executable file: set "
                f"{PYTHON_ENV} to the Python that has AI2-THOR installed"
            )
        script = os.environ.get(SERVER_ENV) or str(DEFAULT_SERVER)
        if not os.path.isfile(script):
            raise ProcTHORServerError(f"no engine server script at {script!r}")
        # Absolute: the server runs with this directory as its working directory.
        self.tmpdir = os.path.abspath(
            tempfile.mkdtemp(prefix="jepath_thor_", dir=os.environ.get("TMPDIR") or None)
        )
        atexit.register(self.close)
        sock = os.path.join(self.tmpdir, SOCKET_NAME)
        if len(os.fsencode(sock)) > MAX_SOCKET_PATH_BYTES:
            raise ProcTHORServerError(
                f"the socket path {sock!r} is longer than {MAX_SOCKET_PATH_BYTES} bytes: point "
                "TMPDIR at a shorter directory"
            )
        home = os.path.join(self.tmpdir, "home")
        os.mkdir(home)
        self.log_path = self.external_log or os.path.join(self.tmpdir, "thor_server.log")
        authkey = os.urandom(16)
        env = {k: v for k, v in os.environ.items() if k not in SCRUBBED_ENV}
        env.update(
            {
                "PYTHONUNBUFFERED": "1",
                AUTHKEY_ENV: authkey.hex(),
                PARENT_PID_ENV: str(os.getpid()),
                "HOME": home,
                # AI2-THOR's pipe directory (tempfile.TemporaryDirectory) is never removed by the
                # server's os._exit: made under this directory, it goes with it in close().
                "TMPDIR": self.tmpdir,
            }
        )
        if os.environ.get(LP_THREADS_ENV):
            env["LP_NUM_THREADS"] = os.environ[LP_THREADS_ENV]
        with open(self.log_path, "ab") as log:
            self.proc = subprocess.Popen(
                [python, script, "--address", sock],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                cwd=self.tmpdir,
                env=env,
                start_new_session=True,  # the server leads its group; Unity inherits it
            )
        self.pid = self.proc.pid
        self.conn = self._connect(sock, authkey)

    def _connect(self, sock: str, authkey: bytes) -> Connection:
        deadline = time.monotonic() + self.connect_timeout
        while True:
            ended = _peek_exit(self.proc.pid)
            if ended is not None:
                raise self._die(f"the server exited ({ended}) before connecting")
            try:
                return Client(sock, family="AF_UNIX", authkey=authkey)
            except (FileNotFoundError, ConnectionRefusedError):
                pass  # the socket is not bound yet
            except (EOFError, OSError, AuthenticationError) as err:
                raise self._die(
                    f"the handshake with the server failed ({type(err).__name__}: {err})"
                ) from err
            if time.monotonic() > deadline:
                raise self._die(
                    f"could not reach the server within {self.connect_timeout:g} s "
                    f"({CONNECT_TIMEOUT_ENV})"
                )
            time.sleep(CONNECT_RETRY_S)

    def request(self, op: str, timeout: Optional[float] = None, **fields: Any) -> dict:
        """One request / reply round trip; returns the ``ok`` reply.

        Raises:
            ProcTHORServerError: after killing the server, on a timeout, a dead connection or an
                error reply.
        """
        if self.failure is not None:
            raise ProcTHORServerError(self.failure)
        if self.closed or self.conn is None:
            raise ProcTHORServerError("the ProcTHOR environment is closed")
        timeout = self.step_timeout if timeout is None else timeout
        try:
            self.conn.send({"op": op, **fields})
            if not self.conn.poll(timeout):
                raise self._die(
                    f"no reply to {op!r} within {timeout:g} s ({INIT_TIMEOUT_ENV} / "
                    f"{STEP_TIMEOUT_ENV})"
                )
            reply = self.conn.recv()
        except ProcTHORServerError:
            raise
        except (EOFError, OSError) as err:
            raise self._die(
                f"the server connection died during {op!r} ({type(err).__name__}: {err})"
            ) from err
        except BaseException:
            # KeyboardInterrupt, an unpicklable reply...: the stream is in an unknown state.
            self._die(f"{op!r} was interrupted")
            raise
        if not isinstance(reply, dict) or not reply.get("ok"):
            error = reply.get("error") if isinstance(reply, dict) else reply
            raise self._die(f"the server failed {op!r}:\n{error}")
        return reply

    def _die(self, reason: str) -> ProcTHORServerError:
        """Kill the server, mark the client dead, and build the error to raise."""
        if self.failure is not None:
            return ProcTHORServerError(self.failure)
        self._reap()
        sections = [reason]
        for path in self._log_paths():
            text = _tail(path) if path else None
            if text is not None:
                sections.append(f"--- last {LOG_TAIL_LINES} lines of {path} ---\n{text}")
        self._copy_unity_logs()
        self.failure = "\n".join(sections)
        self._close_conn()
        self._cleanup_files()
        return ProcTHORServerError(self.failure)

    def _log_paths(self) -> list[Optional[str]]:
        """The server log, Unity's ``Player.log`` and AI2-THOR's ``unity.log``."""
        home = os.path.join(self.tmpdir, "home") if self.tmpdir else None
        return [
            self.log_path,
            os.path.join(home, _PLAYER_LOG) if home else None,
            os.path.join(home, _UNITY_LOG) if home else None,
        ]

    def _copy_unity_logs(self) -> None:
        """Copy Unity's logs beside ``$JEPATH_PROCTHOR_SERVER_LOG`` before the directory goes."""
        if not self.external_log:
            return
        _, player_log, unity_log = self._log_paths()
        for src, suffix in ((player_log, ".Player.log"), (unity_log, ".unity.log")):
            if src and os.path.isfile(src):
                try:
                    shutil.copyfile(src, self.external_log + suffix)
                except OSError:
                    pass

    def close(self) -> None:
        """Idempotent shutdown: ask the server to close, give it :data:`CLOSE_WAIT_S` to exit,
        then SIGTERM and SIGKILL its process group, and remove the private directory. A forked
        copy of the environment (another pid) leaves its parent's server alone."""
        if os.getpid() != self.owner_pid or self.closed:
            return
        self.closed = True
        atexit.unregister(self.close)
        try:
            if self.failure is None and self.conn is not None and not self.reaped:
                try:
                    self.conn.send({"op": "close"})
                    if self.conn.poll(CLOSE_WAIT_S):
                        self.conn.recv()
                except (EOFError, OSError):
                    pass
                if not _wait_exit(self.pid, CLOSE_WAIT_S):
                    logger.warning(
                        "the ProcTHOR server did not exit within %g s of a close request: "
                        "killing it",
                        CLOSE_WAIT_S,
                    )
        finally:
            self._reap()
            self._close_conn()
            self._cleanup_files()

    def _reap(self) -> None:
        """End the server's process group for good, then reap the server.

        SIGTERM first while the server runs (it stops the controller, which ends Unity), then
        SIGKILL on the whole group, also when the server is already gone (to sweep a Unity it
        left behind), and only then ``wait()``: until the reap the group id stays reserved.
        """
        proc = self.proc
        if proc is None or self.reaped:
            return  # once reaped, the pid may be anyone's: never signal it again
        if _peek_exit(proc.pid) is None:
            _signal_group(proc.pid, signal.SIGTERM)
            _wait_exit(proc.pid, KILL_GRACE_S)
        _signal_group(proc.pid, signal.SIGKILL)
        try:
            proc.wait(timeout=REAP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            logger.warning(
                "the ProcTHOR server %d survived SIGKILL for %g s (uninterruptible I/O?)",
                proc.pid,
                REAP_TIMEOUT_S,
            )
            return
        self.reaped = True

    def _close_conn(self) -> None:
        conn, self.conn = self.conn, None
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass

    def _cleanup_files(self) -> None:
        tmpdir, self.tmpdir = self.tmpdir, None
        if tmpdir is not None:
            shutil.rmtree(tmpdir, ignore_errors=True)


# -------------------------------------------------------------------------------- environment


class ProcTHORNavEnv:
    """A ProcTHOR-10k house driven through the 19-action navigation table.

    Construction starts the engine server and the Unity player (about 30 s warm, minutes on a
    cold disk cache), loads the house and teleports to its spawn.

    Args:
        scenario: scenario file of the house (``benchmark/procthor/scenarios/<house>.yaml``).
        frame_skip: composites per action; ``None`` uses the scenario's (1).

    Attributes:
        config: the loaded :class:`~jepath.envs.procthor.scenario.ProcTHORScenario`.
        units_per_meter: world units per metre (80).
        agent_y: standing height of every teleport, in metres: the agent's own height once the
            house is built (the median of the reachable lattice, which is anchored on the agent).
        spawn_pose: the agent's AI2-THOR pose once the house is built (``x, y, z, rot_y,
            horizon``); :meth:`reset` returns there.
        default_spawn: the same pose in world units, ``(x, y, yaw)``.
        n_objects, n_house_objects: objects the engine built / the house file lists.
        ai2thor_version: version of the server's AI2-THOR.
        n_composites, n_moves, n_moves_blocked: executed composites, move primitives, and move
            primitives the engine refused (a blocked move leaves the pose unchanged).
    """

    engine = "procthor"
    #: Replaying a recorded route is exact (every move is a teleport): a miss stops the run.
    spawn_policy = SpawnPolicy(tol_units=1.0, tol_deg=1.0, on_miss="raise")

    def __init__(self, scenario: Union[str, Path], *, frame_skip: Optional[int] = None) -> None:
        if kinematics.NAV_BUTTON_NAMES != NAV_BUTTONS:
            raise RuntimeError("kinematics.NAV_BUTTON_NAMES disagrees with the action table")
        yaml_path = Path(scenario)
        config = load_scenario(yaml_path)
        house = house_json_path(config, yaml_path)
        check_display()
        self.config: ProcTHORScenario = config
        self.scenario = config.name
        self.frame_skip = config.frame_skip if frame_skip is None else int(frame_skip)
        if self.frame_skip < 1:
            raise ValueError(f"frame_skip must be at least 1, got {self.frame_skip!r}")
        self.units_per_meter = config.units_per_meter
        self.action_table = NAV_TABLE
        self.num_actions = int(NAV_TABLE.shape[0])
        self.frame_size = (config.obs_height, config.obs_width)
        self._composites = [
            kinematics.row_to_composite(row.tolist(), NAV_BUTTONS) for row in NAV_TABLE
        ]
        player = resolve_player()

        self.n_composites = 0
        self.n_moves = 0
        self.n_moves_blocked = 0
        self._pose = (0.0, 0.0, 0.0, 0.0, 0.0)  # AI2-THOR x, y, z, rot_y, horizon
        self._frame: Optional[np.ndarray] = None
        self._frame_stale = True

        self._server = _ServerProcess()
        self._finalizer = weakref.finalize(self, self._server.close)
        try:
            self._server.start()
            reply = self._server.request(
                "init",
                timeout=self._server.init_timeout,
                house_json=str(house.absolute()),
                player=player,
                width=config.obs_width,
                height=config.obs_height,
                fov=config.fov_deg,
                quality=config.quality,
            )
            self.spawn_pose: dict[str, float] = reply["spawn_pose"]
            self.agent_y: float = reply["ground_y"]
            self.n_objects: int = reply["n_objects"]
            self.n_house_objects: int = reply["n_house_objects"]
            self.ai2thor_version: str = reply["ai2thor_version"]
            x, y, _, yaw = kinematics.thor_to_world(
                self.spawn_pose["x"],
                self.agent_y,
                self.spawn_pose["z"],
                self.spawn_pose["rot_y"],
                self.units_per_meter,
            )
            self.default_spawn: tuple[float, float, float] = (x, y, yaw)
            if self.ai2thor_version != REFERENCE_AI2THOR_VERSION:
                logger.warning(
                    "AI2-THOR %s runs the engine; the benchmark frames were rendered with %s",
                    self.ai2thor_version,
                    REFERENCE_AI2THOR_VERSION,
                )
            self.reset()
        except BaseException:
            self._server.close()
            raise

    # ------------------------------------------------------------------ episode control

    def reset(self, warmup: Optional[int] = None) -> None:
        """Teleport to the house's spawn (not rendered: the next :meth:`frame` renders).

        ``warmup`` is accepted for the common interface and ignored: AI2-THOR has no input delay
        after a teleport and nothing to wait for, so no idle call is sent.

        Raises:
            RestoreError: the engine refused its own spawn (a broken house).
        """
        if warmup is not None and int(warmup) < 0:
            raise ValueError(f"warmup must be non-negative, got {warmup!r}")
        spawn = self.spawn_pose
        reply = self._teleport(spawn["x"], spawn["z"], spawn["rot_y"])
        if not reply["accepted"]:
            raise RestoreError(
                f"{self.scenario}: AI2-THOR refused the house's own spawn ({spawn['x']:.3f}, "
                f"{spawn['z']:.3f}, rot_y {spawn['rot_y']:.2f}): {_brief(reply['thor_error'])}"
            )

    def restore(self, x: float, y: float, yaw: float, vx: float = 0.0, vy: float = 0.0) -> Pose:
        """Teleport to a planar pose at rest (not rendered: the next :meth:`frame` renders).

        AI2-THOR's own ``Teleport`` validates the pose (capsule collision, ground), so a pose in
        a wall or furniture is refused; the landed pose must then be within
        :data:`POSITION_TOL` units per axis and :data:`ANGLE_TOL_DEG` degrees of the request.

        Args:
            x, y: world position.
            yaw: heading in degrees (any value; reduced to [0, 360)).
            vx, vy: velocity; AI2-THOR has none, so only zero is accepted.

        Returns:
            The landed pose.

        Raises:
            RestoreError: a non-finite pose, a non-zero velocity, a refused teleport, or a
                landing off the request. Checked in that order; no request is sent for the
                first two.
        """
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(yaw)):
            raise RestoreError(
                f"{self.scenario}: restore position mismatch: non-finite pose requested "
                f"({x}, {y}, {yaw})"
            )
        if vx != 0.0 or vy != 0.0:
            raise RestoreError(
                f"{self.scenario}: restore velocity mismatch: asked ({vx}, {vy}); AI2-THOR has "
                "no velocity (every move is a teleport), only (0, 0) can be restored"
            )
        x, y, yaw = float(x), float(y), kinematics.wrap360(float(yaw))
        thor_x, thor_z, rot_y = kinematics.world_to_thor(x, y, yaw, self.units_per_meter)
        reply = self._teleport(thor_x, thor_z, rot_y)
        if not reply["accepted"]:
            raise RestoreError(
                f"{self.scenario}: restore position mismatch: AI2-THOR refused the teleport to "
                f"({x:.2f}, {y:.2f}, {yaw:.2f} deg): {_brief(reply['thor_error'])}"
            )
        landed = self._world_pose()
        dyaw = kinematics.wrap180(landed.yaw - yaw)
        if (
            abs(landed.x - x) > POSITION_TOL
            or abs(landed.y - y) > POSITION_TOL
            or abs(dyaw) > ANGLE_TOL_DEG
        ):
            raise RestoreError(
                f"{self.scenario}: restore position mismatch: asked ({x:.2f}, {y:.2f}, "
                f"{yaw:.2f} deg), landed at ({landed.x:.2f}, {landed.y:.2f}, {landed.yaw:.2f} deg)"
            )
        return landed

    def step(self, action: int) -> None:
        """Execute ``action`` as :attr:`frame_skip` composites; only the very last call renders."""
        if not 0 <= action < self.num_actions:
            raise IndexError(f"action {action} is outside [0, {self.num_actions})")
        forward, strafe, turn = self._composites[action]
        reply: dict = {}
        for k in range(self.frame_skip):
            reply = self._server.request(
                "nav",
                forward=forward,
                strafe=strafe,
                turn=turn,
                step_m=self.config.step_m,
                turn_deg=self.config.turn_deg,
                render=k == self.frame_skip - 1,
            )
            self._store_pose(reply["pose"])
            self.n_composites += 1
            self.n_moves += len(reply["moves_ok"])
            self.n_moves_blocked += sum(not ok for ok in reply["moves_ok"])
        self._frame = self._frame_of(reply)
        self._frame_stale = False

    def idle(self, substeps: int) -> None:
        """Nothing to advance: every AI2-THOR move is instantaneous (no request is sent)."""
        if substeps < 0:
            raise ValueError(f"substeps must be non-negative, got {substeps!r}")

    def episode_finished(self) -> bool:
        """Always False: nothing ends an episode in a house."""
        return False

    # ------------------------------------------------------------------ observations

    def pose(self) -> Pose:
        """Current ``(x, y, yaw)``: world units (Python floats), yaw in [0, 360).

        ``x = 80 * thor_x`` is computed in float64 from the engine's coordinates; a pose fed to a
        network is cast to float32 element by element, as the datasets' poses were.
        """
        self._check_alive()
        return self._world_pose()

    def velocity(self) -> tuple[float, float]:
        """Always ``(0.0, 0.0)``: AI2-THOR moves by teleports."""
        self._check_alive()
        return 0.0, 0.0

    def state_row(self) -> dict[str, Union[int, float]]:
        """The nine state variables stored with a dataset frame.

        ``health`` 100, ``armor`` and ``ammo2`` 0 (ints); the pose; ``position_z`` the agent's
        height (80 x AI2-THOR's y); ``pitch`` the camera horizon in degrees; ``roll`` 0.
        """
        self._check_alive()
        thor_x, thor_y, thor_z, rot_y, horizon = self._pose
        x, y, z, yaw = kinematics.thor_to_world(
            thor_x, thor_y, thor_z, rot_y, self.units_per_meter
        )
        return {
            "health": 100,
            "armor": 0,
            "ammo2": 0,
            "position_x": x,
            "position_y": y,
            "position_z": z,
            "angle": yaw,
            "pitch": horizon,
            "roll": 0.0,
        }

    def frame(self) -> np.ndarray:
        """Current first-person view, ``(240, 320, 3)`` uint8 RGB (a copy).

        After :meth:`reset` or :meth:`restore` the view is rendered on demand by exactly one
        engine call; after :meth:`step` it is the frame that action rendered.
        """
        self._check_alive()
        if self._frame_stale or self._frame is None:
            reply = self._server.request("frame")
            self._store_pose(reply["pose"])
            self._frame = self._frame_of(reply)
            self._frame_stale = False
        return self._frame.copy()

    # ------------------------------------------------------------------ engine access

    @property
    def server_pid(self) -> Optional[int]:
        """Pid of the engine server (the leader of its process group)."""
        return self._server.pid

    def request(self, op: str, **fields: Any) -> dict:
        """One raw request to the engine server (see :mod:`jepath.envs.procthor.server`)."""
        return self._server.request(op, **fields)

    def reachable(self, grid_m: float) -> list[list[float]]:
        """AI2-THOR's reachable lattice at ``grid_m`` metres: ``[[x, y, z], ...]`` in metres.

        The positions the agent's centre can take, on a grid anchored on its current position:
        the raw material of a house's walkable mask.
        """
        return self._server.request("reachable", grid=float(grid_m))["points"]

    # ------------------------------------------------------------------ lifetime

    def close(self) -> None:
        """Stop the server (and with it the Unity player); idempotent."""
        self._server.close()

    def __enter__(self) -> "ProcTHORNavEnv":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # ------------------------------------------------------------------ helpers

    def _check_alive(self) -> None:
        """Raise the recorded failure of a dead environment.

        The getters answer from the cached pose and frame without a request; without this they
        would keep serving the state from before the failure as if the engine were live. Only a
        failed server counts: a closed environment still reads its cached pose.
        """
        if self._server.failure is not None:
            raise ProcTHORServerError(self._server.failure)

    def _store_pose(self, pose: dict[str, float]) -> None:
        self._pose = (pose["x"], pose["y"], pose["z"], pose["rot_y"], pose["horizon"])

    def _world_pose(self) -> Pose:
        thor_x, thor_y, thor_z, rot_y, _ = self._pose
        x, y, _, yaw = kinematics.thor_to_world(
            thor_x, thor_y, thor_z, rot_y, self.units_per_meter
        )
        return Pose(x, y, yaw)

    def _frame_of(self, reply: dict) -> np.ndarray:
        height, width, channels = reply["shape"]
        data = reply["frame"]
        if len(data) != height * width * channels:
            raise self._server._die(
                f"a frame of {len(data)} bytes does not match its shape {reply['shape']}"
            )
        return np.frombuffer(data, dtype=np.uint8).reshape(height, width, channels)

    def _teleport(self, thor_x: float, thor_z: float, rot_y: float) -> dict:
        """One unrendered ``Teleport`` at :attr:`agent_y`, camera level; returns the reply.

        The cached frame goes stale when the teleport was accepted or the pose changed.
        """
        reply = self._server.request(
            "teleport", x=float(thor_x), y=self.agent_y, z=float(thor_z), rot_y=float(rot_y)
        )
        before = self._pose
        self._store_pose(reply["pose"])
        if reply["accepted"] or self._pose != before:
            self._frame_stale = True
        return reply
