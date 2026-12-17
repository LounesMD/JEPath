"""AI2-THOR engine server: owns the Unity player, driven by :mod:`jepath.envs.procthor.env`.

The client starts this file by path, ``python server.py --address <socket>``, in the interpreter
that has AI2-THOR installed. That interpreter may be another Python than the client's (AI2-THOR
is often kept in its own environment), so this file imports only the standard library and its
sibling ``kinematics.py`` at start-up, and stays valid Python 3.10. ``ai2thor`` is imported inside
the first ``init`` request and numpy inside the first frame, AFTER the socket accepts: the
client's authentication handshake has no timeout of its own once the socket exists, so a server
that hung in a heavy import before ``accept()`` would hang its client for ever.

Wire protocol. A ``multiprocessing.connection`` over an ``AF_UNIX`` socket, authenticated with
the 16-byte key the client passes in ``JEPATH_PROCTHOR_AUTHKEY`` (hex). A request is
``{"op": str, ...}``, a reply ``{"ok": bool, "error": str | None, ...}``. Payloads are builtin
types only (dict, list, str, int, float, bool, None, bytes), so the two interpreters' numpy
versions never meet: a frame travels as ``frame`` (uint8 RGB bytes) and ``shape`` ``[H, W, 3]``.
An exception in a handler becomes an ``ok=False`` reply carrying the traceback; a bad request
never ends the loop. ``pose`` is ``{x, y, z, rot_y, horizon}`` of the AI2-THOR agent.

``init``       ``{house_json, player, width, height, fov, quality}``: load the house, start the
               ``Controller`` and require ``CreateHouse`` to have succeeded (AI2-THOR reports a
               failed build as an ordinary unsuccessful action). Reply ``{spawn_pose, ground_y,
               n_objects, n_house_objects, ai2thor_version}``. ``ground_y`` is the median height
               of the 0.25 m reachable lattice; the lattice is anchored on the agent, so this is
               the agent's own height after ``CreateHouse``, the height every teleport uses.
``nav``        ``{forward, strafe, turn, step_m, turn_deg, render}``: the primitives of
               :func:`kinematics.primitives`; only the last call may render. Reply ``{pose,
               moves_ok: [success of every Move* primitive], frame, shape (if render)}``.
``teleport``   ``{x, y, z, rot_y}``: a plain ``Teleport`` (never ``forceAction``: AI2-THOR's own
               capsule and ground validation decides), camera level, standing, not rendered.
               Reply ``{accepted, thor_error, pose}``; a refusal is a normal ``ok`` reply.
``reachable``  ``{grid}``: ``GetReachablePositions``; reply ``{points: [[x, y, z], ...]}``.
``frame``      one rendered ``Pass``; reply ``{pose, frame, shape}``.
``close``      stop the controller (which ends Unity), reply, exit.

Dying with the client. The client starts the server in its own session, so nothing but the
kernel can tell it that the client is gone:

* ``PR_SET_PDEATHSIG = SIGTERM`` is set at start, and the server exits at once when its parent
  is not the client that started it (``JEPATH_PROCTHOR_PARENT_PID``). The kernel ties that signal
  to the parent THREAD: build the environment in the main thread.
* The SIGTERM handler stops the controller and then SIGKILLs the server's own process group, so
  a Unity player started by a ``Controller`` that never finished constructing dies too. This is
  the only path that reaches a busy server (a Unity start takes up to minutes).
* End of stream on the connection without a ``close`` request means the client died: same exit.

The process always ends with ``os._exit``: AI2-THOR registers its own exit hook, and a hung
interpreter teardown would keep the process group alive.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import logging
import os
import signal
import statistics
import sys
import traceback
from multiprocessing.connection import Connection, Listener
from typing import Callable, Dict, List, Optional, Sequence, Tuple

if __package__:
    from . import kinematics
else:
    # Started by file path: kinematics.py is the file next to this one. The directory is then
    # dropped from the import path, so that the engine's own imports never see this package's
    # other modules.
    import kinematics

    _HERE = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [p for p in sys.path if os.path.abspath(p) != _HERE]

logger = logging.getLogger("jepath.procthor.server")

AUTHKEY_ENV = "JEPATH_PROCTHOR_AUTHKEY"
PARENT_PID_ENV = "JEPATH_PROCTHOR_PARENT_PID"

#: ``gridSize`` of the Controller and of the lattice measured at ``init``, in metres.
GRID_SIZE_M = 0.25
#: AI2-THOR's per-message timeout, in seconds.
SERVER_TIMEOUT_S = 900
#: AI2-THOR's Unity start timeout, in seconds (the client's ``init`` timeout stays above it).
SERVER_START_TIMEOUT_S = 1200
OPS = ("init", "nav", "teleport", "reachable", "frame")

_PR_SET_PDEATHSIG = 1


# ------------------------------------------------------------------------------ engine handlers


def pose_of(event) -> Dict[str, float]:
    """``{x, y, z, rot_y, horizon}`` of the agent in an AI2-THOR event."""
    agent = event.metadata["agent"]
    return {
        "x": float(agent["position"]["x"]),
        "y": float(agent["position"]["y"]),
        "z": float(agent["position"]["z"]),
        "rot_y": float(agent["rotation"]["y"]),
        "horizon": float(agent["cameraHorizon"]),
    }


def frame_payload(frame) -> Dict[str, object]:
    """A frame as builtin types: ``{"frame": uint8 RGB bytes, "shape": [H, W, 3]}``."""
    if frame is None:
        raise RuntimeError("the engine returned no frame although one was requested")
    import numpy as np  # after the handshake: not needed before the first frame

    array = np.ascontiguousarray(frame, dtype=np.uint8)
    return {"frame": array.tobytes(), "shape": [int(n) for n in array.shape]}


def build_nav_calls(
    forward: int, strafe: int, turn: int, step_m: float, turn_deg: float, render: bool
) -> List[Tuple[str, dict]]:
    """The AI2-THOR calls of one composite with their ``renderImage`` flags.

    ``renderImage`` is False on every call but the last, and ``render`` on the last.
    """
    calls = kinematics.primitives(forward, strafe, turn, step_m, turn_deg)
    last = len(calls) - 1
    return [
        (name, {**kwargs, "renderImage": bool(render) if i == last else False})
        for i, (name, kwargs) in enumerate(calls)
    ]


class ThorServer:
    """The request handlers around one AI2-THOR ``Controller``."""

    def __init__(self) -> None:
        self.controller = None

    def _make_controller(self, **kwargs):
        from ai2thor.controller import Controller

        return Controller(**kwargs)

    def _ai2thor_version(self) -> str:
        import ai2thor

        return str(ai2thor.__version__)

    def handle(self, request: dict) -> dict:
        """Dispatch one request to its handler; raises on an unknown or premature op."""
        op = request["op"]
        if op not in OPS:
            raise ValueError(f"unknown op {op!r}: expected one of {OPS} or 'close'")
        if (op == "init") == (self.controller is not None):
            raise RuntimeError(f"op {op!r} {'after' if op == 'init' else 'before'} init")
        return getattr(self, f"op_{op}")(request)

    def shutdown(self) -> None:
        """Stop the controller (and with it the Unity player)."""
        controller, self.controller = self.controller, None
        if controller is not None:
            controller.stop()

    def op_init(self, request: dict) -> dict:
        with open(request["house_json"]) as handle:
            house = json.load(handle)
        self.controller = self._make_controller(
            local_executable_path=request["player"],
            scene=house,
            width=request["width"],
            height=request["height"],
            fieldOfView=request["fov"],
            gridSize=GRID_SIZE_M,
            snapToGrid=False,
            rotateStepDegrees=30,
            renderDepthImage=False,
            renderInstanceSegmentation=False,
            quality=request["quality"],
            server_timeout=SERVER_TIMEOUT_S,
            server_start_timeout=SERVER_START_TIMEOUT_S,
            x_display=os.environ["DISPLAY"],
        )
        event = self.controller.last_event
        meta = event.metadata
        if meta["lastAction"] != "CreateHouse" or not meta["lastActionSuccess"]:
            raise RuntimeError(
                f"CreateHouse did not succeed (lastAction={meta['lastAction']!r}, "
                f"lastActionSuccess={meta['lastActionSuccess']}): {meta['errorMessage']}"
            )
        spawn_pose = pose_of(event)
        n_objects = len(meta["objects"])
        points = self._reachable_points(GRID_SIZE_M)
        return {
            "spawn_pose": spawn_pose,
            "ground_y": float(statistics.median(p["y"] for p in points)),
            "n_objects": n_objects,
            "n_house_objects": len(house["objects"]),
            "ai2thor_version": self._ai2thor_version(),
        }

    def op_nav(self, request: dict) -> dict:
        calls = build_nav_calls(
            request["forward"],
            request["strafe"],
            request["turn"],
            request["step_m"],
            request["turn_deg"],
            request["render"],
        )
        moves_ok: List[bool] = []
        event = None
        for name, kwargs in calls:
            event = self.controller.step(action=name, **kwargs)
            if name.startswith("Move"):
                moves_ok.append(bool(event.metadata["lastActionSuccess"]))
        reply: Dict[str, object] = {"pose": pose_of(event), "moves_ok": moves_ok}
        if request["render"]:
            reply.update(frame_payload(event.frame))
        return reply

    def op_teleport(self, request: dict) -> dict:
        event = self.controller.step(
            action="Teleport",
            position=dict(x=request["x"], y=request["y"], z=request["z"]),
            rotation=dict(x=0, y=request["rot_y"], z=0),
            horizon=0.0,
            standing=True,
            renderImage=False,
        )
        meta = event.metadata
        return {
            "accepted": bool(meta["lastActionSuccess"]),
            "thor_error": meta["errorMessage"] or None,
            "pose": pose_of(event),
        }

    def op_reachable(self, request: dict) -> dict:
        points = self._reachable_points(request["grid"])
        return {"points": [[p["x"], p["y"], p["z"]] for p in points]}

    def op_frame(self, request: dict) -> dict:
        event = self.controller.step(action="Pass", renderImage=True)
        return {"pose": pose_of(event), **frame_payload(event.frame)}

    def _reachable_points(self, grid: float) -> List[dict]:
        event = self.controller.step(
            action="GetReachablePositions", gridSize=grid, raise_for_failure=True
        )
        points = event.metadata["actionReturn"]
        if not points:
            raise RuntimeError(f"GetReachablePositions(gridSize={grid}) returned no point")
        return points


# ------------------------------------------------------------------------------ process plumbing


def set_parent_death_signal(parent_pid: int) -> None:
    """Ask the kernel for a SIGTERM when the parent dies; exit now if it already has.

    ``parent_pid`` is the pid this process was started by. The ``prctl`` call comes first and
    the pid check after it: a parent that dies after the check is covered by the signal, one
    that died before it is caught by the check.
    """
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        # prctl is variadic: every unsigned long argument is spelled out so that no register
        # carries garbage in its upper half.
        failed = (
            libc.prctl(
                ctypes.c_int(_PR_SET_PDEATHSIG),
                ctypes.c_ulong(int(signal.SIGTERM)),
                ctypes.c_ulong(0),
                ctypes.c_ulong(0),
                ctypes.c_ulong(0),
            )
            != 0
        )
        errno = ctypes.get_errno()
    except (AttributeError, OSError) as err:
        logger.warning(
            "PR_SET_PDEATHSIG is unavailable (%s): this server will not die with its client, "
            "only the client's own kill paths reach it",
            err,
        )
        return
    if failed:
        raise OSError(errno, "prctl(PR_SET_PDEATHSIG) failed")
    if os.getppid() != parent_pid:
        logger.warning("parent %d is already gone (now %d): exiting", parent_pid, os.getppid())
        os._exit(0)


def _exit_now(group: bool, code: int = 0) -> None:
    """Exit without the interpreter's teardown.

    With ``group``, and when this process leads its own process group, the whole group is
    SIGKILLed first: it holds the engine, including a Unity player the shutdown hook never
    learned about. That signal takes this process too.
    """
    logging.shutdown()
    if group:
        try:
            if os.getpgrp() == os.getpid():
                os.killpg(os.getpgrp(), signal.SIGKILL)
        except OSError:
            pass
    os._exit(code)


class _Shutdown:
    """Runs the shutdown hook at most once; owns the SIGTERM handler."""

    def __init__(self, hook: Callable[[], None]) -> None:
        self._hook = hook
        self._running = False

    def run_hook(self) -> None:
        if self._running:
            return
        self._running = True
        try:
            self._hook()
        except BaseException:  # a failing hook must not keep the process alive
            logger.exception("the shutdown hook failed")

    def exit(self, group: bool) -> None:
        """Hook, then exit; ``group`` when nobody else will sweep the process group."""
        self.run_hook()
        _exit_now(group)

    def on_sigterm(self, signum: int, frame) -> None:
        if self._running:
            # A hook is already running (a close request, or an earlier SIGTERM): let it
            # finish; the client's SIGKILL is the backstop if it hangs.
            return
        self.exit(group=True)


def _error_reply() -> Dict[str, object]:
    return {"ok": False, "error": traceback.format_exc()}


def _send(conn: Connection, reply: Dict[str, object], shutdown: _Shutdown) -> None:
    """Send a reply; a dead client ends the server, an unpicklable reply becomes an error."""
    try:
        conn.send(reply)
    except OSError:  # the client is gone
        shutdown.exit(group=True)
    except Exception:  # e.g. a payload that cannot be pickled
        try:
            conn.send(_error_reply())
        except OSError:
            shutdown.exit(group=True)


def _loop(conn: Connection, handle: Callable[[dict], dict], shutdown: _Shutdown) -> None:
    while True:
        try:
            request = conn.recv()
        except (EOFError, OSError):  # the client closed the connection or died
            shutdown.exit(group=True)
        except Exception:  # a message that does not unpickle
            _send(conn, _error_reply(), shutdown)
            continue
        if not isinstance(request, dict) or not isinstance(request.get("op"), str):
            reply: Dict[str, object] = {
                "ok": False,
                "error": f"bad request (expected {{'op': str, ...}}): {request!r:.200}",
            }
        elif request["op"] == "close":
            shutdown.run_hook()
            _send(conn, {"ok": True, "error": None}, shutdown)
            _exit_now(group=False)  # the client sweeps the group after reaping this process
        else:
            try:
                reply = {"ok": True, "error": None, **handle(request)}
            except Exception:  # never end the loop on a bad request
                reply = _error_reply()
        _send(conn, reply, shutdown)


def serve(
    handle: Callable[[dict], dict],
    shutdown_hook: Callable[[], None],
    argv: Optional[Sequence[str]] = None,
) -> None:
    """Run a server: die with the client, listen, accept, serve until ``close``.

    Never returns (every exit is ``os._exit``).

    Args:
        handle: called with every request but ``close``; returns the reply's payload.
        shutdown_hook: runs once, on ``close``, on a gone client or on SIGTERM.
        argv: command line (``--address <AF_UNIX socket path>``); defaults to ``sys.argv``.
    """
    parser = argparse.ArgumentParser(description="ProcTHOR engine server")
    parser.add_argument("--address", required=True, help="AF_UNIX socket path")
    address = parser.parse_args(argv).address
    logging.basicConfig(
        stream=sys.stderr, level=logging.INFO, format="[server %(process)d] %(message)s"
    )
    authkey = bytes.fromhex(os.environ[AUTHKEY_ENV])
    parent_pid = int(os.environ[PARENT_PID_ENV]) if PARENT_PID_ENV in os.environ else os.getppid()
    set_parent_death_signal(parent_pid)
    shutdown = _Shutdown(shutdown_hook)
    signal.signal(signal.SIGTERM, shutdown.on_sigterm)
    # Before anything heavy is imported (module docstring): bind, then accept at once.
    listener = Listener(address, family="AF_UNIX", authkey=authkey)
    logger.info("listening on %s", address)
    conn = listener.accept()
    listener.close()
    logger.info("client connected")
    try:
        _loop(conn, handle, shutdown)
    except BaseException:
        shutdown.run_hook()
        raise


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Entry point of the AI2-THOR server process."""
    server = ThorServer()
    serve(server.handle, server.shutdown, argv)


if __name__ == "__main__":
    main()
