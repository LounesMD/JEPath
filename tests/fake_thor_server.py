"""A stand-in for the AI2-THOR engine server: the real protocol, no AI2-THOR, no Unity, no X.

The tests start it in place of :mod:`jepath.envs.procthor.server` by setting
``JEPATH_PROCTHOR_SERVER`` to this file. It speaks the same protocol over the same transport
(it reuses the real server's ``serve`` loop), backed by a planar model that moves the agent with
:func:`jepath.envs.procthor.kinematics.apply_primitive_2d`: AI2-THOR's conventions, written from
the engine's side, so that a sign error shared by the client and the model cannot hide.

The world is the free rectangle ``x in [0, 6], z in [0, 4]`` (metres). A move whose end point
leaves it is refused (all-or-nothing, the other primitives of the composite still run); a
teleport outside it, or more than 0.05 m off the ground, is refused. The agent spawns at
``(3, 2)``, heading ``rot_y = 0``, at the ground height 0.9 m with the camera 30 degrees down, as
AI2-THOR leaves it once a house is built. ``reachable`` returns the lattice anchored on the spawn
inside the rectangle shrunk by 0.2 m (AI2-THOR's configuration space). Frames are flat colours, a
function of the pose.

Knobs (environment of the server, i.e. of the client that starts it):

==================================  ==============================================================
``JEPATH_FAKE_THOR_HANG_OP=op[:n]``  sleep for ever on the n-th request of that op (default n=1)
``JEPATH_FAKE_THOR_DIE_OP=op[:n]``   ``os._exit(3)`` on it (a server crash)
``JEPATH_FAKE_THOR_CHILD=1``         ``init`` starts a sleeping child in the server's process group
                                     (the Unity player's stand-in), which the shutdown hook ends;
                                     ``untracked``: the hook does not know it, only a group kill
                                     reaches it
``JEPATH_FAKE_THOR_DRIFT=dx,dz,dr``  every accepted teleport lands that far (m, m, deg) off
``JEPATH_FAKE_THOR_UNITY_LOGS=1``    ``init`` writes 40 lines into Unity's two logs under ``$HOME``
``JEPATH_FAKE_THOR_START_DELAY=s``   sleep that long before listening
``JEPATH_FAKE_THOR_TMP_DIR=1``       ``init`` makes a temporary directory the way AI2-THOR's pipe
                                     server does (the exit never removes it)
==================================  ==============================================================

The extra op ``stats`` returns what the fake did (``ops``: every other op in order, ``renders``,
``nav_renders``) and where it runs (``child_pid``, ``tmp_dir``, ``pid``, ``pgid``, ``sid``,
``cwd``, ``environ``).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from jepath.envs.procthor import kinematics, server  # noqa: E402

HANG_ENV = "JEPATH_FAKE_THOR_HANG_OP"
DIE_ENV = "JEPATH_FAKE_THOR_DIE_OP"
CHILD_ENV = "JEPATH_FAKE_THOR_CHILD"
DRIFT_ENV = "JEPATH_FAKE_THOR_DRIFT"
UNITY_LOGS_ENV = "JEPATH_FAKE_THOR_UNITY_LOGS"
START_DELAY_ENV = "JEPATH_FAKE_THOR_START_DELAY"
TMP_DIR_ENV = "JEPATH_FAKE_THOR_TMP_DIR"
KNOBS = (HANG_ENV, DIE_ENV, CHILD_ENV, DRIFT_ENV, UNITY_LOGS_ENV, START_DELAY_ENV, TMP_DIR_ENV)

FREE = (0.0, 6.0, 0.0, 4.0)  # x0, x1, z0, z1 (metres)
CSPACE_MARGIN_M = 0.2
GROUND_Y = 0.9
GROUND_TOL_M = 0.05
SPAWN = {"x": 3.0, "y": GROUND_Y, "z": 2.0, "rot_y": 0.0, "horizon": 30.0}
UNITY_LOGS = (
    ".config/unity3d/Allen Institute for Artificial Intelligence/AI2-THOR/Player.log",
    ".ai2thor/log/unity.log",
)
_EPS = 1e-9


def inside(x: float, z: float, margin: float = 0.0) -> bool:
    """Whether ``(x, z)`` lies in the free rectangle shrunk by ``margin``."""
    x0, x1, z0, z1 = FREE
    return (
        x0 + margin - _EPS <= x <= x1 - margin + _EPS
        and z0 + margin - _EPS <= z <= z1 - margin + _EPS
    )


def _knob(value: Optional[str]) -> Optional[tuple[str, int]]:
    if not value:
        return None
    op, _, n = value.partition(":")
    return op, int(n) if n else 1


class FakeThor:
    """State and request handlers of the stand-in engine."""

    def __init__(self) -> None:
        self.pose = dict(SPAWN)
        self.width, self.height = 320, 240
        self.initialised = False
        self.ops: list[str] = []
        self.counts: dict[str, int] = {}
        self.renders = 0
        self.nav_renders: list[bool] = []
        self.child: Optional[subprocess.Popen] = None
        self.tmp_dir: Optional[tempfile.TemporaryDirectory] = None
        self.hang = _knob(os.environ.get(HANG_ENV))
        self.die = _knob(os.environ.get(DIE_ENV))
        drift = os.environ.get(DRIFT_ENV)
        self.drift = tuple(float(v) for v in drift.split(",")) if drift else (0.0, 0.0, 0.0)

    def handle(self, request: dict) -> dict:
        op = request["op"]
        if op == "stats":
            return {
                "ops": list(self.ops),
                "renders": self.renders,
                "nav_renders": list(self.nav_renders),
                "child_pid": None if self.child is None else self.child.pid,
                "tmp_dir": None if self.tmp_dir is None else self.tmp_dir.name,
                "pid": os.getpid(),
                "pgid": os.getpgrp(),
                "sid": os.getsid(0),
                "cwd": os.getcwd(),
                "environ": dict(os.environ),
            }
        self.ops.append(op)
        self.counts[op] = self.counts.get(op, 0) + 1
        if self.hang == (op, self.counts[op]):
            while True:
                time.sleep(3600)
        if self.die == (op, self.counts[op]):
            os._exit(3)
        handler = getattr(self, f"op_{op}", None)
        if handler is None:
            raise ValueError(f"unknown op {op!r}")
        if op != "init" and not self.initialised:
            raise RuntimeError(f"op {op!r} before init")
        return handler(request)

    def shutdown(self) -> None:
        if os.environ.get(CHILD_ENV) == "untracked":
            return
        if self.child is not None and self.child.poll() is None:
            self.child.kill()
            self.child.wait()

    def _frame(self) -> dict:
        colour = bytes(
            (
                int(self.pose["x"] * 40) % 256,
                int(self.pose["z"] * 40) % 256,
                int(self.pose["rot_y"]) % 256,
            )
        )
        self.renders += 1
        return {"frame": colour * (self.width * self.height), "shape": [self.height, self.width, 3]}

    def op_init(self, request: dict) -> dict:
        with open(request["house_json"]) as handle:
            house = json.load(handle)
        self.width, self.height = request["width"], request["height"]
        self.pose = dict(SPAWN)
        self.initialised = True
        if os.environ.get(CHILD_ENV) in ("1", "untracked"):
            self.child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(3600)"])
        if os.environ.get(TMP_DIR_ENV) == "1":
            self.tmp_dir = tempfile.TemporaryDirectory()
        if os.environ.get(UNITY_LOGS_ENV) == "1":
            for rel in UNITY_LOGS:
                path = os.path.join(os.environ["HOME"], rel)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "w") as handle:
                    name = os.path.basename(rel)
                    handle.writelines(f"fake {name} line {i}\n" for i in range(40))
        return {
            "spawn_pose": dict(SPAWN),
            "ground_y": GROUND_Y,
            "n_objects": len(house["objects"]),
            "n_house_objects": len(house["objects"]),
            "ai2thor_version": "fake",
        }

    def op_nav(self, request: dict) -> dict:
        calls = kinematics.primitives(
            request["forward"],
            request["strafe"],
            request["turn"],
            request["step_m"],
            request["turn_deg"],
        )
        moves_ok = []
        for name, kwargs in calls:
            x, z, rot_y = kinematics.apply_primitive_2d(
                self.pose["x"], self.pose["z"], self.pose["rot_y"], name, kwargs
            )
            if name.startswith("Move"):
                moves_ok.append(inside(x, z))
                if not moves_ok[-1]:
                    continue  # all-or-nothing: the pose is untouched
            self.pose.update(x=x, z=z, rot_y=rot_y)
        self.nav_renders.append(bool(request["render"]))
        reply = {"pose": dict(self.pose), "moves_ok": moves_ok}
        if request["render"]:
            reply.update(self._frame())
        return reply

    def op_teleport(self, request: dict) -> dict:
        x, z = request["x"], request["z"]
        error = None
        if not inside(x, z):
            error = f"InvalidOperationException: ({x:.3f}, {z:.3f}) is outside the scene"
        elif abs(request["y"] - GROUND_Y) > GROUND_TOL_M:
            error = f"InvalidOperationException: y={request['y']:.3f} is not on the ground"
        if error is not None:
            # AI2-THOR appends the C# stack trace of the exception to its error message.
            error += ". trace:   at PhysicsRemoteFPSAgentController.TeleportFull [0x0017e]"
        else:
            dx, dz, drot = self.drift
            self.pose.update(
                x=x + dx,
                y=GROUND_Y,
                z=z + dz,
                rot_y=kinematics.wrap360(request["rot_y"] + drot),
                horizon=0.0,
            )
        return {"accepted": error is None, "thor_error": error, "pose": dict(self.pose)}

    def op_reachable(self, request: dict) -> dict:
        grid = request["grid"]
        n = int(max(FREE) / grid) + 1
        steps = [k * grid for k in range(-n, n + 1)]
        points = [
            [SPAWN["x"] + dx, GROUND_Y, SPAWN["z"] + dz]
            for dx in steps
            for dz in steps
            if inside(SPAWN["x"] + dx, SPAWN["z"] + dz, margin=CSPACE_MARGIN_M)
        ]
        return {"points": points}

    def op_frame(self, request: dict) -> dict:
        return {"pose": dict(self.pose), **self._frame()}


def main() -> None:
    delay = os.environ.get(START_DELAY_ENV)
    if delay:
        time.sleep(float(delay))
    fake = FakeThor()
    server.serve(fake.handle, fake.shutdown)


if __name__ == "__main__":
    main()
