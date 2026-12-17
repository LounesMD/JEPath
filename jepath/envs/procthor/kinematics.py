"""Kinematics of the ProcTHOR environment: one action as native AI2-THOR calls, and the units.

Pure standard-library Python, imported by both sides of the wire: the client
(:mod:`jepath.envs.procthor.env`) turns a row of the action table into a composite
``(forward, strafe, turn)``; the engine server (:mod:`jepath.envs.procthor.server`) turns that
composite into AI2-THOR primitives. It must stay importable by the interpreter that runs AI2-THOR,
so it imports neither numpy nor ai2thor.

One action is one composite of native AI2-THOR primitives, in this order, and the frame is the
one rendered by the last call::

    turn half    RotateLeft | RotateRight   degrees = turn_deg / 2   only with a turn AND a move
    move         MoveAhead | MoveBack        moveMagnitude = step_m   if forward / backward
    strafe       MoveRight | MoveLeft        moveMagnitude = step_m   if strafe
    turn rest    RotateLeft | RotateRight   degrees = turn_deg / 2 after a move, else turn_deg
    idle         one ``Pass``

Every primitive is all-or-nothing: a move is one capsule sweep over the whole displacement and
then a teleport, or nothing at all (no sliding, no velocity). A blocked primitive moves nothing
and the others still run, so forward + turn into a wall is a pure turn. With the benchmark's
0.5 m and 30 degrees, a forward + strafe diagonal is 0.71 m, and a forward + turn action turns
15 degrees, moves along the new heading, and turns 15 degrees more.

AI2-THOR conventions (Unity): the ground plane is x / z, y is up, and ``rotation.y`` grows
clockwise from +z seen from above::

    RotateLeft   rot_y -= degrees          (counter-clockwise: the heading grows)
    RotateRight  rot_y += degrees
    MoveAhead    (x, z) += m * (sin rot_y,  cos rot_y)
    MoveBack     the negative
    MoveRight    (x, z) += m * (cos rot_y, -sin rot_y)     (heading - 90 degrees)
    MoveLeft     the negative

World units are ``units_per_meter`` (80) per metre, which makes AI2-THOR's 0.20 m body radius the
16-unit body radius of the other engines::

    x = upm * thor_x      y = upm * thor_z      z = upm * thor_y
    yaw = (90 - rot_y) mod 360                  (degrees, counter-clockwise from +x)
    inverse: thor_x = x / upm, thor_z = y / upm, rot_y = (90 - yaw) mod 360
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

#: Buttons of the navigation action table, in column order (``jepath.envs.actions.NAV_BUTTONS``;
#: repeated here because the engine server cannot import numpy-based modules).
NAV_BUTTON_NAMES: Tuple[str, ...] = (
    "MOVE_FORWARD",
    "MOVE_BACKWARD",
    "MOVE_LEFT",
    "MOVE_RIGHT",
    "TURN_RIGHT",
    "TURN_LEFT",
)

#: One AI2-THOR call: ``(action name, keyword arguments)``.
Primitive = Tuple[str, Dict[str, float]]


def wrap360(deg: float) -> float:
    """``deg`` mapped into ``[0, 360)``.

    Python's ``%`` returns exactly 360.0 for a tiny negative input (``-1e-20 % 360.0``), which
    would break the half-open interval, so that case is folded back to 0.0.
    """
    wrapped = deg % 360.0
    return 0.0 if wrapped >= 360.0 else wrapped


def wrap180(deg: float) -> float:
    """``deg`` mapped into ``[-180, 180)``: the signed difference of two angles."""
    return (deg + 180.0) % 360.0 - 180.0


def primitives(
    forward: int, strafe: int, turn: int, step_m: float, turn_deg: float
) -> List[Primitive]:
    """The AI2-THOR calls of one composite, in call order.

    Args:
        forward: +1 ``MoveAhead``, -1 ``MoveBack``, 0 none.
        strafe: +1 ``MoveRight``, -1 ``MoveLeft``, 0 none.
        turn: +1 ``RotateLeft`` (counter-clockwise), -1 ``RotateRight``, 0 none.
        step_m: length of a move, in metres.
        turn_deg: angle of a turn, in degrees. A turn combined with a move is split around the
            moves (``turn_deg / 2`` before, ``turn_deg / 2`` after).

    Returns:
        ``[(action name, kwargs), ...]``; ``[("Pass", {})]`` for the idle composite.
    """
    for name, value in (("forward", forward), ("strafe", strafe), ("turn", turn)):
        if value not in (-1, 0, 1):
            raise ValueError(f"{name}={value!r} must be -1, 0 or 1")
    moves = forward != 0 or strafe != 0
    if not (moves or turn):
        return [("Pass", {})]
    rotate = "RotateLeft" if turn > 0 else "RotateRight"
    calls: List[Primitive] = []
    if turn and moves:
        calls.append((rotate, {"degrees": turn_deg / 2}))
    if forward:
        calls.append(("MoveAhead" if forward > 0 else "MoveBack", {"moveMagnitude": step_m}))
    if strafe:
        calls.append(("MoveRight" if strafe > 0 else "MoveLeft", {"moveMagnitude": step_m}))
    if turn:
        calls.append((rotate, {"degrees": turn_deg / 2 if moves else turn_deg}))
    return calls


def thor_to_world(
    x: float, y: float, z: float, rot_y: float, upm: float
) -> Tuple[float, float, float, float]:
    """AI2-THOR ``(x, y, z, rot_y)`` -> world ``(x, y, z, yaw)``; ``yaw`` in ``[0, 360)``."""
    return upm * x, upm * z, upm * y, wrap360(90.0 - rot_y)


def world_to_thor(x: float, y: float, yaw: float, upm: float) -> Tuple[float, float, float]:
    """World ``(x, y, yaw)`` -> AI2-THOR ``(x, z, rot_y)``; ``rot_y`` in ``[0, 360)``.

    The height is not part of a planar pose.
    """
    return x / upm, y / upm, wrap360(90.0 - yaw)


def row_to_composite(row: Sequence[float], buttons: Sequence[str]) -> Tuple[int, int, int]:
    """``(forward, strafe, turn)`` of one row of the action table.

    ``buttons`` names the columns of ``row``. ``forward`` = FORWARD - BACKWARD, ``strafe`` =
    RIGHT - LEFT, ``turn`` = TURN_LEFT - TURN_RIGHT.

    Raises:
        ValueError: for a row of the wrong length, a non-binary entry, or a button that is not
            one of the six navigation buttons.
    """
    if len(row) != len(buttons):
        raise ValueError(f"row has {len(row)} entries for {len(buttons)} buttons")
    unknown = [b for b in buttons if b not in NAV_BUTTON_NAMES]
    if unknown:
        raise ValueError(f"{unknown} are not navigation buttons {NAV_BUTTON_NAMES}")
    for value in row:
        if value not in (0, 1):
            raise ValueError(f"row {tuple(row)} has a non-binary entry")
    pressed = {name for name, value in zip(buttons, row) if value}
    forward = int("MOVE_FORWARD" in pressed) - int("MOVE_BACKWARD" in pressed)
    strafe = int("MOVE_RIGHT" in pressed) - int("MOVE_LEFT" in pressed)
    turn = int("TURN_LEFT" in pressed) - int("TURN_RIGHT" in pressed)
    return forward, strafe, turn


def apply_primitive_2d(
    x: float, z: float, rot_y: float, name: str, kwargs: Dict[str, float]
) -> Tuple[float, float, float]:
    """AI2-THOR's conventions in pure Python: the pose after ONE primitive in open space.

    There is no collision test: a caller that models walls refuses the result itself. This is the
    reference model of the tests and of their stand-in engine. It is written from the engine's
    conventions (module docstring), not from the world-unit side, so that a sign error shared by
    the client and by this model cannot hide in it.

    Args:
        x, z: AI2-THOR ground-plane position, in metres.
        rot_y: AI2-THOR ``rotation.y``, in degrees.
        name: primitive name, as returned by :func:`primitives`.
        kwargs: its keyword arguments.

    Returns:
        ``(x, z, rot_y)`` after the primitive.
    """
    if name == "Pass":
        return x, z, rot_y
    if name in ("RotateLeft", "RotateRight"):
        degrees = kwargs["degrees"]
        turned = rot_y - degrees if name == "RotateLeft" else rot_y + degrees
        return x, z, wrap360(turned)
    if name in ("MoveAhead", "MoveBack", "MoveRight", "MoveLeft"):
        metres = kwargs["moveMagnitude"]
        heading = math.radians(rot_y)
        if name in ("MoveAhead", "MoveBack"):
            dx, dz = math.sin(heading), math.cos(heading)
        else:
            dx, dz = math.cos(heading), -math.sin(heading)
        if name in ("MoveBack", "MoveLeft"):
            dx, dz = -dx, -dz
        return x + metres * dx, z + metres * dz, rot_y
    raise ValueError(f"unknown AI2-THOR primitive {name!r}")
