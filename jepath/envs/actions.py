"""The discrete action table shared by every engine.

An action is a set of buttons held for one environment step. The table is a pure function of the
ordered button list, so the index of an action means the same thing in the datasets, in the
evaluation pairs (their recorded approach to the start pose) and in the action embeddings of the
trained models. This module depends on numpy only: no simulator is imported.

The 19 navigation actions, with F / B = move forward / backward, L / R = strafe left / right and
TL / TR = turn left / right::

     0 idle     5 R+TR    10 F         15 F+R+TR
     1 TL       6 L       11 F+TL      16 F+L
     2 TR       7 L+TL    12 F+TR      17 F+L+TL
     3 R        8 L+TR    13 F+R       18 F+L+TR
     4 R+TL     9 B       14 F+R+TL
"""

from __future__ import annotations

import itertools
from typing import Sequence

import numpy as np

#: Buttons of the navigation table, in the order of the columns of :data:`NAV_TABLE`.
NAV_BUTTONS: tuple[str, ...] = (
    "MOVE_FORWARD",
    "MOVE_BACKWARD",
    "MOVE_LEFT",
    "MOVE_RIGHT",
    "TURN_RIGHT",
    "TURN_LEFT",
)

#: Pairs of buttons that cancel each other and are never pressed together.
OPPOSITE_BUTTONS: tuple[tuple[str, str], ...] = (
    ("MOVE_RIGHT", "MOVE_LEFT"),
    ("TURN_RIGHT", "TURN_LEFT"),
    ("MOVE_FORWARD", "MOVE_BACKWARD"),
)


def build_action_table(buttons: Sequence[str]) -> np.ndarray:
    """Enumerate the legal button combinations of an ordered button list.

    Combinations are listed in binary counting order (the last button varies fastest), so the
    idle action (no button) comes first. A combination is dropped when it presses two opposite
    buttons, or ``MOVE_BACKWARD`` together with anything else.

    Args:
        buttons: button names, in the order the engine lists them.

    Returns:
        ``(num_actions, len(buttons))`` int64 array of 0 / 1; row ``a`` holds the buttons of
        action ``a``.
    """
    rows = []
    for combination in itertools.product((0, 1), repeat=len(buttons)):
        pressed = {name for name, on in zip(buttons, combination) if on}
        if any(first in pressed and second in pressed for first, second in OPPOSITE_BUTTONS):
            continue
        if "MOVE_BACKWARD" in pressed and len(pressed) > 1:
            continue
        rows.append(combination)
    return np.array(rows, dtype=np.int64).reshape(len(rows), len(buttons))


#: The navigation action table, ``(19, 6)`` int64 of 0 / 1 (read-only).
NAV_TABLE: np.ndarray = build_action_table(NAV_BUTTONS)
NAV_TABLE.setflags(write=False)

#: Number of navigation actions.
NUM_NAV_ACTIONS: int = int(NAV_TABLE.shape[0])


def action_name(
    action: int, table: np.ndarray = NAV_TABLE, buttons: Sequence[str] = NAV_BUTTONS
) -> str:
    """Readable name of an action: its buttons joined by ``+``, or ``IDLE``."""
    pressed = [name for name, on in zip(buttons, table[action]) if on]
    return "+".join(pressed) if pressed else "IDLE"
