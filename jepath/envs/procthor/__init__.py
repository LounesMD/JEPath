"""AI2-THOR / ProcTHOR navigation environment.

* :mod:`~jepath.envs.procthor.env`: :class:`ProcTHORNavEnv`, the client side;
* :mod:`~jepath.envs.procthor.server`: the engine server, a separate process that owns AI2-THOR
  and its Unity player;
* :mod:`~jepath.envs.procthor.kinematics`: one action as native AI2-THOR calls, and the units
  (shared by both sides);
* :mod:`~jepath.envs.procthor.scenario`: the per-house scenario files.

Importing this package imports nothing: the engine server may run in another Python interpreter
(the one AI2-THOR is installed in), which has none of this project's dependencies. The client
classes are loaded on first use.
"""

from __future__ import annotations

from typing import Any

__all__ = ["ProcTHORNavEnv", "ProcTHORServerError"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from jepath.envs.procthor import env

        return getattr(env, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
