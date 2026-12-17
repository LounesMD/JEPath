"""DeepMind Lab mazes: the environment adapter and the scenario files it is built from.

Importing this package does not import DeepMind Lab: ``deepmind_lab`` is loaded when a
:class:`DMLabNavEnv` is built, so the scenario and geometry helpers work without the engine.
"""

from jepath.envs.dmlab.env import DMLabNavEnv
from jepath.envs.dmlab.scenario import DMLabScenario, load_scenario

__all__ = ["DMLabNavEnv", "DMLabScenario", "load_scenario"]
