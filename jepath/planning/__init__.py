"""Closed-loop planning evaluation.

* :mod:`jepath.planning.cem`: the discrete cross-entropy planner;
* :mod:`jepath.planning.costs`: the planning costs (image, position, pose embedding);
* :mod:`jepath.planning.evaluate`: the episode runner shared by planners and policies;
* :mod:`jepath.planning.options`: black frames and pose noise;
* :mod:`jepath.planning.results`: pairs files and run directories.

``eval_planning.py`` at the repository root is the command line around them.
"""
