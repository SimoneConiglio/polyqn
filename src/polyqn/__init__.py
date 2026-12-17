"""polyqn: feasible limited-memory quasi-Newton optimisation under linear constraints.

The main entry point is :func:`polyqn.minimize`. A GEMSEO optimisation library named
``PolyQN`` is registered automatically when GEMSEO is installed.
"""

from polyqn._dual import DualResult, solve_dual
from polyqn._lbfgs import CompactLBFGS
from polyqn._solver import STATUS_MESSAGES, LinearConstraints, minimize, project
from polyqn.lift import simplex_map, simplex_map_jacobian, vertex_lift

__all__ = [
    "STATUS_MESSAGES",
    "CompactLBFGS",
    "DualResult",
    "LinearConstraints",
    "minimize",
    "project",
    "simplex_map",
    "simplex_map_jacobian",
    "solve_dual",
    "vertex_lift",
]

__version__ = "0.1.0"
