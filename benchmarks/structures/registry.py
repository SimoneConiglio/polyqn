"""The instances. The split is by configuration (geometry, supports, loads), never by size or result:
solvers may be tuned on the "tuning" configurations only, at any size."""

from __future__ import annotations

from .beam import Cantilever
from .plate import Plate
from .problem import HiddenLinear
from .truss import Truss
from .wingbox import WingBox

SPLIT = {"tuning": {"A": "short", "B": "cantilever", "C": "simple", "D": "cantilever"},
         "validation": {"A": "vanderplaats", "B": "bridge", "C": "clamped", "D": "propped"},
         # Added when HomeoQN had been corrected after runs on the validation split: configurations that no compared solver had
         # seen, fixed and committed before the first run on them. One campaign (holdout.py); not for tuning or choosing.
         "holdout1": {"B": "wall", "C": "mixed", "D": "midspan"},
         "holdout2": {"B": "propped", "C": "strip", "D": "engine"}}
SIZES = {"A": {"S": 50, "M": 500, "L": 5000}, "B": {"S": 3, "M": 8, "L": 25}, "C": {"S": 10, "M": 32, "L": 100},
         "D": {"S": (4, 4), "M": (16, 10), "L": (52, 32)}}
SLOPE = 0.1

FAMILIES = {
    "A1": lambda s, c: Cantilever(SIZES["A"][s], c),
    "A2": lambda s, c: Cantilever(SIZES["A"][s], c, deflection=True),
    "B1": lambda s, c: Truss(SIZES["B"][s], config=c, kind="B1"),
    "B1v": lambda s, c: Truss(SIZES["B"][s], config=c, kind="B1v"),
    "B2": lambda s, c: Truss(SIZES["B"][s], config=c, kind="B2"),
    "B2sym": lambda s, c: Truss(SIZES["B"][s], config=c, kind="B2", sym=True),
    "B3": lambda s, c: Truss(SIZES["B"][s], config=c, kind="B3"),
    "B3sym": lambda s, c: Truss(SIZES["B"][s], config=c, kind="B3", sym=True),
    "C": lambda s, c: Plate(SIZES["C"][s], c),
    "Cs": lambda s, c: Plate(SIZES["C"][s], c, slope=SLOPE),
    "D": lambda s, c: WingBox(*SIZES["D"][s], c),
    "Dr": lambda s, c: WingBox(*SIZES["D"][s], c, rules=True),
}


def load(family, size="S", split="tuning", hidden=False):
    """``load("B2", "M", "validation")``; ``hidden=True`` gives the linear rows as nonlinear ones."""
    p = FAMILIES[family](size, SPLIT[split][family[0]])
    p.meta.update(size=size, split=split)
    if not hidden:
        return p
    if not p.meta["linear_rows"]:
        raise ValueError(f"{p.name} has no linear row to hide")
    return HiddenLinear(p)
