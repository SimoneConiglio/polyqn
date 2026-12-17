"""Problem providers for the benchmarks.

A provider yields :class:`Problem` instances: a smooth objective with gradient and
linear constraints ``A_ub x <= b_ub``, ``A_eq x = b_eq``, ``lb <= x <= ub``.

- ``hs``: linearly constrained Hock–Schittkowski problems written by hand
  (gradients by complex step, exact to machine precision).
- ``cutest``: the linearly constrained problems of the CUTEst collection
  (classification ``*-C[QSO][LN]*``), through the pure-Python S2MPJ translation
  (https://github.com/GrattonToint/S2MPJ; give its path with ``--s2mpj``).
- ``panels``: the panel-sizing family with sparse constraints (``n = 4 N^2``).
"""

from __future__ import annotations

import glob
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import scipy.sparse as sp


@dataclass
class Problem:
    name: str
    n: int
    fg: Callable
    x0: np.ndarray
    lb: np.ndarray
    ub: np.ndarray
    A_ub: object = None
    b_ub: np.ndarray | None = None
    A_eq: object = None
    b_eq: np.ndarray | None = None
    fstar: float | None = None
    info: dict = field(default_factory=dict)

    @property
    def m(self) -> int:
        return (0 if self.A_ub is None else self.A_ub.shape[0]) + (0 if self.A_eq is None else self.A_eq.shape[0])

    def violation(self, x: np.ndarray, relative: bool = True) -> float:
        """Maximum constraint violation.

        With ``relative=True`` each row residual is divided by ``max(1, |b_i|, sum_j |a_ij x_j|)``
        (bounds by ``max(1, |bound|)``), which makes the measure invariant to the scaling of the rows.
        """
        x = np.asarray(x, dtype=float)

        def rows(A, b, r):
            if not relative:
                return r
            scale = np.maximum(np.maximum(1.0, np.abs(b)), abs(A) @ np.abs(x))
            return r / scale

        v = 0.0
        lo, hi = self.lb - x, x - self.ub
        if relative:
            lo = lo / np.maximum(1.0, np.abs(np.where(np.isfinite(self.lb), self.lb, 0.0)))
            hi = hi / np.maximum(1.0, np.abs(np.where(np.isfinite(self.ub), self.ub, 0.0)))
        v = max(np.max(lo, initial=0.0), np.max(hi, initial=0.0))
        if self.A_ub is not None:
            v = max(v, np.max(rows(self.A_ub, self.b_ub, self.A_ub @ x - self.b_ub), initial=0.0))
        if self.A_eq is not None:
            v = max(v, np.max(rows(self.A_eq, self.b_eq, np.abs(self.A_eq @ x - self.b_eq)), initial=0.0))
        return float(v)


def _complex_step(f):
    def fg(x):
        x = np.asarray(x, dtype=float)
        h = 1e-30
        g = np.array([f(x + 1j * h * e).imag / h for e in np.eye(len(x))])
        return float(f(x).real), g

    return fg


def _hs(name, f, x0, lb=None, ub=None, A_ub=None, b_ub=None, A_eq=None, b_eq=None, fstar=None):
    n = len(x0)
    return Problem(
        name, n, _complex_step(f), np.array(x0, float),
        np.full(n, -np.inf) if lb is None else np.array(lb, float),
        np.full(n, np.inf) if ub is None else np.array(ub, float),
        None if A_ub is None else np.array(A_ub, float), None if b_ub is None else np.array(b_ub, float),
        None if A_eq is None else np.array(A_eq, float), None if b_eq is None else np.array(b_eq, float),
        fstar,
    )


def hs_problems():
    s3 = np.sqrt(3.0)
    yield _hs("HS21", lambda x: 0.01 * x[0] ** 2 + x[1] ** 2 - 100, [-1, -1], [2, -50], [50, 50],
              [[-10, 1]], [-10], fstar=-99.96)
    yield _hs("HS24", lambda x: ((x[0] - 3) ** 2 - 9) * x[1] ** 3 / (27 * s3), [1, 0.5], [0, 0], None,
              [[-1 / s3, 1], [-1, -s3], [1, s3]], [0, 0, 6], fstar=-1.0)
    yield _hs("HS35", lambda x: 9 - 8 * x[0] - 6 * x[1] - 4 * x[2] + 2 * x[0] ** 2 + 2 * x[1] ** 2 + x[2] ** 2
              + 2 * x[0] * x[1] + 2 * x[0] * x[2], [0.5] * 3, [0] * 3, None, [[1, 1, 2]], [3], fstar=1 / 9)
    yield _hs("HS36", lambda x: -x[0] * x[1] * x[2], [10] * 3, [0] * 3, [20, 11, 42], [[1, 2, 2]], [72],
              fstar=-3300.0)
    yield _hs("HS37", lambda x: -x[0] * x[1] * x[2], [10] * 3, [0] * 3, [42] * 3, [[1, 2, 2], [-1, -2, -2]], [72, 0],
              fstar=-3456.0)
    yield _hs("HS44", lambda x: x[0] - x[1] - x[2] - x[0] * x[2] + x[0] * x[3] + x[1] * x[2] - x[1] * x[3],
              [0] * 4, [0] * 4, None,
              [[1, 2, 0, 0], [4, 1, 0, 0], [3, 4, 0, 0], [0, 0, 2, 1], [0, 0, 1, 2], [0, 0, 1, 1]],
              [8, 12, 12, 8, 8, 5], fstar=-15.0)
    yield _hs("HS76", lambda x: x[0] ** 2 + 0.5 * x[1] ** 2 + x[2] ** 2 + 0.5 * x[3] ** 2 - x[0] * x[2]
              + x[2] * x[3] - x[0] - 3 * x[1] + x[2] - x[3], [0.5] * 4, [0] * 4, None,
              [[1, 2, 1, 1], [3, 1, 2, -1], [0, -1, -4, 0]], [5, 4, -1.5], fstar=-4.681818181818)
    yield _hs("HS28", lambda x: (x[0] + x[1]) ** 2 + (x[1] + x[2]) ** 2, [-4, 1, 1],
              A_eq=[[1, 2, 3]], b_eq=[1], fstar=0.0)
    yield _hs("HS48", lambda x: (x[0] - 1) ** 2 + (x[1] - x[2]) ** 2 + (x[3] - x[4]) ** 2, [3, 5, -3, 2, -2],
              A_eq=[[1, 1, 1, 1, 1], [0, 0, 1, -2, -2]], b_eq=[5, -3], fstar=0.0)
    yield _hs("HS49", lambda x: (x[0] - x[1]) ** 2 + (x[2] - 1) ** 2 + (x[3] - 1) ** 4 + (x[4] - 1) ** 6,
              [10, 7, 2, -3, 0.8], A_eq=[[1, 1, 1, 4, 0], [0, 0, 1, 0, 5]], b_eq=[7, 6], fstar=0.0)
    yield _hs("HS50", lambda x: (x[0] - x[1]) ** 2 + (x[1] - x[2]) ** 2 + (x[2] - x[3]) ** 4 + (x[3] - x[4]) ** 2,
              [35, -31, 11, 5, -5], A_eq=[[1, 2, 3, 0, 0], [0, 1, 2, 3, 0], [0, 0, 1, 2, 3]], b_eq=[6, 6, 6],
              fstar=0.0)
    yield _hs("HS51", lambda x: (x[0] - x[1]) ** 2 + (x[1] + x[2] - 2) ** 2 + (x[3] - 1) ** 2 + (x[4] - 1) ** 2,
              [2.5, 0.5, 2, -1, 0.5], A_eq=[[1, 3, 0, 0, 0], [0, 0, 1, 1, -2], [0, 1, 0, 0, -1]], b_eq=[4, 0, 0],
              fstar=0.0)
    f52 = lambda x: (4 * x[0] - x[1]) ** 2 + (x[1] + x[2] - 2) ** 2 + (x[3] - 1) ** 2 + (x[4] - 1) ** 2
    A52 = [[1, 3, 0, 0, 0], [0, 0, 1, 1, -2], [0, 1, 0, 0, -1]]
    yield _hs("HS52", f52, [2] * 5, A_eq=A52, b_eq=[0, 0, 0], fstar=1859 / 349)
    f53 = lambda x: (x[0] - x[1]) ** 2 + (x[1] + x[2] - 2) ** 2 + (x[3] - 1) ** 2 + (x[4] - 1) ** 2
    yield _hs("HS53", f53, [2] * 5, [-10] * 5, [10] * 5, A_eq=A52, b_eq=[0, 0, 0], fstar=176 / 43)


def panel_problems(sizes=(5, 10, 20)):
    sys.path.insert(0, os.path.dirname(__file__))
    from panels import panel_problem

    for N in sizes:
        A, b, fg, x0 = panel_problem(N)
        n = len(x0)
        yield Problem(f"PANEL{N}", n, fg, x0, np.full(n, -np.inf), np.full(n, np.inf), A, b)


_CLASSIF = re.compile(r'classification = "([^"]+)"')


def cutest_candidates(s2mpj_path: str, max_n: int = 1000):
    """List the linearly constrained S2MPJ problems from their header (no code is run)."""
    out = []
    for fn in sorted(glob.glob(os.path.join(s2mpj_path, "python_problems", "*.py"))):
        with open(fn) as fh:
            m = _CLASSIF.search(fh.read(4000))
        if not m:
            continue
        parts = m.group(1).split("-")
        if len(parts) < 5 or len(parts[1]) < 3:
            continue
        objective, constraints = parts[1][1], parts[1][2]
        if objective not in "QSO" or constraints not in "LN":
            continue
        n_str = parts[3]
        if n_str != "V" and int(n_str) > max_n:
            continue
        out.append((os.path.basename(fn)[:-3], m.group(1)))
    return out


def cutest_problem(s2mpj_path: str, name: str, max_n: int = 1000) -> Problem | None:
    """Load one S2MPJ problem and convert its (linear) constraints to matrix form."""
    for p in (s2mpj_path, os.path.join(s2mpj_path, "python_problems")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import importlib

    P = getattr(importlib.import_module(name), name)()
    n = int(P.n)
    if n > max_n:
        return None
    x0 = np.asarray(P.x0, float).ravel()
    lb = np.asarray(getattr(P, "xlower", np.full(n, -np.inf)), float).ravel()
    ub = np.asarray(getattr(P, "xupper", np.full(n, np.inf)), float).ravel()
    lb[lb <= -1e20] = -np.inf
    ub[ub >= 1e20] = np.inf
    A_ub = b_ub = A_eq = b_eq = None
    m = int(getattr(P, "m", 0) or 0)
    if m:
        c0, J = P.cJx(x0.reshape(-1, 1))
        J = sp.csr_matrix(J)
        off = np.asarray(c0, float).ravel() - J @ x0
        cl = np.asarray(P.clower, float).ravel()
        cu = np.asarray(P.cupper, float).ravel()
        cl[cl <= -1e20] = -np.inf
        cu[cu >= 1e20] = np.inf
        eq = cl == cu
        up = ~eq & np.isfinite(cu)
        lo = ~eq & np.isfinite(cl)
        A_ub = sp.vstack([J[up], -J[lo]]).tocsr()
        b_ub = np.concatenate([cu[up] - off[up], -(cl[lo] - off[lo])])
        if eq.any():
            A_eq, b_eq = J[eq], cu[eq] - off[eq]
        if A_ub.shape[0] == 0:
            A_ub = b_ub = None

    def fg(x):
        f, g = P.fgx(np.asarray(x, float).reshape(-1, 1))
        return float(np.asarray(f).ravel()[0]), np.asarray(g, float).ravel()

    return Problem(name, n, fg, x0, lb, ub, A_ub, b_ub, A_eq, b_eq,
                   fstar=None, info={"m": m, "classification": getattr(P, "pbclass", "")})
