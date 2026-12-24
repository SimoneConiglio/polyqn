"""HomeoQN on the structural problems, matrix-free, in two versions. ``research/`` is never modified.

- "HomeoQN": ``research/homeo_nl.py`` as published;
- "HomeoQN-step": the same file with ``homeo_max_step.patch`` applied to a temporary copy, and max_step = 0.2 times the
  range of each variable, for each iteration. 0.2 was fixed beforehand on another problem (the L-bracket), it is not
  tuned here. A variable without an upper bound takes that given to MMA-KS, ten times the uniform start; it serves
  only to compute the step.

Both get the problem as it is: no scaling of x or f. Tolerances tol = 1e-7 (those of ``../lbracket/run.py``)
and ctol = 1e-6 (the tight level); no ``stall`` stop. The number of evaluations is not limited, only the time.
When the time is over the current iterate is returned, as for MMA-KS and ALGENCAN: the last point where the
solver asked for a product with the Jacobian, which it does at accepted points only."""

from __future__ import annotations

import importlib.util
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STEP, TOL, CTOL = 0.2, 1e-7, 1e-6


def module(patched):
    for q in (ROOT / "src", ROOT / "research"):
        if str(q) not in sys.path:
            sys.path.insert(0, str(q))
    src = ROOT / "research" / "homeo_nl.py"
    if not patched:
        spec = importlib.util.spec_from_file_location("homeo_nl_published", src)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "research").mkdir()
        dst = Path(d) / "research" / "homeo_nl.py"
        shutil.copy(src, dst)
        subprocess.run(["git", "apply", str(Path(__file__).with_name("homeo_max_step.patch"))], cwd=d, check=True)
        spec = importlib.util.spec_from_file_location("homeo_nl_max_step", dst)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sys.path[:] = [q for q in sys.path if not q.startswith(d)]
    return mod


class Adapter:
    """The attributes HomeoQN reads; the solver copies it and changes x0 for its second attempts."""

    def __init__(self, p, x0):
        self.p, self.x0, self.last, self.steps = p, np.array(x0, float), [np.array(x0, float)], [0]
        self.n, self.lb, self.ub, self.is_eq = p.n, p.lb, p.ub, p.is_eq
        self.A_ub, self.b_ub, self.A_eq, self.b_eq = p.A_ub, p.b_ub, p.A_eq, p.b_eq
        self.fg, self.c, self.violation = p.fg, p.c, p.violation

    def _seen(self, x):
        if not np.array_equal(x, self.last[0]):
            self.last[0] = np.array(x, float)
            self.steps[0] += 1

    def jvp(self, x, v):
        self._seen(x)
        return self.p.jvp(x, v)

    def vjp(self, x, w):
        self._seen(x)
        return self.p.vjp(x, w)


def solver_commit():
    """Last commit that changed research/ or src/, "+" if they hold uncommitted changes."""
    git = ["git", "-C", str(ROOT)]
    h = subprocess.run(git + ["log", "-1", "--no-merges", "--format=%h", "--", "research", "src"], capture_output=True, text=True).stdout.strip()
    return h + ("+" if subprocess.run(git + ["status", "--porcelain", "--", "research", "src"], capture_output=True, text=True).stdout.strip() else "")


def count_split():
    """Counts the QPs whose sparse rows are kept sparse (7c4aff7); only observes. [QPs seen by the test, kept sparse]"""
    from polyqn import _dual

    if not Path(_dual.__file__).is_relative_to(ROOT / "src"):
        raise RuntimeError(f"polyqn loaded from {_dual.__file__}, not from this repository")
    n, inner = [0, 0], getattr(_dual._split_rows, "inner", _dual._split_rows)

    def seen(*a, **k):
        out = inner(*a, **k)
        n[0] += 1
        n[1] += out is not None
        return out

    seen.inner = inner
    _dual._split_rows = seen
    return n


class _TimeUp(BaseException):
    pass


def max_step(p):
    ub = np.where(np.isfinite(p.ub), p.ub, 10.0 * p.starts["uniform"])
    return STEP * (ub - p.lb)


def solve(p, x0, seconds, step=False, **options):
    a, mod = Adapter(p, x0), module(step)
    kw = dict(dict(tol=TOL, ctol=CTOL, max_eval=10**9), **options)
    if step:
        kw.setdefault("max_step", max_step(p))

    def up(*_):
        raise _TimeUp

    split = count_split()
    old = signal.signal(signal.SIGALRM, up)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        r = mod.homeo_nl(a, a, **kw)
        x, msg = r["x"], r["msg"]
    except _TimeUp:
        x, msg = a.last[0], "time limit"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old)
    p.info = dict(iterations=[a.steps[0]], solver_commit=solver_commit(), qp=split[0], qp_split=split[1])
    return x, msg


def homeoqn(p, x0, seconds=240.0, **options):
    return solve(p, x0, seconds, **options)


def homeoqn_step(p, x0, seconds=240.0, **options):
    return solve(p, x0, seconds, step=True, **options)
