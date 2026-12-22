"""Data replayed by the video's scenes (real runs).  python docs/video/data.py  ->  docs/video/data.npz"""

import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "benchmarks"))
sys.path.insert(0, os.path.join(HERE, "..", "figures"))
import polyqn  # noqa: E402
from panels import panel_problem  # noqa: E402

out = {}
# panel run, n = 40 000
A, b, fg, x0 = panel_problem(100)
fs, viols = [], []


def rec(x):
    f, g = fg(x)
    fs.append(f)
    viols.append(float(np.max(A @ x - b)))
    return f, g


t = time.perf_counter()
r = polyqn.minimize(rec, x0, jac=True, A_ub=A, b_ub=b)
out.update(panel_f=np.array(fs), panel_viol=np.array(viols), panel_time=time.perf_counter() - t,
           panel_T=r.x.reshape(-1, 4).sum(axis=1).reshape(100, 100), panel_m=A.shape[0], panel_n=len(x0))
print("panel", len(fs), max(viols), out["panel_time"])

# pentagon: Rosenbrock over five rules
Ap = np.array([[1.0, 1.0], [-1.0, 2.0], [2.0, -1.0], [-1.0, -1.0], [0.0, -1.0]])
bp = np.array([1.5, 1.6, 1.8, 1.0, 0.8])
f = lambda x: (1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2
g = lambda x: np.array([-2 * (1 - x[0]) - 400 * x[0] * (x[1] - x[0] ** 2), 200 * (x[1] - x[0] ** 2)])
x0p = np.array([-0.6, -0.4])
xs = []
polyqn.minimize(lambda x: (xs.append(np.array(x)), f(x))[1], x0p, g, A_ub=Ap, b_ub=bp, tol=1e-12)
out["pent_polyqn"] = np.array(xs)
from scipy.optimize import minimize as spm  # noqa: E402

xs = []
spm(lambda x: (xs.append(np.array(x)), f(x))[1], x0p, jac=g, method="SLSQP",
    constraints=[{"type": "ineq", "fun": lambda x: bp - Ap @ x, "jac": lambda x: -Ap}])
out["pent_slsqp"] = np.array(xs)
import nlopt  # noqa: E402

xs = []


def obj(x, grad):
    xs.append(x.copy())
    if grad.size:
        grad[:] = g(x)
    return f(x)


def cons(res, x, grad):
    res[:] = Ap @ x - bp
    if grad.size:
        grad[:] = Ap


o = nlopt.opt(nlopt.LD_MMA, 2)
o.set_min_objective(obj)
o.add_inequality_mconstraint(cons, [1e-10] * 5)
o.set_lower_bounds([-3.0, -3.0])
o.set_upper_bounds([3.0, 3.0])
o.set_maxeval(200)
o.set_xtol_rel(1e-10)
o.optimize(x0p.copy())
out["pent_mma"] = np.array(xs)
# fixed-step gradient descent, ignoring the rules
x = x0p.copy()
gd = [x.copy()]
for k in range(20000):
    x = x - 0.0015 * g(x)
    if k % 25 == 0 or np.any(Ap @ x > bp):
        gd.append(x.copy())
    if np.any(Ap @ x > bp + 0.02):
        break
out["pent_gd"] = np.array(gd)
out["pent_A"], out["pent_b"] = Ap, bp
np.savez(os.path.join(HERE, "data.npz"), **out)
print({k: (v.shape if hasattr(v, "shape") else v) for k, v in out.items()})
