import numpy as np
import pytest
import scipy.sparse as sp
from scipy.optimize import Bounds

import polyqn
from polyqn import LinearConstraints, minimize, project


def hs21(x):
    return 0.01 * x[0] ** 2 + x[1] ** 2 - 100.0, np.array([0.02 * x[0], 2.0 * x[1]])


def test_hs21():
    r = minimize(hs21, [-1.0, -1.0], jac=True, A_ub=[[-10.0, 1.0]], b_ub=[-10.0], bounds=[(2, 50), (-50, 50)])
    assert r.success
    assert r.fun == pytest.approx(-99.96, abs=1e-6)
    assert r.maxcv <= 1e-10


def test_hs35():
    def f(x):
        x1, x2, x3 = x
        val = 9 - 8 * x1 - 6 * x2 - 4 * x3 + 2 * x1**2 + 2 * x2**2 + x3**2 + 2 * x1 * x2 + 2 * x1 * x3
        grad = np.array([-8 + 4 * x1 + 2 * x2 + 2 * x3, -6 + 4 * x2 + 2 * x1, -4 + 2 * x3 + 2 * x1])
        return val, grad

    r = minimize(f, [0.5, 0.5, 0.5], jac=True, A_ub=[[1.0, 1.0, 2.0]], b_ub=[3.0], bounds=[(0, None)] * 3)
    assert r.fun == pytest.approx(1.0 / 9.0, abs=1e-7)
    np.testing.assert_allclose(r.x, [4 / 3, 7 / 9, 4 / 9], atol=1e-4)


def test_equality_constraints_hs48():
    # min (x1-1)^2 + (x2-x3)^2 + (x4-x5)^2, x1+x2+x3+x4+x5 = 5, x3 - 2(x4+x5) = -3 ; optimum x = 1, f = 0
    def f(x):
        v = (x[0] - 1) ** 2 + (x[1] - x[2]) ** 2 + (x[3] - x[4]) ** 2
        g = np.array([2 * (x[0] - 1), 2 * (x[1] - x[2]), -2 * (x[1] - x[2]), 2 * (x[3] - x[4]), -2 * (x[3] - x[4])])
        return v, g

    Ae = np.array([[1, 1, 1, 1, 1], [0, 0, 1, -2, -2]], dtype=float)
    be = np.array([5.0, -3.0])
    r = minimize(f, [3.0, 5.0, -3.0, 2.0, -2.0], jac=True, A_eq=Ae, b_eq=be)
    assert r.fun == pytest.approx(0.0, abs=1e-8)
    np.testing.assert_allclose(Ae @ r.x, be, atol=1e-9)


def test_iterates_are_feasible(rng):
    n, m = 10, 30
    A = rng.normal(size=(m, n))
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    b = rng.random(m) + 0.1
    target = 5 * rng.normal(size=n)
    seen = []

    def f(x):
        seen.append(np.max(A @ x - b))
        return 0.5 * np.sum((x - target) ** 2) + np.sum(np.cos(x)), x - target - np.sin(x)

    r = minimize(f, np.zeros(n), jac=True, A_ub=A, b_ub=b)
    assert r.success
    assert max(seen) <= 1e-9
    # KKT: grad + A^T mu = 0 with mu >= 0
    mu = r.multipliers["ub"]
    assert np.all(mu >= 0)
    assert np.linalg.norm(r.jac + A.T @ mu, np.inf) <= 1e-4


def test_infeasible_start_is_projected():
    r = minimize(hs21, [100.0, 100.0], jac=True, A_ub=[[-10.0, 1.0]], b_ub=[-10.0], bounds=[(2, 50), (-50, 50)])
    assert r.fun == pytest.approx(-99.96, abs=1e-6)


def test_empty_feasible_set():
    r = minimize(hs21, [0.0, 0.0], jac=True, A_ub=[[1.0, 0.0], [-1.0, 0.0]], b_ub=[-1.0, -1.0])
    assert r.status == 3 and not r.success


def test_separate_jac_and_scipy_bounds():
    rosen = lambda x: (1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2
    grad = lambda x: np.array([-2 * (1 - x[0]) - 400 * x[0] * (x[1] - x[0] ** 2), 200 * (x[1] - x[0] ** 2)])
    r = minimize(rosen, [-1.2, 1.0], jac=grad, bounds=Bounds([-2, -2], [0.5, 2]))
    np.testing.assert_allclose(r.x, [0.5, 0.25], atol=1e-5)


def test_unconstrained_rosenbrock():
    def f(x):
        return (1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2, np.array(
            [-2 * (1 - x[0]) - 400 * x[0] * (x[1] - x[0] ** 2), 200 * (x[1] - x[0] ** 2)])

    r = minimize(f, [-1.2, 1.0], jac=True)
    np.testing.assert_allclose(r.x, [1.0, 1.0], atol=1e-5)


def test_requires_gradient():
    with pytest.raises(ValueError, match="gradient"):
        minimize(lambda x: x @ x, [1.0])


def test_sparse_large_problem():
    # n = 2000 chain: smoothness |x_i - x_{i+1}| <= 0.01, 0 <= x <= 1, separable convex objective
    n = 2000
    e = np.ones(n - 1)
    Dm = sp.diags([e, -e], [0, 1], shape=(n - 1, n))
    A = sp.vstack([Dm, -Dm]).tocsr()
    b = np.full(2 * (n - 1), 0.01)
    t = np.where(np.arange(n) < n // 2, 0.9, 0.1)

    def f(x):
        return 0.5 * np.sum((x - t) ** 2), x - t

    r = minimize(f, np.full(n, 0.5), jac=True, A_ub=A, b_ub=b, bounds=[(0, 1)] * n)
    assert r.success
    assert r.nfev <= 60
    assert r.maxcv <= 1e-9


def test_linear_constraints_helper():
    c = LinearConstraints(2, A_ub=[[1.0, 1.0]], b_ub=[1.0], bounds=[(0, None), (None, 3)])
    assert c.n_ineq == 3
    assert c.violation(np.array([1.0, 1.0])) == pytest.approx(1.0)
    x, v = project(c, np.array([2.0, 2.0]))
    np.testing.assert_allclose(x, [0.5, 0.5], atol=1e-8)
    assert v <= 1e-10


def test_version():
    assert polyqn.__version__


def test_redundant_equalities_are_exact():
    # three equalities of rank two, badly scaled
    Ae = 1200.0 * np.array([[1.0, 1.0, 0.0, 0.0], [0.0, 1.0, 1.0, 0.0], [1.0, 2.0, 1.0, 0.0]])
    be = Ae @ np.array([1.0, 2.0, 3.0, 4.0])

    def f(x):
        return np.sum((x - 10.0) ** 2), 2 * (x - 10.0)

    r = minimize(f, np.zeros(4), jac=True, A_eq=Ae, b_eq=be, bounds=[(0, 100)] * 4)
    assert r.success
    assert np.max(np.abs(Ae @ r.x - be)) <= 1e-9
