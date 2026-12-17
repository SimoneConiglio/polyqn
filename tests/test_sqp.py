"""Linear and nonlinear constraints (elastic SQP)."""

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.optimize import NonlinearConstraint, minimize as scipy_minimize

import polyqn
from polyqn import solve_dual


def hs071():
    f = lambda x: x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2]
    g = lambda x: np.array([x[0] * x[3] + x[3] * (x[0] + x[1] + x[2]), x[0] * x[3], x[0] * x[3] + 1,
                            x[0] * (x[0] + x[1] + x[2])])
    c1 = NonlinearConstraint(lambda x: np.prod(x), 25.0, np.inf, jac=lambda x: np.array([[np.prod(x) / xi for xi in x]]))
    c2 = NonlinearConstraint(lambda x: x @ x, 40.0, 40.0, jac=lambda x: 2 * x[None, :])
    return f, g, [c1, c2]


@pytest.mark.parametrize(
    ("x0", "f_opt"),
    [([1.0, 5.0, 5.0, 1.0], 17.0140173), ([2.0, 2.0, 2.0, 2.0], 17.0140173),
     ([4.0, 1.0, 1.0, 4.0], 27.1464282)],  # the last start leads to another local minimum, as with SLSQP
)
def test_hs071(x0, f_opt):
    f, g, cons = hs071()
    res = polyqn.minimize(f, x0, g, bounds=[(1, 5)] * 4, constraints=cons)
    assert res.success, res.message
    assert res.fun == pytest.approx(f_opt, rel=1e-8)
    assert res.maxcv <= 1e-8
    assert res.multipliers["nonlinear"].shape == (2,)


def test_lb_ub_rows():
    """Two-sided nonlinear constraints become two rows; the active side gets the multiplier."""
    con = NonlinearConstraint(lambda x: x[0] ** 2 + x[1] ** 2, 1.0, 4.0, jac=lambda x: 2 * x[None, :])
    res = polyqn.minimize(lambda x: (x[0] - 3) ** 2 + x[1] ** 2, [0.5, 0.5], lambda x: np.array([2 * (x[0] - 3), 2 * x[1]]),
                          constraints=con)
    assert res.success
    np.testing.assert_allclose(res.x, [2.0, 0.0], atol=1e-6)
    res = polyqn.minimize(lambda x: x[0] ** 2 + x[1] ** 2, [1.5, 0.5], lambda x: 2 * x, constraints=con)
    assert res.success
    assert np.linalg.norm(res.x) == pytest.approx(1.0, abs=1e-7)


def test_linear_constraints_hold_at_every_evaluation():
    """The nonlinear constraint is violated along the way, the linear ones never are."""
    rng = np.random.default_rng(1)
    n = 30
    A = rng.normal(size=(10, n))
    b = A @ rng.uniform(-0.2, 0.2, n) + 0.1
    target = rng.normal(size=n) * 2
    seen = []

    def f(x):
        seen.append(x.copy())
        return float(np.sum((x - target) ** 2))

    con = NonlinearConstraint(lambda x: np.sum(x ** 2), -np.inf, 1.0, jac=lambda x: 2 * x[None, :])
    res = polyqn.minimize(f, np.zeros(n), lambda x: 2 * (x - target), A_ub=A, b_ub=b, A_eq=np.ones((1, n)), b_eq=[0.5],
                          bounds=[(-0.6, 0.6)] * n, constraints=con)
    assert res.success, res.message
    assert res.maxcv <= 1e-8
    for x in seen:
        assert np.max(A @ x - b) <= 1e-9
        assert abs(np.sum(x) - 0.5) <= 1e-9
        assert np.all(np.abs(x) <= 0.6)
    ref = scipy_minimize(lambda x: np.sum((x - target) ** 2), np.zeros(n), jac=lambda x: 2 * (x - target), method="SLSQP",
                         bounds=[(-0.6, 0.6)] * n,
                         constraints=[{"type": "ineq", "fun": lambda x: b - A @ x, "jac": lambda x: -A},
                                      {"type": "eq", "fun": lambda x: np.sum(x) - 0.5, "jac": lambda x: np.ones((1, n))},
                                      {"type": "ineq", "fun": lambda x: 1 - x @ x, "jac": lambda x: -2 * x[None, :]}],
                         options={"ftol": 1e-14, "maxiter": 1000})
    assert res.fun == pytest.approx(ref.fun, rel=1e-7)


def test_inconsistent_linearisation():
    """Power2 from a point where the linearised equality conflicts with a bound."""
    cons = [NonlinearConstraint(lambda x: x[0] ** 3, 0.5, np.inf, jac=lambda x: np.array([[3 * x[0] ** 2, 0, 0]])),
            NonlinearConstraint(lambda x: x[1] ** 3, 0.5, np.inf, jac=lambda x: np.array([[0, 3 * x[1] ** 2, 0]])),
            NonlinearConstraint(lambda x: x[2] ** 3, 0.9, 0.9, jac=lambda x: np.array([[0, 0, 3 * x[2] ** 2]]))]
    res = polyqn.minimize(lambda x: x @ x, [0.66725275, 1.0, 0.71743283], lambda x: 2 * x, bounds=[(-1, 1)] * 3,
                          constraints=cons)
    assert res.success, res.message
    assert res.fun == pytest.approx(2 * 0.5 ** (2 / 3) + 0.9 ** (2 / 3), rel=1e-8)


def test_sparse_chain_of_equalities():
    """Chained Rosenbrock with n - 2 nonlinear (trig-exp) equalities and a sparse Jacobian."""
    n = 400
    k = np.arange(n - 2)

    def f(x):
        return float(np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2))

    def g(x):
        gr = np.zeros_like(x)
        d = x[1:] - x[:-1] ** 2
        gr[:-1] += -400 * x[:-1] * d - 2 * (1 - x[:-1])
        gr[1:] += 200 * d
        return gr

    def c(x):
        a, b, d = x[k], x[k + 1], x[k + 2]
        return 3 * b ** 3 + 2 * d - 5 + np.sin(b - d) * np.sin(b + d) + 4 * b - a * np.exp(a - b) - 3

    def jac(x):
        a, b, d = x[k], x[k + 1], x[k + 2]
        e = np.exp(a - b)
        vals = [-e - a * e,
                9 * b ** 2 + np.cos(b - d) * np.sin(b + d) + np.sin(b - d) * np.cos(b + d) + 4 + a * e,
                2 - np.cos(b - d) * np.sin(b + d) + np.sin(b - d) * np.cos(b + d)]
        return sp.csr_matrix((np.concatenate(vals), (np.tile(k, 3), np.concatenate([k, k + 1, k + 2]))), shape=(n - 2, n))

    x0 = np.where(np.arange(n) % 2 == 0, -1.2, 1.0)
    res = polyqn.minimize(f, x0, g, constraints=NonlinearConstraint(c, 0.0, 0.0, jac=jac))
    assert res.success, res.message
    assert res.maxcv <= 1e-8
    assert res.fun == pytest.approx(6.232458632, rel=1e-8)
    assert res.nfev <= 40


def test_boxed_dual_matches_elastic_qp():
    """With 0 <= z <= mu the dual solves min g.d + |d|^2/2 + mu * sum([c_i d - s_i]_+)."""
    rng = np.random.default_rng(3)
    n, m, mu = 6, 4, 0.7
    g = rng.normal(size=n)
    C = rng.normal(size=(m, n))
    s = rng.normal(size=m) - 1.0
    res = solve_dual(g, sp.csr_matrix(C), sp.csr_matrix(C.T), s, 0, 1.0, np.zeros((n, 0)), np.zeros((0, 0)),
                     np.zeros(m), 1e-12, lo=np.zeros(m), hi=np.full(m, mu))
    assert np.all(res.z >= 0) and np.all(res.z <= mu)

    def q(d):
        return g @ d + 0.5 * d @ d + mu * np.sum(np.maximum(C @ d - s, 0.0))

    best = scipy_minimize(q, np.zeros(n), method="Nelder-Mead", options={"xatol": 1e-12, "fatol": 1e-14, "maxiter": 200000})
    assert q(res.d) <= best.fun + 1e-8


def test_nonlinear_constraint_needs_jac():
    con = NonlinearConstraint(lambda x: x @ x, -np.inf, 1.0)
    with pytest.raises(ValueError, match="callable jac"):
        polyqn.minimize(lambda x: x @ x, np.ones(2), lambda x: 2 * x, constraints=con)
