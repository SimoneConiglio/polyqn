import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize as sp_minimize

from polyqn import solve_dual


def _qp_reference(g, Bm, A, s, Ae=None, se=None):
    cons = [dict(type="ineq", fun=lambda d: s - A @ d, jac=lambda d: -A)]
    if Ae is not None:
        cons.append(dict(type="eq", fun=lambda d: se - Ae @ d, jac=lambda d: -Ae))
    r = sp_minimize(lambda d: g @ d + 0.5 * d @ Bm @ d, np.zeros(len(g)), jac=lambda d: g + Bm @ d,
                    constraints=cons, method="SLSQP", options=dict(ftol=1e-15, maxiter=1000))
    return r.x


def test_dual_matches_primal_qp(rng):
    n, m = 8, 20
    A = rng.normal(size=(m, n))
    s = rng.random(m)
    g = rng.normal(size=n) * 3
    h0 = 0.7
    U = rng.normal(size=(n, 2)) * 0.1
    K = np.diag([0.5, 0.2])
    Hm = h0 * np.eye(n) + U @ K @ U.T
    Bm = np.linalg.inv(Hm)
    C = sp.csr_matrix(A)
    res = solve_dual(g, C, C.T.tocsr(), s, m, h0, U, K, np.zeros(m), pg_tol=1e-12)
    d_ref = _qp_reference(g, Bm, A, s)
    np.testing.assert_allclose(res.d, d_ref, atol=1e-6)
    assert np.all(res.z >= 0)
    assert np.max(A @ res.d - s) <= 1e-10


def test_dual_with_equalities(rng):
    n = 7
    A = rng.normal(size=(10, n))
    s = rng.random(10)
    Ae = rng.normal(size=(2, n))
    se = np.zeros(2)
    g = rng.normal(size=n)
    C = sp.csr_matrix(np.vstack([A, Ae]))
    res = solve_dual(g, C, C.T.tocsr(), np.r_[s, se], 10, 1.0, np.zeros((n, 0)), np.zeros((0, 0)),
                     np.zeros(12), pg_tol=1e-12)
    d_ref = _qp_reference(g, np.eye(n), A, s, Ae, se)
    np.testing.assert_allclose(res.d, d_ref, atol=1e-6)
    np.testing.assert_allclose(Ae @ res.d, se, atol=1e-10)


def test_no_constraints():
    g = np.array([1.0, -2.0])
    C = sp.csr_matrix((0, 2))
    res = solve_dual(g, C, C.T.tocsr(), np.zeros(0), 0, 0.5, np.zeros((2, 0)), np.zeros((0, 0)),
                     np.zeros(0), pg_tol=1e-12)
    np.testing.assert_allclose(res.d, -0.5 * g)
