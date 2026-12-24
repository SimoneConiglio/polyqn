"""Many sparse rows next to a few dense ones: same solution as with every row dense."""

import numpy as np
import pytest
import scipy.sparse as sp

import polyqn._dual as D


def _qp(lowrank, equality=False, n=300):
    rng = np.random.default_rng(0)
    i = np.arange(n - 1)
    diff = sp.csr_matrix((np.r_[np.ones(n - 1), -np.ones(n - 1)], (np.r_[i, i], np.r_[i, i + 1])), shape=(n - 1, n))
    skip = diff[:-1] + diff[1:]
    dense = rng.standard_normal((40, n)) / n**0.5
    R = sp.vstack([diff, -diff, skip, -skip, sp.csr_matrix(dense)]).tocsr()
    m = R.shape[0]
    s = np.r_[np.full(m - 40, 0.05), np.full(40, -0.1)]
    lo, hi = np.zeros(m), np.r_[np.full(m - 40, np.inf), np.full(40, 5.0)]
    if equality:
        s[-1], lo[-1], hi[-1] = 0.0, -np.inf, np.inf
    kw = {}
    if lowrank:
        W = rng.standard_normal((n, 6)) / n**0.5
        kw = dict(W=W, Mi=0.5 * np.linalg.inv(W.T @ W))
    return (rng.standard_normal(n), np.ones(n), np.full(n, -0.3), np.full(n, 0.3), R, s, lo, hi), kw


@pytest.mark.parametrize("lowrank", [False, True])
@pytest.mark.parametrize("equality", [False, True])
def test_same_solution_as_dense(monkeypatch, lowrank, equality):
    a, kw = _qp(lowrank, equality)
    used = []
    split = D._split_rows
    monkeypatch.setattr(D, "_split_rows", lambda R: used.append(split(R)) or used[-1])
    d, z, zeta, _, ok = D.solve_separable_qp(*a, tol=1e-11, **kw)
    # a row with a free multiplier keeps the former factorisation
    assert (used == []) if equality else (len(used) == 1 and used[0] is not None)
    monkeypatch.setattr(D, "_split_rows", lambda R: None)
    d0, _, _, _, ok0 = D.solve_separable_qp(*a, tol=1e-11, **kw)
    assert ok and ok0
    g, dg, _, _, R, s, _, hi = a

    def metric(d):
        return dg * d - (kw["W"] @ (kw["Mi"] @ (kw["W"].T @ d)) if lowrank else 0.0)

    def objective(d):
        return g @ d + 0.5 * d @ metric(d) + 5.0 * np.maximum((R @ d - s)[-40:], 0.0)[hi[-40:] == 5.0].sum()

    # what "converged" guarantees: residuals below 1e-8 times the largest datum
    scale = 1e-8 * max(1.0, np.abs(g).max())
    assert np.abs(g + metric(d) + R.T @ z + zeta).max() < scale
    assert (R @ d - s)[:-40].max() < scale
    assert abs(objective(d) - objective(d0)) < 1e-8 * abs(objective(d0))
    np.testing.assert_allclose(d, d0, atol=1e-5)


def test_only_for_mostly_sparse_tall_matrices():
    R = _qp(False)[0][4]
    assert D._split_rows(R) is not None
    assert D._split_rows(R.toarray()) is None
    assert D._split_rows(R[:200]) is None
    assert D._split_rows(sp.csr_matrix(np.ones((1200, 300)))) is None
