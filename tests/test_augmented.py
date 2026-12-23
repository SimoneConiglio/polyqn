import numpy as np

from polyqn._dual import solve_separable_qp


def _qp(rng, n=12, m=8):
    R = rng.normal(size=(m, n))
    lo = np.where(np.arange(m) < 3, -50.0, 0.0)
    return (rng.normal(size=n), np.full(n, rng.uniform(0.1, 3)), -np.ones(n), np.ones(n), R,
            rng.uniform(-0.5, 1, m), lo, np.full(m, 50.0))


def test_augmented_matches_normal_equations(rng):
    for _ in range(20):
        a = _qp(rng)
        W, Mi = rng.normal(size=(12, 2)) * 0.1, np.eye(2)
        x = solve_separable_qp(*a, W=W, Mi=Mi)
        y = solve_separable_qp(*a, W=W, Mi=Mi, augmented=True)
        assert x[4] and y[4]
        np.testing.assert_allclose(x[0], y[0], atol=1e-7)


def test_augmented_with_dependent_rows(rng):
    g, D, lo_d, hi_d, R, s, lo, hi = _qp(rng)
    R[1], s[1] = R[0] * (1 + 1e-13), s[0]  # a duplicated equality
    d, _, _, _, ok = solve_separable_qp(g, D, lo_d, hi_d, R, s, lo, hi, augmented=True)
    assert ok
    assert np.abs(R[:3] @ d - s[:3]).max() < 1e-6
