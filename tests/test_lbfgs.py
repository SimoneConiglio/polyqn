import numpy as np

from polyqn import CompactLBFGS


def test_inverse_factors_invert_B(rng):
    n = 12
    H = CompactLBFGS(n, memory=5, gamma=2.0)
    Q = rng.normal(size=(n, n))
    A = Q @ Q.T + n * np.eye(n)
    for _ in range(8):
        s = rng.normal(size=n)
        H.update(s, A @ s)
    B = H.B_mul(np.eye(n))
    h0, U, K = H.inverse_factors()
    Hm = h0 * np.eye(n) + U @ K @ U.T
    np.testing.assert_allclose(B @ Hm, np.eye(n), atol=1e-9)
    np.testing.assert_allclose(H.H_mul(np.eye(n)), Hm, atol=1e-12)


def test_secant_equation_and_memory(rng):
    n = 6
    H = CompactLBFGS(n, memory=3)
    A = np.diag(np.arange(1.0, n + 1))
    for _ in range(5):
        s = rng.normal(size=n)
        y = A @ s
        assert H.update(s, y)
    assert H.n_pairs == 3
    np.testing.assert_allclose(H.B_mul(s), y, rtol=1e-10)


def test_powell_damping_keeps_positive_definite(rng):
    n = 5
    H = CompactLBFGS(n, memory=4)
    for _ in range(6):
        s = rng.normal(size=n)
        H.update(s, -s)  # negative curvature
    B = H.B_mul(np.eye(n))
    assert np.min(np.linalg.eigvalsh(0.5 * (B + B.T))) > 0
