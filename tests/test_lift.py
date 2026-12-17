import numpy as np
import pytest

from polyqn import simplex_map, simplex_map_jacobian, vertex_lift


@pytest.mark.parametrize("k", [1, 2, 3, 6])
def test_simplex_map_lands_in_simplex(rng, k):
    for _ in range(50):
        lam = simplex_map(rng.random(k))
        assert np.all(lam >= 0) and lam.sum() <= 1 + 1e-14


def test_corners_and_faces():
    k = 4
    np.testing.assert_allclose(simplex_map(np.zeros(k)), 0.0)
    e = np.zeros(k)
    e[2] = 1.0
    np.testing.assert_allclose(simplex_map(e), e)
    lam = simplex_map(np.array([0.3, 0.0, 0.7, 0.2]))
    assert lam[1] == 0.0  # face t_i = 0 -> face lambda_i = 0
    lam = simplex_map(np.array([1.0, 0.5, 0.2, 0.9]))
    assert lam.sum() == pytest.approx(1.0)  # t_i = 1 -> sum lambda = 1


def test_closed_form_k2():
    t = np.array([0.4, 0.7])
    np.testing.assert_allclose(simplex_map(t), [0.4 * (1 - 0.35), 0.7 * (1 - 0.2)])


def test_jacobian_matches_finite_differences_and_is_regular(rng):
    k = 5
    for _ in range(10):
        t = rng.random(k) * 0.98 + 0.01
        J = simplex_map_jacobian(t)
        h = 1e-7
        Jfd = np.array([(simplex_map(t + h * e) - simplex_map(t - h * e)) / (2 * h) for e in np.eye(k)]).T
        np.testing.assert_allclose(J, Jfd, atol=1e-6)
        assert np.linalg.det(J) > 0
        off = J - np.diag(np.diag(J))
        assert np.all(off <= 1e-15)  # Z-matrix


def test_vertex_lift_reaches_vertices():
    V = np.array([[1.0, 0.0], [0.0, 1.0]])
    x0 = np.zeros(2)
    np.testing.assert_allclose(vertex_lift(np.array([1.0, 0.0]), V, x0), [1.0, 0.0])
    x = vertex_lift(np.array([0.5, 0.5]), V, x0)
    assert x.sum() <= 1 and np.all(x >= 0)
