r"""Exact face-aligned lift of the unit box onto a polytope.

The simplex map :math:`\varphi : [0,1]^k \to \Delta_k = \{\lambda \ge 0,\ \sum_i \lambda_i \le 1\}`,

.. math::

    \varphi_i(t) = t_i \int_0^1 \prod_{j \ne i} (1 - t_j u)\, du,

is a homeomorphism that maps every face of the box onto a face of the simplex, and is
:math:`C^\infty` on the closed box. Composed with the vertex representation
:math:`x = x_0 + \sum_v \lambda_v (v - x_0)` of a polytope, it gives an exact, smooth,
open and face-aligned parametrisation of the polytope by a box. Optimising
:math:`f \circ \Phi` with a bound-constrained method creates no spurious local minima
(an open map pulls back local minima only).

This module is the theoretical basis of the package. The solver
:func:`polyqn.minimize` keeps its two practical consequences:

- iterates stay feasible;
- curvature information is kept in the original variables.

It solves the model subproblems through their dual, because a vertex representation needs
one linear program per dimension of the optimal face.
"""

from __future__ import annotations

import numpy as np
from numpy.polynomial.legendre import leggauss


def _nodes(k: int):
    u, w = leggauss(max(k // 2 + 1, 1))
    return (u + 1.0) / 2.0, w / 2.0


def simplex_map(t: np.ndarray) -> np.ndarray:
    r"""Evaluate :math:`\varphi(t)`.

    The integrand is a polynomial of degree :math:`k-1` in :math:`u`, so Gauss–Legendre
    quadrature with :math:`\lfloor k/2 \rfloor + 1` nodes is exact.

    Args:
        t: A point of :math:`[0,1]^k`.

    Returns:
        A point of the simplex :math:`\Delta_k`.
    """
    t = np.asarray(t, dtype=float)
    u, w = _nodes(len(t))
    F = 1.0 - t[None, :] * u[:, None]
    return t * (w @ _prod_excluding(F))


def _prod_excluding(F: np.ndarray) -> np.ndarray:
    q, k = F.shape
    out = np.empty_like(F)
    for i in range(k):
        out[:, i] = np.prod(np.delete(F, i, axis=1), axis=1)
    return out


def simplex_map_jacobian(t: np.ndarray) -> np.ndarray:
    r"""Evaluate the Jacobian :math:`\partial \varphi_i / \partial t_j`.

    Args:
        t: A point of :math:`[0,1]^k`.

    Returns:
        The ``k x k`` Jacobian (a Z-matrix with a positive determinant unless two
        coordinates of ``t`` equal 1).
    """
    t = np.asarray(t, dtype=float)
    k = len(t)
    u, w = _nodes(k + 1)
    F = 1.0 - t[None, :] * u[:, None]
    J = np.zeros((k, k))
    for i in range(k):
        Pi = _prod_excluding_one(F, i)
        J[i, i] = w @ Pi
        for j in range(k):
            if j != i:
                J[i, j] = t[i] * (w @ (-u * _prod_excluding_two(F, i, j)))
    return J


def _prod_excluding_one(F, i):
    return np.prod(np.delete(F, i, axis=1), axis=1)


def _prod_excluding_two(F, i, j):
    return np.prod(np.delete(F, [i, j], axis=1), axis=1)


def vertex_lift(t: np.ndarray, vertices: np.ndarray, anchor: np.ndarray) -> np.ndarray:
    r"""Map a point of the box onto the convex hull of ``anchor`` and ``vertices``.

    .. math::

        x(t) = x_0 + \sum_v \varphi_v(t)\, (v - x_0).

    Args:
        t: A point of :math:`[0,1]^k`.
        vertices: The ``k x n`` array of vertices.
        anchor: The anchor point :math:`x_0` (``n``).

    Returns:
        The point of the polytope.
    """
    lam = simplex_map(t)
    return anchor + lam @ (np.asarray(vertices) - anchor)
