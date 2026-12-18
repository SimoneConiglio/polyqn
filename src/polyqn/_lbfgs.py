"""Compact limited-memory BFGS matrices in the design space."""

from __future__ import annotations

import numpy as np


class CompactLBFGS:
    r"""Limited-memory BFGS approximation of the Hessian in compact form.

    The direct and inverse operators are

    .. math::

        B = \gamma I - W M^{-1} W^\top, \qquad H = B^{-1} = h_0 I + U K U^\top,

    with :math:`W = [\gamma S,\ Y]` (Byrd, Nocedal & Schnabel, 1994). The inverse
    factors come from the Woodbury identity, so that both products cost
    :math:`O(n m)` for a memory of :math:`m` pairs.

    Pairs are modified with Powell's damping, so :math:`B` stays positive definite
    even when the objective is not convex along the step.

    Args:
        n: The number of variables.
        memory: The maximum number of stored pairs.
        gamma: The initial scaling :math:`\gamma` of :math:`B_0 = \gamma I`.
    """

    def __init__(self, n: int, memory: int = 10, gamma: float = 1.0) -> None:
        self.n = n
        self.memory = memory
        self.gamma = float(gamma)
        self._S: list[np.ndarray] = []
        self._Y: list[np.ndarray] = []
        self._cache = None

    @property
    def n_pairs(self) -> int:
        """The number of stored pairs."""
        return len(self._S)

    def _factors(self):
        if self._cache is None:
            k = len(self._S)
            if k == 0:
                self._cache = (np.zeros((self.n, 0)), np.zeros((0, 0)), np.zeros((self.n, 0)), np.zeros((0, 0)))
            else:
                S = np.array(self._S).T
                Y = np.array(self._Y).T
                SY = S.T @ Y
                L = np.tril(SY, -1)
                D = np.diag(np.diag(SY))
                Mid = np.block([[self.gamma * (S.T @ S), L], [L.T, -D]])
                W = np.hstack([self.gamma * S, Y])
                Minv = np.linalg.inv(Mid)
                K = np.linalg.inv(Mid - (W.T @ W) / self.gamma) / self.gamma**2
                self._cache = (W, Minv, W, K)
        return self._cache

    def B_mul(self, v: np.ndarray) -> np.ndarray:
        """Return :math:`B v` (``v`` may be a vector or an ``n x p`` matrix)."""
        W, Minv, _, _ = self._factors()
        if W.shape[1] == 0:
            return self.gamma * v
        return self.gamma * v - W @ (Minv @ (W.T @ v))

    def diag(self) -> np.ndarray:
        """Return the diagonal of :math:`B`."""
        W, Minv, _, _ = self._factors()
        if W.shape[1] == 0:
            return np.full(self.n, self.gamma)
        return self.gamma - np.einsum("ij,ij->i", W @ Minv, W)

    def inverse_factors(self) -> tuple[float, np.ndarray, np.ndarray]:
        r"""Return :math:`(h_0, U, K)` such that :math:`B^{-1} = h_0 I + U K U^\top`."""
        _, _, U, K = self._factors()
        return 1.0 / self.gamma, U, K

    def H_mul(self, v: np.ndarray) -> np.ndarray:
        """Return :math:`B^{-1} v`."""
        h0, U, K = self.inverse_factors()
        if U.shape[1] == 0:
            return h0 * v
        return h0 * v + U @ (K @ (U.T @ v))

    def update(self, s: np.ndarray, y: np.ndarray) -> bool:
        """Add the pair ``(s, y)`` with Powell's damping.

        Args:
            s: The step.
            y: The change of gradient.

        Returns:
            Whether the pair was stored.
        """
        sy = float(s @ y)
        Bs = self.B_mul(s)
        sBs = float(s @ Bs)
        if sBs <= 0.0:
            return False
        if sy < 0.2 * sBs:
            theta = 0.8 * sBs / (sBs - sy)
            y = theta * y + (1.0 - theta) * Bs
            sy = float(s @ y)
        if sy <= 1e-16 * np.linalg.norm(s) * np.linalg.norm(y):
            return False
        gamma = float(y @ y) / sy
        if not np.isfinite(gamma) or gamma > 1e8 * max(self.gamma, 1e-300) or gamma > 1e100:
            return False  # a pair that would blow up the scaling (e.g. a tiny step across a kink)
        self._S.append(np.array(s, dtype=float))
        self._Y.append(np.array(y, dtype=float))
        if len(self._S) > self.memory:
            self._S.pop(0)
            self._Y.pop(0)
        self.gamma = gamma
        self._cache = None
        return True
