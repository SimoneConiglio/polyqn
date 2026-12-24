"""Linear finite elements whose element stiffness is s_e(x_e) K_e: state, tangent and adjoint solves."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from .problem import StructProblem

STATE = ("_x", "_cplx", "_lu", "U", "_ue", "_G")
KEEP = 3  # factorised points kept: a solver that goes back to its current point after a trial pays nothing


class LinearFE(StructProblem):
    """``loc``: n x k free-dof numbers (-1: fixed), ``Ke``: n x k x k, ``F``: nd x L.

    Subclasses give ``_s(x)`` and ``_ds(x)`` and use ``_state``, ``_du`` and ``_adj``."""

    def _setup(self, loc, Ke, F):
        n, k = loc.shape
        self.nd, self.L = F.shape
        self.loc, self.Ke, self.F = loc, Ke, F
        self._pad = np.where(loc >= 0, loc, self.nd)
        r, c = np.repeat(loc, k, axis=1).ravel(), np.tile(loc, (1, k)).ravel()
        e, keep = np.repeat(np.arange(n), k * k), (r >= 0) & (c >= 0)
        key, inv = np.unique(c[keep].astype(np.int64) * self.nd + r[keep], return_inverse=True)
        self._T = sp.csr_matrix((Ke.reshape(-1)[keep], (inv, e[keep])), shape=(len(key), n))
        self._ind = (key % self.nd).astype(np.int32)
        self._ptr = np.searchsorted(key, np.arange(self.nd + 1, dtype=np.int64) * self.nd).astype(np.int32)
        self._keep = (loc >= 0).ravel()
        self._gptr = np.r_[0, np.cumsum((loc >= 0).sum(axis=1))].astype(np.int32)
        self._gind = loc.ravel()[self._keep].astype(np.int32)
        self._x, self._kept = None, []

    def _solve(self, R):
        self.counters["rhs"] += R.shape[1]
        if np.iscomplexobj(R) and not self._cplx:
            return self._lu.solve(R.real) + 1j * self._lu.solve(R.imag)
        return self._lu.solve(R.astype(complex) if self._cplx else R)

    def _elem(self, U):
        """Element displacements n x k x cols."""
        return np.concatenate([U, np.zeros((1, U.shape[1]), U.dtype)])[self._pad]

    def _state(self, x):
        for i, q in enumerate(self._kept):
            if q["_x"].dtype == x.dtype and np.array_equal(q["_x"], x):
                self.__dict__.update(q)
                self._kept.append(self._kept.pop(i))
                return
        self._x = None
        self._cplx = np.iscomplexobj(x)
        K = sp.csc_matrix((self._T @ self._s(x), self._ind, self._ptr), shape=(self.nd, self.nd))
        self._lu = splu(K, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
        self.counters["factor"] += 1
        self.U = self._solve(self.F)
        self._ue = self._elem(self.U)
        ds = self._ds(x)
        self._G = []  # dK/dx_e u as a sparse matrix nd x n, one per load
        for j in range(self.L):
            q = np.einsum("eab,eb->ea", self.Ke, self._ue[:, :, j]) * ds[:, None]
            self._G.append(sp.csc_matrix((q.ravel()[self._keep], self._gind, self._gptr), shape=(self.nd, self.n)))
        self._x = np.array(x)
        self._kept = (self._kept + [{k: self.__dict__[k] for k in STATE}])[-KEEP:]

    def _du(self, V):
        """dU for the columns of V: list over the loads of nd x cols."""
        R = np.hstack([-(G @ V) for G in self._G])
        D, k = self._solve(R), V.shape[1]
        return [D[:, j * k:(j + 1) * k] for j in range(self.L)]

    def _adj(self, Q):
        """sum_l (dU_l/dx)^T Q_l; Q: list over the loads of nd x cols. Zero columns are not solved."""
        out = np.zeros((self.n, Q[0].shape[1]), np.result_type(Q[0], self._x))
        R = np.hstack(Q)
        nz = np.flatnonzero(np.any(R != 0, axis=0))
        if len(nz):
            Y, k = self._solve(R[:, nz]), Q[0].shape[1]
            for j in range(self.L):
                i = np.flatnonzero(nz // k == j)
                out[:, nz[i] - j * k] -= self._G[j].T @ Y[:, i]
        return out
