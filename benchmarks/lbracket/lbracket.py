r"""Stress-constrained L-bracket: volume minimisation with one stress constraint per element.

The classical benchmark of stress-based topology optimisation (Le et al., 2010, Struct. Multidisc.
Optim. 41:605-620; Holmberg et al., 2013):

- domain: the unit square without its upper-right :math:`0.6 \times 0.6` quadrant, meshed with
  :math:`N \times N` square bilinear (Q4) plane-stress elements, of which :math:`0.64 N^2` remain;
- clamped top edge (:math:`y = 1`, :math:`0 \le x \le 0.4`), unit downward load spread over the nodes of
  the right edge within 0.05 of its top corner (:math:`x = 1`, :math:`y = 0.4`);
- SIMP stiffness :math:`E(\tilde\rho) = E_{\min} + \tilde\rho^{\,p} (E_0 - E_{\min})`, :math:`p = 3`, with
  the density filter :math:`\tilde\rho = H \rho` (radius 1.5 elements);
- relaxed von Mises stress at the element centroid ("qp" approach): :math:`\tilde\rho_e^{\,q}\,
  \sigma_{vm}(D_0 B u_e)` with :math:`q = 1/2`;
- problem: :math:`\min_\rho \frac1n \sum_e \tilde\rho_e` s.t.
  :math:`g_e = \tilde\rho_e^{\,q} \sigma_{vm,e} / \sigma_{\lim} - 1 \le 0` for every element outside a
  radius of 0.08 around the load, :math:`0 \le \rho \le 1`.

The Jacobian of the :math:`m \approx n` stress constraints is dense. It is computed by the adjoint
method: :math:`K \Lambda = A^\top` with :math:`m` right-hand sides on the factorised stiffness
matrix, which is what a non-intrusive interface (a full Jacobian per iteration) costs.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

V_VM = np.array([[1.0, -0.5, 0.0], [-0.5, 1.0, 0.0], [0.0, 0.0, 3.0]])


def q4_matrices(nu: float = 0.3):
    """Unit-modulus plane-stress Q4 stiffness (2x2 Gauss) and centroid strain matrix (unit square)."""
    D = np.array([[1.0, nu, 0.0], [nu, 1.0, 0.0], [0.0, 0.0, (1.0 - nu) / 2]]) / (1.0 - nu**2)
    xi_n = np.array([-1.0, 1.0, 1.0, -1.0])
    eta_n = np.array([-1.0, -1.0, 1.0, 1.0])

    def B_at(xi, eta, h=1.0):
        dNdxi = xi_n * (1 + eta * eta_n) / 4
        dNdeta = eta_n * (1 + xi * xi_n) / 4
        dNdx, dNdy = dNdxi * 2 / h, dNdeta * 2 / h
        B = np.zeros((3, 8))
        B[0, 0::2] = dNdx
        B[1, 1::2] = dNdy
        B[2, 0::2] = dNdy
        B[2, 1::2] = dNdx
        return B

    g = 1 / np.sqrt(3)
    KE = sum(B_at(a, b).T @ D @ B_at(a, b) / 4 for a in (-g, g) for b in (-g, g))  # det J = h^2/4, h = 1
    return KE, B_at(0.0, 0.0), D


class LBracket:
    """The finite-element model, its constraints and their adjoint Jacobian."""

    def __init__(self, N: int = 40, sigma_lim: float = 1.0, p: float = 3.0, q: float = 0.5,
                 rmin: float = 1.5, e_min: float = 1e-9, nu: float = 0.3, load_width: float = 0.05,
                 exclusion: float = 0.08, chunk: int = 512):
        self.N, self.p, self.q, self.e_min, self.sigma_lim, self.chunk = N, p, q, e_min, sigma_lim, chunk
        h = 1.0 / N
        a = int(round(0.4 * N))
        I, Jy = np.meshgrid(np.arange(N), np.arange(N), indexing="xy")
        active = ~((I >= a) & (Jy >= a))
        self.ei, self.ej = I[active], Jy[active]  # element grid indices (x, y from the bottom)
        n = self.n = self.ei.size
        node = lambda i, j: j * (N + 1) + i
        n1, n2 = node(self.ei, self.ej), node(self.ei + 1, self.ej)
        n3, n4 = node(self.ei + 1, self.ej + 1), node(self.ei, self.ej + 1)
        nodes = np.stack([n1, n2, n3, n4], axis=1)
        self.edof = np.stack([2 * nodes, 2 * nodes + 1], axis=2).reshape(n, 8)
        ndof = 2 * (N + 1) ** 2
        used = np.zeros(ndof, bool)
        used[self.edof.ravel()] = True
        xs = (np.arange(N + 1) * h)[None, :].repeat(N + 1, 0).ravel()
        ys = (np.arange(N + 1) * h)[:, None].repeat(N + 1, 1).ravel()
        yc = a * h  # width of the arms (0.4 rounded to the mesh)
        fixed_nodes = np.flatnonzero((np.abs(ys - 1.0) < 1e-12) & (xs <= yc + 1e-12))
        fixed = np.zeros(ndof, bool)
        fixed[2 * fixed_nodes] = fixed[2 * fixed_nodes + 1] = True
        self.free = np.flatnonzero(used & ~fixed)
        self.map = -np.ones(ndof, int)
        self.map[self.free] = np.arange(self.free.size)
        F = np.zeros(ndof)
        load_nodes = np.flatnonzero((np.abs(xs - 1.0) < 1e-12) & (ys <= yc + 1e-12) & (ys >= yc - load_width - 1e-12))
        F[2 * load_nodes + 1] = -1.0 / load_nodes.size
        self.F = F[self.free]
        self.KE, Bc, D = q4_matrices(nu)
        self.SB = D @ (Bc / h)  # stress per unit modulus, from element displacements
        # assembly pattern on free dofs
        loc = self.map[self.edof]  # n x 8, -1 for fixed
        rows = np.repeat(loc, 8, axis=1).ravel()
        cols = np.tile(loc, (1, 8)).ravel()
        keep = (rows >= 0) & (cols >= 0)
        self._rows, self._cols, self._keep = rows[keep], cols[keep], keep
        self.loc = loc
        # density filter
        cx, cy = (self.ei + 0.5) * h, (self.ej + 0.5) * h
        from scipy.spatial import cKDTree

        tree = cKDTree(np.c_[cx, cy])
        pairs = tree.sparse_distance_matrix(tree, rmin * h, output_type="coo_matrix")
        W = sp.coo_matrix((rmin * h - pairs.data, (pairs.row, pairs.col)), shape=(n, n)).tocsr()  # with the diagonal
        self.H = sp.diags(1.0 / np.asarray(W.sum(axis=1)).ravel()) @ W
        self.H = self.H.tocsr()
        self.HT = self.H.T.tocsr()
        dist_load = np.hypot(cx - 1.0, cy - yc)
        self.cons = np.flatnonzero(dist_load > exclusion)
        self.m = self.cons.size
        self.centers = np.c_[cx, cy]
        self.n_solve = 0
        self.n_adjoint = 0
        self._x = None
        self._xj = None

    # ------------------------------------------------------------------ state
    def _state(self, x):
        x = np.asarray(x, float)
        if self._x is not None and np.array_equal(x, self._x):
            return
        rt = self.H @ x
        E = self.e_min + np.clip(rt, 0.0, None) ** self.p * (1.0 - self.e_min)
        vals = (E[:, None] * self.KE.ravel()[None, :]).ravel()[self._keep]
        nf = self.free.size
        K = sp.csc_matrix((vals, (self._rows, self._cols)), shape=(nf, nf))
        lu = splu(K, permc_spec="MMD_AT_PLUS_A")
        u = lu.solve(self.F)
        ue = np.where(self.loc >= 0, u[np.maximum(self.loc, 0)], 0.0)  # n x 8
        sig = ue @ self.SB.T  # n x 3, unit modulus
        vm = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", sig, V_VM, sig), 0.0))
        self.n_solve += 1
        self._x, self._rt, self._E, self._lu, self._u, self._ue, self._sig, self._vm = x.copy(), rt, E, lu, u, ue, sig, vm

    def volume(self, x):
        return float(np.mean(self.H @ np.asarray(x, float)))

    def volume_grad(self, x):
        return self.HT @ np.full(self.n, 1.0 / self.n)

    def compliance(self, x):
        self._state(x)
        return float(self.F @ self._u)

    def stress(self, x):
        """Relaxed von Mises stresses of all elements, divided by the limit."""
        self._state(x)
        return np.clip(self._rt, 0.0, None) ** self.q * self._vm / self.sigma_lim

    def constraints(self, x):
        return self.stress(x)[self.cons] - 1.0

    def _adjoint_parts(self, x):
        """A (m x free dofs: d stress / d u), R^T (n x free dofs: -(dK/drt) u) and the explicit term
        (cached for the current state: no new factorisation, no reassembly)."""
        self._state(x)
        if getattr(self, "_parts_of", None) is self._x:
            return self._parts
        rt = np.clip(self._rt, 1e-12, None)
        c = self.cons
        vm = np.maximum(self._vm[c], 1e-300)
        # d vm / d u_e = (V sig)^T SB / vm  (8 entries per constrained element)
        dvm = np.einsum("ij,jk,kl->il", self._sig[c], V_VM, self.SB) / vm[:, None]
        coef = rt[c] ** self.q / self.sigma_lim
        Arow = coef[:, None] * dvm  # m x 8
        loc = self.loc[c]
        keep = loc >= 0
        nf = self.free.size
        A = sp.csr_matrix((Arow[keep], (np.repeat(np.arange(self.m), 8).reshape(-1, 8)[keep], loc[keep])), shape=(self.m, nf))
        # R[:, j] = dE_j/drt_j * KE u_j on the free dofs of element j
        dE = self.p * rt ** (self.p - 1) * (1.0 - self.e_min)
        Rv = dE[:, None] * (self._ue @ self.KE.T)  # n x 8
        keepR = self.loc >= 0
        R = sp.csr_matrix((Rv[keepR], (self.loc[keepR], np.repeat(np.arange(self.n), 8).reshape(-1, 8)[keepR])), shape=(nf, self.n))
        expl = self.q * rt[c] ** (self.q - 1) * self._vm[c] / self.sigma_lim
        self._parts, self._parts_of = (A, R.T.tocsr(), expl, R.tocsr()), self._x
        return self._parts

    def jacobian(self, x):
        """Dense m x n Jacobian of :meth:`constraints` (adjoint method, ``m`` right-hand sides)."""
        A, RT, expl, _ = self._adjoint_parts(x)
        self.n_adjoint += 1
        c = self.cons
        Jrt = np.empty((self.m, self.n))
        AT = A.T.tocsc()
        for s in range(0, self.m, self.chunk):  # Lambda = K^-1 A^T in chunks of right-hand sides
            lam = self._lu.solve(AT[:, s:s + self.chunk].toarray())
            Jrt[s:s + self.chunk] = -(RT @ lam).T
        Jrt[np.arange(self.m), c] += expl
        return np.asarray((self.HT @ Jrt.T).T)  # chain rule through the filter: J_rho = J_rt H

    def vjp(self, x, w):
        """J^T w (one adjoint solve; w may be an m x k matrix: k right-hand sides at once)."""
        A, RT, expl, _ = self._adjoint_parts(x)
        self.n_adjoint += 1
        w = np.asarray(w, float)
        self.n_rhs = getattr(self, "n_rhs", 0) + (w.shape[1] if w.ndim == 2 else 1)
        lam = self._lu.solve(np.asarray(A.T @ w))
        g = -(RT @ lam)
        g[self.cons] += w * (expl[:, None] if w.ndim == 2 else expl)
        return self.HT @ g

    def jvp(self, x, v):
        """J v (one direct sensitivity solve with the current factorisation)."""
        A, _, expl, R = self._adjoint_parts(x)
        self.n_jvp = getattr(self, "n_jvp", 0) + 1
        self.n_rhs = getattr(self, "n_rhs", 0) + 1
        u = self.H @ v
        Jv = -(A @ self._lu.solve(R @ u))
        Jv += expl * u[self.cons]
        return Jv

    # ------------------------------------------- unified aggregation and relaxation (Verbart et al. 2017)
    def uar_local(self, x):
        """UAR local constraints rho~_e (sigma_e / sigma_lim - 1), sigma_e the solid von Mises stress."""
        self._state(x)
        rt = np.clip(self._rt, 0.0, None)[self.cons]
        return rt * (self._vm[self.cons] / self.sigma_lim - 1.0)

    def uar(self, x, P):
        """Lower-bound KS aggregate of :meth:`uar_local` (aggregation and relaxation at once)."""
        g = self.uar_local(x)
        gm = g.max()
        return np.array([gm + np.log(np.mean(np.exp(P * (g - gm)))) / P])

    def uar_jac(self, x, P):
        self._state(x)
        g = self.uar_local(x)
        w = np.exp(P * (g - g.max()))
        w /= w.sum()  # dG/dg_i
        c = self.cons
        rt = np.clip(self._rt, 1e-12, None)[c]
        vm = np.maximum(self._vm[c], 1e-300)
        # g_i = rt_i (vm_i / s - 1): d/du through vm, explicit d/drt_i = vm_i/s - 1
        A, RT, _, _ = self._adjoint_parts(x)
        # A holds rt^q / s * dvm/du: rescale rows to rt / s * dvm/du
        Ascale = sp.diags(rt / np.maximum(rt ** self.q, 1e-300)) @ A
        self.n_adjoint += 1
        lam = self._lu.solve(Ascale.T @ w)
        grad = -(RT @ lam)
        grad[c] += w * (vm / self.sigma_lim - 1.0)
        return (self.HT @ grad)[None, :]

    # ----------------------------- lower-bound KS of the qp constraints themselves (aggregation only)
    def ks(self, x, P):
        g = self.constraints(x)
        gm = g.max()
        return np.array([gm + np.log(np.mean(np.exp(P * (g - gm)))) / P])

    def ks_jac(self, x, P):
        g = self.constraints(x)
        w = np.exp(P * (g - g.max()))
        return self.vjp(x, w / w.sum())[None, :]
