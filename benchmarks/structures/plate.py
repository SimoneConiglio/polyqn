r"""Family C: square plate under uniform pressure, one thickness and one von Mises row per element.

After the clamped plate of Arreckx, Lambe, Martins and Orban (GERAD G-2014-71, section 3.3): pressure
0.40 MPa, 320 x 320 mm, one quarter modelled, initial thickness 5 mm. The report gives neither the
material nor the thickness bounds, nor whether 320 mm is the side of the plate or of the quarter: we
take E = 70 GPa, nu = 0.3, a limit of 300 MPa, 1 <= t <= 20 mm, and 320 mm for the whole plate. The element
also differs (theirs: third-order shell): 12-dof ACM Kirchhoff rectangle, stress at the element centre
on the surface. Values are therefore not comparable with theirs.

    min mean(t) / 5 mm   s.t.  sigma_vm,e(t) / 300 MPa - 1 <= 0,  1 <= t_e <= 20.

``slope`` (Cs) adds the linear rows |t_i - t_j| <= slope * h between neighbours.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .fe import LinearFE

EY, NU, PRESSURE, SIDE, SLIM, TREF = 7.0e4, 0.3, 0.40, 320.0, 300.0, 5.0
# supports of the edges x = 0 and y = 0 (and, by symmetry, of the opposite ones)
EDGES = {"clamped": ("clamped", "clamped"), "simple": ("simple", "simple"), "mixed": ("clamped", "simple"),
         "strip": ("clamped", "free")}
VM = np.array([[1.0, -0.5, 0.0], [-0.5, 1.0, 0.0], [0.0, 0.0, 3.0]])


def acm(h):
    """Square ACM element of side h: stiffness and load per unit t^3 and pressure; centre curvatures.
    Dofs (w, w_x, w_y) at (0,0), (h,0), (h,h), (0,h)."""
    P = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3), (3, 1), (1, 3)]

    def mono(x, y, dx=0, dy=0):
        def d(p, z, k):
            c = 1.0
            for i in range(k):
                c *= p - i
            return c * z ** (p - k) if p >= k else 0.0

        return np.array([d(p, x, dx) * d(q, y, dy) for p, q in P])

    pts = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]  # unit square, then scaling of the rotations
    A = np.array([r for p in pts for r in (mono(*p), mono(*p, 1, 0), mono(*p, 0, 1))])
    N = np.linalg.inv(A) @ np.diag(np.tile([1.0, h, h], 4))
    B = lambda x, y: -np.array([mono(x, y, 2, 0), mono(x, y, 0, 2), 2.0 * mono(x, y, 1, 1)]) @ N / h**2
    D = EY / (1 - NU**2) * np.array([[1, NU, 0], [NU, 1, 0], [0, 0, (1 - NU) / 2]])
    g, w = np.polynomial.legendre.leggauss(4)
    g, w = (g + 1) / 2, w / 2
    K = sum(wi * wj * h * h * B(x, y).T @ (D / 12.0) @ B(x, y) for x, wi in zip(g, w) for y, wj in zip(g, w))
    F = sum(wi * wj * h * h * mono(x, y) @ N for x, wi in zip(g, w) for y, wj in zip(g, w))
    return K, F, D @ B(0.5, 0.5) / 2.0  # surface stress = t * S u_e


class Plate(LinearFE):
    def __init__(self, N=10, support="clamped", slope=None):
        self.N, self.n, self.m, self.L = N, N * N, N * N, 1
        super().__init__()
        self.h = h = SIDE / 2 / N
        I, J = [a.ravel() for a in np.meshgrid(np.arange(N), np.arange(N), indexing="ij")]
        node = lambda i, j: i * (N + 1) + j
        en = np.c_[node(I, J), node(I + 1, J), node(I + 1, J + 1), node(I, J + 1)]
        dof = (3 * en[:, :, None] + np.arange(3)).reshape(self.n, 12)
        Ii, Jj = [a.ravel() for a in np.meshgrid(np.arange(N + 1), np.arange(N + 1), indexing="ij")]
        fix = np.zeros((len(Ii), 3), bool)  # supports at x = 0 and y = 0, symmetry at x = N h and y = N h
        ex, ey = EDGES[support]
        if ex != "free":
            fix[Ii == 0, 0] = fix[Ii == 0, 2] = True  # deflection and tangential slope of a supported edge
        if ey != "free":
            fix[Jj == 0, 0] = fix[Jj == 0, 1] = True
        fix[Ii == 0, 1] |= ex == "clamped"
        fix[Jj == 0, 2] |= ey == "clamped"
        fix[Ii == N, 1] = fix[Jj == N, 2] = True
        num = np.full(fix.size, -1)
        fr = np.flatnonzero(~fix.ravel())
        num[fr] = np.arange(len(fr))
        K, Fe, self.S = acm(h)
        F = np.zeros(fix.size)
        np.add.at(F, dof.ravel(), np.tile(PRESSURE * Fe, self.n))
        self._setup(num[dof], np.broadcast_to(K, (self.n, 12, 12)), F[fr][:, None])
        self.wc = num[3 * node(N, N)]  # deflection at the centre of the plate
        self.lb, self.ub = np.full(self.n, 1.0), np.full(self.n, 20.0)
        t = np.sqrt(self._c(np.ones(self.n)).max() + 1.0)  # uniform plate at the stress limit
        rng = np.random.default_rng(0)
        self.starts = {"uniform": np.full(self.n, t), "infeasible": np.full(self.n, TREF),
                       "random": np.clip(t * np.exp(rng.uniform(-0.3, 0.3, self.n)), 1.0, 20.0)}
        for i in range(2, 9):  # C and Cs have several local minima: ten starts in all
            rng = np.random.default_rng(i)
            self.starts[f"random{i}"] = np.clip(t * np.exp(rng.uniform(-0.3, 0.3, self.n)), 1.0, 20.0)
        if slope is not None:
            e = np.arange(self.n).reshape(N, N)
            p = np.r_[np.c_[e[:-1].ravel(), e[1:].ravel()], np.c_[e[:, :-1].ravel(), e[:, 1:].ravel()]]
            r = np.arange(len(p))
            A = sp.csr_matrix((np.r_[np.ones(len(p)), -np.ones(len(p))], (np.r_[r, r], p.T.ravel())),
                              shape=(len(p), self.n))
            self.A_ub, self.b_ub = sp.vstack([A, -A], format="csr"), np.full(2 * len(p), slope * h)
        self.meta = dict(family="Cs" if slope is not None else "C", config=support, slope=slope, loads=1, dofs=self.nd,
                         convexity="nonconvex", linear_rows=0 if self.A_ub is None else self.A_ub.shape[0])
        self.name = f"{self.meta['family']}-{support}-n{self.n}"
        self.counters.clear()

    def _s(self, x):
        return x**3

    def _ds(self, x):
        return 3.0 * x * x

    def _f(self, x):
        return np.sum(x) / (self.n * TREF)

    def _g(self, x):
        return np.full(self.n, 1.0 / (self.n * TREF))

    def _vm(self, x):
        self._state(x)
        s = self._ue[:, :, 0] @ self.S.T / SLIM  # per unit thickness
        v = np.sqrt(np.einsum("ei,ij,ej->e", s, VM, s) + 1e-12)  # smooth at zero stress; 5e-13 at the limit
        return s, v

    def _c(self, x):
        return x * self._vm(x)[1] - 1.0

    def _jvp(self, x, V):
        s, v = self._vm(x)
        due = self._elem(self._du(V)[0])
        a = (s @ VM / v[:, None]) @ (self.S / SLIM)  # dv/du_e
        return v[:, None] * V + x[:, None] * np.einsum("ea,eac->ec", a, due)

    def _vjp(self, x, W):
        s, v = self._vm(x)
        a = (s @ VM / v[:, None]) @ (self.S / SLIM) * x[:, None]
        A = sp.csc_matrix((a.ravel()[self._keep], self._gind, self._gptr), shape=(self.nd, self.n))
        return v[:, None] * W + self._adj([A @ W])
