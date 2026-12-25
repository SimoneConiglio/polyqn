r"""Family D: stiffened cover panels of a simplified wing box.

A box beam of half span 15 m is cut into N bays, and each cover (upper, lower) into Np panels across the
chord. A panel has three variables: skin thickness t, height h and thickness s of blade stiffeners of fixed
pitch b [mm]. x = (t, h, s), each block ordered bay, cover, chord. Units: N, mm; the objective is in kg.

Model (smeared stiffeners, webs and ribs not sized, no shear in the covers):

- panel area A = w (t + h s / b); beam theory in each bay, with the centroid and the inertia of all the
  panels (own inertia of a panel neglected): sigma = -M (z - z_c) / I. The panels of a bay are thus coupled;
- triangular lift, two load cases (+1 and -0.4), moment taken at the middle of each bay;
- "cantilever": statically determinate, the bays are coupled by the tip deflection limit only;
- "engine": cantilever with a weight at a third of the span, times the load factor of the case;
- "midspan": as "propped", with the support at half span;
- "propped": a rigid support at a quarter of the span. Its reaction comes from the compatibility equation (unit-load
  method) and depends on every variable: loads are redistributed between the bays.

Rows for each panel and load case, with sigma the stress (compression < 0):

- strength: +-sigma / 300 MPa - 1 <= 0;
- skin buckling between stiffeners, long simply supported plate: 4 pi^2 E / (12 (1 - nu^2)) (t / b)^2;
- stiffener buckling, long plate with one free edge: the same with 0.43 and (s / h)^2;
- column buckling between ribs (pin ended, stiffener and a skin width b): pi^2 E I_s / (A_s a^2).

These are the classical formulas of Timoshenko and Gere, Theory of Elastic Stability. Then two rows for each
load case limit the tip deflection. ``rules=True`` (Dr) adds linear design rules: h <= 12 s, s <= 2 t, and
a skin thickness step between consecutive bays of at most 2 mm per metre.
All data are our choices; they are plausible orders of magnitude, not those of an aircraft.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .problem import StructProblem

E, NU, RHO, SLIM = 7.0e4, 0.33, 2.7e-6, 300.0
SPAN, CHORD, PITCH, RIBS = 15000.0, 2000.0, 150.0, 600.0
LIFT, CASES = 9.2e5, np.array([1.0, -0.4])
# Limits for which strength or buckling and the tip deflection are active together at the optimum (n = 96).
# "midspan", "engine": 0.9 times the deflection at the optimum without limit (IPOPT), two digits.
WTIP = {"cantilever": 1250.0, "propped": 650.0, "midspan": 200.0, "engine": 1200.0}
PROP = {"propped": 1 / 4, "midspan": 1 / 2}  # position of the rigid support, fraction of the span
ENGINE = 1.5e5, 1 / 3  # weight, times the load factor of the case, and position
PLATE = np.pi**2 * E / (12 * (1 - NU**2))


class WingBox(StructProblem):
    def __init__(self, N=4, Np=4, config="cantilever", rules=False):
        if config not in WTIP or (config in PROP and N % 4):
            raise ValueError("config: cantilever, engine, or propped and midspan with a multiple of 4 bays")
        self.N, self.Np, self.L = N, Np, len(CASES)
        self.k = 2 * N * Np  # panels
        self.n, self.m = 3 * self.k, 5 * self.k * self.L + 2 * self.L
        super().__init__()
        self.l, self.w = SPAN / N, CHORD / Np
        y = (np.arange(N) + 0.5) * self.l
        depth = 700.0 - 400.0 * y / SPAN
        xi = 2 * (np.arange(Np) + 0.5) / Np - 1
        prof = np.r_[0.5 * (1 - 0.3 * xi**2), -0.5 * (1 - 0.5 * xi**2)]
        self.z = depth[:, None] * prof[None, :]  # N x 2 Np
        # lift per length 2 Q / S (1 - y / S): moment Q (S - y)^3 / (3 S^2)
        self.M0 = CASES[:, None] * LIFT * (SPAN - y) ** 3 / (3 * SPAN**2)
        if config == "engine":
            self.M0 = self.M0 - CASES[:, None] * ENGINE[0] * np.maximum(SPAN * ENGINE[1] - y, 0.0)
        self.mu = SPAN - y  # moment of a unit tip load
        self.mp = np.maximum(SPAN * PROP[config] - y, 0.0) if config in PROP else None
        self.wtip = WTIP[config]
        lo, hi = np.array([1.5, 15.0, 1.5]), np.array([30.0, 120.0, 30.0])
        self.lb, self.ub = np.repeat(lo, self.k), np.repeat(hi, self.k)
        one = lambda s: np.repeat(np.clip(s * np.array([4.0, 40.0, 4.0]), lo, hi), self.k)
        a, b = 0.4, 7.5
        if self._c(one(b)).max() > 0:
            raise ValueError("no feasible uniform design")
        for _ in range(50):
            q = 0.5 * (a + b)
            a, b = (a, q) if self._c(one(q)).max() <= 0 else (q, b)
        noise = np.exp(np.random.default_rng(0).uniform(-0.2, 0.2, self.n))
        self.starts = {"uniform": one(b), "infeasible": one(0.6 * b),
                       "random": np.clip(one(b) * noise, self.lb, self.ub)}
        if rules:
            I, O = sp.identity(self.k, format="csr"), sp.csr_matrix((self.k, self.k))
            D = (I[2 * Np:] - I[:-2 * Np]) if N > 1 else sp.csr_matrix((0, self.k))
            Z = sp.csr_matrix((D.shape[0], self.k))
            self.A_ub = sp.vstack([sp.hstack([O, I, -12.0 * I]), sp.hstack([-2.0 * I, O, I]),
                                   sp.hstack([D, Z, Z]), sp.hstack([-D, Z, Z])], format="csr")
            self.b_ub = np.r_[np.zeros(2 * self.k), np.full(2 * D.shape[0], 2e-3 * self.l)]
        self.meta = dict(family="Dr" if rules else "D", config=config, bays=N, panels=2 * Np, loads=self.L,
                         convexity="nonconvex", linear_rows=0 if self.A_ub is None else self.A_ub.shape[0])
        self.name = f"{self.meta['family']}-{config}-n{self.n}"
        self.counters.clear()

    def row_types(self):
        k = self.L * self.k
        return [("strength", 0, 2 * k), ("skin", 2 * k, 3 * k), ("stiffener", 3 * k, 4 * k), ("column", 4 * k, 5 * k),
                ("deflection", 5 * k, self.m)]

    def _split(self, x):
        return x[:self.k], x[self.k:2 * self.k], x[2 * self.k:]

    def _f(self, x):
        t, h, s = self._split(x)
        return RHO * self.l * self.w * np.sum(t + h * s / PITCH)

    def _dA(self, x):
        """dA/d(t, h, s) for each panel."""
        t, h, s = self._split(x)
        return self.w * np.array([np.ones(self.k), s / PITCH, h / PITCH])

    def _g(self, x):
        return RHO * self.l * self._dA(x).ravel()

    def _state(self, x):
        t, h, s = self._split(x)
        z, bay = self.z, lambda a: a.reshape(self.N, -1)
        A = bay(self.w * (t + h * s / PITCH))
        S0, S1 = A.sum(1), (A * z).sum(1)
        zc = S1 / S0
        phi = 1.0 / ((A * z * z).sum(1) - S1 * zc)
        M, D = self.M0.astype(phi.dtype), None
        if self.mp is not None:
            D = np.sum(self.mp**2 * phi)
            M = M - ((self.M0 * phi) @ self.mp / D)[:, None] * self.mp
        arm = z - zc[:, None]
        sig = -(M * phi)[:, :, None] * arm  # load, bay, panel
        tip = self.l / E * (M * phi) @ self.mu
        return dict(S0=S0, zc=zc, phi=phi, M=M, D=D, arm=arm, sig=sig, tip=tip)

    def _crit(self, x):
        """Critical stresses (3 x k) and their derivatives (3 x 3 variables x k)."""
        t, h, s = self._split(x)
        a1, a2, e = PITCH * t, h * s, 0.5 * (h + t)
        A, H = a1 + a2, a1 * a2 / (a1 + a2)
        J = PITCH * t**3 / 12 + s * h**3 / 12 + H * e * e
        dA = np.array([PITCH + 0 * t, s, h])
        # dH = (a2^2 da1 + a1^2 da2) / A^2
        dH = np.array([PITCH * a2**2, a1**2 * s, a1**2 * h]) / A**2
        dJ = np.array([PITCH * t * t / 4, s * h * h / 4, h**3 / 12]) + dH * e * e + np.array([H * e, H * e, 0 * t])
        c = np.pi**2 * E / RIBS**2
        skin, web = 4 * PLATE / PITCH**2, 0.43 * PLATE
        o = 0 * t
        val = np.array([skin * t * t, web * (s / h) ** 2, c * J / A])
        der = np.array([[2 * skin * t, o, o], [o, -2 * web * s * s / h**3, 2 * web * s / h**2],
                        c * (dJ / A - J * dA / A**2)])
        return val, der

    def _c(self, x):
        q = self._state(x)
        sig, tip = q["sig"].reshape(self.L, -1), q["tip"] / self.wtip
        cr = self._crit(x)[0]
        r = [sig / SLIM - 1, -sig / SLIM - 1] + [-sig / cr[i] - 1 for i in range(3)]
        return np.r_[np.array(r).ravel(), tip - 1, -tip - 1]  # row type, load, panel

    def _jvp(self, x, V):
        q, r = self._state(x), V.shape[1]
        V3, L, N = V.reshape(3, self.k, r), self.L, self.N
        z, zc, phi, M, arm = self.z, q["zc"], q["phi"], q["M"], q["arm"]
        dA = np.einsum("vk,vkr->kr", self._dA(x), V3).reshape(N, -1, r)
        d1 = np.einsum("ip,ipr->ir", arm, dA)  # dS1 - zc dS0
        dzc = d1 / q["S0"][:, None]
        dphi = -np.einsum("ip,ipr->ir", arm**2, dA) * (phi**2)[:, None]
        dMp = M[:, :, None] * dphi[None]  # d(M phi) = M dphi + phi dM
        if self.mp is not None:
            dR = -np.einsum("li,i,ir->lr", M, self.mp, dphi) / q["D"]
            dMp = dMp + np.einsum("lr,i->lir", dR, self.mp * phi)
        ds = (-dMp[:, :, None, :] * arm[None, :, :, None] + ((M * phi)[:, :, None] * dzc[None])[:, :, None, :])
        ds = ds.reshape(L, self.k, r)
        dt = self.l / E / self.wtip * np.einsum("lir,i->lr", dMp, self.mu)
        cr, der = self._crit(x)
        sig = q["sig"].reshape(L, -1)
        out = [ds / SLIM, -ds / SLIM]
        for i in range(3):
            dc = np.einsum("vk,vkr->kr", der[i], V3)
            out.append(-ds / cr[i][None, :, None] + (sig / cr[i] ** 2)[:, :, None] * dc[None])
        return np.vstack([np.array(out).reshape(-1, r), dt, -dt])

    def _vjp(self, x, W):
        q, r, L, N = self._state(x), W.shape[1], self.L, self.N
        phi, M, arm = q["phi"], q["M"], q["arm"]
        p = 5 * L * self.k
        Y = W[:p].reshape(5, L, self.k, r)
        yt = (W[p:p + L] - W[p + L:]) * self.l / E / self.wtip
        cr, der = self._crit(x)
        sig = q["sig"].reshape(L, -1)
        ys = (Y[0] - Y[1]) / SLIM
        out = np.zeros((3, self.k, r), np.result_type(Y, phi))
        for i in range(3):
            ys = ys - Y[2 + i] / cr[i][None, :, None]
            out += der[i][:, :, None] * np.einsum("lk,lkr->kr", sig / cr[i] ** 2, Y[2 + i])[None]
        ys = ys.reshape(L, N, -1, r)
        yMp = -np.einsum("lipr,ip->lir", ys, arm) + yt[:, None, :] * self.mu[None, :, None]
        yzc = np.einsum("lipr,li->ir", ys, M * phi)
        yphi = np.einsum("li,lir->ir", M, yMp)
        if self.mp is not None:
            yR = np.einsum("lir,i->lr", yMp, self.mp * phi)
            yphi = yphi - np.einsum("lr,li,i->ir", yR, M, self.mp) / q["D"]
        yA = arm[:, :, None] * (yzc / q["S0"][:, None])[:, None] - (arm**2)[:, :, None] * (yphi * (phi**2)[:, None])[:, None]
        out += self._dA(x)[:, :, None] * yA.reshape(self.k, r)[None]
        return out.reshape(self.n, r)
