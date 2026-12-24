r"""Family A: Vanderplaats' stepped cantilever (NASA NTRS 20020070545, section 4.6, listing 3).

Variables x = (b_1..b_N, h_1..h_N) [cm], segments numbered from the clamped end; tip load P.

    min sum b_i h_i l   s.t.  6 M_i / (b_i h_i^2 sigma) - 1 <= 0,  h_i - 20 b_i <= 0,  b_i >= 1,  h_i >= 5

with M_i the moment at the left end of segment i. ``deflection=True`` (A2) adds the exact tip deflection
of the stepped beam, sum_i C_i / (b_i h_i^3) <= ybar, which couples all segments.

In log variables both are convex (geometric programmes), so the reference optimum is global. It is
semi-analytic: for a given area a = b h, the largest admissible h (20 b or b = 1) is the best for the
stress and for the deflection, so each segment reduces to its area, and A2 to one scalar multiplier.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .problem import StructProblem

CONFIGS = {
    # validation: the published data; ybar = 2.5 cm is on the published figure, not in the published problem
    "vanderplaats": dict(P=50000.0, L=500.0, E=2.0e7, sigma=14000.0, ybar=2.5),
    # tuning: a shorter beam with a larger load (our choice)
    "short": dict(P=80000.0, L=300.0, E=2.0e7, sigma=14000.0, ybar=0.8),
}


class Cantilever(StructProblem):
    jac_is_sparse = True

    def __init__(self, N=50, config="vanderplaats", deflection=False):
        d = CONFIGS[config]
        self.N, self.n, self.defl = N, 2 * N, deflection
        self.m = N + int(deflection)
        super().__init__()
        self.l = d["L"] / N
        left = d["L"] - self.l * np.arange(N)  # distance from the left end of the segment to the load
        self.a = 6.0 * d["P"] * left / d["sigma"]  # stress row: a / (b h^2) - 1
        right = left - self.l
        self.C = 4.0 * d["P"] * (left**3 - right**3) / d["E"]  # P/(3 E I) with I = b h^3 / 12
        self.ybar, self.d = d["ybar"], d
        self.lb = np.r_[np.full(N, 1.0), np.full(N, 5.0)]
        self.ub = np.full(2 * N, np.inf)
        I = sp.identity(N, format="csr")
        self.A_ub, self.b_ub = sp.hstack([-20.0 * I, I], format="csr"), np.zeros(N)
        rng = np.random.default_rng(0)
        u = np.r_[np.full(N, 5.0), np.full(N, 60.0)]
        self.starts = {"uniform": u, "infeasible": np.r_[np.full(N, 2.0), np.full(N, 30.0)],
                       "random": u * np.exp(rng.uniform(-0.3, 0.3, 2 * N))}
        self.meta = dict(family="A2" if deflection else "A1", config=config, convexity="geometric programme",
                         loads=1, linear_rows=N)
        self.name = f"A{2 if deflection else 1}-{config}-n{self.n}"

    def _bh(self, x):
        return x[:self.N], x[self.N:]

    def _f(self, x):
        b, h = self._bh(x)
        return self.l * np.sum(b * h)

    def _g(self, x):
        b, h = self._bh(x)
        return self.l * np.r_[h, b]

    def tip(self, x):
        b, h = self._bh(x)
        return np.sum(self.C / (b * h**3))

    def _c(self, x):
        b, h = self._bh(x)
        c = self.a / (b * h * h) - 1.0
        return np.r_[c, self.tip(x) / self.ybar - 1.0] if self.defl else c

    def jac(self, x, count=True):
        self.counters["jac"] += int(count)
        b, h = self._bh(np.asarray(x))
        s = self.a / (b * h * h)
        J = sp.hstack([sp.diags(-s / b), sp.diags(-2.0 * s / h)], format="csr")
        if self.defl:
            t = self.C / (b * h**3) / self.ybar
            J = sp.vstack([J, sp.csr_matrix(np.r_[-t / b, -3.0 * t / h][None, :])], format="csr")
        return J

    def _jvp(self, x, V):
        return self.jac(x, False) @ V

    def _vjp(self, x, W):
        return self.jac(x, False).T @ W

    def row_types(self):
        return [("stress", 0, self.N)] + ([("deflection", self.N, self.m)] if self.defl else [])

    # -- reference
    def reference(self):
        """Global optimum: dict(x, value, lower_bound). The lower bound is the Lagrangian dual value."""
        def shape(a):  # tallest section of area a with h <= 20 b, b >= 1
            h = np.where(a >= 20.0, np.sqrt(20.0 * a), a)
            return a / h, h

        # smallest area: stress a_i <= b h^2 = a h(a), and h >= 5
        s1 = (self.a / np.sqrt(20.0)) ** (2.0 / 3.0)
        amin = np.maximum(np.where(s1 >= 20.0, s1, np.minimum(np.sqrt(self.a), 20.0)), 5.0)

        def area(lam):  # argmin l a + lam C / (a h^2): C/(20 a^2) above a = 20, C/a^3 below
            up = (lam * self.C / (10.0 * self.l)) ** (1.0 / 3.0)
            low = (3.0 * lam * self.C / self.l) ** 0.25
            return np.maximum(np.where(up >= 20.0, up, np.minimum(low, 20.0)), amin)

        x = np.r_[shape(amin)]
        lam = 0.0
        if self.defl and self.tip(x) > self.ybar:
            lo, hi = 0.0, 1.0
            while self.tip(np.r_[shape(area(hi))]) > self.ybar:
                lo, hi = hi, 4.0 * hi
            for _ in range(200):
                lam = 0.5 * (lo + hi)
                lo, hi = (lam, hi) if self.tip(np.r_[shape(area(lam))]) > self.ybar else (lo, lam)
            lam = hi
            x = np.r_[shape(area(lam))]
        value = float(self._f(x))
        return dict(x=x, value=value, lower_bound=value + lam * float(self.tip(x) - self.ybar) if lam else value,
                    kind="global", how="semi-analytic")
