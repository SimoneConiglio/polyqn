r"""Stress-based L-bracket with the unified aggregation and relaxation (UAR) of Verbart et al. (2017).

The set-up follows the thesis of S. Coniglio (2019), section 2.3 and appendix A1:

- the same mesh, supports and load as :mod:`lbracket` (load spread over 5 % of the side, as the
  thesis spreads it over 5 elements of 100);
- density filter then Heaviside projection (top88 ``ft = 3``):
  :math:`x_{phys} = 1 - e^{-\beta \tilde x} + \tilde x e^{-\beta}`, :math:`\tilde x = H x`;
- SIMP :math:`E = E_{\min} + x_{phys}^p (1 - E_{\min})`, :math:`E_{\min} = 10^{-9}`;
- microscopic von Mises stress :math:`\hat\sigma_i` (the stress of the full material, unit modulus);
- relaxed violations :math:`\bar g_i = x_{phys,i} (\hat\sigma_i / \sigma_{\lim} - 1)` aggregated by the
  lower-bound KS function :math:`G = \frac1P \ln(\frac1{N} \sum_i e^{P \bar g_i})`;
- problem :math:`\min \overline{x_{phys}}` s.t. :math:`G \le 0`, :math:`0 \le x \le 1`, from :math:`x = 1`.

One stress evaluation point per element (the centroid); elements within 0.08 of the load are left out,
as in :mod:`lbracket`.  Lengths are those of the unit square, so a thesis allowable of 1 (elements of
size 1 on a 100 x 100 grid) corresponds to :math:`\sigma = 100` here.

The gradient of :math:`G` costs one adjoint solve.  :class:`MMA` is a port of Svanberg's ``mmasub``
and ``subsolv`` (2007 version, "always accept"), with the maximum asymptote distance as a parameter
(10 by default in ``mmasub``, 0.1 in the thesis).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from lbracket import V_VM, LBracket


class UARBracket(LBracket):
    """The L-bracket with projection, SIMP continuation parameters and the UAR constraint."""

    def __init__(self, N: int = 100, sigma: float = 100.0, P: float = 16.0, beta: float = 1.0,
                 p: float = 1.0, **kw):
        super().__init__(N=N, sigma_lim=sigma, p=p, **kw)
        self.P, self.beta = P, beta

    # projection -----------------------------------------------------------------------------------
    def _proj(self, xt):
        b = self.beta
        return 1.0 - np.exp(-b * xt) + xt * np.exp(-b)

    def _dproj(self, xt):
        b = self.beta
        return b * np.exp(-b * xt) + np.exp(-b)

    def set(self, **kw):
        for k, v in kw.items():
            setattr(self, k if k != "sigma" else "sigma_lim", v)
        self._x = None

    # state ----------------------------------------------------------------------------------------
    def _state(self, x):
        x = np.asarray(x, float)
        if self._x is not None and np.array_equal(x, self._x):
            return
        xt = np.clip(self.H @ x, 0.0, 1.0)
        xp = self._proj(xt)
        E = self.e_min + xp ** self.p * (1.0 - self.e_min)
        vals = (E[:, None] * self.KE.ravel()[None, :]).ravel()[self._keep]
        nf = self.free.size
        K = sp.csc_matrix((vals, (self._rows, self._cols)), shape=(nf, nf))
        lu = splu(K, permc_spec="MMD_AT_PLUS_A")
        u = lu.solve(self.F)
        ue = np.where(self.loc >= 0, u[np.maximum(self.loc, 0)], 0.0)
        sig = ue @ self.SB.T
        vm = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", sig, V_VM, sig), 0.0))
        self.n_solve += 1
        self._x, self._xt, self._xp, self._lu, self._ue, self._sig, self._vm = x.copy(), xt, xp, lu, ue, sig, vm

    def physical(self, x):
        self._state(x)
        return self._xp

    def vol(self, x):
        xt = np.clip(self.H @ np.asarray(x, float), 0.0, 1.0)
        return float(np.mean(self._proj(xt)))

    def vol_grad(self, x):
        xt = np.clip(self.H @ np.asarray(x, float), 0.0, 1.0)
        return self.HT @ (self._dproj(xt) / self.n)

    def local(self, x):
        """Relaxed violations g_i on the constrained elements."""
        self._state(x)
        c = self.cons
        return self._xp[c] * (self._vm[c] / self.sigma_lim - 1.0)

    def sigma_max(self, x):
        """Largest relaxed stress x_phys * sigma_hat (the full-material stress where x_phys = 1)."""
        self._state(x)
        c = self.cons
        return float(np.max(self._xp[c] * self._vm[c]))

    def G(self, x):
        g = self.local(x)
        gm = g.max()
        return gm + np.log(np.mean(np.exp(self.P * (g - gm)))) / self.P

    def G_grad(self, x):
        g = self.local(x)
        w = np.exp(self.P * (g - g.max()))
        w /= w.sum()
        c = self.cons
        xp, vm, sig = self._xp, self._vm, self._sig
        # explicit part, d/dx_phys
        dxp = np.zeros(self.n)
        dxp[c] = w * (vm[c] / self.sigma_lim - 1.0)
        # through u: dG/du_e = w_i x_i / s * SB^T V sig_i / vm_i
        coef = w * xp[c] / self.sigma_lim / np.maximum(vm[c], 1e-300)
        due = coef[:, None] * ((sig[c] @ V_VM) @ self.SB)  # m x 8
        rhs = np.zeros(self.free.size)
        loc = self.loc[c]
        keep = loc >= 0
        np.add.at(rhs, loc[keep], due[keep])
        lam = self._lu.solve(rhs)  # K symmetric
        self.n_adjoint += 1
        le = np.where(self.loc >= 0, lam[np.maximum(self.loc, 0)], 0.0)
        dE = self.p * np.maximum(xp, 1e-300) ** (self.p - 1.0) * (1.0 - self.e_min)
        dxp -= dE * np.einsum("ij,jk,ik->i", le, self.KE, self._ue)
        return self.HT @ (self._dproj(self._xt) * dxp)


class MMA:
    """Svanberg's MMA (mmasub + subsolv, 2007), always-accept, for min f0 s.t. f_i <= 0, xmin <= x <= xmax.

    ``asymax`` is the largest distance of the asymptotes from the current point, as a fraction of
    ``xmax - xmin`` (10 in mmasub; the thesis uses 0.1). ``asymin`` is the smallest (0.01).
    """

    def __init__(self, n, m, xmin, xmax, move=0.5, asyinit=0.5, asyincr=1.2, asydecr=0.7,
                 asymax=10.0, asymin=0.01, albefa=0.1, raa0=1e-5, c=1000.0, d=1.0, init_move=None):
        self.n, self.m = n, m
        self.xmin, self.xmax = np.asarray(xmin, float) * np.ones(n), np.asarray(xmax, float) * np.ones(n)
        self.move, self.asyinit, self.asyincr, self.asydecr = move, asyinit, asyincr, asydecr
        self.asymax, self.asymin, self.albefa, self.raa0 = asymax, asymin, albefa, raa0
        self.init_move = init_move
        self.a0, self.a = 1.0, np.zeros(m)
        self.c, self.d = np.full(m, c), np.full(m, d)
        self.reset()

    def reset(self):
        self.k = 0
        self.xold1 = self.xold2 = None
        self.low = self.upp = None

    def step(self, xval, f0, df0, fval, dfdx):
        n, m = self.n, self.m
        xmin, xmax = self.xmin, self.xmax
        span = xmax - xmin
        self.k += 1
        if self.k <= 2 or self.xold2 is None:
            low = xval - self.asyinit * span
            upp = xval + self.asyinit * span
        else:
            zzz = (xval - self.xold1) * (self.xold1 - self.xold2)
            fac = np.ones(n)
            fac[zzz > 0] = self.asyincr
            fac[zzz < 0] = self.asydecr
            low = xval - fac * (self.xold1 - self.low)
            upp = xval + fac * (self.upp - self.xold1)
            low = np.clip(low, xval - self.asymax * span, xval - self.asymin * span)
            upp = np.clip(upp, xval + self.asymin * span, xval + self.asymax * span)
        move = self.move if (self.init_move is None or self.k > 2) else self.init_move
        alpha = np.maximum.reduce([low + self.albefa * (xval - low), xval - move * span, xmin])
        beta = np.minimum.reduce([upp - self.albefa * (upp - xval), xval + move * span, xmax])
        ux1, xl1 = upp - xval, xval - low
        ux2, xl2 = ux1**2, xl1**2
        xmami = np.maximum(span, 1e-5)
        p0 = np.maximum(df0, 0.0)
        q0 = np.maximum(-df0, 0.0)
        pq0 = 0.001 * (p0 + q0) + self.raa0 / xmami
        p0 = (p0 + pq0) * ux2
        q0 = (q0 + pq0) * xl2
        P = np.maximum(dfdx, 0.0)
        Q = np.maximum(-dfdx, 0.0)
        PQ = 0.001 * (P + Q) + self.raa0 / xmami[None, :]
        P = (P + PQ) * ux2[None, :]
        Q = (Q + PQ) * xl2[None, :]
        b = P @ (1.0 / ux1) + Q @ (1.0 / xl1) - fval
        if m == 1 and not np.any(self.a):
            x = _dual_m1(low, upp, alpha, beta, p0, q0, P[0], Q[0], b[0], self.c[0], self.d[0])
        else:
            x = _subsolv(m, n, 1e-9, low, upp, alpha, beta, p0, q0, P, Q, self.a0, self.a, b, self.c, self.d)
        self.xold2, self.xold1 = self.xold1, xval.copy()
        self.low, self.upp = low, upp
        return x


def _dual_m1(low, upp, alfa, beta, p0, q0, p1, q1, b, c, d):
    """The MMA subproblem with one constraint (a = 0), solved exactly through its concave dual.

    min sum (p0 + l p1)/(u - x) + (q0 + l q1)/(x - l) + c y + d y^2 / 2 - l (y + b), alfa <= x <= beta:
    x(l) in closed form, y(l) = max(0, (l - c) / d); the dual slope sum p1/(u-x) + q1/(x-l) - y - b is
    decreasing in l, and l* is found by bisection.  Same subproblem and solution as subsolv, much faster.
    """

    def x_of(lam):
        sp_, sq_ = np.sqrt(p0 + lam * p1), np.sqrt(q0 + lam * q1)
        return np.clip((sp_ * low + sq_ * upp) / (sp_ + sq_), alfa, beta)

    def slope(lam):
        x = x_of(lam)
        return float(np.sum(p1 / (upp - x) + q1 / (x - low))) - max(0.0, (lam - c) / d) - b

    if slope(0.0) <= 0.0:
        return x_of(0.0)
    lo, hi = 0.0, 1.0
    while slope(hi) > 0.0:
        lo, hi = hi, 2.0 * hi
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if slope(mid) > 0.0:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-14 * hi:
            break
    return x_of(0.5 * (lo + hi))


def _subsolv(m, n, epsimin, low, upp, alfa, beta, p0, q0, P, Q, a0, a, b, c, d):
    """Svanberg's primal-dual interior point for the MMA subproblem (subsolv.m)."""
    een, eem = np.ones(n), np.ones(m)
    epsi = 1.0
    x = 0.5 * (alfa + beta)
    y, z, lam = eem.copy(), 1.0, eem.copy()
    xsi = np.maximum(een / (x - alfa), een)
    eta = np.maximum(een / (beta - x), een)
    mu = np.maximum(eem, 0.5 * c)
    zet, s = 1.0, eem.copy()
    while epsi > epsimin:
        epsvecn, epsvecm = epsi * een, epsi * eem
        ux1, xl1 = upp - x, x - low
        ux2, xl2 = ux1**2, xl1**2
        uxinv1, xlinv1 = 1 / ux1, 1 / xl1
        plam = p0 + P.T @ lam
        qlam = q0 + Q.T @ lam
        gvec = P @ uxinv1 + Q @ xlinv1
        dpsidx = plam / ux2 - qlam / xl2
        rex = dpsidx - xsi + eta
        rey = c + d * y - mu - lam
        rez = a0 - zet - a @ lam
        relam = gvec - a * z - y + s - b
        rexsi = xsi * (x - alfa) - epsvecn
        reeta = eta * (beta - x) - epsvecn
        remu = mu * y - epsvecm
        rezet = zet * z - epsi
        res = lam * s - epsvecm
        residu = np.concatenate([rex, rey, [rez], relam, rexsi, reeta, remu, [rezet], res])
        residunorm = np.linalg.norm(residu)
        residumax = np.max(np.abs(residu))
        ittt = 0
        while residumax > 0.9 * epsi and ittt < 200:
            ittt += 1
            ux1, xl1 = upp - x, x - low
            ux2, xl2 = ux1**2, xl1**2
            ux3, xl3 = ux1 * ux2, xl1 * xl2
            uxinv1, xlinv1 = 1 / ux1, 1 / xl1
            uxinv2, xlinv2 = 1 / ux2, 1 / xl2
            plam = p0 + P.T @ lam
            qlam = q0 + Q.T @ lam
            gvec = P @ uxinv1 + Q @ xlinv1
            GG = P * uxinv2[None, :] - Q * xlinv2[None, :]
            dpsidx = plam / ux2 - qlam / xl2
            delx = dpsidx - epsvecn / (x - alfa) + epsvecn / (beta - x)
            dely = c + d * y - lam - epsvecm / y
            delz = a0 - a @ lam - epsi / z
            dellam = gvec - a * z - y - b + epsvecm / lam
            diagx = 2 * (plam / ux3 + qlam / xl3) + xsi / (x - alfa) + eta / (beta - x)
            diagxinv = 1 / diagx
            diagy = d + mu / y
            diagyinv = 1 / diagy
            diaglam = s / lam
            diaglamyi = diaglam + diagyinv
            # m < n: solve the (m+1) system
            blam = dellam + dely / diagy - GG @ (delx / diagx)
            bb = np.concatenate([blam, [delz]])
            Alam = np.diag(diaglamyi) + (GG * diagxinv[None, :]) @ GG.T
            AA = np.block([[Alam, a[:, None]], [a[None, :], np.array([[-zet / z]])]])
            solut = np.linalg.solve(AA, bb)
            dlam = solut[:m]
            dz = solut[m]
            dx = -delx / diagx - (GG.T @ dlam) / diagx
            dy = -dely / diagy + dlam / diagy
            dxsi = -xsi + epsvecn / (x - alfa) - (xsi * dx) / (x - alfa)
            deta = -eta + epsvecn / (beta - x) + (eta * dx) / (beta - x)
            dmu = -mu + epsvecm / y - (mu * dy) / y
            dzet = -zet + epsi / z - zet * dz / z
            ds = -s + epsvecm / lam - (s * dlam) / lam
            xx = np.concatenate([y, [z], lam, xsi, eta, mu, [zet], s])
            dxx = np.concatenate([dy, [dz], dlam, dxsi, deta, dmu, [dzet], ds])
            stepxx = -1.01 * dxx / xx
            stmxx = np.max(stepxx)
            stepalfa = -1.01 * dx / (x - alfa)
            stmalfa = np.max(stepalfa)
            stepbeta = 1.01 * dx / (beta - x)
            stmbeta = np.max(stepbeta)
            stmalbe = max(stmalfa, stmbeta)
            stmalbexx = max(stmalbe, stmxx)
            stminv = max(stmalbexx, 1.0)
            steg = 1.0 / stminv
            xold, yold, zold, lamold = x, y, z, lam
            xsiold, etaold, muold, zetold, sold = xsi, eta, mu, zet, s
            itto = 0
            resinew = 2 * residunorm
            while resinew > residunorm and itto < 30:
                itto += 1
                x = xold + steg * dx
                y = yold + steg * dy
                z = zold + steg * dz
                lam = lamold + steg * dlam
                xsi = xsiold + steg * dxsi
                eta = etaold + steg * deta
                mu = muold + steg * dmu
                zet = zetold + steg * dzet
                s = sold + steg * ds
                ux1, xl1 = upp - x, x - low
                ux2, xl2 = ux1**2, xl1**2
                uxinv1, xlinv1 = 1 / ux1, 1 / xl1
                plam = p0 + P.T @ lam
                qlam = q0 + Q.T @ lam
                gvec = P @ uxinv1 + Q @ xlinv1
                dpsidx = plam / ux2 - qlam / xl2
                rex = dpsidx - xsi + eta
                rey = c + d * y - mu - lam
                rez = a0 - zet - a @ lam
                relam = gvec - a * z - y + s - b
                rexsi = xsi * (x - alfa) - epsvecn
                reeta = eta * (beta - x) - epsvecn
                remu = mu * y - epsvecm
                rezet = zet * z - epsi
                res = lam * s - epsvecm
                residu = np.concatenate([rex, rey, [rez], relam, rexsi, reeta, remu, [rezet], res])
                resinew = np.linalg.norm(residu)
                steg = steg / 2
            if resinew > residunorm:  # no decrease even with a tiny step: stalled at this epsi
                x, y, z, lam = xold, yold, zold, lamold
                xsi, eta, mu, zet, s = xsiold, etaold, muold, zetold, sold
                break
            residunorm = resinew
            residumax = np.max(np.abs(residu))
            steg = 2 * steg
        epsi = 0.1 * epsi
    return x
