"""python -m pytest benchmarks/structures/test_structures.py"""

import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from structures import FAMILIES, kkt_residual, load  # noqa: E402
from structures.beam import Cantilever  # noqa: E402
from structures.plate import EY, NU, PRESSURE, SIDE, Plate  # noqa: E402
from structures.truss import Truss  # noqa: E402
from structures.wingbox import E as EW, SPAN, WingBox  # noqa: E402

SPLITS = ("tuning", "validation")
HOLD = [(f, s) for f in ("B1", "B1v", "B2", "B3", "C", "Cs", "D", "Dr") for s in ("holdout1", "holdout2")]
PAIRS = [(f, s) for f in FAMILIES for s in SPLITS] + HOLD
HIDDEN = [f for f in FAMILIES if f not in ("B1v", "B2", "B3", "C", "D")]


@pytest.mark.parametrize("fam,split,hidden", [(f, s, False) for f, s in PAIRS] + [(f, s, True) for f, s in PAIRS if f in HIDDEN])
def test_derivatives(fam, split, hidden):
    p = load(fam, "S", split, hidden)
    rng = np.random.default_rng(1)
    x = p.starts["random"]
    v = rng.standard_normal(p.n)
    e = 1e-30
    z = x + 1j * e * v
    g = p.grad(x)
    assert np.imag(p.f(z)) / e == pytest.approx(g @ v, rel=1e-9)
    if p.m:
        Jv = p.jvp(x, v)
        np.testing.assert_allclose(np.imag(p.c(z)) / e, Jv, atol=1e-9 * np.abs(Jv).max())
        W = rng.standard_normal((p.m, 3))
        JW = p.vjp(x, W)
        np.testing.assert_allclose(v @ JW, Jv @ W, rtol=1e-8)
        np.testing.assert_allclose(p.vjp(x, W[:, 0]), JW[:, 0], atol=1e-9 * np.abs(JW).max())
        J = p.jac(x)
        np.testing.assert_allclose(J @ v, Jv, atol=1e-9 * np.abs(Jv).max())
        # and central differences, independent of the complex arithmetic
        t = 1e-6
        fd = (p.c(x + t * v * x) - p.c(x - t * v * x)) / (2 * t)
        ref = p.jvp(x, v * x)
        np.testing.assert_allclose(fd, ref, atol=1e-5 * np.abs(ref).max())


@pytest.mark.parametrize("fam,split", PAIRS)
def test_starts(fam, split):
    p = load(fam, "S", split)
    assert p.violation(p.starts["uniform"]) <= 1e-9
    assert p.violation(p.starts["infeasible"]) > 1e-2
    x = p.x0
    p.counters.clear()
    p.f(x), p.grad(x), p.c(x)
    assert p.counters["factor"] <= 1


@pytest.mark.parametrize("fam", ["B2", "C"])
def test_state_cache(fam):
    """Going back to a recent point costs no factorisation and gives the same values."""
    p, q = load(fam), load(fam)
    a, b = p.starts["uniform"], p.starts["random"]
    w = np.random.default_rng(0).standard_normal(p.m)
    p.counters.clear()
    p.c(a), p.c(b), p.vjp(a, w), p.vjp(b, w)
    assert p.counters["factor"] == 2
    np.testing.assert_array_equal(p.c(a), q.c(a))
    np.testing.assert_array_equal(p.vjp(b, w), q.vjp(b, w))


def test_beam_theory():
    """Without the bounds on b and h the published continuous optimum is 53,714."""
    d = Cantilever(5).d
    theory = 12 * (6 * d["P"] / (400 * d["sigma"])) ** (2 / 3) * d["L"] ** (5 / 3)
    assert theory == pytest.approx(53713.9, abs=0.1)
    p = Cantilever(20000)
    p.lb = 0 * p.lb
    s = (p.a / np.sqrt(20.0)) ** (2 / 3)
    assert p.l * s.sum() == pytest.approx(theory, rel=1e-4)
    assert p.reference()["value"] >= p.l * s.sum() - 1e-6  # the bounds can only increase it


def test_beam_deflection_recursion():
    """The closed form against the recursion of listing 3."""
    p = Cantilever(37, deflection=True)
    x = p.starts["random"]
    b, h = p._bh(x)
    P, E, L, l = p.d["P"], p.d["E"], p.d["L"], p.l
    y = yp = al = 0.0
    for i in range(p.N):
        I = b[i] * h[i] ** 3 / 12
        al += l
        y += 0.5 * P * l * l * (L - al + 2 * l / 3) / (E * I) + yp * l
        yp += P * l * (L + 0.5 * l - al) / (E * I)
    assert p.tip(x) == pytest.approx(y, rel=1e-12)


@pytest.mark.parametrize("fam", ["A1", "A2"])
@pytest.mark.parametrize("split", SPLITS)
def test_beam_reference(fam, split):
    for size in ("S", "M", "L"):
        p = load(fam, size, split)
        r = p.reference()
        assert p.violation(r["x"]) <= 1e-10
        assert r["value"] == pytest.approx(r["lower_bound"], rel=1e-9)
        if fam == "A2":
            assert p.c(r["x"])[-1] > -1e-9  # the deflection limit is active
        if size == "S":
            assert kkt_residual(p, r["x"]) < 1e-6


def test_truss_statics():
    """Two-bar check of the stiffness: equilibrium residual, and energy = work of the load."""
    p = Truss(4, kind="B2", config="bridge")
    x = p.starts["random"]
    p._state(x)
    q = p._sig() * x[:, None]
    Be = p._BT().multiply((p.len / 1000.0)[:, None]).T
    np.testing.assert_allclose(Be @ q, p.F, atol=1e-9)
    np.testing.assert_allclose((q**2 * (p.len / x)[:, None]).sum(0) / 1000.0, (p.F * p.U).sum(0), rtol=1e-9)


@pytest.mark.parametrize("fam", ["B1", "B1v"])
@pytest.mark.parametrize("split", SPLITS)
def test_truss_reference(fam, split):
    p = load(fam, "S", split)
    r = p.reference()
    assert p.violation(r["x"]) <= 1e-9
    assert r["value"] == pytest.approx(r["lower_bound"], rel=1e-6)
    assert kkt_residual(p, r["x"]) < 1e-3
    assert kkt_residual(p, p.starts["random"]) > 1e-2
    s = p.reference("scs", 1e-7)
    assert s["value"] == pytest.approx(r["value"], rel=1e-4)


@pytest.mark.parametrize("support,w,m", [("clamped", 0.00126, 0.0513), ("simple", 0.00406, 0.0479)])
def test_plate_series(support, w, m):
    """Timoshenko: deflection at the centre, and bending moment (mid-edge if clamped, centre if simple)."""
    p = Plate(40, support)
    t = 5.0
    x = np.full(p.n, t)
    v = p._vm(x)[1] * t * 300.0
    D = EY * t**3 / 12 / (1 - NU**2)
    assert abs(p.U[p.wc, 0]) == pytest.approx(w * PRESSURE * SIDE**4 / D, rel=0.01)
    M = m * PRESSURE * SIDE**2
    vm = 6 * M / t**2 * (np.sqrt(1 - NU + NU**2) if support == "clamped" else 1.0)
    if support == "clamped":  # stresses are at the element centres: quadratic extrapolation to the edge
        v0, v1, v2 = (v[i * p.N + p.N - 1] for i in range(3))
        got = 1.875 * v0 - 1.25 * v1 + 0.375 * v2
    else:
        got = v[-1]
    assert got == pytest.approx(vm, rel=0.01)


@pytest.mark.parametrize("config", ["cantilever", "propped"])
def test_wingbox_beam(config):
    """Moments and tip deflection against an independent beam model (cubic elements, exact nodal loads)."""
    p = WingBox(60, 2, config)
    q = p._state(p.starts["uniform"] * np.repeat(np.linspace(1.3, 1.0, 60), 4)[None].repeat(3, 0).ravel())
    N, l = p.N, p.l
    K, F = np.zeros((2 * N + 2,) * 2), np.zeros(2 * N + 2)
    ke = np.array([[12, 6 * l, -12, 6 * l], [6 * l, 4 * l * l, -6 * l, 2 * l * l],
                   [-12, -6 * l, 12, -6 * l], [6 * l, 2 * l * l, -6 * l, 4 * l * l]]) / l**3
    g, w = np.polynomial.legendre.leggauss(4)
    for i in range(N):
        d = slice(2 * i, 2 * i + 4)
        K[d, d] += EW / q["phi"][i] * ke
        for s, ws in zip((g + 1) / 2, w / 2):
            load = 2 * 9.2e5 / SPAN * (1 - (i + s) * l / SPAN)
            F[d] += ws * l * load * np.array([1 - 3 * s**2 + 2 * s**3, l * (s - 2 * s**2 + s**3),
                                              3 * s**2 - 2 * s**3, l * (s**3 - s**2)])
    free = np.setdiff1d(np.arange(2 * N + 2), [0, 1] + ([N // 2] if config == "propped" else []))
    u = np.zeros(2 * N + 2)
    u[free] = np.linalg.solve(K[np.ix_(free, free)], F[free])
    assert q["tip"][0] == pytest.approx(u[-2], rel=5e-3)
    i = np.arange(N)
    mid = EW / q["phi"] * (u[2 * i + 3] - u[2 * i + 1]) / l  # mean moment of each bay
    np.testing.assert_allclose(q["M"][0], mid, atol=2e-3 * np.abs(mid).max())


def test_wingbox_equilibrium():
    """The stresses balance the moment, without axial force."""
    p = WingBox(4, 5, "propped")
    x = p.starts["random"]
    q = p._state(x)
    t, h, s = p._split(x)
    A = (p.w * (t + h * s / 150.0)).reshape(p.N, -1)
    np.testing.assert_allclose((q["sig"] * A).sum(2), 0.0, atol=1e-6)
    np.testing.assert_allclose(-(q["sig"] * A * p.z).sum(2), q["M"], rtol=1e-9)


def test_mma_dual():
    """The dual solver of the MMA subproblem against the interior point of the thesis code."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lbracket"))
    from structures.matrixfree import mma_dual
    from thesis import _subsolv

    rng = np.random.default_rng(3)
    for m in (1, 2, 5):
        for shift in (0.5, 0.0, -0.5, -20.0):  # slack, active, then unreachable in the box
            n = 40
            x = rng.uniform(0.2, 0.8, n)
            low, upp, alfa, beta = x - 0.5, x + 0.5, x - 0.2, x + 0.2
            p0, q0 = rng.uniform(0.01, 0.05, n), rng.uniform(0.1, 0.5, n)
            P, Q = rng.uniform(0.1, 1.0, (m, n)), rng.uniform(0.0, 0.1, (m, n))
            b = P @ (1 / (upp - x)) + Q @ (1 / (x - low)) + shift
            c, d = np.full(m, 1000.0), np.ones(m)
            y = mma_dual(low, upp, alfa, beta, p0, q0, P, Q, b, c, d)
            z = _subsolv(m, n, 1e-9, low, upp, alfa, beta, p0, q0, P, Q, 1.0, np.zeros(m), b, c, d)
            np.testing.assert_allclose(y, z, atol=1e-6)


@pytest.mark.parametrize("fam", FAMILIES)
def test_row_types(fam):
    p = load(fam)
    if p.m:
        t = p.row_types()
        assert t[0][1] == 0 and t[-1][2] == p.m and all(a[2] == b[1] for a, b in zip(t, t[1:]))


@pytest.mark.parametrize("family,split", [(f, s) for f, s in PAIRS if f in ("B2", "B3", "C", "Cs", "B2sym")])
def test_sand_form(family, split):
    """At the true displacements: equilibrium holds, the rows are those of the problem; derivatives by complex steps."""
    from structures.reference_runs import Sand, two_sided

    p = load(family, "S", split)
    x = p.starts["random"]
    q = Sand(p, x)
    c, N = q.constraints(q.z0), p.nd * p.L
    A, lo, hi = two_sided(p)
    if family == "Cs":
        y = x + 0.3 * np.random.default_rng(4).standard_normal(p.n)
        assert np.isclose(np.max(p.A_ub @ y - p.b_ub), np.max(np.maximum(A @ y - hi, lo - A @ y)))
    k = len(c) - A.shape[0]
    assert np.allclose(c[k:], A @ x) and np.array_equal(q.cl[k:], lo) and np.array_equal(q.cu[k:], hi)
    c_all, c = c, c[:k]
    assert np.abs(c[:N]).max() < 1e-9
    if family in ("C", "Cs"):
        assert np.allclose(c[N:], p.c(x), atol=1e-10)
    else:
        n = p.n * p.L
        both = np.r_[c[N:N + n] - 1, -c[N:N + n] - 1, c[N + n:]]
        assert np.allclose(both, p.c(x)[:len(both)], atol=1e-9)
        assert np.allclose(q.ub[p.n:][q.ub[p.n:] < np.inf] * q.us, p.ubar) and np.sum(q.ub < np.inf) == p.L**2
    rng = np.random.default_rng(3)
    z = q.z0 * rng.uniform(0.9, 1.1, len(q.z0))
    d, y, h = rng.standard_normal(len(z)), rng.standard_normal(len(c_all)), 1e-20j
    J = lambda z: sp.csr_matrix((q.jacobian(z), (q.jr, q.jc)), shape=(len(c_all), len(z)))
    r = q.constraints(z + h * d).imag / 1e-20
    assert np.allclose(J(z) @ d, r, atol=1e-10 * np.abs(r).max())
    H = sp.csr_matrix((q.hessian(z, y, 1.0), (q.hr, q.hc)), shape=(len(z),) * 2)
    H = H + sp.tril(H, -1).T
    r = (J(z + h * d).T @ y).imag / 1e-20
    assert np.allclose(H @ d, r, atol=1e-9 * np.abs(r).max())


def test_homeoqn_versions():
    """The patch with max_step=None changes nothing; with it, no iterate moves further than the limit."""
    from structures.homeo import Adapter, max_step, module

    p = load("D", "S", "tuning")
    runs = []
    for patched, kw in ((False, {}), (True, {}), (True, dict(max_step=0.1 * max_step(p)))):
        a, xs = Adapter(p, p.x0), []
        seen = a._seen
        a._seen = lambda x: (xs.append(np.array(x)), seen(x))
        runs.append((module(patched).homeo_nl(a, a, max_eval=40, tol=1e-7, ctol=1e-6, **kw), xs))
    assert np.array_equal(runs[0][0]["x"], runs[1][0]["x"]) and runs[0][0]["nfev"] == runs[1][0]["nfev"]
    steps = np.abs(np.diff(runs[2][1], axis=0)) / (0.1 * max_step(p))
    assert steps.max() <= 1 + 1e-6


def test_ipopt_lbfgs():
    """The entries left out are zero, the optimum is found, and the time limit holds (the process is killed)."""
    pytest.importorskip("cyipopt")
    from structures.ipopt_lbfgs import ipopt_lbfgs, structure

    p = load("D", "S", "validation")
    r, c, zero = structure(p)
    assert len(r) < 0.5 * p.n * p.m and np.abs(p.jac(p.starts["random"])[zero]).max() < 1e-12
    x, msg = ipopt_lbfgs(p, p.x0, 30.0)
    assert p.violation(x) <= 1e-6 and abs(p.f(x) / 444.0790966 - 1) < 1e-5
    p = load("B2", "M", "validation")
    x, msg = ipopt_lbfgs(p, p.x0, 2.0)
    assert msg == "time limit" and 2.0 <= p.info["wall"] < 2.5 and np.all(np.isfinite(x))


def test_holdout_models(monkeypatch):
    """Independent checks of the configurations added: mixed plate against Timoshenko's coefficient, strip with nu = 0
    against the clamped beam, wing box with a weight against statics, support at half span: no deflection there."""
    from structures import plate

    def w(support):
        p = Plate(10, support)
        p._state(np.full(p.n, 5.0))
        return abs(p.U[p.wc, 0])

    assert w("mixed") == pytest.approx(0.00192 * PRESSURE * SIDE**4 / (EY * 125.0 / 12 / (1 - NU**2)), rel=0.01)
    monkeypatch.setattr(plate, "NU", 0.0)
    assert w("strip") == pytest.approx(PRESSURE * SIDE**4 / 384 / (EY * 125.0 / 12), rel=0.002)
    p, q = WingBox(16, 4, "engine"), WingBox(16, 4, "cantilever")
    y = (np.arange(16) + 0.5) * SPAN / 16
    assert np.allclose(q.M0 - p.M0, np.array([1, -0.4])[:, None] * 1.5e5 * np.maximum(SPAN / 3 - y, 0))
    p = WingBox(16, 4, "midspan")
    s = p._state(p.starts["random"])
    assert np.abs((s["M"] * s["phi"]) @ p.mp).max() < 1e-9 * np.abs((p.M0 * s["phi"]) @ p.mp).max()
