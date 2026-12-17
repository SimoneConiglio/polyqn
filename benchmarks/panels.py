"""Panel-sizing-like family with sparse linear constraints (n = 4 N^2), numpy only.

x[p, k] is the thickness of ply direction k in panel p.

- bounds 0.05 <= x <= 1;
- neighbour smoothness |T_p - T_q| <= delta on the total thickness T_p = sum_k x[p, k];
- ply percentages x[p, k] >= 0.15 T_p;
- balance |x[p, 1] - x[p, 2]| <= 0.05 T_p.

Objective: sum_p L_p / (c . x_p) / P + sum(x) / P + rho/2 sum_k ||grad x[:, k]||^2.
"""

import numpy as np
import scipy.sparse as sp


def panel_problem(N, delta=0.15, seed=0):
    rng = np.random.default_rng(seed)
    P = N * N
    n = 4 * P
    idx = np.arange(n).reshape(P, 4)
    rows, cols, vals, rhs = [], [], [], []
    r = 0

    def add(cs, vs, bb):
        nonlocal r
        rows.extend([r] * len(cs))
        cols.extend(cs)
        vals.extend(vs)
        rhs.append(bb)
        r += 1

    for j in range(n):
        add([j], [1.0], 1.0)
        add([j], [-1.0], -0.05)
    pid = np.arange(P).reshape(N, N)
    edges = [(pid[i, j], pid[i, j + 1]) for i in range(N) for j in range(N - 1)] + [
        (pid[i, j], pid[i + 1, j]) for i in range(N - 1) for j in range(N)
    ]
    for p, q in edges:
        cs = list(idx[p]) + list(idx[q])
        add(cs, [1.0] * 4 + [-1.0] * 4, delta)
        add(cs, [-1.0] * 4 + [1.0] * 4, delta)
    for p in range(P):
        for k in range(4):
            v = [0.15] * 4
            v[k] -= 1.0
            add(list(idx[p]), v, 0.0)
        add(list(idx[p]), [-0.05, 1 - 0.05, -1 - 0.05, -0.05], 0.0)
        add(list(idx[p]), [-0.05, -1 - 0.05, 1 - 0.05, -0.05], 0.0)
    A = sp.csr_matrix((vals, (rows, cols)), shape=(r, n))
    b = np.array(rhs)
    nr = np.sqrt(np.asarray(A.multiply(A).sum(axis=1)).ravel())
    A = (sp.diags(1 / nr) @ A).tocsr()
    b = b / nr
    yy, xx = np.meshgrid(np.linspace(0, 1, N), np.linspace(0, 1, N), indexing="ij")
    L = 0.2 + np.exp(-((xx - 0.3) ** 2 + (yy - 0.6) ** 2) / 0.02) + 0.6 * np.exp(
        -((xx - 0.75) ** 2 + (yy - 0.25) ** 2) / 0.005)
    L = L.ravel() * (1 + 0.1 * rng.random(P))
    c = np.array([1.0, 0.6, 0.6, 0.3])
    ei = np.array([e[0] for e in edges], dtype=int)
    ej = np.array([e[1] for e in edges], dtype=int)
    w, rho = 1.0 / P, 0.05 / P

    def fg(x):
        X = x.reshape(P, 4)
        stiff = X @ c
        dX = X[ei] - X[ej]
        f = np.sum(L / stiff) / P + w * np.sum(x) + 0.5 * rho * np.sum(dX**2)
        G = -(L / stiff**2)[:, None] * c[None, :] / P + w
        gd = np.zeros_like(X)
        np.add.at(gd, ei, rho * dX)
        np.add.at(gd, ej, -rho * dX)
        return float(f), (G + gd).ravel()

    x0 = np.full(n, 0.3)
    return A, b, fg, x0
