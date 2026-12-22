"""Synthetic degenerate linear polytopes mimicking the CUTEst failures (no S2MPJ code)."""
import sys, time, numpy as np, scipy.sparse as sp
import os; _h = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _h); sys.path.insert(0, os.path.join(_h, '..', 'benchmarks'))
from problems import Problem
import homeo_qn as H

def liswet(n=53, seed=0, K=3):
    # Li-Swetits type: K-th differences of x nonnegative, free variables
    from math import comb
    t = np.linspace(0, 1, n); rng = np.random.default_rng(seed)
    y = np.sqrt(t) + 0.1 * rng.normal(size=n)  # concave data: many constraints active
    co = [(-1) ** (K - j) * comb(K, j) for j in range(K + 1)]
    D = sp.diags([np.full(n - K, c) for c in co], list(range(K + 1)), shape=(n - K, n))
    def fg(x): r = x - y; return 0.5 * r @ r, r
    return Problem("LISWETlike", n, fg, np.zeros(n), np.full(n, -np.inf), np.full(n, np.inf),
                   A_ub=-D.toarray(), b_ub=np.zeros(n - K))

def qpband(n=100):
    # banded convex QP, x>=0, x_i + x_{i+1} >= 1 type rows (m = n/2)
    m = n // 2; rows = np.zeros((m, n))
    for i in range(m): rows[i, 2 * i] = -1; rows[i, 2 * i + 1] = -1
    c = -np.arange(1, n + 1) / n
    Q = sp.diags([2 * np.ones(n), -np.ones(n - 1), -np.ones(n - 1)], [0, 1, -1]).tocsr()
    def fg(x): q = Q @ x; return 0.5 * x @ q + c @ x, q + c
    return Problem("QPBANDlike", n, fg, np.full(n, 0.5), np.zeros(n), np.full(n, 2.0),
                   A_ub=rows, b_ub=-np.ones(m))

def pentagon_like():
    # 6 vars, 15 rows: pairwise distance-like linear cuts, free variables
    rng = np.random.default_rng(3); A = []
    for i in range(3):
        for j in range(3):
            if i != j:
                a = np.zeros(6); a[2*i] = 1; a[2*j] = -1; a[2*i+1] = 0.5; a[2*j+1] = -0.5; A.append(a)
    for k in range(9):
        a = np.zeros(6); a[k % 6] = 1; a[(k + 1) % 6] = 1.0 - 1e-6 * k; A.append(a)
    A = np.array(A[:15]); b = np.ones(15)
    def fg(x): return float(np.sum(1/(1+(x[0]-x[2])**2+(x[1]-x[3])**2))), np.zeros(6)
    def fg2(x):
        f = 0; g = np.zeros(6)
        for i, j in ((0, 1), (1, 2), (0, 2)):
            dx = x[2*i:2*i+2] - x[2*j:2*j+2]; r = 1/(dx@dx)**4; f += r
            gr = -8 * dx / (dx@dx)**5; g[2*i:2*i+2] += gr; g[2*j:2*j+2] -= gr
        return f, g
    x0 = np.array([-1., 0, 0, -1, 1, 1])*0.3
    return Problem("PENTlike", 6, fg2, x0, np.full(6, -np.inf), np.full(6, np.inf), A_ub=A, b_ub=b)

if __name__ == "__main__":
    import polyqn
    for mk in (liswet, lambda: liswet(53, 1, 2), lambda: liswet(53, 2, 4), qpband, pentagon_like, lambda: liswet(203, 1), lambda: qpband(400)):
        p = mk(); t = time.time()
        try:
            r = H.homeo_qn(p); print(f"{p.name:11s} n={p.n} nf={r['nfev']} f={r['f']:.8g} viol={r['viol']:.1e} {r['msg']} {time.time()-t:.1f}s")
        except Exception as e:
            print(f"{p.name:11s} n={p.n} FAIL {type(e).__name__}: {str(e)[:70]}")
        try:
            from scipy.optimize import LinearConstraint
            rr = polyqn.minimize(p.fg, p.x0, jac=True, A_ub=p.A_ub, b_ub=p.b_ub, bounds=list(zip(p.lb, p.ub)))
            print(f"   PolyQN nf={rr.nfev} f={rr.fun:.8g}")
        except Exception as e:
            print("   PolyQN", type(e).__name__, str(e)[:80])
