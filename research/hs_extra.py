"""HS54 and HS118 coded by hand from Hock & Schittkowski (1981)."""
import sys, numpy as np
import os; _h = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _h); sys.path.insert(0, os.path.join(_h, '..', 'benchmarks'))
from problems import Problem

def hs54():
    def h(x):
        u = x[0] - 1e4; v = x[1] - 1
        return (u*u/6.4e7 + u*v/2e4 + v*v)/0.96 + (x[2]-2e6)**2/4.9e13 + (x[3]-10)**2/2.5e3 + (x[4]-1e-3)**2/2.5e-3 + (x[5]-1e8)**2/2.5e17
    def fg(x):
        u = x[0] - 1e4; v = x[1] - 1
        dh = np.array([(2*u/6.4e7 + v/2e4)/0.96, (u/2e4 + 2*v)/0.96, 2*(x[2]-2e6)/4.9e13, 2*(x[3]-10)/2.5e3,
                       2*(x[4]-1e-3)/2.5e-3, 2*(x[5]-1e8)/2.5e17])
        e = np.exp(-h(x)/2); return -e, 0.5*e*dh
    return Problem("HS54", 6, fg, np.array([6e3, 1.5, 4e6, 2, 3e-3, 5e7]),
                   np.array([0, -10, 0, 0, -1, 0.]), np.array([2e4, 10, 1e7, 20, 1, 2e8]),
                   A_eq=np.array([[1, 4e3, 0, 0, 0, 0.]]), b_eq=np.array([1.76e4])), -0.90807476

def hs118():
    a = np.tile([2.3, 1.7, 2.2], 5); q = np.tile([1e-4, 1e-4, 1.5e-4], 5)
    def fg(x): return float(a @ x + q @ x**2), a + 2*q*x
    rows, rhs = [], []
    for j in range(1, 5):
        for i, hi in ((0, 13), (1, 14), (2, 13)):
            r = np.zeros(15); r[3*j+i] = 1; r[3*(j-1)+i] = -1
            rows += [-r, r]; rhs += [7, hi - 7]       # 0 <= r x + 7 <= hi
    for k, lo in enumerate((60, 50, 70, 85, 100)):
        r = np.zeros(15); r[3*k:3*k+3] = -1; rows.append(r); rhs.append(-lo)
    lb = np.array([8, 43, 3] + [0, 0, 0]*4, float); ub = np.array([21, 57, 16] + [90, 120, 60]*4, float)
    x0 = np.array([20, 55, 15] + [20, 60, 20]*4, float)
    return Problem("HS118", 15, fg, x0, lb, ub, A_ub=np.array(rows), b_ub=np.array(rhs, float)), 664.82045

if __name__ == "__main__":
    import homeo_qn as H, polyqn
    for mk in (hs54, hs118):
        p, fs = mk()
        r = H.homeo_qn(p)
        rr = polyqn.minimize(p.fg, p.x0, jac=True, A_ub=p.A_ub, b_ub=p.b_ub, A_eq=p.A_eq, b_eq=p.b_eq, bounds=list(zip(p.lb, p.ub)))
        print(f"{p.name}: HomeoQN nf={r['nfev']} f={r['f']:.8g} {r['msg']} viol={r['viol']:.1e} | PolyQN nf={rr.nfev} f={rr.fun:.8g} | f*={fs}")
