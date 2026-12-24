"""Third-party solvers behind one signature: solver(problem, x0, max_iter) -> (x, message)."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .homeo import homeoqn, homeoqn_step
from .ipopt_lbfgs import ipopt_lbfgs
from .matrixfree import algencan, mma_ks


def slsqp(p, x0, max_iter=500):
    from scipy.optimize import minimize

    cons = []
    A, lo, hi = p.linear_rows()
    A = A.toarray()
    for k, t in ((lo == hi, "eq"), (lo != hi, "ineq")):
        if k.any():
            cons.append(dict(type=t, fun=lambda x, k=k: hi[k] - A[k] @ x, jac=lambda x, k=k: -A[k]))

    def jac(x, k):
        J = p.jac(x)
        return -(J.toarray() if sp.issparse(J) else J)[k]

    for k, t in ((p.is_eq, "eq"), (~p.is_eq, "ineq")):
        if k.any():
            cons.append(dict(type=t, fun=lambda x, k=k: -p.c(x)[k], jac=lambda x, k=k: jac(x, k)))
    r = minimize(p.f, x0, jac=p.grad, method="SLSQP", bounds=list(zip(p.lb, p.ub)), constraints=cons,
                 options=dict(maxiter=max_iter, ftol=1e-9))
    return r.x, r.message


def ipopt(p, x0, max_iter=1000, tol=1e-7):
    """IPOPT with its limited-memory Hessian and exact first derivatives (MUMPS)."""
    import cyipopt

    A, lo, hi = p.linear_rows()
    A = A.tocoo()
    if p.jac_is_sparse:
        # fixed structure: that at a random positive point
        S = sp.coo_matrix(p.jac(p.starts["random"]))
        jr, jc = S.row, S.col
        key = np.argsort(jr.astype(np.int64) * p.n + jc)
        jr, jc = jr[key], jc[key]
    else:
        jr, jc = [a.ravel() for a in np.indices((p.m, p.n))]

    class Obj:
        objective = staticmethod(p.f)
        gradient = staticmethod(p.grad)

        def constraints(self, x):
            return np.r_[p.c(x), A @ x]

        def jacobianstructure(self):
            return np.r_[jr, p.m + A.row], np.r_[jc, A.col]

        def jacobian(self, x):
            if not p.m:
                return A.data
            J = p.jac(x)
            return np.r_[np.asarray(J[jr, jc]).ravel() if sp.issparse(J) else J.ravel(), A.data]

    pb = cyipopt.Problem(n=p.n, m=p.m + A.shape[0], problem_obj=Obj(), lb=p.lb, ub=p.ub,
                         cl=np.r_[np.where(p.is_eq, 0.0, -np.inf), lo], cu=np.r_[np.zeros(p.m), hi])
    for k, v in dict(hessian_approximation="limited-memory", tol=tol, max_iter=max_iter, print_level=0, sb="yes",
                     mu_strategy="adaptive").items():
        pb.add_option(k, v)
    x, info = pb.solve(x0)
    msg = info["status_msg"]
    return x, msg.decode() if isinstance(msg, bytes) else msg


SOLVERS = {"SLSQP": slsqp, "IPOPT": ipopt, "MMA-KS": mma_ks, "ALGENCAN": algencan,
           "HomeoQN": homeoqn, "HomeoQN-step": homeoqn_step, "IPOPT-LBFGS": ipopt_lbfgs}
ANYTIME = ("MMA-KS", "ALGENCAN", "HomeoQN", "HomeoQN-step", "IPOPT-LBFGS")  # take ``seconds`` and return their current point when it is over
