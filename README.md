# polyqn

Documentation: https://simoneconiglio.github.io/polyqn/

**Limited-memory quasi-Newton optimisation with exact (sparse) linear constraints and nonlinear ones, with a GEMSEO plugin.**

```
min f(x)   s.t.   A_ub x <= b_ub,   A_eq x = b_eq,   lb <= x <= ub,   c_I(x) <= 0,   c_E(x) = 0
```

- **Feasible iterates for the linear constraints.** Every evaluated design satisfies the linear
  constraints and bounds (to `feas_tol`, 1e-10 by default). An infeasible start point is projected first.
- **Nonlinear constraints, local and global, without aggregation.** They enter the same dual as
  box-constrained multipliers (elastic ℓ1 SQP, Powell's merit weights, second-order correction), and
  hold at convergence (`cons_tol`, 1e-8). Sparse Jacobians stay sparse.
- **SQP-like evaluation counts without dense algebra.**
  - A limited-memory BFGS model is kept in the design space.
  - Each quadratic subproblem is solved through its dual, which has bounds only and uses sparse
    mat-vecs alone.
  - Memory is O(nnz(A) + n·memory).
- **GEMSEO plugin.** `pip install polyqn` registers the optimisation algorithm `"PolyQN"`.

The method comes out of a study of nonlinear remappings of the design variables onto a box, to
satisfy linear constraints automatically:

- Open maps create no spurious minima.
- The face-aligned simplex map is an exact, smooth homeomorphism of the box onto a polytope.
- Its practical lessons are to keep iterates feasible and to keep curvature in x-space.

See the theory chapter of the documentation.

## Install

```console
pip install -e ".[test,doc,bench]"
pytest
sphinx-build -W -b html docs/source docs/build/html
```

## Use

```python
import numpy as np, polyqn

def f(x):
    return 0.01 * x[0]**2 + x[1]**2 - 100.0, np.array([0.02 * x[0], 2.0 * x[1]])

res = polyqn.minimize(f, [-1.0, -1.0], jac=True, A_ub=[[-10.0, 1.0]], b_ub=[-10.0],
                      bounds=[(2, 50), (-50, 50)])
```

Nonlinear constraints are `scipy.optimize.NonlinearConstraint` objects with a callable `jac`:

```python
from scipy.optimize import NonlinearConstraint

con = NonlinearConstraint(lambda x: x @ x, -np.inf, 1.0, jac=lambda x: 2 * x[None, :])
res = polyqn.minimize(fun, x0, grad, A_ub=A, b_ub=b, bounds=bounds, constraints=[con])
```

With GEMSEO: `execute_algo(problem, algo_name="PolyQN")`. Constraints built on `MDOLinearFunction`
are treated as linear (exact at every design); the others as nonlinear (dense or sparse Jacobians).

## Benchmarks

`benchmarks/` contains:

| script | role |
|---|---|
| `run_benchmark.py` | runs solvers through GEMSEO on a suite and logs every evaluation |
| `profiles.py` | Dolan–Moré performance profiles and Moré–Wild data profiles |
| `scaling.py` | the panel-sizing family up to n = 10 000 |

Suites:
- `hs`: linearly constrained Hock–Schittkowski problems;
- `panels`: the panel-sizing family;
- `cutest`: the linearly constrained CUTEst problems, through
  [S2MPJ](https://github.com/GrattonToint/S2MPJ), which is not distributed here:

```console
git clone --depth 1 https://github.com/GrattonToint/S2MPJ /path/to/S2MPJ
python benchmarks/run_benchmark.py --suite cutest --s2mpj /path/to/S2MPJ --max-n 200 --out results/cutest.json
python benchmarks/profiles.py results/cutest.json --out figures/cutest
```

On the 121 scored CUTEst problems with n ≤ 200, with relative feasibility 1e-8:

| target τ | PolyQN | SLSQP | NLOPT_SLSQP | NLOPT_MMA |
|---|---|---|---|---|
| 1e-3 | **114** | 100 | 99 | 39 |
| 1e-5 | **111** | 99 | 98 | 36 |
| 1e-7 | **105** | 99 | 98 | 35 |

NLOPT_MMA does not accept equality constraints. The profiles and the list of problems where PolyQN
fails are in the documentation (benchmarks chapter).

### Against IPOPT_LM (linear and nonlinear constraints)

`benchmarks/nonlinear/duel.py` runs the benchmark harness of
[gemseo-nlp](https://github.com/SimoneConiglio/gemseo-nlp) with PolyQN added. Cost = evaluations of f
and grad f (f + g); every instance below is solved by both solvers.

| experiment | PolyQN f+g | IPOPT_LM f+g | PolyQN time | IPOPT_LM time |
|---|---|---|---|---|
| 15 small problems × 10 starts (medians) | 18 | 24 | 0.15 s | 0.17 s |
| sparse, n = 300, 90 constraints | 50 | 102 | 0.31 s | 0.40 s |
| sparse, n = 3000, 900 constraints | 53 | 159 | 1.7 s | 4.3 s |
| sparse, n = 500, 900 constraints | 28 | 108 | 1.4 s | 3.2 s |
| sparse, n = 10 000, 3000 constraints | 62 | 185 | 43 s | 93 s |

Times include GEMSEO; `polyqn.minimize` alone solves the n = 10 000 case in 6.7 s with 13 MB.
On the chained Rosenbrock family with n − 2 trig-exp equalities, PolyQN reaches the local minimum
f ≈ 6.23 where IPOPT_LM often finds the global one (f = 0): see the documentation.

### Stress-constrained L-bracket (one stress constraint per element, no aggregation)

`benchmarks/lbracket` (SIMP, density filter, qp-relaxed von Mises, m ≈ n, dense adjoint Jacobian).
The dual of the L-BFGS subproblem is degenerate here; `subproblem="auto"` switches to an interior-point
solution of the same subproblem with the bounds out of the dual. Budget 500 FE solves; volume of the best
design with max g ≤ 1e-6:

| N (n) | PolyQN FE solves / volume | IPOPT_LM FE solves / volume |
|---|---|---|
| 20 (256) | 179, converged / **0.4846** | 500, budget / 0.4889 |
| 30 (576) | 243, converged / 0.4541 | 237, converged / 0.4541 |
| 40 (1024) | 500, budget / **0.4636** | 500, budget / 0.4729 |
| 50 (1600) | 500, budget / **0.4755** | 500, budget / 0.4774 |

With the same constraints aggregated (lower-bound KS, corrected as in Le et al. 2010), the volumes
are 6–9 % higher (PolyQN 0.517 / 0.481 / 0.504 at N = 20 / 30 / 40), but each run takes seconds:
see the documentation.

`benchmarks/structures` compares HomeoQN, IPOPT, MMA-KS, ALGENCAN and SLSQP on trusses, plates and wing boxes
with up to about 1000 variables; see the structural sizing chapter of the documentation.

## License

PolyQN is distributed under the GNU Lesser General Public License v3.0, the same license as GEMSEO
(see `LICENSE.txt`). The LGPL v3 adds permissions to the GNU GPL v3, whose text is in
`LICENSES/GPL-3.0.txt`.
