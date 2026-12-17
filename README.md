# polyqn

Documentation: https://simoneconiglio.github.io/polyqn/

**Feasible limited-memory quasi-Newton optimisation under (sparse) linear constraints, with a GEMSEO plugin.**

```
min f(x)   s.t.   A_ub x <= b_ub,   A_eq x = b_eq,   lb <= x <= ub
```

- **Feasible iterates.** Every evaluated design satisfies the constraints (to `feas_tol`, 1e-10 by
  default). An infeasible start point is projected first.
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

With GEMSEO: `execute_algo(problem, algo_name="PolyQN")`. The constraints must be
`MDOLinearFunction`s, with dense or sparse coefficients.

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

## License

PolyQN is distributed under the GNU Lesser General Public License v3.0, the same license as GEMSEO
(see `LICENSE.txt`). The LGPL v3 adds permissions to the GNU GPL v3, whose text is in
`LICENSES/GPL-3.0.txt`.
