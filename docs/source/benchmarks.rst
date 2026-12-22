Benchmarks
==========

All the scripts are in ``benchmarks/``. Every solver runs through GEMSEO
(``run_benchmark.py``) from the same feasible start: the projection of the problem's
starting point onto the feasible set. Every evaluation is logged, with one count per distinct design
vector, since GEMSEO caches by design vector.

``profiles.py`` draws three kinds of profiles:

- Dolan–Moré performance profiles on evaluations;
- Dolan–Moré performance profiles on wall time;
- Moré–Wild data profiles.

The convergence test, for a tolerance :math:`\tau`, is

.. math::

   \text{violation}_{\rm rel}(x) \le 10^{-8} \quad\text{and}\quad f(x) \le f_L + \tau\,(f(x_s) - f_L),

where :math:`f_L` is the best feasible value found by any solver (or the known optimum). The violation is
relative and scale invariant: each row residual is divided by
:math:`\max(1, |b_i|, \sum_j |a_{ij} x_j|)`, and each bound violation by :math:`\max(1, |\text{bound}|)`.
An absolute measure would let a solver gain on :math:`f` by violating constraints slightly (HS44), or count
round-off as infeasibility when GEMSEO normalises the design space and the rows have large coefficients.

Solvers:

- ``PolyQN`` (this package);
- ``SLSQP``, from SciPy;
- ``NLOPT_SLSQP``;
- ``NLOPT_MMA`` (Svanberg's method of moving asymptotes), which does not accept equality constraints.
  Its runs on problems with equalities count as failures.

Hock–Schittkowski problems with linear constraints
---------------------------------------------------

There are 14 problems: HS21, 24, 35, 36, 37, 44, 76 (inequalities) and HS28, 48–53 (equalities).

.. include:: _generated/summary_hs.rst

.. image:: _static/profiles_hs.png
   :width: 100%

On these problems:

- ``PolyQN`` solves all 14 at every tolerance.
- ``SLSQP`` and ``NLOPT_SLSQP`` stop at a worse local point on HS36 and HS37 (−3243 and −3405, against −3300 and
  −3456); ``PolyQN`` reaches the reported optima.
- Median evaluation counts are equal (6), but ``PolyQN`` is fastest on more problems.

Panel sizing through GEMSEO
---------------------------

The panel-sizing family has :math:`n = 4N^2` ply thicknesses on an :math:`N\times N` panel grid, with
sparse rules:

- bounds;
- smoothness :math:`|T_p - T_q|\le\delta` of the total thickness between neighbouring panels;
- ply percentages :math:`\ge 15\,\%`;
- :math:`\pm45^\circ` balance within 5 %.

The objective is convex and compliance-like. Runs use :math:`N = 3, 5, 8, 10`, that is
:math:`n = 36` to 400, with a 60 s limit per run (MMA runs that ignore it are killed after 90 s).

.. include:: _generated/summary_panels.rst

.. image:: _static/profiles_panels.png
   :width: 100%

NLOPT_MMA stops after 3–4 evaluations from :math:`n = 100` (NLopt round-off error) and runs out of time
on the larger cases. Wall time per run, including GEMSEO's overhead:

.. csv-table::
   :header: "n", "PolyQN", "SLSQP", "NLOPT_SLSQP"

   "36", "0.2 s (9 ev.)", "0.2 s (14 ev.)", "0.3 s (14 ev.)"
   "100", "0.3 s (12 ev.)", "0.3 s (20 ev.)", "1.1 s (20 ev.)"
   "256", "1.5 s (13 ev.)", "3.9 s (33 ev.)", "26 s (33 ev.)"
   "400", "0.9 s (13 ev.)", "18 s (40 ev.)", "61 s (22 ev.)"

Scaling to 10 000 variables
---------------------------

``scaling.py`` calls :func:`polyqn.minimize` directly, without GEMSEO, and SciPy's SLSQP while it is affordable.
Time is wall time on one core; memory is the peak of Python/NumPy allocations.

.. csv-table::
   :header: "n", "constraints", "nnz", "polyqn evaluations (to 1e-6 / total)", "polyqn time", "polyqn memory", "SLSQP calls", "SLSQP time"

   "100", "430", "1 440", "8 / 12", "0.09 s", "3.2 MB", "32", "0.07 s"
   "400", "1 760", "6 080", "9 / 13", "0.18 s", "0.9 MB", "68", "13.7 s"
   "900", "3 990", "13 920", "9 / 14", "0.34 s", "1.9 MB", "98", "196 s"
   "1 600", "7 120", "24 960", "8 / 13", "0.88 s", "3.4 MB", "–", "–"
   "4 900", "21 910", "77 280", "10 / 15", "0.45 s", "10.2 MB", "–", "–"
   "10 000", "44 800", "158 400", "10 / 16", "0.94 s", "20.9 MB", "–", "–"
   "19 600", "87 920", "311 360", "10 / 16", "1.4 s", "41 MB", "–", "–"
   "40 000", "179 600", "636 800", "10 / 14", "4.6 s", "84 MB", "–", "–"

- **Evaluations** do not depend on :math:`n`.
- **Memory** is linear.
- **Time** stays below one second up to :math:`n = 10^4`.

The total counts include the last iterations needed to reach the default ``tol`` of :math:`10^{-12}`
(0.2.0); 0.1.0 stopped at :math:`10^{-9}`, two or three evaluations earlier.

SLSQP's dense algebra makes it impractical beyond about a thousand variables: its constraint Jacobian
alone would take 3.6 GB at :math:`n = 10^4`.

CUTEst
------

The linearly constrained CUTEst problems (classification ``*-C[QSO][LN]*``, 161 problems) are read
through S2MPJ, a pure-Python translation of the SIF collection, so no Fortran toolchain is needed:

.. code-block:: console

   git clone --depth 1 https://github.com/GrattonToint/S2MPJ /path/to/S2MPJ
   python benchmarks/run_benchmark.py --suite cutest --s2mpj /path/to/S2MPJ --max-n 200 --out results/cutest.json
   python benchmarks/profiles.py results/cutest.json --out figures/cutest

Results for the 129 problems with :math:`n \le 200` (S2MPJ, December 2026, ``polyqn`` 0.1.0 with
``tol`` :math:`= 10^{-9}`; not rerun with 0.2.0). Each run had a 30 s limit
and a budget of :math:`100\,(n+1)` evaluations. Feasibility is the relative measure defined above,
with tolerance :math:`10^{-8}`.

Eight problems are left out of the profiles:

- on seven of them the common feasible start is already optimal;
- on NASH no solver reaches a feasible point.

NLOPT_MMA does not accept equality constraints, so it fails on the 77 problems that have them.

.. include:: _generated/summary_cutest.rst

.. image:: _static/profiles_cutest.png
   :width: 100%

On evaluations, PolyQN is the most robust and the most often fastest at the 1e-3 and 1e-5 targets. At 1e-7
it is on par with SLSQP. On wall time, SLSQP and NLOPT_SLSQP are faster on most of these small
problems (:math:`n \le 200`): their Fortran or C kernels cost less per iteration than PolyQN's Python
dual solver. PolyQN pulls ahead only through robustness. The time advantage appears at larger
:math:`n` (see the panel and scaling results above).

PolyQN misses the :math:`\tau = 10^{-7}` target on 16 problems, for three reasons.

- **Feasibility tolerance (4 problems).** On HUESTIS, HUESmMOD, STANCMIN and PORTFL1 the reference
  value differs from PolyQN's by a relative :math:`10^{-8}` or less. It comes from a point that another
  solver reached using the full :math:`10^{-8}` feasibility tolerance.
- **Stopping slightly early (7 problems).** On BLOWEYA, BLOWEYB, BLOWEYC, RDW2D51U, RDW2D52B, RDW2D52F
  and TFI3 the relative gap is between :math:`10^{-5}` and :math:`10^{-7}`. The stopping test on the
  quadratic-model decrement fires before the last digits are reached.
- **Real failures (5 problems).** On QPCBLEND, QPNBLEND, LIN, LOADBAL and HIMMELBI PolyQN stops at a
  worse point. The main open issue is QPCBLEND: PolyQN stops after five evaluations, at
  :math:`f = -8.7\cdot10^{-6}` against :math:`-7.8\cdot10^{-3}`. Its constraints are degenerate
  blending equalities.


Linear and nonlinear constraints: against IPOPT_LM
--------------------------------------------------

The challenger is ``IPOPT_LM`` from `gemseo-nlp <https://github.com/SimoneConiglio/gemseo-nlp>`_:
IPOPT 3.11.9 (Debian build, MUMPS) with a limited-memory Hessian and sparse Jacobians, through GEMSEO.
The runs use the benchmark harness of gemseo-nlp unchanged, with ``PolyQN`` registered next to its
solvers (``benchmarks/nonlinear/duel.py``):

- the cost is the number of user-level evaluations of :math:`f` and :math:`\nabla f` (f + g); constraint
  values and Jacobians (c + cj) are counted separately;
- a run solves an instance if its best point with violation :math:`\le 10^{-6}` is within
  :math:`10^{-6}` (relative) of the best value found by any solver or of the known optimum;
- one core, ``OMP_NUM_THREADS=1``; the wall time includes GEMSEO's overhead.

**Small problems (E1).** 14 Hock–Schittkowski problems with nonlinear constraints and Power2, from 10
starting points each:

.. csv-table::
   :header: "solver", "solved", "median f+g", "median c+cj", "median time"

   "PolyQN", "150/150", "18", "18", "0.15 s"
   "IPOPT_LM", "150/150", "24", "19", "0.17 s"
   "SLSQP", "150/150", "19", "20", "0.16 s"

On the 150 instances, the geometric mean of the cost ratio PolyQN / IPOPT_LM is 0.76 (PolyQN cheaper on
105, equal on 21, dearer on 24); against SLSQP it is 0.95.

**Scaling in n (E2).** Sparse problems ``sqc:n:k:k:k`` (:math:`k = n/10` nonlinear equalities,
:math:`k` convex nonlinear inequalities and :math:`k` linear inequalities, each coupling 5 random
variables). Median f+g / wall time (solved instances):

.. csv-table::
   :header: "n", "PolyQN", "IPOPT_LM", "SLSQP"

   "10", "32 / 0.17 s (3/3)", "54 / 0.25 s (3/3)", "66 / 0.18 s (3/3)"
   "30", "36 / 0.18 s (3/3)", "65 / 0.23 s (3/3)", "120 / 0.21 s (3/3)"
   "100", "42 / 0.17 s (3/3)", "99 / 0.33 s (3/3)", "369 / 0.64 s (3/3)"
   "300", "50 / 0.31 s (3/3)", "102 / 0.40 s (3/3)", "985 / 13.9 s (3/3)"
   "1 000", "50 / 0.58 s (2/2)", "142 / 0.85 s (2/2)", "–"
   "3 000", "53 / 1.68 s (1/1)", "159 / 4.31 s (1/1)", "–"

**Scaling in m (E3).** The same family at :math:`n = 500`, from 3 to 900 constraints:

.. csv-table::
   :header: "constraints", "PolyQN", "IPOPT_LM"

   "3", "36 / 0.31 s (3/3)", "53 / 0.23 s (3/3)"
   "9", "38 / 0.30 s (3/3)", "63 / 0.26 s (3/3)"
   "30", "46 / 0.37 s (3/3)", "104 / 0.38 s (3/3)"
   "90", "50 / 0.39 s (3/3)", "106 / 0.35 s (3/3)"
   "300", "48 / 0.56 s (3/3)", "147 / 0.89 s (3/3)"
   "900", "28 / 1.35 s (3/3)", "108 / 3.19 s (3/3)"

**Large instance.** ``sqc:10000:1000:1000:1000`` (:math:`n = 10^4`, 1 000 nonlinear equalities, 1 000
nonlinear inequalities, 1 000 linear inequalities): PolyQN 62 f+g in 43 s, IPOPT_LM 185 f+g in 93 s,
same optimum. Most of these times is GEMSEO's: :func:`polyqn.minimize` alone solves the instance in 6.7 s
(28 evaluations) with a peak of 13 MB of Python allocations.

**Chained Rosenbrock with trig-exp equalities.** :math:`n - 2` nonlinear equalities. Both solvers reach
KKT points in 28–45 f+g, PolyQN slightly cheaper (median 30 against 39 at :math:`n = 100`). But the
family has two minima: :math:`f = 0` at :math:`x = \mathbf{1}`, and :math:`f \approx 6.2325`. PolyQN,
whose first step is short, reaches the second from every perturbed start; IPOPT_LM reaches the first
on 8 of 15 instances (SLSQP on 4 of 12). With ``initial_step=100``, PolyQN reaches :math:`f = 0` on 7 of
9 instances at :math:`n \in \{100, 300, 1000\}`.

**Accuracy.** IPOPT's iterates are feasible to round-off at the end; PolyQN stops at a violation of
about :math:`10^{-11}` and a relative KKT residual of :math:`10^{-6}`–:math:`10^{-5}` (IPOPT:
:math:`10^{-7}`–:math:`10^{-9}`). The harness measures the KKT residual at the best point with violation
:math:`\le 10^{-6}`. For PolyQN that point is often a rejected trial point slightly outside the feasible
set with a lower :math:`f`, where the residual is larger: the harness counts 2 of 18 E3 runs with a
residual :math:`\le 10^{-5}`, against 18 of 18 at the returned points.

**Summary.** On problems with linear and nonlinear constraints, PolyQN needs 1.3× (small problems) to
4× (hundreds of constraints) fewer evaluations than IPOPT_LM, with a similar or lower wall time, and it
keeps the linear constraints satisfied at every evaluated design.

Stress-constrained L-bracket: against IPOPT_LM
----------------------------------------------

The classical L-bracket (``benchmarks/lbracket``): an :math:`N \times N` grid of Q4 elements with
the top-right :math:`0.6N \times 0.6N` block removed, the top edge clamped and a unit load on the
right edge. SIMP (:math:`p = 3`), density filter (radius 1.5 elements) and qp-relaxed von Mises
stresses (:math:`q = 0.5`). The problem minimises the volume subject to **one stress constraint per
element** (:math:`\sqrt{\tilde\rho_e}\,\sigma^{vM}_e/\bar\sigma - 1 \le 0`, :math:`\bar\sigma = 40`;
the elements next to the load are excluded). There is no aggregation and no relaxation beyond the qp one:
the solvers see :math:`m \approx n` constraints and a dense :math:`m \times n` Jacobian computed by
adjoints. Both solvers start from the full design and run through GEMSEO with a budget of 500
iterations, on one core. A design is feasible when its largest constraint is at most
:math:`10^{-6}`, recomputed from the stored designs. MMA is not in the comparison: without aggregation
its subproblem has one dual variable per element as well, which is the case this section is about.

With one constraint per element, the dual of PolyQN's L-BFGS subproblem fails: a fully stressed design
has more nearly active constraints than free variables, and the dual (bounds and stresses) is
degenerate. ``subproblem="auto"`` then switches to the interior-point solution of the same subproblem,
with the bounds out of the dual (``"ip"``, see :doc:`theory`). All PolyQN runs below use it after the
first iterations.

.. csv-table::
   :header: "N", "n / m", "solver", "stop", "FE solves", "adjoints", "time (s)", "volume", "FE to target"

   "20", "256 / 253", "PolyQN", "converged", "179", "176", "16", "0.4846", "141"
   "20", "256 / 253", "IPOPT_LM", "budget", "500", "502", "16", "0.4889", "326"
   "30", "576 / 572", "PolyQN", "converged", "243", "242", "80", "0.4541", "128"
   "30", "576 / 572", "IPOPT_LM", "converged", "237", "239", "62", "0.4541", "227"
   "40", "1 024 / 1 016", "PolyQN", "budget", "500", "501", "859", "0.4636", "360"
   "40", "1 024 / 1 016", "IPOPT_LM", "budget", "500", "502", "631", "0.4729", "469"
   "50", "1 600 / 1 587", "PolyQN", "budget", "500", "501", "2 404", "0.4755", "448"
   "50", "1 600 / 1 587", "IPOPT_LM", "budget", "500", "502", "2 191", "0.4774", "336"

"Volume" is the best feasible volume. "FE to target" counts the FE solves after which a solver has a
feasible design within 0.1 % of the larger of the two final volumes.

.. image:: _static/lbracket_history.png
   :alt: Best feasible volume against FE solves for PolyQN and IPOPT_LM at four mesh sizes.

.. image:: _static/lbracket_designs.png
   :alt: Final designs of both solvers at four mesh sizes.

**What it shows.**

- Both solvers handle 250–1 600 local stress constraints without aggregation and give similar
  truss-like designs. PolyQN's final volume is lower or equal at every size: 0.9 % lower at N = 20,
  equal at N = 30 (same optimum), 2.0 % lower at N = 40, 0.4 % lower at N = 50.
- PolyQN converges at N = 20 and 30; IPOPT_LM converges at N = 30 only. Neither converges within
  500 FE solves at N = 40 and 50.
- PolyQN reaches the common target first at N = 20, 30 and 40; IPOPT_LM reaches it first at N = 50.
- Time: per FE solve, both solvers pay an adjoint with :math:`m` right-hand sides, which dominates at
  N = 50 (about 4.4 s per iteration for IPOPT_LM). PolyQN's interior-point subproblem adds a dense
  factorisation of the size of the working set: PolyQN is 1.26× (N = 30), 1.36× (N = 40) and
  1.10× (N = 50) slower per FE solve.
- With the diagonal metric (``subproblem="diagonal"``, an earlier version of this benchmark,
  ``results/lbracket_diagonal.jsonl``) the volumes were 0.4909, 0.4552, 0.4673 and 0.5193: the full
  L-BFGS metric matters.

Aggregated constraints, for comparison
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The usual way to scale is to aggregate. The same problem was solved with one constraint, the
lower-bound KS aggregate (:math:`P = 32`) of the same qp stress constraints, corrected in an outer
loop by the adaptive normalisation of Le, Norato, Bruns, Ha and Tortorelli (2010) in additive form:
solve with :math:`G(x) + \delta \le 0`, then set :math:`\delta` to the gap
:math:`\max_i g_i - G` at the solution (damped by 1/2 after the first loop), and solve again from it,
until :math:`|\max_i g_i| \le 10^{-3}` or 1 000 FE solves. PolyQN restarts each solve with
``warm_start`` (``benchmarks/lbracket/run.py --form ks --correct 8``):

.. csv-table::
   :header: "N", "PolyQN volume / max g", "NLOPT_MMA volume / max g", "IPOPT_LM volume / max g", "no aggregation (PolyQN)"

   "20", "0.5173 / 1e-3", "0.5365 / 2e-3", "0.6084 / 0.14 (first solve not converged)", "0.4846"
   "30", "0.4806 / −6e-4", "0.5146 / −4e-3", "0.6502 / 0.16 (idem)", "0.4541"
   "40", "0.5042 / −4e-4", "0.5106 / −5e-3", "0.6795 / 0.18 (idem)", "0.4636"

Aggregation costs 6–9 % of volume here, even with the correction. Its per-iteration cost is one adjoint
instead of :math:`m`: the aggregated runs take 6–22 s against 16–860 s. The warm start saves about 4 % of the FE
solves of the correction loop: after each change of :math:`\delta`, most of the cost is restoring
feasibility.

Unified aggregation and relaxation, with the protocol of a thesis
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``benchmarks/lbracket/thesis_run.py`` reproduces the stress-based set-up of S. Coniglio's thesis
(2019, section 2.3): the unified aggregation and relaxation of Verbart et al. (2017),
:math:`\bar g_i = x_{phys,i}(\hat\sigma_i/\sigma_{\lim} - 1)` with the microscopic (full-material) von
Mises stress :math:`\hat\sigma_i`, aggregated by the lower-bound KS function with :math:`P = 16`; SIMP
:math:`p = 3`, :math:`E_{\min} = 10^{-9}`; density filter then Heaviside projection with :math:`\beta`
raised from 1 to 6 (a stage ends at convergence or after 300 iterations); start from :math:`x = 1`; then
the allowable update :math:`\sigma_{\lim} \leftarrow \sigma_{\lim}\,\sigma_{alw}/\sigma_{\max}` at each
convergence until :math:`|\sigma_{\max}/\sigma_{alw} - 1| \le 1\,\%`. Loads and supports are those of
the section above; :math:`\sigma_{alw}` corresponds to the thesis allowable of 1 on a 100 × 100 grid.

MMA is Svanberg's 2007 ``mmasub`` (always accept), ported to Python, with ``move = 0.5`` and
``asyinit = 0.5``. With a single constraint its subproblem is solved exactly through its
one-dimensional dual. The asymptotes must be kept close to the current point: with a maximum distance
of 0.5 to 0.02 of the variable range, MMA diverges to an empty design (at :math:`N = 100`; already at
:math:`N = 40` with 0.1). The aggregate is very nonlinear where elements are being removed: an element at
:math:`x_{phys} \approx 0.2` carries a microscopic stress of up to 57 :math:`\sigma_{\lim}`, and a step of
0.01 per variable raised :math:`G` from 0.13 to 2.1 while its linearisation predicted a decrease
(adjoint gradients agree with finite differences to :math:`10^{-7}`). With the asymptotes between
:math:`10^{-4}` and 0.01 of the range, as recommended for this formulation, MMA converges. PolyQN runs
the same stages with its default settings, without warm start between allowable updates (the warm
start made the first update take 2 190 FE solves instead of 86).

.. csv-table::
   :header: "N", "elements", "solver", "volume", ":math:`\sigma_{\max}/\sigma_{alw}`", "FE solves", "time (s)"

   "40", "1 024", "MMA", "0.2431", "0.997", "1 139", "28"
   "40", "1 024", "PolyQN", "**0.2381**", "0.995", "1 655", "247"
   "100", "6 400", "MMA", "**0.1995**", "1.006", "2 388", "283"
   "100", "6 400", "PolyQN", "0.2228", "1.010", "925", "608"

At :math:`N = 40` PolyQN finds a 2 % lower volume with more FE solves; at :math:`N = 100` MMA finds a
10 % lower volume and PolyQN uses 2.6 times fewer FE solves. PolyQN converges each continuation stage
in fewer iterations and ends in a different local optimum. Times include the solvers' Python
overhead (PolyQN's per-iteration cost is higher on these sizes) and were measured on a shared machine.
With aggregation, each iteration costs one FE solve and one adjoint, so both solvers scale like the
finite-element solve (0.4 s at :math:`N = 200`, 2.8 s at :math:`N = 400` with a direct factorisation).

**Matrix-free interior point, and its limit.** Since the runs above, the interior-point systems
are solved by preconditioned conjugate gradients beyond 500 rows (see :doc:`theory`). At N = 50 PolyQN
then takes 1 554 s instead of 2 404 s (IPOPT_LM: 2 191 s), for the same volume (0.4756). At N = 80
(4 096 elements, about 2 500 constraints) the run reached a feasible volume of 0.519 after 458 FE
solves, then hit the 20 000 s limit: with up to 2 000 near-active rows, against a preconditioner exact on
800, about half of the subproblems end inexact and fall back on the diagonal metric. The run of
IPOPT_LM at N = 80 was lost to a machine restart.

**Limits of this study.** Few mesh sizes and a single start; a budget of 500 FE solves without
aggregation (IPOPT_LM and PolyQN stop on it at N = 40 and 50); a dense Jacobian computed by :math:`m`
adjoints per iteration.
