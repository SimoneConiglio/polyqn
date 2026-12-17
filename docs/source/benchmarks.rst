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

   "36", "0.2 s (8 ev.)", "0.2 s (14 ev.)", "0.2 s (14 ev.)"
   "100", "0.4 s (10 ev.)", "0.3 s (20 ev.)", "1.0 s (20 ev.)"
   "256", "0.5 s (11 ev.)", "3.4 s (33 ev.)", "25 s (33 ev.)"
   "400", "1.0 s (11 ev.)", "16 s (40 ev.)", "64 s (23 ev.)"

Scaling to 10 000 variables
---------------------------

``scaling.py`` calls :func:`polyqn.minimize` directly, without GEMSEO, and SciPy's SLSQP while it is affordable.
Time is wall time on one core; memory is the peak of Python/NumPy allocations.

.. csv-table::
   :header: "n", "constraints", "nnz", "polyqn evaluations (to 1e-6 / total)", "polyqn time", "polyqn memory", "SLSQP calls", "SLSQP time"

   "100", "430", "1 440", "8 / 10", "0.08 s", "0.2 MB", "32", "0.07 s"
   "400", "1 760", "6 080", "9 / 11", "0.13 s", "0.8 MB", "68", "13.7 s"
   "900", "3 990", "13 920", "9 / 12", "0.28 s", "1.8 MB", "98", "196 s"
   "1 600", "7 120", "24 960", "8 / 10", "0.63 s", "3.2 MB", "–", "–"
   "4 900", "21 910", "77 280", "10 / 13", "0.39 s", "9.7 MB", "–", "–"
   "10 000", "44 800", "158 400", "10 / 13", "0.75 s", "19.7 MB", "–", "–"

- **Evaluations** do not depend on :math:`n`.
- **Memory** is linear.
- **Time** stays below one second up to :math:`n = 10^4`.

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
