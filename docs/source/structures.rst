Structural sizing benchmark
===========================

CUTEst has few problems from structural sizing: many constraints, most of them the response of a
finite element model, with a cost dominated by linear solves. ``benchmarks/structures`` adds a set whose
size can be chosen, with exact gradients and products :math:`Jv` and :math:`J^\top w` that do not form the
Jacobian. HomeoQN with nonlinear constraints (see :doc:`homeomorphism`) is compared here with four other solvers.

In short:

- **At** :math:`n\approx 1000`, from the uniform start, HomeoQN solves 7 of the 8 original instances and 8 of 8
  new ones at the strict level; IPOPT with a limited-memory Hessian solves 4 of 8 in both sets.
- **At** :math:`n\approx 100`, IPOPT finds better points on plates with several local minima, and solves more
  of the new instances (24 of 38 runs against 18).
- **The solver was corrected twice after its first results on the original instances.** The new instances were
  fixed before any compared solver ran on them, to test the corrected version. They come from the same families.

Problems
--------

=======  =================================================================  ====================  =================
family   problem                                                            linear rows           nonlinear rows
=======  =================================================================  ====================  =================
B2       truss, volume; stresses and displacements, 2 or 3 load cases       0                     about :math:`2nL`
B3       B2 with Euler buckling                                             0                     about :math:`3nL`
Cs       plate under pressure, one thickness and one von Mises stress per   about :math:`4n`      :math:`n`
         element, limited thickness jump between neighbours
D        simplified wing box with stiffened panels, 3 variables per panel,  0                     10 per panel, and 4
         2 load cases: strength, buckling, tip deflection
=======  =================================================================  ====================  =================

(:math:`L`: number of load cases.) The benchmark also has beams and compliance trusses with a known global
optimum (A, B1), used to check the models, and variants with linear design rules. Plate C is Cs without the limit
on thickness jumps. Its result depends mostly on the start: **no solver solves it** at :math:`n\approx 1000`,
and it is left out of the totals. This was decided after seeing the results on C, where HomeoQN also failed.

Each family has two original configurations (supports and loads) and two new ones. The full specification is in
``benchmarks/structures/SPEC.md`` and every result in ``RESULTS.md`` (both in French).

Protocol
--------

- One BLAS thread per process; 240 s per run at :math:`n\approx 100`, 900 s at :math:`n\approx 1000`.
- A verdict is computed from the returned point, never from the solver's message. Levels (violation, relative gap
  to the reference): **strict** (:math:`10^{-6}`, 0.1 %), **loose** (:math:`10^{-4}`, 1 %), **1 %** (1 %, 1 %).
- The reference is the best value known, from IPOPT with exact second derivatives, several starts and restarts from the
  end points of the compared solvers. It is not proved to be a global optimum.
- HomeoQN: ``tol = 1e-7``, ``ctol = 1e-6``, no ``stall``.
- IPOPT L-BFGS: same formulation, first derivatives only, memory 10, MUMPS, other options at their defaults. It needs the
  complete Jacobian; HomeoQN forms only the rows near activity.
- MMA-KS: lower-bound KS aggregation, one aggregate per type of constraint, allowable updated after
  each block of 200 iterations. It does not apply to Cs, which has linear rows.
- ALGENCAN 3.1.1: augmented Lagrangian, products only.

Results with about 1000 variables
---------------------------------

Runs solved from the uniform start, strict / loose / 1 %:

================  =====================  =====================
solver            original instances     new instances
================  =====================  =====================
**HomeoQN**       **7 / 8 / 8** of 8     **8 / 8 / 8** of 8
IPOPT L-BFGS      4 / 4 / 6 of 8         4 / 4 / 6 of 8
MMA-KS            0 / 0 / 2 of 6         0 / 2 / 2 of 6
ALGENCAN          0 / 0 / 1 of 8         0 / 2 / 2 of 8
================  =====================  =====================

Gap to the reference and time. (l): stopped at 900 s.

=================  ======================  ========================  ===========  ===========
instance           HomeoQN                 IPOPT L-BFGS              MMA-KS       ALGENCAN
=================  ======================  ========================  ===========  ===========
*Original*
B2 cantilever      0.00 %, 119 s           0.02 % (a), 900 s (l)     59.9 %       19.0 %
B2 bridge          0.00 %, 45 s            0.43 % (a), 900 s (l)     14.0 %       17.0 %
B3 cantilever      0.00 %, 148 s           22.4 %, 900 s (l)         16.9 %       12.4 %
B3 bridge          0.11 % (b), 94 s        159 %, 900 s (l)          24.6 %       11.7 %
Cs simple          0.00 %, 121 s           0.00 %, 508 s             n/a          0.04 % (a)
Cs clamped         0.02 %, 255 s           0.00 %, 600 s             n/a          2.86 %
D cantilever       0.00 %, 43 s            0.00 %, 14 s              0.64 % (a)   2.78 %
D propped          0.00 %, 32 s            0.00 %, 52 s              0.59 % (a)   1.87 %
*New*
B2 wall            0.003 %, 31 s           0.12 % (a), 900 s (l)     40.3 %       13.0 %
B2 propped         0.000 %, 64 s           0.62 % (a), 900 s (l)     5.9 %        15.8 %
B3 wall            0.009 %, 62 s           3.2 %, 900 s (l)          64.6 %       5.5 %
B3 propped         0.024 %, 73 s           6.5 %, 900 s (l)          23.5 %       7.5 %
Cs mixed           0.011 %, 253–277 s      0.005 %, 562–602 s        n/a          2.2 %
Cs strip           0.012 %, 178–220 s      0.007 %, 532–699 s        n/a          0.45 %
D mid-span         0.000 %, 12–17 s        0.000 %, 119–165 s        0.40 %       0.42 %
D engine           0.000 %, 32–46 s        0.000 %, 11–14 s          0.43 %       2.4 %
=================  ======================  ========================  ===========  ===========

(a) Gap below 1 %, but a violation above :math:`10^{-4}`: not solved at the loose level. (b) Just above the
strict threshold of 0.1 %.

- **Trusses.** IPOPT is stopped by the clock on all eight. Its factorisation with a dense Jacobian of thousands of rows
  takes nearly all the time, 21 to 150 s per iteration on the original instances. This says nothing of its convergence: at
  :math:`n\approx 100` it solves 23 of the 24 truss runs. Another formulation or linear solver might help it; none was tried.
- **Plates and wing boxes.** Both solve all eight. HomeoQN is 1.6 to 10 times faster on six, IPOPT about three
  times faster on two (D cantilever and D engine).
- **Precision.** IPOPT ends closer to the reference on three of the four plates, and with smaller KKT residuals: those of
  HomeoQN reach :math:`4\cdot 10^{-3}`, as it stops on the predicted decrease of its merit function.
- **MMA-KS** takes 1 to 5 s where it applies, but ends 6 to 65 % above the reference on the trusses.

The times of HomeoQN and IPOPT come from the same shuffled campaigns and can be compared. Speeds of that machine changed by 30 to
60 % from one day to another.

Five starts on the original plates
----------------------------------

:math:`n=1024`; uniform, infeasible and three random starts (30 % around the uniform one), fixed beforehand.

===========  ==============  ========  ========================  =======================
plate        solver          strict    gap, median / worst       time, median (range)
===========  ==============  ========  ========================  =======================
Cs simple    HomeoQN         5 of 5    0.001 / 0.003 %           121 s (113–188)
Cs simple    IPOPT L-BFGS    5 of 5    0.003 / 0.004 %           760 s (326–900)
Cs clamped   HomeoQN         5 of 5    0.053 / 0.055 %           220 s (178–300)
Cs clamped   IPOPT L-BFGS    5 of 5    0.002 / 0.013 %           602 s (453–900)
===========  ==============  ========  ========================  =======================

With a threshold of 0.05 % instead of 0.1 %, HomeoQN would miss three of its five runs on the clamped plate, and IPOPT none.

Results with about 100 variables
--------------------------------

Three starts, ten for Cs; 38 runs per set. Runs solved, strict / loose:

================  ====================  ===============  =====================  ===============
solver            original instances    of which Cs      new instances          of which Cs
================  ====================  ===============  =====================  ===============
HomeoQN           28 / 32               10 / 14 of 20    18 / 36                0 / 18 of 20
IPOPT L-BFGS      27 / 37               9 / 19 of 20     24 / 37                7 / 20 of 20
SLSQP             27                    10 of 20         18 / 37                1 / 20 of 20
ALGENCAN          11                    0 of 20          15 / 30                0 / 13 of 20
MMA-KS (of 18)    0                     n/a              0 / 0                  n/a
================  ====================  ===============  =====================  ===============

(SLSQP, ALGENCAN and MMA-KS on the original instances: strict level only. SLSQP had 60 s there.)

HomeoQN solves every run on B2, B3 and D. **The plates are its weak point at this size**: it converges, but to
slightly worse points. On the new ones its median gaps are 0.27 and 0.75 %, against 0.08 and 0.33 % for IPOPT. On the original
clamped plate, 63 % of 80 random starts end 5 to 7 % above the best value known. The cause is not known; it
does not appear at :math:`n\approx 1000`.

What the corrections changed
----------------------------

The solver was frozen (commit ``b0d1205``) before the benchmark, and solved 5 of the 8 original instances at the strict level: the two
plates were stopped at 900 s. Two corrections of the cost of the step's QP followed, described in :ref:`subproblem-cost`:

===========  ===============  ===============  ===============
version      strict, of 8     Cs simple        Cs clamped
===========  ===============  ===============  ===============
``b0d1205``  5                900 s (l)        900 s (l)
``7c4aff7``  7                274 s            803 s
``9da28d8``  7                121 s            255 s
===========  ===============  ===============  ===============

Neither tunes a parameter on the results, but the second was chosen among several variants by its results on the original
instances, including those meant for validation, and on the L-bracket. The original set is therefore no
longer an independent test of HomeoQN; the new one was built for that. It has now been seen in turn, and cannot serve again
for a future version. The other solvers were not modified.

A variant limiting each step to 0.2 times the range of each variable was also run. It solves the same instances at
:math:`n\approx 1000` and brings nothing clear; it is not in the published solver.

Limits
------

- One start per instance at :math:`n\approx 1000`, except on the two original plates.
- The new instances change supports and loads, not the type of problem. The benchmark and HomeoQN come from the same project.
- Nothing was run above :math:`n\approx 1000`.
- The wing box is a simplified model: no webs, ribs or shear in the covers.
- These results do not carry over to topology optimisation: on the L-bracket with :math:`N=100`, HomeoQN had not converged after 500
  evaluations (see :doc:`homeomorphism`). That run has not been repeated with the two corrections.

Running it
----------

From ``benchmarks/``, with ``clarabel``, ``scs`` and ``cyipopt`` installed::

    export OPENBLAS_NUM_THREADS=1
    python -m pytest structures/test_structures.py
    python -m structures.check_homeo S B2          # HomeoQN, n = 100
    python -m structures.check_homeo ipopt S B2    # IPOPT L-BFGS
    python -m structures.summarize                 # references and verdicts

All commands are in section 8 of ``SPEC.md``.
