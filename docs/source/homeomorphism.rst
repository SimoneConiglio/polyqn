The weighted-centre homeomorphism (HomeoQN)
===========================================

This chapter gives a remapping of a polytope by simple bounds that is generic (it uses only the
inequalities :math:`Ax \le b`, never the vertices), exact (every image point is feasible), and whose
local minima are those of the original problem. It is the basis of the research solver HomeoQN
(``research/homeo_qn.py``). Results are in :ref:`homeo-results`. For an introduction without proofs, with
pictures from mechanics and a two-variable beam, see :doc:`homeoqn_simple` (in French).

Setting
-------

:math:`P = \{x \in \mathbb{R}^n : Ax \le b\}` with rows :math:`a_i^\top` (:math:`i = 1..m`), slacks
:math:`s(x) = b - Ax` (the signed distances to the faces when the rows have unit norm) and

  **(H)** :math:`P` is bounded and has a non-empty interior.

Equalities are removed beforehand by :math:`x = x_p + Zy`, with :math:`Z` a basis of their null space;
variables without a finite bound get an artificial one far from the start.

**Lemma 1 (positive dependence).** Under (H), :math:`\operatorname{rank} A = n` and there is
:math:`\lambda > 0` with :math:`A^\top\lambda = 0`. Let :math:`C = \{\lambda \ge 0 : A^\top \lambda = 0\}`.

*Proof.* If :math:`Ad = 0` with :math:`d \ne 0`, :math:`P` contains the line :math:`x + \mathbb{R}d`.
Boundedness means that :math:`Ad \le 0` implies :math:`d = 0`, so no :math:`d` has :math:`Ad \le 0,\
Ad \ne 0`. Stiemke's alternative then gives :math:`\lambda > 0` with :math:`A^\top\lambda = 0`.
:math:`\square`

The map
-------

Let :math:`\Delta = \{\hat w \in \mathbb{R}^m : \hat w \ge 0,\ \sum_i \hat w_i = 1\}` and
:math:`\Delta^\circ` its relative interior (:math:`\hat w > 0`). For :math:`\hat w \in \Delta^\circ`,
:math:`\Phi(\hat w)` is the **weighted analytic centre**

.. math::

   \Phi(\hat w) = \arg\max_{x \in \operatorname{int} P}\ \sum_{i=1}^m \hat w_i \log s_i(x).

The objective is strictly concave (its Hessian :math:`-A^\top \hat W S^{-2} A` is negative definite
because :math:`\operatorname{rank} A = n`) and tends to :math:`-\infty` at the boundary of the compact
set :math:`P`, so the maximiser exists and is unique. Its optimality condition
:math:`\sum_i \hat w_i a_i / s_i = 0` reads, with :math:`\lambda_i = \hat w_i / s_i`,

.. math::
   :label: wac

   A^\top \lambda = 0, \qquad \lambda_i\, s_i(x) = \hat w_i \quad (i = 1..m),\qquad s > 0,\ \lambda > 0.

**Proposition 2 (exact and smooth).** :math:`\Phi(\Delta^\circ) \subset \operatorname{int} P`, and
:math:`\Phi` is :math:`C^\infty` on :math:`\Delta^\circ`.

*Proof.* Feasibility holds by construction. For smoothness, the Jacobian of :eq:`wac` with respect to
:math:`(x, \lambda)` is :math:`\begin{pmatrix} 0 & A^\top \\ -\Lambda A & S \end{pmatrix}`. Eliminating
:math:`d\lambda = S^{-1}(\Lambda A\, dx + \cdot)` leaves :math:`K = A^\top \Lambda S^{-1} A`, which is
positive definite when :math:`\lambda, s > 0` and :math:`\operatorname{rank} A = n`. The implicit
function theorem applies. :math:`\square`

The derivative is :math:`D\Phi(\hat w)\,\delta\hat w = -K^{-1} A^\top S^{-1}\,\delta \hat w`, so a gradient
pulls back as :math:`\nabla_{\hat w}(f\circ\Phi) = -S^{-1} A K^{-1} \nabla f`. This costs one sparse
solve with the matrix of the last Newton iteration.

Exact transport and sections
----------------------------

**Lemma 3 (exact transport).** Let :math:`x = \Phi(\hat w)` with multipliers :math:`\lambda`. For every
:math:`d` with :math:`x + d \in \operatorname{int} P`,

.. math::

   \hat w' = \hat w + \lambda \circ (-A d) = \lambda \circ s(x + d) \in \Delta^\circ
   \qquad\text{and}\qquad \Phi(\hat w') = x + d .

*Proof.* :math:`\hat w' > 0` because :math:`\lambda > 0` and :math:`s(x + d) > 0`. Also
:math:`\sum_i \hat w'_i = 1 - \lambda^\top A d = 1 - (A^\top\lambda)^\top d = 1`. The pair
:math:`(x + d, \lambda)` satisfies :eq:`wac` with the weights :math:`\hat w'`, and that solution is
unique. :math:`\square`

The map is therefore *exactly affine* along the directions :math:`\lambda \circ (-A d)`. This is why
HomeoQN can learn its curvature in :math:`x`: a quasi-Newton step computed in :math:`x` is reproduced
exactly by the weights, as long as it stays inside :math:`P`.

**Theorem 4 (structure).** Under (H):

1. :math:`\Phi : \Delta^\circ \to \operatorname{int} P` is **onto**. For every :math:`\mu \in C` with
   :math:`\mu > 0`, the affine map

   .. math:: \sigma_\mu(x) = \frac{\mu \circ s(x)}{\mu^\top b}

   is a global section: :math:`\Phi \circ \sigma_\mu = \mathrm{id}` on :math:`\operatorname{int} P`.
2. :math:`\Phi` is a **submersion** (:math:`D\Phi(\hat w)` has rank :math:`n`), hence an **open map**.
3. The fibre :math:`\Phi^{-1}(x)` is :math:`\{\sigma_\mu(x) : \mu \in C,\ \mu > 0\}`, a relatively open
   polytope of dimension :math:`m - n - 1`.

*Proof.* (1) :math:`\mu^\top s(x) = \mu^\top b - (A^\top\mu)^\top x = \mu^\top b > 0`, so
:math:`\sigma_\mu(x) \in \Delta^\circ`. The pair :math:`(x,\ \mu / \mu^\top b)` solves :eq:`wac` with
the weights :math:`\sigma_\mu(x)`. Lemma 1 gives such a :math:`\mu`. (2) By Lemma 3,
:math:`D\Phi(\hat w)\,[\lambda\circ(-Ad)] = d` for every :math:`d`. (3) If :math:`\Phi(\hat w) = x`,
then :math:`\hat w = \lambda \circ s(x)` with :math:`\lambda \in C`, :math:`\lambda > 0` and
:math:`\lambda^\top b = \lambda^\top s(x) = 1`. Conversely every such :math:`\lambda` gives a point
of the fibre. :math:`\square`

**Corollary 5 (no spurious minima).** If :math:`\hat w^*` is a local minimiser of :math:`f\circ\Phi`
on :math:`\Delta^\circ`, then :math:`x^* = \Phi(\hat w^*)` is a local minimiser of :math:`f` on
:math:`\operatorname{int} P`.

*Proof.* Let :math:`\lambda^*` be the multipliers of :math:`x^*`. For :math:`x \in \operatorname{int} P`,
:math:`\hat w(x) = \lambda^* \circ s(x)` satisfies :math:`\Phi(\hat w(x)) = x` by Lemma 3, and
:math:`\|\hat w(x) - \hat w^*\| \le \|\lambda^*\|_\infty \|A\|\,\|x - x^*\|`. For :math:`x` close enough to
:math:`x^*`, :math:`f(x) = (f\circ\Phi)(\hat w(x)) \ge (f\circ\Phi)(\hat w^*) = f(x^*)`. :math:`\square`

The proof uses only a continuous local right inverse. It is the general reason why open maps, and
submersions in particular, create no spurious minima, whereas collapsing maps (radial retractions,
Fourier–Motzkin with vanishing intervals) can.

Faces become bounds
-------------------

**Theorem 6 (face alignment).** Let :math:`\hat w^k \in \Delta^\circ` with
:math:`x^k = \Phi(\hat w^k) \to \bar x \in \partial P`, and let :math:`I = \{i : s_i(\bar x) = 0\}`.
Then the multipliers :math:`\lambda^k` stay bounded and :math:`\hat w^k_i \to 0` for every
:math:`i \in I`.

*Proof.* Suppose :math:`\|\lambda^k\| \to \infty` along a subsequence, with
:math:`\lambda^k / \|\lambda^k\| \to \mu \ge 0`, :math:`\|\mu\| = 1`, :math:`A^\top\mu = 0`. For
:math:`j \notin I`, :math:`\lambda^k_j = \hat w^k_j / s_j(x^k) \le 1 / s_j(x^k)` stays bounded, so
:math:`\mu_j = 0`. Hence :math:`\sum_{i\in I} \mu_i a_i = 0` with :math:`\mu_I \ge 0,\ \mu_I \ne 0`, and
the normal cone of :math:`P` at :math:`\bar x` contains a line. A full-dimensional :math:`P` cannot
have such a cone (for :math:`x \in \operatorname{int} P`,
:math:`0 = \sum_I \mu_i a_i^\top(x - \bar x) = -\sum_I \mu_i s_i(x) < 0`). So :math:`\lambda^k` is
bounded, and :math:`\hat w^k_i = \lambda^k_i s_i(x^k) \to 0` for :math:`i \in I`. :math:`\square`

Active constraints of the original problem thus become active **bounds** :math:`\hat w_i = 0` of the
remapped one. Bounds are what box-constrained methods handle well, and that is the point of the
construction. Radial (gauge) maps do not have this property: their kinks run through the interior of
the box, and L-BFGS-B stalls on them.

In floating point, the weights are floored at :math:`\varepsilon = 10^{-13}`
(:math:`\lambda_i s_i = \hat w_i + \varepsilon`). The map is then defined on all of :math:`\Delta`, its
image stays at a distance about :math:`\varepsilon / \lambda_i` from face :math:`i`, and points on a face
are reached to that accuracy. Every evaluated point satisfies :math:`Ax \le b` exactly.

The method
----------

HomeoQN works with :math:`\hat w \in \Delta` and :math:`x = \Phi(\hat w)`, and keeps a compact L-BFGS
matrix :math:`B` in :math:`x`. One iteration:

1. **Active set.** Among the near-active faces (:math:`s_i \le 10^{-2} D`, with :math:`D` a length scale of
   :math:`P`), take those that the quasi-Newton step would cross. Release those whose multiplier in
   step 2 is negative, and repeat.
2. **Landing step.** :math:`d = \arg\min\ g^\top d + \tfrac12 d^\top B d` subject to
   :math:`a_i^\top d = s_i` (:math:`i` active): the step lands on the active faces. This is solved by
   conjugate gradients on :math:`A_a H A_a^\top`, with :math:`H = B^{-1}` in compact form.
3. **Transport.** :math:`\delta\hat w = \lambda\circ(-Ad)` (Lemma 3).
4. **Curvilinear search.** Try :math:`\hat w(\alpha) = \max(\hat w + \alpha\,\delta\hat w,\ 0)` and
   :math:`x(\alpha) = \Phi(\hat w(\alpha))` for :math:`\alpha = 1, \tfrac12, \dots`, with the Armijo test
   :math:`f(x(\alpha)) \le f(x) + 10^{-4}\, g^\top(x(\alpha) - x)`. Where no weight is clipped,
   :math:`x(\alpha) = x + \alpha d` exactly. Where a weight is clipped, the map bends the path along
   that face. This is a projection arc given by the homeomorphism itself.
5. **Update** :math:`B` with :math:`(x_+ - x,\ \nabla f(x_+) - \nabla f(x))`, using Powell's damping.

**Proposition 7.** Every evaluated point is in :math:`P`, :math:`f` decreases monotonically, and if
:math:`g^\top d < 0` the search ends after finitely many trials.

*Proof.* Feasibility comes from Proposition 2, and monotonicity from the acceptance test. If
:math:`g^\top d < 0`, the free faces satisfy :math:`s_i > 0`, so for :math:`\alpha` below
:math:`\min_{i \text{ free},\, a_i^\top d > 0} s_i / a_i^\top d` no weight is clipped. The active faces
are approached and not crossed for :math:`\alpha \le 1`. By Lemma 3,
:math:`x(\alpha) = x + \alpha d`, and the Armijo test holds for :math:`\alpha` small, because
:math:`f(x + \alpha d) = f + \alpha g^\top d + o(\alpha)`. :math:`\square`

**What is not proven yet.** Global convergence to KKT points, and finite identification of the active
set. Where no weight is clipped, the method coincides with a feasible active-set quasi-Newton method
in :math:`x`, so the usual arguments (Bertsekas' projected Newton, L-BFGS-B) should carry over. The
bent arcs need a separate argument.

Cost
----

One evaluation of :math:`\Phi`, warm-started from the previous point, takes a few primal–dual Newton
iterations on :eq:`wac`. Each needs a sparse Cholesky-type solve with
:math:`K = A^\top\Lambda S^{-1} A` (:math:`n\times n`, with the sparsity of :math:`A^\top A`). The gradient
pull-back costs one more solve. At the start, one analytic centre (uniform weights) gives
:math:`\mu > 0` in :math:`C`, and :math:`\hat w_0 = \sigma_\mu(x_0)` maps exactly to the start point
(Theorem 4). No linear programme is needed when :math:`x_0` is interior.

.. _homeo-results:

Results
-------

The table counts evaluations of :math:`f` until convergence. Every run of HomeoQN has zero violation
at every evaluation.

.. csv-table::
   :header: "problem", "n", "HomeoQN", "PolyQN", "SLSQP"

   "HS21", "2", "9", "8", "9"
   "HS24", "2", "2", "3", "16"
   "HS36", "3", "3", "5", "3 (−3243, local)"
   "HS37", "3", "8", "6", "37 (−3405, local)"
   "HS44", "4", "8", "7", "32"
   "HS76", "4", "7", "8", "9"
   "panels", "100", "12", "12", "—"
   "panels", "1 600", "13", "12", "—"
   "panels", "10 000", "14", "16", "—"
   "panels", "40 000", "14", "16", "—"

The HS rows use the benchmark harness: the start is projected onto :math:`P` and is the same for all
solvers. On the panels HomeoQN reaches the same optima as PolyQN. Its wall time is higher (31 s
against a few seconds at :math:`n = 40\,000`), because each evaluation of the map takes a few sparse
factorisations.

Learning the curvature in :math:`x` is essential. With L-BFGS-B applied directly to the weights, the
remapping is still exact and solves the HS problems, but it needs 86 evaluations at :math:`n = 100` and
424 at :math:`n = 400`. The weight space is :math:`m`-dimensional and its fibres (Theorem 4) are
flat directions, so a box-constrained quasi-Newton method learns little in it.

Nonlinear constraints
---------------------

The linear constraints stay in the map; the nonlinear ones :math:`c_E(x)=0`, :math:`c_I(x)\le 0`
enter the x-step through their linearisation, exactly as in an SQP method. The step solves

.. math::

   \min_d\ g^\top d + \tfrac12 d^\top B d\quad\text{s.t.}\quad a_i^\top d = s_i\ (i\in\mathcal A_{lin}),\qquad
   c_j + \nabla c_j^\top d = 0\ (j\in E\cup\mathcal A_{nl}),

with the same active-set rule for both kinds of rows. It is carried to the weights by the exact
transport of Lemma 3, so the linear constraints remain satisfied at every trial point, and the
line search is done on the :math:`\ell_1` merit :math:`f+\sum_j\rho_j|c_j|_+` with Powell's weights;
:math:`B` is updated with differences of the Lagrangian gradient (the linear multipliers cancel,
because the linear constraints are exact). Code: ``research/homeo_nl.py``.

Experiment E1 of gemseo-nlp (14 Hock–Schittkowski problems and Power2, 10 starting points each,
150 runs; cost = evaluations of :math:`f` plus :math:`\nabla f`):

=========  ==========================  ======================
solver     solved (:math:`10^{-6}`)    median cost (solved)
=========  ==========================  ======================
HomeoQN    150                         16
PolyQN     150                         18
SLSQP      150                         19
IPOPT_LM   150                         24
=========  ==========================  ======================

Head to head with PolyQN, HomeoQN is cheaper on 68 runs, equal on 41 and dearer on 41 (geometric
mean of PolyQN's cost over HomeoQN's: 1.10); its median cost is higher on HS006, HS043 and HS065 only:

=========  =======  ======  =====  ========
problem    HomeoQN  PolyQN  SLSQP  IPOPT_LM
=========  =======  ======  =====  ========
HS006      28       24      23     24
HS007      19       20      20     20
HS010      24       24      27     28
HS011      14       15      20     18
HS014      16       16      15     16
HS021      11       17      11     38
HS028      12       20      16     14
HS035      13       16      16     26
HS040      18       18      19     19
HS043      22       18      27     28
HS048      16       20      20     20
HS065      22       19      28     36
HS071      16       16      20     27
HS076      14       18      16     22
Power2     10       12      13     26
=========  =======  ======  =====  ========

HS006 and HS043 have neither bounds nor linear constraints: the map is the identity there and the
two methods differ only in their SQP layer. Two details of that layer matter: the initial metric and
the backtracking. (With them HS006 took 24 and HS043 20; the later changes for the L-bracket and CUTEst,
`Scale of the metric`_, cost them 4 and 2.) The first step now has length
:math:`\max(1, D/10)` (:math:`B_0 = |g|/\max(1,D/10)\,I`): unit length as in PolyQN on small or
unbounded domains, where :math:`D/10` made it four times too short, and longer on large polytopes
(HS065, where a unit step cost one more evaluation per run). The backtracking interpolates the merit
quadratically, safeguarded in :math:`[0.1,0.5]`, instead of halving.

What was needed near the solution:

* the step's active set considers *every* nonlinear row whose linearisation the step would cross,
  not only the rows already near activity. Without it a quasi-Newton step could jump over a slightly
  inactive constraint (Power2: :math:`0.5-x_1^3\le 0` at :math:`-0.02`), land where its gradient
  vanishes and blow up the multiplier and the penalty weight (Power2 went from 33 to 10, HS071 from
  24 to 14);
* merit weights :math:`\rho_j = 2|z_j|` (with :math:`\rho_j=|z_j|` the predicted decrease vanishes);
* a second-order correction and a non-monotone acceptance of a full step that halves the
  violation (Maratos effect);
* an iterative refinement of the step so that the landing rows hold to round-off (otherwise the map
  bends the residual against the faces and the linearisation of the nonlinear rows is lost).

Experiments E2 and E3 (nonlinear constraints, up to 3000 variables)
-------------------------------------------------------------------

Same instances, budgets and rules as the reference runs (``research/run_nl_exp.py``). E2 varies
:math:`n` from 10 to 3000 (30 runs), E3 varies the number of constraints from 3 to 900 at
:math:`n=500` (18 runs). HomeoQN stops on its own test, with a violation below :math:`10^{-6}`, on
the 48 runs. Evaluations needed to come within :math:`10^{-6}\max(1,|f^\star|)` of the best value
found:

==========  ==============  ==============  ==============  ==============
solver      E2 reached      E2 median       E3 reached      E3 median
==========  ==============  ==============  ==============  ==============
HomeoQN     20/30           13              18/18           14
PolyQN      20/30           13              18/18           14
IPOPT_LM    28/30           21              18/18           29
SLSQP       20/24           37              not run         not run
==========  ==============  ==============  ==============  ==============

* The ten E2 runs not reached are all on the ``chained`` problem, which has two local minima, 0 and
  6.2325. HomeoQN and PolyQN end at the second one from every start; IPOPT_LM and SLSQP sometimes
  find the first.
* With 900 constraints for 500 variables HomeoQN takes 14 to 15 evaluations to its stop, PolyQN 14. It took 39 to
  41 before *penalty steering*: the first linearisations are inconsistent, and the elastic QP returned
  multipliers at its cap, then fixed at :math:`10^6` (the true ones are about 17). They entered the
  secant pairs (:math:`\gamma` near :math:`10^6` instead of 10) and the merit weights, which took
  tens of iterations to come back to scale. The cap now starts at ten times :math:`|\nabla f|` over
  the median norm of the rows and is raised tenfold only while that reduces the linearised violation,
  as in PolyQN. The predicted decrease of the merit also counts the violation the elastic step leaves.
  On the L-bracket (8 uniform starts) the change is neutral at :math:`N=30` (median 136 factorisations
  against 138) and dearer at :math:`N=40` (223 against 180); it removes one false convergence.
* At a tolerance of :math:`10^{-8}` it reaches 14 runs of E2, as PolyQN, and 16 of E3, PolyQN 18. In
  the two others PolyQN's value is that of a point violating the constraints by about
  :math:`10^{-6}`.

* Its linear algebra is dense here: 37 s at :math:`n=3000` with 900 constraints, against 1.7 s for
  PolyQN and 4.3 s for IPOPT_LM (reference times recorded in an earlier run).

Stopping test
-------------

HomeoQN stops when the predicted decrease of the merit is below :math:`10^{-9}(1+|\phi|)` with a
nonlinear violation below :math:`10^{-8}` (before: :math:`10^{-7}` and :math:`10^{-6}`). The median
number of evaluations goes from 8 to 8 on E1, 13 to 14.5 on E2 and 14.5 to 18.5 on E3 (19 with the final
code). Two corrections
were needed.

* *Reachable faces.* The map keeps every slack above :math:`\varepsilon/\lambda_i` (about
  :math:`5\cdot10^{-9}` with 1000 variables), but the step aimed at slack 0. The shortfall came back as a
  violation of the nonlinear rows of :math:`10^{-8}` that no step could remove. The step now aims at
  :math:`s_i=\varepsilon/\lambda_i`.
* *Confirmation.* A spoiled secant metric (scaling of :math:`10^{10}` on some L-bracket starts) makes every
  step tiny, which looked like convergence: two runs at :math:`N=50` stopped at volumes 0.594 and 0.521
  with a relative stationarity residual near 0.7. Every stop is now confirmed with the initial metric,
  without any evaluation. If that step still predicts a decrease, the iterations restart from it. The
  two runs then reach 0.466.

Such tolerances make no engineering sense on the L-bracket. A loose tolerance on the predicted decrease
is no substitute: it can be small at one isolated iterate, and the runs would stop up to 27 % above their
final volume. The option ``stall`` stops when the volume varies by less than 0.2 % over 20 iterations with
a violation below :math:`10^{-3}`, and does so again after a restart from the initial metric. On 13
runs (:math:`N=30, 40, 50`, starts 0.65 to 1) eleven end within 1.5 % of the best volume the strict test
gave from the same start, for about two thirds of its factorisations. Two starts at :math:`N=50` (0.8
and 0.95) stopped on a plateau near 0.56 and 0.59, and :math:`N=80` at 0.550: the metric was at fault,
see `Scale of the metric`_.

Scale of the metric
-------------------

On the L-bracket the scaling :math:`\gamma` of :math:`B_0` rose to :math:`10^{12}`; the steps became tiny
and the volume looked steady. Two changes removed this.

* *Multipliers of the secant pairs.* Those of the step contain a part that repairs the violation,
  proportional to :math:`B`; in :math:`y` it makes the next :math:`B` larger, and so on. When they exceed
  ten times those of the same active rows with a zero right-hand side, the latter are used.
* :math:`\gamma=s^\top y/s^\top s`, the curvature along the step, instead of
  :math:`y^\top y/s^\top y`, that of the stiffest direction; at least :math:`0.1\,|y|/|s|` (before
  damping) and :math:`|g|` over the longest step allowed, :math:`10(1+|x|_\infty)`.

Volumes and evaluations with ``stall`` (one factorisation per evaluation):

=========  =====================  =====================  =====================
:math:`N`  start 1                second start           third start
=========  =====================  =====================  =====================
30         0.469 / 49             0.453 / 63 (0.9)       0.453 / 69 (0.8)
40         0.458 / 82             0.457 / 65 (0.95)      0.457 / 150 (0.8)
50         0.461 / 134            0.469 / 86 (0.95)      0.455 / 155 (0.8)
80         0.440 / 250            not run                not run
100        0.434 / 500 (*)        not run                not run
=========  =====================  =====================  =====================

(*) Not converged: the run reached its limit of 500 evaluations (98 minutes) with a violation of
:math:`2\cdot10^{-2}`, against the :math:`10^{-3}` that ``stall`` requires, so this volume is not that of
a feasible design.

From the start 1, :math:`N=30` ends at a slightly worse local minimum than from the two others.

.. _subproblem-cost:

Cost of the step's QP
---------------------

On the plates of :doc:`structures` with 1024 variables and 3968 slope constraints, 93 % of the time went into the
step's QP. Two changes reduced it; the results above on the L-bracket were obtained before them.

* *Sparse rows stay sparse.* With an L-BFGS metric the interior point turned every row dense. When there are more rows
  than variables and most rows hold few entries, the :math:`n\times n` system is now formed with a sparse product for these
  rows and a rank-k update for the others, with iterative refinement. Rows with a free multiplier (equalities) keep
  the former factorisation.
* *Fewer solves per iteration*, with a matrix-free Jacobian only. The scale of the QP comes from the length of the last step,
  instead of a second solve to find it. The QP takes the nonlinear rows near activity, and is solved again when the step crosses
  another one. With more general linear rows than variables, the margin that defines "near" now follows what the last steps
  needed. With fewer, taking more rows made the L-bracket 2 to 4 times slower, so the margin stays fixed.

On one machine the two plates went from more than 900 s to 262 and 530 s with the first change, then to 103 and 228 s with the
second. The second also made the trusses, the wing boxes and the L-bracket at :math:`N=40, 50` 1.3 to 2.2 times faster, one
run each, with equivalent objectives.

CUTEst with nonlinear constraints
---------------------------------

All S2MPJ/CUTEst problems with quadratic or general constraints and an objective, :math:`n\le 200` and
:math:`m\le 500` at their default size: 317 problems (``benchmarks/nonlinear/run_cutest_nl.py``; budget
:math:`100(n+1)` evaluations, at most 2000, and 30 s). A point is feasible when the absolute violation is
at most :math:`10^{-6}`; "best" means within the tolerance, times :math:`\max(1,|f|)`, of the lowest
feasible value found by the four solvers or by earlier versions of HomeoQN.

==================  =========  ==============================  ==============================
solver              feasible   best at :math:`10^{-4}`         best at :math:`10^{-6}`
==================  =========  ==============================  ==============================
HomeoQN             297        259                             252
IPOPT_LM            305        257                             243
PolyQN              297        252                             241
SLSQP               280        248                             246
HomeoQN, before     274        234                             222
==================  =========  ==============================  ==============================

On the problems both solve at :math:`10^{-4}`, HomeoQN takes fewer evaluations than IPOPT_LM on 145 and
more on 68 (20 ties), than PolyQN 101 and 84 (44), than SLSQP 111 and 74 (33).

**These counts are optimistic for HomeoQN**: its defects were found and corrected on these very
problems, while the other solvers were run as they are. They need confirmation on other problems. Timings
are not compared, the machine being shared between runs. The corrections, none specific to a problem:

* map: the floor :math:`\varepsilon` goes from :math:`10^{-12}` to :math:`10^{-13}`, with Newton's iterations continued
  until each weight is accurate relatively; the artificial box on unbounded directions is smaller;
* step: rows scaled to unit norm in the linear systems, elastic QP solved in scaled variables, refined on
  its active rows, and by an indefinite system when the normal equations fail (dependent rows);
* globalisation: step limited to :math:`10(1+|x|_\infty)`; violation limited to ten times its initial
  value (at least 10), since the merit can fall without bound while its weights are too small; memory
  dropped after three short steps in a row;
* the confirmation of a stop keeps the cap on the multipliers;
* a run that ends infeasible restarts twice at most, from a point moved at random by 10 %.

HomeoQN finds no feasible point on 13 problems where another solver, or an earlier version, finds one:
ALJAZZAF, DISC2, DISCS, DRUGDISE, HS87, HS99EXP, LAKES, LOOTSMA, NET1, POLAK5, SNAKE, SSEBNLN and TRO6X2.
On LAKES, and on MANNE, it stops at once because it finds the linear constraints infeasible.

*Quadratic bounds.* Replacing the linearisation of the inequalities by quadratic upper bounds (scalar or
diagonal, as in GCMMA) was tried on E1, 17 runs of E2/E3, 101 of these problems and the L-bracket, against
the version before the last corrections. It saves a few evaluations on small smooth problems (HS043 11 to
8, HS100 15 to 11), but solves 69 to 76 of the 101 problems, against 75, costs two to eight times more
per step, and does not improve the L-bracket at :math:`N=30`. It was not kept.

CUTEst (linearly constrained set)
---------------------------------

HomeoQN on the 129 linearly constrained S2MPJ/CUTEst problems with :math:`n\le 200` (budget
:math:`100(n+1)` evaluations, 30 s), same starting points as the other solvers. Solved: the best
feasible value within :math:`\tau\,|f_0-f^\star|` of the best value any run found. Three successive
versions of HomeoQN:

==================  ======================  ======================  ======================
solver              :math:`\tau=10^{-3}`    :math:`\tau=10^{-5}`    :math:`\tau=10^{-7}`
==================  ======================  ======================  ======================
**HomeoQN, final**  **118**                 **117**                 **105**
PolyQN              112                     109                     93
NLOPT_SLSQP         106                     105                     99
SLSQP               105                     105                     98
NLOPT_MMA           39                      36                      34
HomeoQN, first      71                      67                      56
HomeoQN, second     91                      87                      77
HomeoQN, third      113                     111                     95
==================  ======================  ======================  ======================

First to second: implicit equalities detected (22 "no interior point" failures removed). Second to
third: the robust map described below (23 Newton failures removed). Third to final: diagonal scaling
of the variables by their range (HS54), per-component small-step test, small-decrease test relative
to :math:`|f|` (PENTAGON), start pulled in by :math:`10^{-9}` of the slack instead of
:math:`10^{-3}`, particular solution of the equalities next to :math:`x_0` (SPANHYD), a single
feasible point returned at once (SOSQP1). The final version runs without error on 127 of the 128
problems; NASH is reported infeasible, as it is (every solver ends with violation 1). On SPANHYD it
reaches :math:`f=239.738` (feasible to :math:`2\cdot10^{-14}`), where the other solvers stop at 1202.8 or above.

On the 104 problems solved by both HomeoQN and PolyQN at :math:`10^{-5}`, HomeoQN is cheaper
(geometric-mean evaluation ratio 0.92): cheaper on 51, equal on 23, dearer on 30; 13 problems are
solved only by HomeoQN, 5 only by PolyQN. Of the problems counted as unsolved, HATFLDH and
NCVXQP1 end at another local minimum (PolyQN restarted from HomeoQN's point does not improve it);
HS41, HS55, RDW2D51F, SOSQP1 and STANCMIN start at the optimum and stay there, a difference of
order :math:`10^{-10}` with the best value found by solvers allowed a :math:`10^{-6}` violation.

Implicit equalities (fixed variables, rows tight on the whole polytope) are detected by one linear
programme and moved to the null space.

Robustness of the map (developed on synthetic copies of the failing geometries:
third- and fourth-difference cones as in LISWET, banded rows as in QPBAND, a free 6-variable
polytope with 15 rows, then confirmed on CUTEst above). The failures had three causes, now removed:

* *scale*: the artificial box on unbounded polytopes was at :math:`10^3(1+|x_0|_\infty)`, so slacks
  ranged over 15 decades and :math:`b-Ax` lost its digits. The box is now at :math:`10(1+|x_0|_\infty)`
  and widened a hundredfold, from the current point, whenever it is active at the end;
* *the step's QP*: with nearly parallel faces the add/release rule did not settle and the map had to
  bend a step crossing tens of faces. When it does not settle in 12 rounds, the QP on the near faces
  is now solved exactly by PolyQN's dual solver;
* *the inner Newton*: when the primal-dual Newton (and the continuation in the weights) fails, a
  damped primal Newton on :math:`-\sum_i \hat w_i\log s_i` with backtracking takes over. It is
  globally convergent (convex, self-concordant up to the weights' scale) and falls back on a
  least-squares solve of :math:`\mathrm{diag}(\sqrt{\lambda/s})A\,dx=-\sqrt{\lambda s}` when the
  normal matrix is numerically singular. The analytic centre at the start uses the same routine (the
  former undamped step could leave the polytope and give negative weights).

All synthetic cases reach PolyQN's optimum to eight digits; HS, panels up to :math:`n=10\,000`
(12 evaluations, 6 s) and E1 are unchanged or cheaper.
