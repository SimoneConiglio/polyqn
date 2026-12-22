Theory
======

Overview
--------

``polyqn`` solves

.. math::

   \min_x f(x) \quad\text{s.t.}\quad A x \le b,\quad A_E x = b_E,\quad l \le x \le u,
   \quad c_I(x) \le 0,\quad c_E(x) = 0,

for smooth :math:`f` and :math:`c` whose gradients are available, typically from a simulation and
its adjoint. It rests on three ideas, each answering a limitation of the previous one:

1. **Curvature in the design space, constraints in the subproblem.** A limited-memory BFGS matrix
   :math:`B_k`, built from the pairs :math:`(\Delta x, \Delta \nabla f)`, defines a quadratic model at
   each iterate. The model is minimised over the linear constraints exactly, so every evaluated design
   satisfies them. This is the step of an SQP method, but without its dense algebra.
2. **The subproblem through its dual.** The dual of "quadratic model over a polytope" has bound
   constraints only, and the inverse of a compact L-BFGS matrix is a diagonal plus a low-rank term. A
   dual iteration therefore needs a few sparse products with :math:`A` and :math:`A^\top`, and nothing
   of size :math:`n\times n` or :math:`m\times m` is formed.
3. **Nonlinear constraints as elastic rows.** A linearised nonlinear constraint is one more row of the
   same dual, with its multiplier in a box :math:`[0, \mu]`. The penalty :math:`\mu` keeps the
   subproblem feasible when the linearisation is not, and an exact :math:`\ell_1` merit function
   decides which steps to accept.

The figure shows the first idea at work on a Rosenbrock function over a pentagon. PolyQN takes as many
evaluations as SLSQP, which solves the same subproblem with dense algebra. The method of moving
asymptotes, which replaces the curvature by separable convex approximations, needs ten times more.
All three keep every iterate in the pentagon.

.. image:: _static/theory_feasible_path.png
   :width: 100%

One iteration, at :math:`x_k` with :math:`g = \nabla f(x_k)` and :math:`J = \nabla c(x_k)`:

.. code-block:: text

   1. model      q(d) = g.d + 1/2 d.B d  (+ mu * l1 violation of c + J d)
   2. subproblem d = argmin q(d) subject to the linear constraints on x + d
                 - dual, projected quasi-Newton or projected Newton     (default)
                 - primal interior point, bounds out of the dual        (many local constraints)
   3. step       x+ = x + alpha d, alpha <= ratio test of the linear rows, Armijo on the merit
   4. update     pair (x+ - x, grad L(x+) - grad L(x)), Powell damping; multipliers -> merit weights

Which variant for which problem:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Problem
     - What ``polyqn`` does
   * - Linear constraints and bounds only, up to :math:`10^4`–:math:`10^5` variables
     - Dual subproblem; every iterate feasible; evaluations independent of :math:`n` on the panel
       family.
   * - A few nonlinear constraints next to linear ones
     - Elastic SQP, dual subproblem (``subproblem="auto"``).
   * - One nonlinear constraint per element (stress), up to about :math:`10^3` of them active
     - Elastic SQP with the interior-point subproblem (``"auto"`` switches to it when the dual
       fails, or ``subproblem="ip"``). Each iteration needs the full Jacobian: one adjoint per
       constraint.
   * - Many thousands of active local constraints, or an expensive adjoint
     - Aggregate them (KS or unified aggregation and relaxation, with an allowable correction) and
       treat the aggregate as one nonlinear constraint, with ``warm_start`` across the corrections.
       See :ref:`stress-constraints`.

From remapping to feasible quasi-Newton
---------------------------------------

This section tells how the method was found; the method itself starts at `The method`_.

The starting point is a reparametrisation :math:`x = \Phi(t)` of the polytope

.. math::

   P = \{x : A x \le b\}

by the unit box, so that a bound-constrained method applied to :math:`f \circ \Phi` satisfies
the linear constraints automatically.

Open maps create no spurious minima
   If :math:`\Phi` is continuous, onto and **open**, every local minimiser :math:`t^*` of
   :math:`f\circ\Phi` maps to a local minimiser :math:`\Phi(t^*)` of :math:`f` on :math:`P`.
   Indeed, the image of a neighbourhood of :math:`t^*` is a neighbourhood of :math:`\Phi(t^*)` in
   :math:`P`. Non-open maps fail:

   - collapsing maps such as stick-breaking or Fourier–Motzkin elimination with :math:`U_k = L_k` do;
   - so does a linear program on the triangle, whose pulled-back problem has a spurious local
     minimum on a collapsed edge.

   Saddle points of :math:`f\circ\Phi` are harmless for gradient methods, but spurious minima are not.

The simplex map
   The map

   .. math::

      \varphi_i(t) = t_i \int_0^1 \prod_{j\ne i}(1 - t_j u)\,du = \mathbb E\!\left[\frac{B_i}{|B|}\right],
      \qquad B_i \sim \mathrm{Bernoulli}(t_i),

   (with :math:`0/0 = 0`) is a homeomorphism of :math:`[0,1]^k` onto
   :math:`\Delta_k = \{\lambda\ge0, \sum\lambda\le1\}`.

   - Its Jacobian is a Z-matrix with dominant columns, and :math:`\det J > 0` unless two coordinates
     equal 1.
   - Faces map to faces: :math:`t_i = 0 \Leftrightarrow \lambda_i = 0`, and :math:`\max_i t_i = 1
     \Leftrightarrow \sum\lambda = 1`.
   - Restricted to a face, the map is the simplex map of that face. This gives an induction on the
     dimension for injectivity.

   .. image:: _static/theory_simplex_map.png
      :width: 80%

   Composed with a vertex representation
   :math:`x = x_0 + \sum_v \lambda_v (v - x_0)`, which is affine and therefore open on the simplex, it
   gives an exact, :math:`C^\infty`, open and face-aligned parametrisation of :math:`P`. See
   :mod:`polyqn.lift`.

Lessons from the experiments
   Three findings shaped the method:

   1. Radial maps (gauge functions) are either inexact (smoothed gauge, which needs a continuation on the
      smoothing) or only Lipschitz on the boundary. Then L-BFGS-B stalls at box corners, so exactness,
      :math:`C^1` and face alignment must hold together.
   2. The lazy vertex lift is exact and smooth. It adds vertices by LP pricing,
      :math:`\min_{v\in P}\nabla f\cdot v`, whose gap is the Frank–Wolfe certificate. Restarting
      L-BFGS-B on the lifted box each time the face grows loses all curvature information, and the
      number of evaluations then grows with the dimension of the optimal face.
   3. Keeping the curvature pairs in **x-space** removes this dependence. The lift then only serves to
      minimise a quadratic model over :math:`P`, and that subproblem is better solved directly.

The method
----------

At an iterate :math:`x_k \in P`, with :math:`g = \nabla f(x_k)`:

1. **Model.** :math:`q(d) = g^\top d + \tfrac12 d^\top B_k d`, where :math:`B_k` is a compact
   limited-memory BFGS matrix (:class:`polyqn.CompactLBFGS`) with Powell damping, so it stays positive
   definite on nonconvex problems.
2. **Subproblem.** :math:`d_k = \arg\min\{q(d) : A_I (x_k + d) \le b_I,\ A_E (x_k+d) = b_E\}`. With
   :math:`H = B_k^{-1} = h_0 I + U K U^\top` (Woodbury), the dual

   .. math::

      \min_{z_I\ge0,\ z_E}\ \tfrac12 (g + A^\top z)^\top H (g + A^\top z) + z^\top s,
      \qquad s = b - A x_k,

   has bound constraints only. It is solved by a projected quasi-Newton method
   (:func:`polyqn.solve_dual`):

   - :math:`\varepsilon`-active multipliers are sent to 0;
   - the free ones follow a compact L-BFGS direction;
   - the step is the exact minimiser along the direction (the dual is quadratic), then projection and
     Armijo backtracking.

   The dual is warm-started from one outer iteration to the next, and its accuracy is adapted to the
   current decrement. Equalities are then enforced exactly, by an orthogonal correction with a sparse
   factorisation of :math:`A_E A_E^\top` computed once.
3. **Line search.** Armijo backtracking along :math:`x_k + \alpha d_k`, with
   :math:`\alpha \le \alpha_{\max}` given by a ratio test on the inequalities. The segment lies in
   :math:`P` because :math:`P` is convex, so every evaluated point is feasible. The full step is
   usually accepted, which costs one evaluation of :math:`(f, \nabla f)` per iteration.
4. **Update.** Store the pair :math:`(x_{k+1} - x_k,\ \nabla f_{k+1} - \nabla f_k)`.

The method stops when the model decrement :math:`-g^\top d_k` falls below
:math:`\mathrm{tol}\,(1 + |f|)`. Since :math:`B_k` is positive definite, :math:`d_k = 0` exactly at a
KKT point of the original problem. The dual variables are then its Lagrange multipliers.

Cost and memory
---------------

One dual iteration costs two or three sparse products with :math:`A` and :math:`A^\top`, plus
:math:`O((n + m) p)` operations for memories of :math:`p` pairs. No :math:`n\times n` or
:math:`m\times m` matrix is ever formed, except the factorisation of :math:`A_E A_E^\top` when there
are equality constraints.

Two properties follow:

- Memory is :math:`O(\mathrm{nnz}(A) + n\,p)`.
- On the panel-sizing family (sparse constraints, :math:`n` up to :math:`10^4`), the number of
  evaluations does not grow with :math:`n`, and time grows roughly linearly.

The starting point is projected onto :math:`P` by the same dual, with :math:`g = 0` and :math:`B = I`.

Nonlinear constraints
---------------------

Structural problems rarely have linear constraints alone: stresses, displacements and buckling
loads add nonlinear ones, often one per element (local) next to a few global ones. ``polyqn`` keeps
the linear constraints exact and treats the nonlinear ones, :math:`c_I(x) \le 0` and
:math:`c_E(x) = 0`, with an elastic SQP inside the same machinery.

**Subproblem.** At :math:`x_k`, with :math:`J_k` the Jacobian of the nonlinear constraints,

.. math::

   \min_d\ g^\top d + \tfrac12 d^\top B d
   + \mu \sum_{i\in I} [c_i + J_{k,i} d]_+ + \mu \sum_{i\in E} |c_i + J_{k,i} d|
   \quad\text{s.t. the linear constraints on } d .

The :math:`\ell_1` (elastic) terms make the subproblem feasible even when the linearisation is
inconsistent, for instance when it conflicts with a bound. Its dual is the dual of the linear case with
the nonlinear rows stacked under the linear ones, and with their multipliers in boxes:

.. math::

   0 \le w_i \le \mu \quad (i \in I), \qquad -\mu \le w_i \le \mu \quad (i \in E).

The dual still has bound constraints only. The projected quasi-Newton method needs one change:
it projects onto a box instead of the non-negative orthant. Every nonlinear row is one more dual
variable, so thousands of local constraints cost sparse products, not a dense factorisation. When the
dual is small (at most 1 500 rows), its matrix :math:`C H C^\top` is formed and a projected Newton
method solves it in a few iterations, whatever its conditioning.

**Cap.** :math:`\mu` is raised (×10) while a multiplier sits at its cap with its linearised row still
violated. It is not raised when a larger cap no longer reduces the linearised violation: the
linearisation is then inconsistent, and the elastic step minimises its violation.

**Line search.** The step is accepted on the exact penalty

.. math::

   \phi(x) = f(x) + \sum_i \rho_i\, v_i(x), \qquad v_i = [c_i]_+ \ (i\in I),\quad |c_i| \ (i\in E),

along the segment allowed by the linear constraints. The weights follow the multipliers by Powell's rule
:math:`\rho_i \leftarrow \max(|w_i|, (\rho_i + |w_i|)/2)`, as in SLSQP. A single large weight, such as
the cap, makes the line search reject full steps along curved constraints, and the iterates then creep
along them: on HS71 it cost 191 evaluations instead of 18. A second-order correction (the subproblem
again, with the linearisation shifted by :math:`c(x+d) - c - J d`) is tried when the full step is
rejected, against the Maratos effect.

**Hessian.** :math:`B` is the compact L-BFGS matrix built from
:math:`y = \nabla_x L(x_{k+1}, w) - \nabla_x L(x_k, w)`, with the multipliers :math:`w` of the
subproblem and Powell's damping. Linear constraints do not contribute to :math:`y`.

**Evaluations.** :math:`f` and :math:`c` are evaluated at every trial point; :math:`\nabla f` and
:math:`J` only at accepted points.

**Many local constraints: bounds out of the dual.** In stress-constrained topology optimisation there
is one constraint per element, so :math:`m \approx n`, and a fully stressed design has more nearly
active constraints than free variables. With the dual above, the bounds of the design variables are
rows of the dual next to the stress rows. The dual is then badly degenerate (many multipliers are not
unique), and neither the projected Newton nor the projected quasi-Newton method converges in a
reasonable number of iterations. Aggregating the constraints (KS, :math:`p`-norm, or unified
aggregation and relaxation) would remove the degeneracy, but it changes the problem. ``polyqn``
changes the way the subproblem is solved instead. With ``subproblem="ip"``, the same subproblem
(same L-BFGS matrix :math:`B`) is solved in the primal by a primal-dual interior point (Mehrotra
predictor-corrector), and the bounds only add to a diagonal. Its Newton system is

.. math::

   \bigl(R\,(\Sigma - W M^{-1} W^\top)^{-1} R^\top + E\bigr)\,\Delta z = r,

where :math:`R` stacks the general linear rows and the nonlinear Jacobian, :math:`\Sigma` is diagonal
(:math:`\gamma` plus the bound terms), :math:`W M^{-1} W^\top` is the low-rank part of the compact
L-BFGS matrix, and :math:`E` is the diagonal of the slacks. The inverse is applied with the
Sherman–Morrison–Woodbury formula, and the matrix stays positive definite however degenerate the
subproblem is. An interior point converges in 20–40 iterations whatever the active set.

With more than 500 rows in the system, it is not formed. It is solved by conjugate gradients with one
product by :math:`R` and one by :math:`R^\top` per iteration, to a relative tolerance tied to the
interior-point residual (:math:`10^{-6}` down to :math:`10^{-10}`). The preconditioner is exact on
the rows where :math:`E` does not dominate the diagonal of :math:`R\,S^{-1}R^\top`: the near-active
rows, which carry the ill-conditioning (at most 800 of them, factorised by Cholesky). It is diagonal on
the others. On the L-bracket this takes 6–8 conjugate-gradient iterations per system. Forming the system
costs :math:`O(m^2 n)` per interior-point iteration, against :math:`O(k\,m n + |A|^2 n)` here. If the
conjugate gradients need more than 100 iterations, the rest of that subproblem forms the matrix.

Only nonlinear rows close to activity (:math:`c_i \ge -0.25`, relative to the median :math:`|c|`) or
with a nonzero multiplier enter the system. The others are checked after the solve and added back if
the step violates their linearisation, so the subproblem solved is still the full one. If the
interior point does not converge (an ill-conditioned low-rank correction), that iteration uses the
diagonal of :math:`B` instead.

``subproblem="diagonal"`` uses only :math:`\sigma_k\,\mathrm{diag}(B_k)`, with a scaling
:math:`\sigma_k` adapted like a trust region. It is cheaper per iteration but needs many more
iterations, and is kept as an option.

With the default ``subproblem="auto"``, the dual is used until one of its solves fails, and
``"ip"`` from then on. On the problems of the benchmarks against IPOPT_LM that never happens, and their
results are those of the dual.

**Warm start.** ``minimize(..., warm_start=previous_result)`` restarts from the quasi-Newton pairs,
scaling, penalty cap, merit weights and multipliers of a previous run on the same variables and
constraint rows, for instance in an outer loop that shifts the bound of an aggregated constraint.

**Merit weights and penalty cap.** A row whose multiplier is zero would get a zero weight, and a step
could then increase its violation without limit. The weights are floored at :math:`10^{-3}\mu_0`
(:math:`\mu_0`: the initial cap). The cap is not raised beyond :math:`10^6 \mu_0`. When the
linearisation stays inconsistent, as from a full design that already violates the stress limit at a
re-entrant corner, raising it further only makes the line search creep.

**What holds when.**

- Linear constraints and bounds: at every evaluated design, as in the linear case.
- Nonlinear constraints: at convergence, to ``cons_tol`` (default :math:`10^{-8}`). Intermediate
  designs may violate them.

The stopping test asks for the model decrement below ``tol`` (relative to :math:`1+|f|`) and the
nonlinear violation below ``cons_tol``. Any convergence is confirmed by an accurate dual solve. If the
violation cannot be reduced any more (a stationary point of the violation), the status is 6.


.. _stress-constraints:

Stress constraints: local or aggregated
---------------------------------------

Stress-based topology optimisation is the hardest case for the nonlinear path, because each element
carries a constraint and most of them are active at the optimum of a fully stressed design.

**Local constraints.** With the interior-point subproblem, ``polyqn`` solves the L-bracket with one
relaxed (qp) stress constraint per element and no aggregation. On grids of up to 50 × 50 elements it
finds lower volumes than IPOPT with a limited-memory Hessian, in a comparable time. Beyond that,
two costs grow with the number :math:`m` of constraints: the Jacobian (:math:`m` adjoints per
iteration) and the interior-point systems, whose preconditioner is exact on at most 800 near-active
rows. At 80 × 80 elements, with more than 2 000 near-active rows, the subproblems become inexact and
the run does not finish within its budget (see :doc:`benchmarks`).

**Aggregated constraint.** With the unified aggregation and relaxation of Verbart et al. (2017),
:math:`\bar g_i = x_{phys,i}(\hat\sigma_i/\sigma_{\lim} - 1)` aggregated by the lower-bound KS function,
there is one constraint and its gradient costs one adjoint. The aggregate underestimates the largest
stress, which an outer correction of the allowable restores (Le et al., 2010:
:math:`\sigma_{\lim} \leftarrow \sigma_{\lim}\,\sigma_{alw}/\sigma_{\max}` at each convergence). Each
corrected problem differs from the previous one by a shift of the bound only, so ``warm_start`` reuses
the quasi-Newton pairs, penalty and multipliers. This formulation scales like the finite-element solve.

The aggregate is very nonlinear where elements are being removed: an element at
:math:`x_{phys} \approx 0.2` can carry a microscopic stress of tens of :math:`\sigma_{\lim}`, so a step
of 0.01 per variable can raise :math:`G` from 0.1 to 2 while its linearisation predicts a decrease.
Gradients are not at fault (they match finite differences to :math:`10^{-7}`); the function is.
Methods without a line search must then be made conservative: MMA converges only with the asymptotes
held close to the current point (maximum distance 0.01 and minimum :math:`10^{-4}` of the variable
range, instead of 10 and 0.01 in ``mmasub``). ``polyqn`` relies on its merit function instead.

Limitations
-----------

- Nonlinear constraints hold at convergence only, not at every iterate (unlike the linear ones).
- The Jacobian of the local constraints is computed and stored as given: :math:`m` adjoint solves and
  :math:`8mn` bytes per iteration for a dense one, which is the price of not aggregating them. Sparse
  Jacobians stay sparse.
- The interior-point systems are not formed beyond 500 rows, but their preconditioner is exact on at
  most 800 near-active rows; with thousands of them the subproblems become inexact.
- Like any quasi-Newton method, it finds local solutions of nonconvex problems.
- Line searches on the :math:`\ell_1` merit are slow to restore feasibility from a far infeasible start.
