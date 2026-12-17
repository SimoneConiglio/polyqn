Theory
======

From remapping to feasible quasi-Newton
---------------------------------------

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

Limitations
-----------

- Only linear constraints: nonlinear constraints need a different method, such as SQP or an augmented
  Lagrangian.
- Like any quasi-Newton method, it finds local solutions of nonconvex problems.
- The dual of a strongly degenerate subproblem (many redundant active constraints) can need many
  iterations, which costs time but not evaluations.
