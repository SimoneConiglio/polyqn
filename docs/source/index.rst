polyqn
======

**Limited-memory quasi-Newton optimisation with exact linear constraints, and nonlinear ones.**

``polyqn`` minimises a smooth function subject to linear inequality and equality constraints, bounds
and, optionally, nonlinear constraints:

.. math::

   \min_x f(x) \quad \text{s.t.} \quad A_{ub} x \le b_{ub},\quad A_{eq} x = b_{eq},\quad l \le x \le u,
   \quad c_I(x) \le 0,\quad c_E(x) = 0.

- **Feasible iterates for the linear constraints.** Every evaluated design satisfies the linear
  constraints and bounds, to ``feas_tol``. This suits simulations
  that are invalid or meaningless outside the design rules, such as ply percentages, thickness
  continuity or volume budgets.
- **Curvature in the design space.** A limited-memory BFGS matrix built from
  :math:`(\Delta x, \Delta \nabla f)` drives a sequence of quadratic models. The number of
  evaluations is close to that of SQP, without SQP's dense :math:`O(n^3)` algebra.
- **Scalable subproblems.** Each model is minimised over the polytope through its dual, which has bound
  constraints only and needs sparse matrix–vector products alone. Memory is
  :math:`O(\mathrm{nnz}(A) + n\,m)`, and problems with :math:`10^4` variables and :math:`4.5\times 10^4`
  constraints run in seconds.
- **Nonlinear constraints, local and global.** They enter the same dual as box-constrained multipliers
  (elastic SQP), so thousands of them cost sparse products, without aggregation. On the benchmark of
  gemseo-nlp, PolyQN needs 1.3× to 4× fewer evaluations than IPOPT with a limited-memory Hessian.
- **GEMSEO plugin.** Installing the package registers the algorithm ``"PolyQN"``.

.. toctree::
   :maxdepth: 2

   installation
   quickstart
   theory
   homeoqn_simple
   homeomorphism
   benchmarks
   structures
   api
   references

License
-------

PolyQN is distributed under the GNU Lesser General Public License v3.0, the same license as GEMSEO.
The LGPL v3 adds permissions to the GNU GPL v3. Both texts are in the repository
(``LICENSE.txt`` and ``LICENSES/GPL-3.0.txt``).
