Quick start
===========

SciPy-like interface
--------------------

.. code-block:: python

   import numpy as np
   import polyqn

   def f(x):  # Hock & Schittkowski problem 21
       return 0.01 * x[0] ** 2 + x[1] ** 2 - 100.0, np.array([0.02 * x[0], 2.0 * x[1]])

   res = polyqn.minimize(
       f, x0=[-1.0, -1.0], jac=True,
       A_ub=[[-10.0, 1.0]], b_ub=[-10.0],
       bounds=[(2.0, 50.0), (-50.0, 50.0)],
   )
   print(res.x, res.fun, res.nfev, res.maxcv)

- **Start point.** ``x0`` may be infeasible: it is projected onto the feasible set first.
- **Constraint matrices.** ``A_ub`` and ``A_eq`` may be dense arrays or SciPy sparse matrices.
- **Result.** It contains the multipliers by block (``res.multipliers["ub"]``, ``["eq"]``,
  ``["lower"]``, ``["upper"]``) and the history ``(nfev, f, maxcv, time)``.

Nonlinear constraints
---------------------

Nonlinear constraints are :class:`scipy.optimize.NonlinearConstraint` objects,
``lb <= fun(x) <= ub``, with a callable ``jac`` that returns a dense array or a SciPy sparse matrix.
Pass the objective and its gradient separately: gradients and Jacobians are then requested at
accepted points only.

.. code-block:: python

   import numpy as np
   from scipy.optimize import NonlinearConstraint
   import polyqn

   def f(x):  # Hock & Schittkowski problem 71
       return x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2]

   def grad(x):
       return np.array([x[0] * x[3] + x[3] * (x[0] + x[1] + x[2]), x[0] * x[3], x[0] * x[3] + 1,
                        x[0] * (x[0] + x[1] + x[2])])

   product = NonlinearConstraint(lambda x: np.prod(x), 25.0, np.inf,
                                 jac=lambda x: np.array([[np.prod(x) / xi for xi in x]]))
   sphere = NonlinearConstraint(lambda x: x @ x, 40.0, 40.0, jac=lambda x: 2 * x[None, :])
   res = polyqn.minimize(f, [1.0, 5.0, 5.0, 1.0], grad, bounds=[(1, 5)] * 4,
                         constraints=[product, sphere])
   print(res.fun, res.nfev, res.njev, res.maxcv)   # 17.0140173 after 8 evaluations

Linear constraints (``A_ub``, ``A_eq``, ``bounds``) can be given at the same time: they hold at every
evaluated design, the nonlinear ones at convergence (``cons_tol``). ``res.multipliers["nonlinear"]``
holds the multipliers of the nonlinear rows (one row per finite ``lb`` or ``ub``).

GEMSEO
------

The algorithm is available to every GEMSEO scenario and problem. Constraints whose original
function is an :class:`~gemseo.core.mdo_functions.mdo_linear_function.MDOLinearFunction` are linear:
they and the bounds hold at every evaluated design. The other constraints are nonlinear and need
Jacobians, dense or sparse (sparse Jacobians stay sparse).

.. code-block:: python

   import numpy as np
   from gemseo import execute_algo
   from gemseo.algos.design_space import DesignSpace
   from gemseo.algos.optimization_problem import OptimizationProblem
   from gemseo.core.mdo_functions.mdo_function import MDOFunction
   from gemseo.core.mdo_functions.mdo_linear_function import MDOLinearFunction

   design_space = DesignSpace()
   design_space.add_variable("x", size=2, lower_bound=[2.0, -50.0], upper_bound=[50.0, 50.0], value=[10.0, -1.0])
   problem = OptimizationProblem(design_space)
   problem.objective = MDOFunction(
       lambda x: 0.01 * x[0] ** 2 + x[1] ** 2 - 100.0, "f",
       jac=lambda x: np.array([0.02 * x[0], 2.0 * x[1]]),
   )
   problem.add_constraint(  # 10 - 10 x1 + x2 <= 0
       MDOLinearFunction(np.array([[-10.0, 1.0]]), "g", value_at_zero=np.array([10.0])),
       constraint_type=MDOFunction.ConstraintType.INEQ,
   )
   result = execute_algo(problem, algo_name="PolyQN", max_iter=200)

Settings (see :class:`polyqn.gemseo_lib.settings.PolyQN_Settings`):

- ``memory``: the number of BFGS pairs;
- ``tol``: the tolerance on the model decrement;
- ``feas_tol``: the tolerated violation of the linear constraints;
- ``cons_tol``: the tolerated violation of the nonlinear constraints at convergence;
- ``initial_step``;
- ``dual_memory``;
- ``dual_rtol``;
- the usual GEMSEO driver settings (``max_iter``, ``max_time``, ``normalize_design_space``, ...).
  As in gemseo-nlp, GEMSEO's criteria on successive iterates (``ftol_*``, ``xtol_*``) are off by
  default, and ``eq_tolerance`` is :math:`10^{-6}`.

With sparse Jacobians, keep ``normalize_design_space=True`` (the default): without normalization,
GEMSEO 6.3 applies ``numpy.isnan`` to the sparse Jacobian and fails before the solver starts.
