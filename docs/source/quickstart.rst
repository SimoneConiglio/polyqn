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

GEMSEO
------

The algorithm is available to every GEMSEO scenario and problem. The constraints must be
:class:`~gemseo.core.mdo_functions.mdo_linear_function.MDOLinearFunction` instances; dense or sparse
coefficients are both accepted.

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
- ``feas_tol``: the tolerated constraint violation;
- ``initial_step``;
- ``dual_memory``;
- ``dual_rtol``;
- the usual GEMSEO driver settings (``max_iter``, ``max_time``, ``normalize_design_space``, ...).

A nonlinear constraint raises an error: ``PolyQN`` is not a general nonlinear programming method.
