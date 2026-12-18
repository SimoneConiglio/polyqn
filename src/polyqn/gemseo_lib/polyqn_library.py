"""GEMSEO optimization library for :func:`polyqn.minimize`.

GEMSEO finds this library through the ``gemseo_plugins`` entry point of the package,
so that ``execute_algo(problem, algo_name="PolyQN")`` works once ``polyqn`` is installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import scipy.sparse as sp
from scipy.optimize import NonlinearConstraint
from gemseo.algos.design_space_utils import get_value_and_bounds
from gemseo.algos.opt.base_optimization_library import (
    BaseOptimizationLibrary,
    OptimizationAlgorithmDescription,
)
from gemseo.algos.opt.core.linear_constraints import build_constraints_matrices
from gemseo.core.mdo_functions.mdo_function import MDOFunction
from gemseo.core.mdo_functions.mdo_linear_function import MDOLinearFunction

from polyqn._solver import minimize
from polyqn.gemseo_lib.settings import PolyQN_Settings

if TYPE_CHECKING:
    from gemseo.algos.optimization_problem import OptimizationProblem


def _real_2d(jac, n):
    if sp.issparse(jac):
        return sp.csr_matrix(jac.real if np.iscomplexobj(jac.data) else jac)
    return np.real(np.atleast_2d(jac)).reshape(-1, n)


@dataclass
class PolyQNAlgorithmDescription(OptimizationAlgorithmDescription):
    """The description of the PolyQN library."""

    library_name: str = "PolyQN"
    Settings: type[PolyQN_Settings] = PolyQN_Settings


class PolyQNLibrary(BaseOptimizationLibrary[PolyQN_Settings]):
    """Limited-memory quasi-Newton method that keeps the linear constraints exact.

    Constraints whose original function is an :class:`.MDOLinearFunction` and the bounds of
    the design space hold at every evaluated design (to ``feas_tol``), after a projection
    of the starting point if needed. Other constraints are nonlinear: they enter an elastic
    SQP (:mod:`polyqn._sqp`) and hold at convergence (to ``cons_tol``). Their Jacobians may be
    sparse.
    """

    _SUPPORT_SPARSE_JACOBIAN: ClassVar[bool] = True
    _support_sparse_jacobian: ClassVar[bool] = True

    ALGORITHM_INFOS: ClassVar[dict[str, PolyQNAlgorithmDescription]] = {
        "PolyQN": PolyQNAlgorithmDescription(
            algorithm_name="PolyQN",
            description=(
                "Limited-memory quasi-Newton method with exact linear constraints and an "
                "elastic SQP for nonlinear ones; subproblems solved through their dual"
            ),
            handle_equality_constraints=True,
            handle_inequality_constraints=True,
            internal_algorithm_name="PolyQN",
            require_gradient=True,
            positive_constraints=False,
            website="https://github.com/",
            Settings=PolyQN_Settings,
        ),
    }

    @staticmethod
    def _linear_matrices(problem: OptimizationProblem):
        originals = [c for c in problem.constraints.get_originals() if isinstance(c, MDOLinearFunction)]
        A_ub, b_ub = build_constraints_matrices(originals, MDOFunction.ConstraintType.INEQ)
        A_eq, b_eq = build_constraints_matrices(originals, MDOFunction.ConstraintType.EQ)
        return A_ub, b_ub, A_eq, b_eq

    def _run(self, problem: OptimizationProblem) -> tuple[str, Any]:
        settings = self._settings
        normalize = settings.normalize_design_space
        x_0, l_b, u_b = get_value_and_bounds(problem.design_space, normalize)
        A_ub, b_ub, A_eq, b_eq = self._linear_matrices(problem)

        if normalize:
            # x = c + D x_n  (componentwise affine, identity for unbounded components)
            design_space = problem.design_space
            c = design_space.unnormalize_vect(np.zeros_like(x_0))
            D = design_space.unnormalize_vect(np.ones_like(x_0)) - c

            def to_normalized(A, b):
                if A is None:
                    return None, None
                return A @ np.diag(D) if isinstance(A, np.ndarray) else A.multiply(D).tocsr(), b - A @ c

            A_ub, b_ub = to_normalized(A_ub, b_ub)
            A_eq, b_eq = to_normalized(A_eq, b_eq)

        bounds = list(zip(l_b, u_b, strict=True))
        objective = problem.objective

        linear = [c for c in problem.constraints if isinstance(c.original, MDOLinearFunction)]
        nonlinear = []
        for constraint in problem.constraints:
            if isinstance(constraint.original, MDOLinearFunction):
                continue
            size = np.atleast_1d(constraint.evaluate(x_0)).size
            is_eq = constraint.f_type == MDOFunction.ConstraintType.EQ
            nonlinear.append(
                NonlinearConstraint(
                    lambda x, c=constraint: np.real(np.atleast_1d(c.evaluate(x))),
                    np.zeros(size) if is_eq else np.full(size, -np.inf),
                    np.zeros(size),
                    jac=lambda x, c=constraint: _real_2d(c.jac(x), x.size),
                )
            )

        def fun(x):
            value = np.real(objective.evaluate(x))
            for constraint in linear:  # stored in the database (GEMSEO checks feasibility there)
                constraint.evaluate(x)
            return value

        def grad(x):
            return np.real(objective.jac(x)).ravel()

        result = minimize(
            fun,
            np.real(x_0),
            jac=grad,
            constraints=nonlinear,
            cons_tol=settings.cons_tol,
            subproblem=settings.subproblem,
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=bounds,
            memory=settings.memory,
            tol=settings.tol,
            feas_tol=settings.feas_tol,
            max_eval=settings.max_iter,
            initial_step=settings.initial_step,
            dual_memory=settings.dual_memory,
            dual_rtol=settings.dual_rtol,
        )
        return result.message, result.status
