"""Settings of the GEMSEO ``PolyQN`` algorithm."""

from __future__ import annotations

from pydantic import Field, NonNegativeFloat, PositiveFloat, PositiveInt

from gemseo.algos.opt.base_gradient_based_algorithm_settings import BaseGradientBasedAlgorithmSettings
from gemseo.algos.opt.base_optimizer_settings import BaseOptimizerSettings


class PolyQN_Settings(BaseOptimizerSettings, BaseGradientBasedAlgorithmSettings):  # noqa: N801
    """Settings of the ``PolyQN`` algorithm (see :func:`polyqn.minimize`).

    PolyQN stops on its own KKT-based test, so GEMSEO's criteria on successive iterates
    (``ftol_*``, ``xtol_*``) are off by default, and ``eq_tolerance`` is 1e-6 instead of
    GEMSEO's generic 1e-2.
    """

    _TARGET_CLASS_NAME = "PolyQN"

    memory: PositiveInt = Field(default=10, description="The number of BFGS pairs.")
    tol: NonNegativeFloat = Field(
        default=1e-12,
        description="The tolerance on the model decrement relative to 1 + |f|.",
    )
    feas_tol: PositiveFloat = Field(default=1e-10, description="The tolerated violation of the linear constraints.")
    cons_tol: PositiveFloat = Field(
        default=1e-8, description="The tolerated violation of the nonlinear constraints at convergence."
    )
    subproblem: str = Field(
        default="auto",
        description="The metric of the SQP subproblem: 'lbfgs', 'diagonal' (the bounds are then not rows "
        "of the dual: for many more active nonlinear constraints than variables) or 'auto'.",
    )
    eq_tolerance: NonNegativeFloat = Field(default=1e-6, description="GEMSEO's tolerance on equality constraints.")
    ftol_rel: NonNegativeFloat = Field(default=0.0, description="GEMSEO's relative tolerance on the objective (0: off).")
    ftol_abs: NonNegativeFloat = Field(default=0.0, description="GEMSEO's absolute tolerance on the objective (0: off).")
    xtol_rel: NonNegativeFloat = Field(default=0.0, description="GEMSEO's relative tolerance on the design (0: off).")
    xtol_abs: NonNegativeFloat = Field(default=0.0, description="GEMSEO's absolute tolerance on the design (0: off).")
    initial_step: PositiveFloat = Field(
        default=1.0, description="The length of the first step along the projected gradient direction."
    )
    dual_memory: PositiveInt = Field(default=5, description="The number of quasi-Newton pairs in the dual.")
    dual_rtol: PositiveFloat = Field(
        default=1e-2, description="The relative accuracy of the dual solve far from the solution."
    )
