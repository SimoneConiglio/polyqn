"""Settings of the GEMSEO ``PolyQN`` algorithm."""

from __future__ import annotations

from pydantic import Field, NonNegativeFloat, PositiveFloat, PositiveInt

from gemseo.algos.opt.base_gradient_based_algorithm_settings import BaseGradientBasedAlgorithmSettings
from gemseo.algos.opt.base_optimizer_settings import BaseOptimizerSettings


class PolyQN_Settings(BaseOptimizerSettings, BaseGradientBasedAlgorithmSettings):  # noqa: N801
    """Settings of the ``PolyQN`` algorithm (see :func:`polyqn.minimize`)."""

    _TARGET_CLASS_NAME = "PolyQN"

    memory: PositiveInt = Field(default=10, description="The number of BFGS pairs.")
    tol: NonNegativeFloat = Field(
        default=1e-9,
        description="The tolerance on the model decrement relative to 1 + |f|.",
    )
    feas_tol: PositiveFloat = Field(default=1e-10, description="The tolerated constraint violation.")
    initial_step: PositiveFloat = Field(
        default=1.0, description="The length of the first step along the projected gradient direction."
    )
    dual_memory: PositiveInt = Field(default=5, description="The number of quasi-Newton pairs in the dual.")
    dual_rtol: PositiveFloat = Field(
        default=1e-2, description="The relative accuracy of the dual solve far from the solution."
    )
