import numpy as np
import pytest

gemseo = pytest.importorskip("gemseo")

from gemseo import execute_algo, get_available_opt_algorithms  # noqa: E402
from gemseo.algos.design_space import DesignSpace  # noqa: E402
from gemseo.algos.optimization_problem import OptimizationProblem  # noqa: E402
from gemseo.core.mdo_functions.mdo_function import MDOFunction  # noqa: E402
from gemseo.core.mdo_functions.mdo_linear_function import MDOLinearFunction  # noqa: E402


def hs21_problem():
    ds = DesignSpace()
    ds.add_variable("x", size=2, lower_bound=[2.0, -50.0], upper_bound=[50.0, 50.0], value=[10.0, -1.0])
    pb = OptimizationProblem(ds)
    pb.objective = MDOFunction(lambda x: 0.01 * x[0] ** 2 + x[1] ** 2 - 100.0, "f",
                               jac=lambda x: np.array([0.02 * x[0], 2.0 * x[1]]))
    # 10 - 10 x1 + x2 <= 0
    pb.add_constraint(MDOLinearFunction(np.array([[-10.0, 1.0]]), "g", value_at_zero=np.array([10.0])),
                      constraint_type=MDOFunction.ConstraintType.INEQ)
    return pb


def test_registered():
    assert "PolyQN" in get_available_opt_algorithms()


@pytest.mark.parametrize("normalize", [True, False])
def test_hs21_through_gemseo(normalize):
    pb = hs21_problem()
    res = execute_algo(pb, algo_name="PolyQN", normalize_design_space=normalize, max_iter=200)
    assert res.f_opt == pytest.approx(-99.96, abs=1e-6)
    assert res.is_feasible


def test_equality_through_gemseo():
    ds = DesignSpace()
    ds.add_variable("x", size=3, lower_bound=-10.0, upper_bound=10.0, value=[1.0, 2.0, 3.0])
    pb = OptimizationProblem(ds)
    pb.objective = MDOFunction(lambda x: np.sum(x**2), "f", jac=lambda x: 2 * x)
    pb.add_constraint(MDOLinearFunction(np.array([[1.0, 1.0, 1.0]]), "h", value_at_zero=np.array([-3.0])),
                      constraint_type=MDOFunction.ConstraintType.EQ)
    res = execute_algo(pb, algo_name="PolyQN", max_iter=100)
    np.testing.assert_allclose(res.x_opt, [1.0, 1.0, 1.0], atol=1e-6)


def test_nonlinear_constraint_is_rejected():
    pb = hs21_problem()
    pb.add_constraint(MDOFunction(lambda x: x[0] ** 2 - 4.0, "c", jac=lambda x: np.array([[2 * x[0], 0.0]])),
                      constraint_type=MDOFunction.ConstraintType.INEQ)
    with pytest.raises(ValueError, match="linear constraints only"):
        execute_algo(pb, algo_name="PolyQN", max_iter=50)
