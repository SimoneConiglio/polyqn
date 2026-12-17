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


@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("sparse", [False, True])
def test_hs071_nonlinear_through_gemseo(normalize, sparse):
    """HS71: a nonlinear inequality and a nonlinear equality, bounds, f* = 17.0140173."""
    import scipy.sparse as sps

    if sparse and not normalize:
        pytest.xfail("GEMSEO 6.3 applies numpy.isnan to sparse Jacobians when the design space is not normalized")

    ds = DesignSpace()
    ds.add_variable("x", size=4, lower_bound=1.0, upper_bound=5.0, value=[1.0, 5.0, 5.0, 1.0])
    pb = OptimizationProblem(ds)
    pb.objective = MDOFunction(
        lambda x: x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2], "f",
        jac=lambda x: np.array([x[0] * x[3] + x[3] * (x[0] + x[1] + x[2]), x[0] * x[3], x[0] * x[3] + 1,
                                x[0] * (x[0] + x[1] + x[2])]),
    )
    wrap = sps.csr_array if sparse else np.atleast_2d
    pb.add_constraint(MDOFunction(lambda x: np.array([25.0 - np.prod(x)]), "c1",
                                  jac=lambda x: wrap(-np.array([[np.prod(x) / xi for xi in x]]))),
                      constraint_type=MDOFunction.ConstraintType.INEQ)
    pb.add_constraint(MDOFunction(lambda x: np.array([x @ x - 40.0]), "c2", jac=lambda x: wrap(2 * x[None, :])),
                      constraint_type=MDOFunction.ConstraintType.EQ)
    res = execute_algo(pb, algo_name="PolyQN", normalize_design_space=normalize, max_iter=200)
    assert res.f_opt == pytest.approx(17.0140173, rel=1e-7)
    assert res.is_feasible


def test_mixed_linear_and_nonlinear_through_gemseo():
    """Linear constraints hold at every evaluated design, nonlinear ones at the solution."""
    pb = hs21_problem()
    pb.add_constraint(MDOFunction(lambda x: np.array([x[1] ** 2 + 1.0 - x[0]]), "c",
                                  jac=lambda x: np.array([[-1.0, 2 * x[1]]])),
                      constraint_type=MDOFunction.ConstraintType.INEQ)
    res = execute_algo(pb, algo_name="PolyQN", max_iter=200)
    assert res.is_feasible
    assert res.f_opt == pytest.approx(-99.96, abs=1e-6)
    for x in pb.database.get_x_vect_history():
        assert -10.0 * x[0] + x[1] + 10.0 <= 1e-9
