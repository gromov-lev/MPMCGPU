import cupy as cp
import numpy as np
import pytest

from mpmcgpu.evaluator import make_level_evaluator
from mpmcgpu.levels import LevelHierarchy
from mpmcgpu.linalg.reductions import DomainAverage, make_scaled_sum_kernel


def test_domain_average_of_constant() -> None:
    x = cp.ones((4, 9), dtype=np.float32)
    out = DomainAverage(make_scaled_sum_kernel()).reduce(x, out=cp.empty(4))
    # Trapezoidal rule with zero boundary values: 9 * 1 / (9 + 1).
    cp.testing.assert_allclose(out, 0.9, rtol=1e-15)


def test_level_hierarchy() -> None:
    hierarchy = LevelHierarchy(base_subintervals=4)
    assert [hierarchy.system_size(level) for level in range(3)] == [3, 7, 15]
    assert hierarchy.mesh_width(1) == 0.25
    with pytest.raises(ValueError):
        LevelHierarchy(base_subintervals=1)


def qoi_error(system_size: int, precision, theta: np.ndarray) -> np.ndarray:
    with make_level_evaluator(system_size, theta.size, precision) as evaluator:
        qoi = cp.asnumpy(evaluator.evaluate(cp.asarray(theta)))
    return qoi - theta / 3


def test_fp64_second_order_convergence() -> None:
    theta = np.random.default_rng(0).uniform(1, 2, 64)
    errors = [np.max(np.abs(qoi_error(2**k - 1, np.float64, theta))) for k in range(3, 9)]
    rates = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    np.testing.assert_allclose(rates, 2, atol=0.05)


def test_fp32_close_to_fp64_on_coarse_grid() -> None:
    theta = np.random.default_rng(1).uniform(1, 2, 64)
    diff = qoi_error(15, np.float32, theta) - qoi_error(15, np.float64, theta)
    assert np.max(np.abs(diff)) < 1e-5


def test_partial_batch_matches_full_batch() -> None:
    theta = cp.asarray(np.random.default_rng(2).uniform(1, 2, 10))
    with make_level_evaluator(31, 10, np.float64) as evaluator:
        full = evaluator.evaluate(theta).copy()
        partial = evaluator.evaluate(theta[:4])
    cp.testing.assert_allclose(partial, full[:4], rtol=1e-15)
