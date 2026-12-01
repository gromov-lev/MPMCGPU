import cupy as cp
import numpy as np
import pytest

from mpmcgpu.linalg.solvers import CuSparseTridiagonalSolver
from mpmcgpu.linalg.systems import TridiagonalAllocator, TridiagonalBatch, tridiagonal_matvec

TOLERANCES = pytest.mark.parametrize(
    "dtype, rtol", [(np.float32, 1e-5), (np.float64, 1e-12)], ids=["fp32", "fp64"]
)


def make_system(batch_size: int, n: int, dtype, seed: int = 0):
    """Random diagonally dominant systems with known solution."""
    rng = np.random.default_rng(seed)
    batch = TridiagonalAllocator(dtype=dtype, xp=cp).allocate(system_size=n, batch_size=batch_size)
    batch.lower[...] = cp.asarray(-rng.uniform(0.5, 1, (batch_size, n)))
    batch.upper[...] = cp.asarray(-rng.uniform(0.5, 1, (batch_size, n)))
    batch.lower[:, 0] = 0
    batch.upper[:, -1] = 0
    batch.diagonal[...] = 2.5
    x = cp.asarray(rng.standard_normal((batch_size, n)), dtype=dtype)
    tridiagonal_matvec(
        lower=batch.lower, diagonal=batch.diagonal, upper=batch.upper, x=x, out=batch.rhs
    )
    return batch, x


@TOLERANCES
def test_solve_one(dtype, rtol: float) -> None:
    x = cp.array([[1, 2, 3]], dtype=dtype)
    batch = TridiagonalBatch(
        lower=cp.array([[0, -1, -1]], dtype=dtype),
        diagonal=cp.array([[2, 2, 2]], dtype=dtype),
        upper=cp.array([[-1, -1, 0]], dtype=dtype),
        rhs=cp.array([[0, 0, 4]], dtype=dtype),
    )
    with CuSparseTridiagonalSolver(batch) as solver:
        cp.testing.assert_allclose(solver.solve(batch), x, rtol=rtol)


@TOLERANCES
def test_solve_batch(dtype, rtol: float) -> None:
    batch, x = make_system(13, 6, dtype)
    with CuSparseTridiagonalSolver(batch) as solver:
        cp.testing.assert_allclose(solver.solve(batch), x, rtol=rtol, atol=rtol)


@TOLERANCES
def test_solve_partial_batches(dtype, rtol: float) -> None:
    batch, _ = make_system(16, 9, dtype)
    with CuSparseTridiagonalSolver(batch) as solver:
        for size, seed in [(16, 1), (5, 2), (1, 3)]:
            small, x = make_system(size, 9, dtype, seed)
            view = batch.view(size)
            for name in ("lower", "diagonal", "upper", "rhs"):
                getattr(view, name)[...] = getattr(small, name)
            cp.testing.assert_allclose(solver.solve(view), x, rtol=rtol, atol=rtol)


def test_solve_rejects_mismatched_sizes() -> None:
    batch, _ = make_system(4, 5, np.float64)
    with CuSparseTridiagonalSolver(batch) as solver:
        with pytest.raises(ValueError):
            solver.solve(make_system(8, 5, np.float64)[0])
        with pytest.raises(ValueError):
            solver.solve(make_system(4, 6, np.float64)[0])
