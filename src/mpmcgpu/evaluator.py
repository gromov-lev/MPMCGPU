"""Batched QoI evaluation: assembly, tridiagonal solve and reduction for one level."""

from types import TracebackType
from typing import Self

import cupy as cp
import numpy as np
from numpy.typing import DTypeLike

from mpmcgpu.cuda.kernels import make_kernel_factory_poisson
from mpmcgpu.linalg.assembly import FiniteDifferenceAssembler, UniformGrid
from mpmcgpu.linalg.reductions import DomainAverage, make_scaled_sum_kernel
from mpmcgpu.linalg.solvers import CuSparseTridiagonalSolver
from mpmcgpu.linalg.systems import TridiagonalAllocator, TridiagonalBatch
from mpmcgpu.linalg.types import Matrix, Vector

DOMAIN = (-1.0, 1.0)


class LevelEvaluator:
    """Computes QoI samples for a fixed system size and precision.

    Storage and solver workspace are allocated once for ``batch_size`` systems; smaller
    batches reuse a view of the same storage. The kernel evaluates the problem data in double
    precision and stores the systems in ``precision``; the reduction accumulates in double.
    """

    def __init__(
        self,
        *,
        batch: TridiagonalBatch,
        assembler: FiniteDifferenceAssembler,
        solver: CuSparseTridiagonalSolver,
        reduction: DomainAverage,
    ) -> None:
        self.batch = batch
        self.assembler = assembler
        self.solver = solver
        self.reduction = reduction

    @property
    def system_size(self) -> int:
        return self.batch.system_size

    @property
    def batch_size(self) -> int:
        return self.batch.batch_size

    @property
    def dtype(self) -> np.dtype:
        return self.batch.rhs.dtype

    def assemble(self, parameters: Vector) -> TridiagonalBatch:
        """Assemble the systems for the given parameters into (a view of) the storage."""
        batch = self.batch.view(parameters.size)
        return self.assembler.assemble(parameters, out=batch)

    def solve(self, parameters: Vector) -> Matrix:
        """Assemble and solve; returns the solutions (in the evaluator precision).

        The returned array aliases the internal storage and is overwritten by the next call.
        """
        return self.solver.solve(self.assemble(parameters))

    def evaluate(self, parameters: Vector, *, out: Vector | None = None) -> Vector:
        """Compute the float64 QoI values for a batch of float64 parameters."""
        if out is None:
            out = cp.empty(parameters.size, dtype=np.float64)
        return self.reduction.reduce(self.solve(parameters), out=out)

    def close(self) -> None:
        self.solver.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


def make_level_evaluator(
    system_size: int,
    batch_size: int,
    precision: DTypeLike,
    model: str = "quadratic",
    domain: tuple[float, float] = DOMAIN,
) -> LevelEvaluator:
    precision = np.dtype(precision)
    batch = TridiagonalAllocator(dtype=precision, xp=cp).allocate(
        system_size=system_size, batch_size=batch_size
    )

    kernel = make_kernel_factory_poisson().get_kernel(model=model, precision=precision)
    assembler = FiniteDifferenceAssembler(
        mesh=UniformGrid(domain=domain, num_points=system_size), kernel=kernel
    )

    return LevelEvaluator(
        batch=batch,
        assembler=assembler,
        solver=CuSparseTridiagonalSolver(batch),
        reduction=DomainAverage(kernel=make_scaled_sum_kernel()),
    )
