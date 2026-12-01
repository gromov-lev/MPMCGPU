"""Reductions of batched solutions to scalar QoI values."""

from abc import abstractmethod
from typing import Protocol, override

import cupy as cp
import numpy as np

from mpmcgpu.linalg.types import Array, Matrix, Vector


class Reduction(Protocol):
    @abstractmethod
    def reduce(self, x: Array, *, out: Array) -> Array: ...


def make_scaled_sum_kernel() -> cp.ReductionKernel:
    """Sum along an axis in double precision (regardless of input precision) and scale."""
    return cp.ReductionKernel(
        "T x, float64 scale",
        "float64 y",
        "(double)x",
        "a + b",
        "y = a * scale",
        "0",
        "scaled_sum",
        reduce_type="double",
    )


class DomainAverage(Reduction):
    """Trapezoidal domain average of a grid function with zero boundary values.

    For n interior points on a uniform grid of [a, b] with mesh width h = (b - a) / (n + 1),
    the average (1 / (b - a)) * h * sum(u_i) reduces to sum(u_i) / (n + 1).
    """

    def __init__(self, kernel: cp.ReductionKernel) -> None:
        self.kernel = kernel

    @override
    def reduce(self, x: Matrix, *, out: Vector) -> Vector:
        scale = np.float64(1 / (x.shape[-1] + 1))
        self.kernel(x, scale, axis=-1, out=out)
        return out
