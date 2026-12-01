"""Batched linear system representations."""

from abc import abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, Self, override

import numpy as np
from numpy.typing import DTypeLike

from mpmcgpu.linalg.types import ArrayModule, Matrix


class LinearSystemBatch(Protocol):
    @abstractmethod
    def view(self, batch_size: int) -> Self: ...

    @property
    @abstractmethod
    def system_size(self) -> int: ...

    @property
    @abstractmethod
    def batch_size(self) -> int: ...


@dataclass(frozen=True, kw_only=True)
class TridiagonalBatch(LinearSystemBatch):
    lower: Matrix
    diagonal: Matrix
    upper: Matrix
    rhs: Matrix

    @override
    def view(self, batch_size: int) -> Self:
        return type(self)(
            lower=self.lower[:batch_size],
            diagonal=self.diagonal[:batch_size],
            upper=self.upper[:batch_size],
            rhs=self.rhs[:batch_size],
        )

    @property
    @override
    def system_size(self) -> int:
        return self.rhs.shape[-1]

    @property
    @override
    def batch_size(self) -> int:
        return self.rhs.shape[0]


class LinearSystemBatchAllocator[BatchT: LinearSystemBatch]:
    @abstractmethod
    def allocate(self, system_size: int, batch_size: int) -> BatchT: ...


def tridiagonal_matvec(
    *, lower: Matrix, diagonal: Matrix, upper: Matrix, x: Matrix, out: Matrix
) -> Matrix:
    """Batched product y = A x for tridiagonal A in cuSPARSE gtsv storage.

    Row i of A is (lower[i], diagonal[i], upper[i]) acting on (x[i-1], x[i], x[i+1]);
    lower[..., 0] and upper[..., -1] are ignored.
    """
    out[...] = diagonal * x
    out[..., 1:] += lower[..., 1:] * x[..., :-1]
    out[..., :-1] += upper[..., :-1] * x[..., 1:]
    return out


@dataclass(kw_only=True)
class TridiagonalAllocator(LinearSystemBatchAllocator[TridiagonalBatch]):
    dtype: DTypeLike
    xp: ArrayModule

    @override
    def allocate(self, system_size: int, batch_size: int) -> TridiagonalBatch:
        if TYPE_CHECKING:
            self.xp = np

        shape = (batch_size, system_size)
        return TridiagonalBatch(
            lower=self.xp.empty(shape, dtype=self.dtype),
            diagonal=self.xp.empty(shape, dtype=self.dtype),
            upper=self.xp.empty(shape, dtype=self.dtype),
            rhs=self.xp.empty(shape, dtype=self.dtype),
        )
