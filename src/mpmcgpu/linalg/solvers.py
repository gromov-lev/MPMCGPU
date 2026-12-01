from abc import abstractmethod
from types import TracebackType
from typing import Protocol, Self, cast, override

import cupy as cp
import numpy as np
from nvmath.bindings import cusparse

from mpmcgpu.linalg.systems import LinearSystemBatch, TridiagonalBatch
from mpmcgpu.linalg.types import Matrix


class LinearSystemSolver[BatchT: LinearSystemBatch](Protocol):
    @abstractmethod
    def solve(self, system: BatchT) -> Matrix: ...


class CuSparseTridiagonalSolver(LinearSystemSolver[TridiagonalBatch]):
    def __init__(
        self,
        max_size_batch: TridiagonalBatch,
    ) -> None:
        self.system_size = max_size_batch.system_size
        self.max_batch_size = max_size_batch.batch_size

        self.dtype = max_size_batch.rhs.dtype
        match self.dtype:
            case np.float32:
                self.solve_fn = cusparse.sgtsv2strided_batch
                self.buffer_size_fn = cusparse.sgtsv2strided_batch_buffer_size_ext
            case np.float64:
                self.solve_fn = cusparse.dgtsv2strided_batch
                self.buffer_size_fn = cusparse.dgtsv2strided_batch_buffer_size_ext
            case _:
                raise TypeError(f"dtype ({self.dtype}) must be float32 or float64")

        self.handle = cast(int, cusparse.create())
        buffer_size_bytes = self.buffer_size_fn(
            handle=self.handle,
            m=self.system_size,
            dl=max_size_batch.lower.data.ptr,
            d=max_size_batch.diagonal.data.ptr,
            du=max_size_batch.upper.data.ptr,
            x=max_size_batch.rhs.data.ptr,
            batch_count=self.max_batch_size,
            batch_stride=self.system_size,
        )
        buffer_size_bytes = cast(int, buffer_size_bytes)

        self.buffer = cp.empty(buffer_size_bytes, dtype=cp.uint8)
        # Buffer address must be multiple of 128 Bytes
        assert self.buffer.data.ptr % 128 == 0

    @override
    def solve(self, system: TridiagonalBatch) -> Matrix:
        if system.batch_size > self.max_batch_size:
            raise ValueError(
                f"Batch count ({system.batch_size}) must not exceed maximum batch size "
                f"({self.max_batch_size}) of solver."
            )

        if system.system_size != self.system_size:
            raise ValueError(
                f"System size ({system.system_size}) must match solver system size "
                f"({self.system_size})."
            )

        self.solve_fn(
            handle=self.handle,
            m=system.system_size,
            dl=system.lower.data.ptr,
            d=system.diagonal.data.ptr,
            du=system.upper.data.ptr,
            x=system.rhs.data.ptr,
            batch_count=system.batch_size,
            batch_stride=system.system_size,
            p_buffer=self.buffer.data.ptr,
        )

        return system.rhs

    def close(self) -> None:
        if self.handle is not None:
            cusparse.destroy(self.handle)
            self.handle = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self.handle is not None:
            self.close()
