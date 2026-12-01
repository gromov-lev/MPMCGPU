"""Linear system assembly."""

from abc import abstractmethod
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from mpmcgpu.cuda.kernels import Kernel, KernelArgsTridiagonal1D
from mpmcgpu.linalg.systems import LinearSystemBatch, TridiagonalBatch
from mpmcgpu.linalg.types import Vector


class LinearSystemAssembler[BatchT: LinearSystemBatch, SampleT](Protocol):
    @abstractmethod
    def assemble(self, samples: SampleT, *, out: BatchT) -> BatchT: ...


@dataclass(frozen=True, kw_only=True)
class UniformGrid:
    """Interior points of a uniform grid on the given domain."""

    domain: tuple[float, float]
    num_points: int

    @property
    def width(self) -> float:
        return (self.domain[1] - self.domain[0]) / (self.num_points + 1)


class FiniteDifferenceAssembler(LinearSystemAssembler[TridiagonalBatch, Vector]):
    """Assembles the scaled finite difference systems h^2 A^h u^h = h^2 f^h on the GPU.

    The kernel evaluates coefficient and source in double precision and stores the entries
    in the precision of the output batch.
    """

    def __init__(
        self,
        *,
        mesh: UniformGrid,
        kernel: Kernel[KernelArgsTridiagonal1D],
        block_size: int = 128,
    ) -> None:
        self.mesh = mesh
        self.kernel = kernel
        self.block_size = block_size

    def assemble(self, samples: Vector, *, out: TridiagonalBatch) -> TridiagonalBatch:
        if samples.dtype != np.float64:
            raise TypeError(f"samples dtype ({samples.dtype}) must be float64")
        if samples.size != out.batch_size:
            raise ValueError(
                f"Number of samples ({samples.size}) must match batch size ({out.batch_size})"
            )
        if out.system_size != self.mesh.num_points:
            raise ValueError(
                f"System size ({out.system_size}) must match number of grid points "
                f"({self.mesh.num_points})"
            )

        num_elements = out.rhs.size
        grid_size = (num_elements + self.block_size - 1) // self.block_size
        self.kernel(
            (grid_size,),
            (self.block_size,),
            KernelArgsTridiagonal1D(
                samples=samples,
                batch_size=np.int32(out.batch_size),
                system_size=np.int32(out.system_size),
                left_boundary=np.float64(self.mesh.domain[0]),
                mesh_width=np.float64(self.mesh.width),
                lower=out.lower,
                diagonal=out.diagonal,
                upper=out.upper,
                rhs=out.rhs,
            ),
        )
        return out
