from importlib.resources import files
from typing import Any, NamedTuple, Protocol, cast

import cupy as cp
import numpy as np

from mpmcgpu.linalg.types import Matrix, Vector

type KernelShape = tuple[int] | tuple[int, int] | tuple[int, int, int]
type KernelArgs = tuple[Any, ...]


class Kernel[ArgsT: KernelArgs](Protocol):
    def __call__(self, grid: KernelShape, block: KernelShape, args: ArgsT) -> None: ...


type RawKernel = Kernel[KernelArgs]


class RawKernelFactory:
    def __init__(
        self,
        file_name: str,
        kernel_name: str,
        models: dict[str, str],
        precisions: dict[np.dtype, str],
    ) -> None:
        self.kernel_name = kernel_name
        self.models = models
        self.precisions = precisions

        source = files(__package__).joinpath(file_name).read_text()
        name_expressions = tuple(
            self.get_name_expression(model, precision)
            for model in self.models
            for precision in self.precisions
        )

        self.module = cp.RawModule(
            code=source,
            backend="nvrtc",
            options=("-std=c++17",),
            name_expressions=name_expressions,
        )

    def get_name_expression(self, model: str, precision: np.dtype) -> str:
        return f"{self.kernel_name}<{self.precisions[precision]}, {self.models[model]}>"

    def get_kernel(self, model: str, precision: np.dtype) -> RawKernel:
        name = self.get_name_expression(model, precision)
        return cast(RawKernel, self.module.get_function(name))


def make_kernel_factory_poisson() -> RawKernelFactory:
    return RawKernelFactory(
        file_name="kernels.cu",
        kernel_name="parametric_poisson_1d",
        models={"quadratic": "QuadraticPoisson"},
        precisions={np.dtype(np.float64): "double", np.dtype(np.float32): "float"},
    )


class KernelArgsTridiagonal1D(NamedTuple):
    samples: Vector
    batch_size: np.int32
    system_size: np.int32
    left_boundary: np.float64
    mesh_width: np.float64
    lower: Matrix
    diagonal: Matrix
    upper: Matrix
    rhs: Matrix
