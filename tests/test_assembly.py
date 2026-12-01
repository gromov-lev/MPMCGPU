import cupy as cp
import numpy as np
import pytest

from mpmcgpu.cuda.kernels import make_kernel_factory_poisson
from mpmcgpu.linalg.assembly import FiniteDifferenceAssembler, UniformGrid
from mpmcgpu.linalg.systems import TridiagonalAllocator


def reference(theta: np.ndarray, n: int, domain=(-1.0, 1.0)):
    """Scaled FD system h^2 A u = h^2 f for kappa = 1 + theta x^2, f = theta (1 + 3 theta x^2)."""
    h = (domain[1] - domain[0]) / (n + 1)
    t = theta[:, None]
    x = domain[0] + h * np.arange(1, n + 1)[None, :]
    k_left = 1 + t * (x - h / 2) ** 2
    k_right = 1 + t * (x + h / 2) ** 2
    lower, upper = -k_left, -k_right
    lower[:, 0] = 0
    upper[:, -1] = 0
    rhs = h**2 * t * (1 + 3 * t * x**2)
    return lower, k_left + k_right, upper, rhs


@pytest.mark.parametrize("dtype, rtol", [(np.float32, 1e-6), (np.float64, 1e-14)])
@pytest.mark.parametrize("n, batch_size", [(1, 1), (7, 3), (130, 5)])
def test_assembly_matches_reference(dtype, rtol: float, n: int, batch_size: int) -> None:
    theta = np.random.default_rng(0).uniform(1, 2, batch_size)
    kernel = make_kernel_factory_poisson().get_kernel(model="quadratic", precision=np.dtype(dtype))
    assembler = FiniteDifferenceAssembler(
        mesh=UniformGrid(domain=(-1, 1), num_points=n), kernel=kernel
    )
    batch = TridiagonalAllocator(dtype=dtype, xp=cp).allocate(system_size=n, batch_size=batch_size)

    assembler.assemble(cp.asarray(theta), out=batch)

    for actual, expected in zip(
        (batch.lower, batch.diagonal, batch.upper, batch.rhs), reference(theta, n), strict=True
    ):
        assert actual.dtype == dtype
        np.testing.assert_allclose(cp.asnumpy(actual), expected, rtol=rtol)


def test_assembly_rejects_mismatch() -> None:
    kernel = make_kernel_factory_poisson().get_kernel(
        model="quadratic", precision=np.dtype(np.float64)
    )
    assembler = FiniteDifferenceAssembler(
        mesh=UniformGrid(domain=(-1, 1), num_points=5), kernel=kernel
    )
    batch = TridiagonalAllocator(dtype=np.float64, xp=cp).allocate(system_size=5, batch_size=2)
    with pytest.raises(ValueError):
        assembler.assemble(cp.ones(3), out=batch)
    with pytest.raises(TypeError):
        assembler.assemble(cp.ones(2, dtype=np.float32), out=batch)
