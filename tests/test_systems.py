import cupy as cp
import numpy as np
import pytest

from mpmcgpu.linalg.systems import TridiagonalAllocator, tridiagonal_matvec


def dense(lower, diagonal, upper):
    """Dense batch (b, n, n) from gtsv storage (on the host)."""
    b, n = diagonal.shape
    a = np.zeros((b, n, n))
    idx = np.arange(n)
    a[:, idx, idx] = diagonal
    a[:, idx[1:], idx[:-1]] = lower[:, 1:]
    a[:, idx[:-1], idx[1:]] = upper[:, :-1]
    return a


@pytest.mark.parametrize("n", [1, 2, 5])
def test_matvec_matches_dense(n: int) -> None:
    rng = np.random.default_rng(0)
    lower, diagonal, upper, x = (rng.standard_normal((3, n)) for _ in range(4))
    expected = np.einsum("bij,bj->bi", dense(lower, diagonal, upper), x)

    out = cp.empty((3, n))
    tridiagonal_matvec(
        lower=cp.asarray(lower),
        diagonal=cp.asarray(diagonal),
        upper=cp.asarray(upper),
        x=cp.asarray(x),
        out=out,
    )
    np.testing.assert_allclose(cp.asnumpy(out), expected, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_allocate_and_view(dtype) -> None:
    batch = TridiagonalAllocator(dtype=dtype, xp=cp).allocate(system_size=7, batch_size=5)
    assert (batch.batch_size, batch.system_size) == (5, 7)
    assert all(a.dtype == dtype for a in (batch.lower, batch.diagonal, batch.upper, batch.rhs))

    view = batch.view(3)
    assert (view.batch_size, view.system_size) == (3, 7)
    assert view.rhs.data.ptr == batch.rhs.data.ptr
