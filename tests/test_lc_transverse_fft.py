"""Batch boundaries, wall forcing and discrete Helmholtz residuals."""
import numpy as np
import pytest

from lcprop.lc.theta_cn import (
    _solve_reflected_batches, prepare_cn_operator, solve_dirichletx_periody,
)


@pytest.mark.parametrize("shape", [(2, 3), (17, 12), (16, 15), (21, 23)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_reflected_batches(shape, dtype):
    nx, ny = shape
    rng = np.random.default_rng(17)
    _, off, diag, _ = prepare_cn_operator(
        dt=0.02, mobility=1, dx=0.1, dy=0.125, Ny=ny, dtype=dtype)
    rhs = rng.normal(size=(67, nx, ny)).astype(dtype)
    shifts = np.linspace(0, 1.5, len(rhs), dtype=dtype)
    solution = rhs.copy()
    _solve_reflected_batches(solution, off=off, diag=diag, shifts=shifts, xp=np)
    assert solution.dtype == dtype
    tol = 4e-6 if dtype == np.float32 else 1e-13
    for i in (0, 1, 63, 64, 66):
        expected = solve_dirichletx_periody(rhs[i], off=off, diag=diag + shifts[i])
        np.testing.assert_allclose(solution[i], expected, rtol=tol, atol=tol)
    wall = dtype(0.3)
    single = rhs[:1].copy()
    single[:, [0, -1]] -= 2 * off * wall
    _solve_reflected_batches(single, off=off, diag=diag, shifts=None, xp=np)
    reference = solve_dirichletx_periody(rhs[0], off=off, diag=diag, theta_bc=wall)
    np.testing.assert_allclose(single[0], reference, rtol=tol, atol=tol)
