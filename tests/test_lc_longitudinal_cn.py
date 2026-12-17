"""Independent temporal and restart checks for the longitudinal LC step."""
from dataclasses import replace

import numpy as np
import pytest

from lcprop.lc.theta_cn import prepare_cn_operator
from lcprop.lc.theta_cn_zcoupled import cn_stack_step
from lcprop.lc.workflows.timedependent import continue_timedependent, run_timedependent
from tests.test_unified_execution import _static_request, _td_request


@pytest.mark.parametrize("nz", [1, 4, 5])
def test_stack_decay(nz):
    nx, ny, q, wall = 12, 8, 56.25, 0.4
    dx = 2 / nx
    x = np.sin(np.pi * (np.arange(nx) + 0.5) / nx)
    j = nz - 1
    z = np.cos(j * np.pi * (np.arange(nz) + 0.5) / nz)
    mode = 0.01 * z[:, None, None] * x[None, :, None] * np.ones(ny)
    rate = 4 * (np.sin(np.pi / (2 * nx))**2 / dx**2
                + q * np.sin(j * np.pi / (2 * nz))**2)
    errors = []
    for steps in (16, 32):
        h = 0.02 / steps
        s, off, diag, _ = prepare_cn_operator(
            dt=h, mobility=1, dx=dx, dy=dx, Ny=ny, dtype=np.float64)
        theta = wall + mode
        for _ in range(steps):
            theta = cn_stack_step(
                theta, np.zeros_like(mode[0]), lambda a, t, k: (a, a),
                b=0, bi=0, theta_bc=wall, dx=dx, dy=dx, q=q, half_dt=s,
                off=off, diag=diag, clamp=None, max_iter=2, tol_update=1e-12, xp=np)
        ratio = ((1 - s * rate) / (1 + s * rate))**steps
        np.testing.assert_allclose(theta - wall, mode * ratio, atol=1e-14, rtol=0)
        errors.append(np.linalg.norm(theta - wall - mode * np.exp(-rate * 0.02)))
    assert 3.9 < errors[0] / errors[1] < 4.1


def test_coupled_continuation():
    req = _td_request(_static_request())
    req = replace(req, solver=replace(req.solver, gamma_z=1, max_picard_iter=12),
                  bias=replace(req.bias, theta_bc=0.12))
    checkpoint = run_timedependent(req).checkpoint
    resumed = continue_timedependent(req, checkpoint, 1)
    full = run_timedependent(replace(req, solver=replace(req.solver, Nt=2)))
    np.testing.assert_array_equal(resumed.checkpoint.theta, full.checkpoint.theta)
    legacy = replace(checkpoint, grid_summary={
        k: v for k, v in checkpoint.grid_summary.items() if k != "longitudinal_integrator"})
    with pytest.raises(ValueError, match="longitudinal integrator"):
        continue_timedependent(req, legacy, 1)
    with pytest.raises(RuntimeError, match="Picard"):
        run_timedependent(replace(req, solver=replace(
            req.solver, tolerance_update=1e-15, max_picard_iter=1)))
