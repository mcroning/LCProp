"""Regression cases for cell-centred LC execution."""
from dataclasses import replace

import numpy as np
import pytest

from lcprop.algorithms.thomas import solve_const_offdiag_batched
from lcprop.core.context import GridSpec, integral_slices
from lcprop.core.grid import make_grid
from lcprop.lc.bias import build_bias, theta_bias_1d_exact
from lcprop.lc.requests import StaticWorkflowOptions
from lcprop.lc.specs import BiasSpec, LCMaterial
from lcprop.lc.theta_cn import (
    prepare_cn_operator, solve_dirichletx_periody, static_director_residual,
)
from lcprop.lc.workflows.runtime import build_runtime_components, make_zcoupled_theta_step
from lcprop.lc.workflows.static import run_static
from .test_slurm_runner import _request, BeamStack, BeamChannel


@pytest.mark.parametrize("step", [300, 400, 700, 2000, 250.00000001])
def test_no_partial_or_extra_slice(step):
    with pytest.raises(ValueError, match="use dz_um"):
        replace(_request().grid, dz_um=step, z_length_um=1000).validate()
    assert integral_slices(0.3, 0.1) == 3
    assert integral_slices(1000, 1000 / 7) == 7


@pytest.mark.parametrize("nx,ny", [(2, 8), (17, 16), (32, 19)])
def test_implicit_wall_solver(nx, ny):
    rng = np.random.default_rng(208)
    target = rng.normal(size=(nx, ny))
    wall = 0.17
    dx, dy = 2 / nx, 3 / ny
    s, off, diag, _ = prepare_cn_operator(
        dt=.01, mobility=1, dx=dx, dy=dy, Ny=ny, dtype=np.float64)
    extended = np.vstack((2*wall-target[0], target, 2*wall-target[-1]))
    rhs = target - s * (np.diff(extended, n=2, axis=0)/dx**2
                         + (np.roll(target, 1, 1)+np.roll(target, -1, 1)-2*target)/dy**2)
    calls = []

    def legacy(a, b, c, d):
        calls.append(True)
        return solve_const_offdiag_batched(a, b, c, d)

    for solver in (None, legacy):
        actual = solve_dirichletx_periody(
            rhs, off=off, diag=diag, theta_bc=wall, tridiag_solver=solver)
        np.testing.assert_allclose(actual, target, atol=1e-12, rtol=1e-12)
    assert len(calls) == 1

    def broken(*args, **kwargs):
        calls.append(False)
        raise TypeError("internal error")

    with pytest.raises(TypeError, match="internal error"):
        solve_dirichletx_periody(rhs, off=off, diag=diag, tridiag_solver=broken)
    assert calls == [True, False]


def test_dark_refinement_and_discrete_threshold():
    errors = []
    for n in [32, 64, 128]:
        grid = make_grid(GridSpec(Nx=n, Ny=4, dz_um=1, z_length_um=1), real_dtype=np.float64)
        bias, material = BiasSpec(), LCMaterial()
        dark = build_bias(bias, grid, material)
        errors.append(np.max(abs(dark.theta_2d[:, 0]-theta_bias_1d_exact(grid, bias, material))))
        threshold = 2*(np.sin(np.pi/(2*n))*n/2)**2
        for sign in [-1, 1]:
            state = build_bias(replace(bias, b_override=threshold+sign*1e-6), grid, material)
            t = state.theta_2d
            assert (t.max() > 0) == (sign > 0)
            r = static_director_residual(t, t*0, b=state.b, bi=0, dx=2/n, dy=.1)
            assert np.max(abs(r)) < 1e-9
    np.testing.assert_allclose(np.array(errors[:-1])/errors[1:], 4, rtol=.03)


def test_equal_physical_curvature_and_zero_coupling():
    n = 65
    dx = 75/n
    req = replace(_request(), grid=GridSpec(Nx=n, Ny=n, y_aperture_um=75,
                                            dz_um=dx, z_length_um=3*dx))
    dt = 1e-9
    comps = replace(build_runtime_components(req, theta_dt=dt), b=0, bi=0)
    j = n//2
    a = np.full((n, n), .5)
    k = 2*np.pi/16
    v = a + .1*np.cos(k*(np.arange(n)[:, None]-j))
    for gamma in (0, 1):
        step = make_zcoupled_theta_step(comps, theta_dt=dt, gamma_z=gamma)

        def val(t, u):
            return step(t, a*0, u, u, 1)[j, j]

        base = val(a+.1, a+.1)
        x = base-val(v, v)
        y = base-val(v.T, v.T)
        z = base-val(a+.1, a+.1*np.cos(k))
        assert x > 0
        assert y == pytest.approx(x, rel=1e-5)
        assert z == pytest.approx(x*gamma, rel=1e-5, abs=1e-14)


def test_weak_beam_against_tight_refreshed_solution():
    r = _request()
    s = replace(r.solver, workflow=StaticWorkflowOptions(
        strategy="local_self_consistent", theta_solver="picard_cn", coupling="self_consistent"))
    beam = BeamChannel(wavelength_um=.633, power_mW=.01, w1_um=4, w2_um=4)
    r = replace(r, grid=GridSpec(Nx=65, Ny=64, y_aperture_um=75, dz_um=1, z_length_um=2),
                beams=BeamStack(channels=(beam,)), solver=s)
    default = run_static(r)
    tight = run_static(replace(r, solver=replace(s, static_max_relax_iterations=2000,
                       static_residual_rms_tol=1e-10, static_residual_max_tol=1e-9)))
    assert default.all_slices_converged and tight.all_slices_converged
    peak = np.max(abs(tight.theta_final-tight.theta_bias))
    assert np.max(abs(default.theta_final-tight.theta_final)) < 5e-4*peak
    limited = run_static(replace(r, solver=replace(s, static_max_relax_iterations=1)))
    assert not limited.all_slices_converged
    assert any("NOT CONVERGED" in msg for msg in limited.warnings)


@pytest.mark.parametrize("wall", [0., .13])
def test_discrete_dark_stationary_in_td(wall):
    r = _request()
    r = replace(r, bias=replace(r.bias, theta_bc=wall),
                grid=GridSpec(Nx=33, Ny=32, dz_um=2, z_length_um=6))
    dt = .001
    c = build_runtime_components(r, theta_dt=dt)
    t = c.bias.theta_2d
    for gamma in (0, 1):
        step = make_zcoupled_theta_step(c, theta_dt=dt, gamma_z=gamma)
        np.testing.assert_allclose(step(t, np.zeros_like(t), t, t, 0), t,
                                   rtol=0, atol=2e-13)


def test_legacy_experiment_defaults_and_grid_guard():
    from lcprop.lc.experiment_codec import encode_lc_static_request, decode_lc_static_request
    from lcprop.lc.workflows.static import validate_static_continuation
    r = _request()
    payload = encode_lc_static_request(r)
    payload["solver"].pop("static_relative_tol")
    assert decode_lc_static_request(payload).solver.static_relative_tol == 1e-4
    checkpoint = run_static(r).checkpoint
    summary = dict(checkpoint.grid_summary)
    summary.pop("director_grid")
    with pytest.raises(ValueError, match="director grid"):
        validate_static_continuation(r, replace(checkpoint, grid_summary=summary))
