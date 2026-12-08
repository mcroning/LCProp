"""Independent dispersion, workflow and eigenmode consistency checks."""
from dataclasses import replace
import math
import numpy as np
import pytest

from lcprop.lc.dispersion import angular_spectrum_kernel, beta_symbol
from lcprop.optics.splitstep import linear_kernel
from lcprop.core.context import GridSpec, BiasSpec, LCMaterial
from lcprop.core.grid import make_grid
from lcprop.core.beams import BeamChannel, BeamStack
from lcprop.core.requests import (StaticRunRequest, StaticSolverOptions, RuntimeOptions,
    OutputOptions, TimeDependentRunRequest, TimeDependentSolverOptions)
from lcprop.lc.workflows.static import run_static, validate_static_continuation
from lcprop.lc.workflows.timedependent import run_timedependent, validate_timedependent_continuation
from lcprop.lc.workflows.soliton import make_beta_symbol, apply_optical_eigen_operator
from lcprop.lc.workflows.soliton_trans import _transverse_eigenpair
from lcprop.lc.propagation import advance_slice


@pytest.mark.parametrize('dtype,tol', [(np.float64, 3e-14), (np.float32, 2e-7)])
def test_exact_dispersion_cutoff_semigroup_and_inverse(dtype, tol):
    f2 = np.array([0, .02, 1, 4, 5], dtype=dtype)
    k = angular_spectrum_kernel(f2, dz=.7, wavelength=.75, n_ref=1.5)
    # k_ref=4*pi; transverse carrier is 2*pi*f. f=2 is grazing.
    kz = np.sqrt(np.maximum((4*np.pi)**2 - (2*np.pi)**2*f2.astype(float), 0))
    expected = np.where(f2 <= 4, np.exp(1j*.7*(kz-4*np.pi)), 0)
    np.testing.assert_allclose(k, expected, atol=tol, rtol=0)
    k2 = angular_spectrum_kernel(f2, dz=1.4, wavelength=.75, n_ref=1.5)
    km = angular_spectrum_kernel(f2, dz=-.7, wavelength=.75, n_ref=1.5)
    np.testing.assert_allclose(k*k, k2, atol=tol)
    np.testing.assert_allclose(k*km, f2 <= 4, atol=tol)
    assert k.dtype == (np.complex64 if dtype == np.float32 else np.complex128)


def test_paraxial_limit_has_fourth_order_phase_correction():
    f = np.array([.002, .004, .008])
    beta, mask = beta_symbol(f*f, wavelength_um=.633, n_ref=1.5)
    fresnel = -np.pi*.633/1.5*f*f
    error = abs(beta-fresnel)
    np.testing.assert_allclose(error[1:]/error[:-1], 16, rtol=2e-5)
    assert mask.all()
    assert max(abs(angular_spectrum_kernel(f*f,dz=10,wavelength=.633,n_ref=1.5)
                   -linear_kernel(f*f,dz=10,wavelength=.633,n_ref=1.5))) < 4e-9


def request():
    return StaticRunRequest(
        grid=GridSpec(Nx=32, Ny=32, x_aperture_um=12, y_aperture_um=12,
                      dz_um=.2, z_length_um=1),
        material=LCMaterial(), bias=BiasSpec(),
        beams=BeamStack(channels=(BeamChannel(wavelength_um=.633, power_mW=.05,
                                              w1_um=2,w2_um=2),)),
        solver=StaticSolverOptions(), output=OutputOptions(),
        runtime=RuntimeOptions(optical_substeps_enabled=False),
        initial_theta=np.full((32,32), .4))


def test_static_and_frozen_td_plane_wave_match_exact_phase(monkeypatch):
    import lcprop.lc.workflows.timedependent as td_module
    def frozen(*args, **kwargs):
        return lambda theta, intensity, prev, nxt, k: theta.copy()
    monkeypatch.setattr(td_module, 'make_zcoupled_theta_step', frozen)
    req = request()
    grid = make_grid(req.grid, real_dtype=np.float64)
    ix, iy = np.indices((32,32))
    field = np.exp(2j*np.pi*(5*ix/32+3*iy/32))[None,:,:]
    req = replace(req, initial_A=field)
    static = run_static(req)
    td_req = TimeDependentRunRequest(grid=req.grid, material=req.material,
        bias=req.bias, beams=req.beams, solver=TimeDependentSolverOptions(Nt=1),
        output=req.output, runtime=req.runtime, initial_A=field, initial_theta=req.initial_theta)
    td = run_timedependent(td_req)
    f2 = float(grid.fxy2_um[5,3]); n=req.material.no; ne=req.material.ne
    k0=2*np.pi/.633
    neff=ne*n/np.sqrt((ne*np.cos(.4))**2+(n*np.sin(.4))**2)
    phase = req.grid.z_length_um*(np.sqrt((k0*n)**2-4*np.pi**2*f2)-k0*n+k0*(neff-n))
    expected=field*np.exp(1j*phase)
    np.testing.assert_allclose(static.A_final, expected, atol=2e-13)
    np.testing.assert_allclose(td.A_final, expected, atol=2e-13)
    assert static.provenance['lc_optical_dispersion']=='scalar_angular_spectrum'
    assert td.provenance['lc_optical_n_ref']==n
    # Old checkpoints remain readable but cannot mix optical models on resume.
    old_static=replace(static.checkpoint, grid_summary={})
    with pytest.raises(ValueError, match='optical model'):
        validate_static_continuation(req, old_static)
    old_td=replace(td.checkpoint, grid_summary={})
    with pytest.raises(ValueError, match='optical model'):
        validate_timedependent_continuation(td_req, old_td)


def test_eigenmode_propagation_converges_quadratically(record_property):
    req=request(); grid=make_grid(req.grid, real_dtype=np.float64)
    x,y=np.meshgrid(grid.x_um,grid.y_um,indexing='ij')
    theta=.3+.2*np.exp(-(x*x+y*y)/8)
    guess=np.exp(-(x*x+y*y)/4)[None,:,:]
    symbol,_=make_beta_symbol(grid,wavelength_um=.633,n_ref=1.5)
    field,beta,residual=_transverse_eigenpair(guess,theta,symbol,grid=grid,
        mode='custom',ne=1.7,no=1.5,n_ref=1.5,wavelength_um=.633,
        eig_tol=1e-11,eig_maxiter=2000)
    assert residual < 1e-9
    errors=[]
    for steps in (16,32,64):
        dz=1/steps; A=field[None,:,:].copy()
        kernel=angular_spectrum_kernel(grid.fxy2_um,dz=dz,wavelength=.633,n_ref=1.5)
        for _ in range(steps):
            advance_slice(A,theta,kernel=kernel,dz=dz,wavelength=.633,n_ref=1.5,ne=1.7,no=1.5)
        errors.append(np.linalg.norm(A[0]-field*np.exp(1j*beta))/np.linalg.norm(field))
    record_property("eigen_residual", float(residual))
    record_property("propagation_errors", [float(e) for e in errors])
    assert errors[0]/errors[1] > 3.8
    assert errors[1]/errors[2] > 3.8
    assert errors[-1] < 1e-5


def test_eigenoperator_projects_out_evanescent_modes_and_is_hermitian():
    grid=make_grid(replace(request().grid,x_aperture_um=2,y_aperture_um=2), real_dtype=np.float64)
    symbol,mask=make_beta_symbol(grid,wavelength_um=.633,n_ref=1.5)
    rng=np.random.default_rng(43)
    a=rng.normal(size=(1,32,32))+1j*rng.normal(size=(1,32,32))
    b=rng.normal(size=a.shape)+1j*rng.normal(size=a.shape)
    theta=rng.uniform(.2,.8,size=(32,32))
    def op(a):
        return apply_optical_eigen_operator(a,theta,symbol,grid=grid,
            ne=1.7,no=1.5,n_ref=1.5,wavelength_um=.633)
    np.testing.assert_allclose(np.vdot(a,op(b)),np.vdot(op(a),b),atol=1e-12)
    assert np.linalg.norm(np.fft.fft2(op(a))[0][~mask]) < 1e-11
    f,beta,res=_transverse_eigenpair(a,theta,symbol,grid=grid,mode='custom',
        ne=1.7,no=1.5,n_ref=1.5,wavelength_um=.633,eig_tol=1e-10,eig_maxiter=2000)
    assert res < 1e-8
    assert np.linalg.norm(np.fft.fft2(f)[~mask]) < 1e-11

@pytest.mark.parametrize('workflow', ['static', 'td'])
def test_weak_angle_agreement_with_previous_fresnel_solver(monkeypatch, workflow, record_property):
    import lcprop.lc.workflows.static as st
    import lcprop.lc.workflows.runtime as rt
    from lcprop.optics.substeps import build_optical_substep_kernel as legacy
    from lcprop.core.requests import StaticWorkflowOptions
    base=request()
    base=replace(base,grid=replace(base.grid,x_aperture_um=64,y_aperture_um=64,
                                  dz_um=1,z_length_um=4),initial_theta=np.full((32,32),.4),
                 beams=BeamStack(channels=(BeamChannel(wavelength_um=.633,power_mW=.01,
                                                        w1_um=8,w2_um=8),)))
    if workflow=='static':
        req=replace(base,solver=StaticSolverOptions(
            workflow=StaticWorkflowOptions(strategy='local_self_consistent',
                theta_solver='picard_cn',optics_solver='splitstep',coupling='self_consistent'),
            static_max_relax_iterations=2,static_max_coupled_passes=1))
        run=run_static
    else:
        req=TimeDependentRunRequest(grid=base.grid,material=base.material,bias=base.bias,
            beams=base.beams,solver=TimeDependentSolverOptions(Nt=2,dt=.00075),
            output=base.output,runtime=base.runtime,initial_theta=base.initial_theta)
        run=run_timedependent
    current=run(req)
    monkeypatch.setattr(st,'build_optical_substep_kernel',legacy)
    monkeypatch.setattr(rt,'build_optical_substep_kernel',legacy)
    old=run(req)
    field_error=np.linalg.norm(current.A_final-old.A_final)/np.linalg.norm(old.A_final)
    theta_error=np.max(abs(current.theta_final-old.theta_final))
    record_property("relative_field_error", float(field_error))
    record_property("max_director_difference", float(theta_error))
    assert field_error < 1e-5
    assert theta_error < 1e-7


def test_single_retained_mode_eigenproblem():
    grid=make_grid(replace(request().grid,x_aperture_um=.1,y_aperture_um=.1),
                   real_dtype=np.float64)
    symbol,mask=make_beta_symbol(grid,wavelength_um=.633,n_ref=1.5)
    assert mask.sum()==1
    field,beta,res=_transverse_eigenpair(np.ones((1,32,32)),np.full((32,32),.4),
        symbol,grid=grid,mode='custom',ne=1.7,no=1.5,n_ref=1.5,
        wavelength_um=.633,eig_tol=1e-11,eig_maxiter=100)
    assert res < 1e-12
    np.testing.assert_allclose(field,field[0,0],atol=1e-14)


@pytest.mark.parametrize('mode,indices', [('00',(0,0)), ('10',(1,0)),
                                         ('01',(0,1)), ('11',(1,1))])
@pytest.mark.parametrize('aperture', [12.0, 2.0])
def test_parity_eigenmodes_match_free_medium_dispersion(mode, indices, aperture):
    """Parity projection must not select a spurious zero/null-space eigenpair."""
    grid=make_grid(replace(request().grid,x_aperture_um=aperture,
                           y_aperture_um=aperture),real_dtype=np.float64)
    x,y=np.meshgrid(grid.x_um,grid.y_um,indexing='ij')
    guess=np.exp(-8*(x*x+y*y)/aperture**2)
    if mode[0]=='1':
        guess=guess*x
    if mode[1]=='1':
        guess=guess*y
    symbol,mask=make_beta_symbol(grid,wavelength_um=.633,n_ref=1.5)
    field,beta,residual=_transverse_eigenpair(guess[None,:,:],np.zeros((32,32)),
        symbol,grid=grid,mode=mode,ne=1.7,no=1.5,n_ref=1.5,
        wavelength_um=.633,eig_tol=1e-10,eig_maxiter=2000)
    assert np.linalg.norm(field)==pytest.approx(1.0,abs=1e-10)
    assert beta==pytest.approx(float(symbol[indices]),abs=1e-10)
    assert residual < 1e-9
    assert np.linalg.norm(np.fft.fft2(field)[~mask]) < 1e-11
    np.testing.assert_allclose(field[::-1,:],(-1 if mode[0]=='1' else 1)*field,atol=1e-12)
    np.testing.assert_allclose(field[:,::-1],(-1 if mode[1]=='1' else 1)*field,atol=1e-12)
