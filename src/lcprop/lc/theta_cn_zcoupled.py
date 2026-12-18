"""Time-centred LC director updates.

The full longitudinal march solves for increments on all planes together.
Plane calls alone treat the two supplied neighbours as fixed boundary data.
"""
from __future__ import annotations

from typing import Any

from .theta_cn import (
    _solve_reflected_batches,
    laplacian_dirichletx_periody,
    solve_dirichletx_periody,
    theta_drive,
)

Array = Any


def _enforce(theta: Array, *, clamp: tuple[float, float] | None, xp: Any) -> Array:
    """Clamp samples. Wall values enter through reflected ghosts."""
    if clamp is not None:
        theta = xp.clip(theta, clamp[0], clamp[1])
    return theta


def cn_predictor_step_zcoupled(
    theta_n: Array,
    *,
    theta_bc: float = 0.0,
    dt: float,
    b: float,
    bi: float,
    Ixy: Array,
    theta_prev: Array,
    theta_next: Array,
    gamma_z: float,
    mobility: float,
    dx: float,
    dy: float,
    s: Any,
    off: Array,
    diag: Array,
    inv_dz2: float,
    clamp: tuple[float, float] | None = None,
    tridiag_solver: Any | None = None,
    xp: Any,
) -> Array:
    """One CN predictor step with z-neighbor coupling.

    ``dx`` and ``dy`` are the theta-PDE grid spacings, normally ``du`` and
    ``dv``.
    """

    dtype = theta_n.dtype
    theta_n = theta_n.astype(dtype, copy=False)
    Ixy = Ixy.astype(dtype, copy=False)
    tp = theta_prev.astype(dtype, copy=False)
    tn = theta_next.astype(dtype, copy=False)

    lap_n = laplacian_dirichletx_periody(theta_n, dx, dy, theta_bc=theta_bc, xp=xp).astype(dtype, copy=False)
    alpha = dtype.type(b) + dtype.type(bi) * Ixy
    drive_n = alpha * xp.sin(dtype.type(2.0) * theta_n)

    gam = dtype.type(gamma_z) * dtype.type(inv_dz2)
    dt_over_m = dtype.type(float(dt) / float(mobility))

    rhs = theta_n + s * lap_n + dt_over_m * (drive_n + gam * (tp + tn - theta_n))

    diag_eff = diag + dt_over_m * gam

    out = solve_dirichletx_periody(
        rhs,
        off=off,
        diag=diag_eff,
        theta_bc=theta_bc,
        tridiag_solver=tridiag_solver,
        xp=xp,
    )
    return _enforce(out, clamp=clamp, xp=xp)


def cn_trapezoid_picard_step_zcoupled(
    theta_n: Array,
    Ixy: Array,
    *,
    theta_bc: float = 0.0,
    dt: float,
    b: float,
    bi: float,
    theta_prev: Array,
    theta_next: Array,
    gamma_z: float,
    mobility: float,
    dx: float,
    dy: float,
    s: Any,
    off: Array,
    diag: Array,
    inv_dz2: float,
    max_iter: int = 4,
    tol_update: float = 1e-6,
    clamp: tuple[float, float] | None = None,
    tridiag_solver: Any | None = None,
    xp: Any,
) -> Array:
    """Single-plane CN diagnostic with fixed neighbours. Use the stack for evolution."""

    dtype = theta_n.dtype
    theta_n = theta_n.astype(dtype, copy=False)
    Ixy = Ixy.astype(dtype, copy=False)
    tp = theta_prev.astype(dtype, copy=False)
    tn = theta_next.astype(dtype, copy=False)

    lap_n = laplacian_dirichletx_periody(theta_n, dx, dy, theta_bc=theta_bc, xp=xp).astype(dtype, copy=False)
    alpha = dtype.type(b) + dtype.type(bi) * Ixy
    N_n = alpha * xp.sin(dtype.type(2.0) * theta_n)

    gam = dtype.type(gamma_z) * dtype.type(inv_dz2)
    dt_over_m = dtype.type(float(dt) / float(mobility))

    rhs_base = (
        theta_n
        + s * lap_n
        + dtype.type(0.5) * dt_over_m * N_n
        + dt_over_m * gam * (tp + tn - theta_n)
    )

    diag_eff = diag + dt_over_m * gam

    theta_g = cn_predictor_step_zcoupled(
        theta_n,
        dt=dt,
        theta_bc=theta_bc,
        b=b,
        bi=bi,
        Ixy=Ixy,
        theta_prev=tp,
        theta_next=tn,
        gamma_z=gamma_z,
        mobility=mobility,
        dx=dx,
        dy=dy,
        s=s,
        off=off,
        diag=diag,
        inv_dz2=inv_dz2,
        clamp=clamp,
        tridiag_solver=tridiag_solver,
        xp=xp,
    )

    for _ in range(int(max_iter)):
        N_g = alpha * xp.sin(dtype.type(2.0) * theta_g)
        rhs = rhs_base + dtype.type(0.5) * dt_over_m * N_g

        theta_new = solve_dirichletx_periody(
            rhs,
            off=off,
            diag=diag_eff,
            theta_bc=theta_bc,
            tridiag_solver=tridiag_solver,
            xp=xp,
        )
        theta_new = _enforce(theta_new, clamp=clamp, xp=xp)

        d = theta_new - theta_g
        rms = float(xp.sqrt(xp.mean(d * d)))
        theta_g = theta_new
        if rms < float(tol_update):
            break

    return theta_g


__all__ = [
    "Array",
    "cn_predictor_step_zcoupled",
    "cn_trapezoid_picard_step_zcoupled",
]


def _solve_stack(rhs, *, half_dt, q, off, diag, xp):
    """Invert I - half_dt L on increments with homogeneous wall data.

    Even extension at z faces gives the cell-centred cosine basis.
    Rotate out the half-cell phase so each transverse solve stays real.
    """
    nz = rhs.shape[0]
    angle = xp.arange(nz, dtype=xp.float64) * (xp.pi / (2 * nz))
    phase = xp.exp(-1j * angle)[:, None, None]
    extended = xp.concatenate((rhs, rhs[::-1]), axis=0)
    modes = (xp.fft.rfft(extended, axis=0)[:nz] * phase).real.astype(rhs.dtype)
    del extended
    shifts = (4 * half_dt * q * xp.sin(angle)**2).astype(rhs.dtype)
    if getattr(xp, "__name__", None) == "cupy":
        _solve_reflected_batches(modes, off=off, diag=diag, shifts=shifts, xp=xp)
    else:
        for k in range(nz):
            modes[k] = solve_dirichletx_periody(
                modes[k], off=off, diag=diag + shifts[k], theta_bc=0.0, xp=xp,
            )
    # irfft zero-pads the absent Nyquist mode of the even extension.
    return xp.fft.irfft(modes * phase.conj(), n=2*nz, axis=0)[:nz].astype(rhs.dtype)


def cn_stack_step(theta, entrance, optics_step, *, b, bi, theta_bc, dx, dy,
                  q, half_dt, off, diag, clamp, max_iter, tol_update, xp):
    """Solve the trapezoidal equation for the increment of the whole stack.

    q is gamma_z/dw². The wall source occurs only in L(theta_old).
    The increment has homogeneous Dirichlet x and no-flux z conditions.
    """
    import math

    if not math.isfinite(q) or q < 0 or not math.isfinite(half_dt) or half_dt <= 0:
        raise ValueError("Invalid longitudinal coupling or timestep")
    if max_iter < 1 or not math.isfinite(tol_update) or tol_update < 0:
        raise ValueError("Invalid stack Picard controls")

    def drive(state):
        field = entrance.copy()
        torque = xp.empty_like(theta)
        for k, plane in enumerate(state):
            field, intensity = optics_step(field, plane, k)
            torque[k] = theta_drive(plane, intensity, b=b, bi=bi, xp=xp)
        return torque

    elastic = xp.empty_like(theta)
    for k, plane in enumerate(theta):
        elastic[k] = laplacian_dirichletx_periody(
            plane, dx, dy, theta_bc=theta_bc, xp=xp)
    # One flux per internal face. The two exterior fluxes are zero.
    flux = q * (theta[1:] - theta[:-1])
    elastic[:-1] += flux
    elastic[1:] -= flux
    del flux
    old_drive = drive(theta)
    base = half_dt * (2 * elastic + old_drive)
    del elastic

    def update(torque):
        increment = _solve_stack(base + half_dt * torque, half_dt=half_dt,
                                 q=q, off=off, diag=diag, xp=xp)
        return _enforce(theta + increment, clamp=clamp, xp=xp)

    guess = update(old_drive)
    del old_drive
    for _ in range(max_iter):
        new = update(drive(guess))
        rms = float(xp.sqrt(xp.mean((new - guess)**2)))
        if not math.isfinite(rms):
            raise FloatingPointError("Nonfinite longitudinal director update")
        if rms <= tol_update:
            return new
        guess = new
    raise RuntimeError(f"Longitudinal Picard iteration failed after {max_iter} corrections "
                       f"(RMS update {rms:.4g}). Reduce dt or increase max_picard_iter.")
