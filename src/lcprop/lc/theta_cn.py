"""Crank-Nicolson / implicit x-solve kernels for theta.

This module is a small numerical black box. It consumes arrays and numerical
coefficients only. It knows nothing about liquid crystals as an experiment,
beam geometry, GUI state, files, continuation, or diagnostics.

Boundary convention
-------------------
* x: reflected Dirichlet ghosts at physical walls.
* y: periodic, diagonalized by FFT along axis 1.

Array convention
----------------
2-D theta arrays are shaped ``(Nx, Ny)``.
"""

from __future__ import annotations

from functools import lru_cache
from inspect import signature
from typing import Any, Callable, Tuple

import numpy as np

from lcprop.algorithms.fft_y import fft_y, lam_y_periodic_second_diff, real_ifft_y
from lcprop.algorithms.thomas import solve_const_offdiag_batched

Array = Any
TridiagSolver = Callable[..., Array]


def _xp_from(*arrays: Array, xp: Any | None = None):
    """Return NumPy/CuPy-like array module, preferring explicit ``xp``."""
    if xp is not None:
        return xp
    for a in arrays:
        if type(a).__module__.split(".")[0] == "cupy":
            import cupy as cp  # type: ignore

            return cp
    return np


def _dtype_type(dtype: Any | None):
    """Return scalar constructor for dtype, or None."""
    if dtype is None:
        return None
    return np.dtype(dtype).type


def _cast(value: Any, dtype: Any | None):
    """Cast scalar value if dtype is provided."""
    dtype_type = _dtype_type(dtype)
    return value if dtype_type is None else dtype_type(value)


def prepare_ie_operator(
    *,
    dt: float,
    mobility: float,
    dx: float,
    dy: float,
    Ny: int,
    xp: Any = np,
    dtype: Any | None = None,
) -> Tuple[Any, Any, Array, Array]:
    """Prepare implicit-Euler operator after diagonalizing periodic y."""

    dtype = np.float32 if dtype is None else dtype
    a = float(dt) / float(mobility)

    lam_y = lam_y_periodic_second_diff(Ny, dy, xp=xp, dtype=dtype)
    inv_dx2 = 1.0 / (float(dx) * float(dx))

    off = _cast(-a * inv_dx2, dtype)
    diag = 1.0 + 2.0 * a * inv_dx2 - a * lam_y
    diag = diag.astype(dtype, copy=False)

    return _cast(a, dtype), off, diag, lam_y


def prepare_cn_operator(
    *,
    dt: float,
    mobility: float,
    dx: float,
    dy: float,
    Ny: int,
    xp: Any = np,
    dtype: Any | None = None,
) -> Tuple[Any, Any, Array, Array]:
    """Prepare Crank-Nicolson operator after diagonalizing periodic y."""

    dtype = np.float32 if dtype is None else dtype
    s = float(dt) / (2.0 * float(mobility))

    lam_y = lam_y_periodic_second_diff(Ny, dy, xp=xp, dtype=dtype)
    inv_dx2 = 1.0 / (float(dx) * float(dx))

    off = _cast(-s * inv_dx2, dtype)
    diag = 1.0 + 2.0 * s * inv_dx2 - s * lam_y
    diag = diag.astype(dtype, copy=False)

    return _cast(s, dtype), off, diag, lam_y


def laplacian_dirichletx_periody(
    theta: Array,
    dx: float,
    dy: float,
    *,
    theta_bc: float = 0.0,
    xp: Any | None = None,
) -> Array:
    """2-D Laplacian with Dirichlet x ghosts and periodic y."""

    xp = _xp_from(theta, xp=xp)
    lap = xp.zeros_like(theta)

    dx2 = float(dx) * float(dx)
    dy2 = float(dy) * float(dy)

    yp = xp.roll(theta, -1, axis=1)
    ym = xp.roll(theta, +1, axis=1)

    lap[1:-1, :] = (
        (theta[2:, :] - 2.0 * theta[1:-1, :] + theta[:-2, :]) / dx2
        + (yp[1:-1, :] - 2.0 * theta[1:-1, :] + ym[1:-1, :]) / dy2
    )

    for i, adjacent in ((0, 1), (-1, -2)):
        lap[i] = ((theta[adjacent] - 3 * theta[i] + 2 * theta_bc) / dx2
                  + (yp[i] - 2 * theta[i] + ym[i]) / dy2)
    return lap


@lru_cache(maxsize=32)
def _takes_xp(solver):
    sig = signature(solver)
    args = (None,) * 4
    try:
        sig.bind(*args, xp=None)
    except TypeError:
        sig.bind(*args)
        return False
    return True


def _call_tridiag_solver(
    solver: TridiagSolver,
    lower: Any,
    diag: Array,
    upper: Any,
    rhs: Array,
    *,
    xp: Any,
) -> Array:
    """Call either the reference or fast tridiagonal solver.

    The reference solver accepts ``xp=``. The fast solver intentionally does
    not require it. This wrapper keeps ``solve_dirichletx_periody`` simple.
    """
    inspect_solver = _takes_xp if type(solver).__hash__ is not None else _takes_xp.__wrapped__
    if inspect_solver(solver):
        return solver(lower, diag, upper, rhs, xp=xp)
    return solver(lower, diag, upper, rhs)


def _solve_reflected_batches(planes, *, off, diag, shifts, xp):
    """Solve real transverse systems in place on private (mode, x, y) data.

    Odd extension through each physical x wall turns the reflected
    second difference into a periodic stencil on 2*Nx cells. Its symbol
    uses the discrete cosine, preserving the same finite differences.
    Wall sources, if any, have already been included in the RHS.
    """
    count, nx, ny = planes.shape
    # Limit transform workspace independently of the number of z modes.
    batch = max(1, min(64, (32 << 20) // (nx * ny * planes.itemsize)))
    k = xp.arange(2 * nx, dtype=xp.float64)
    angle = xp.minimum(k, 2 * nx - k) * (xp.pi / nx)
    symbol = (2 * off * xp.cos(angle)).astype(planes.dtype)
    base = symbol[:, None] + diag[None, :ny // 2 + 1]
    for first in range(0, count, batch):
        block = planes[first:first + batch]
        extended = xp.concatenate((block, -block[:, ::-1, :]), axis=1)
        spectrum = xp.fft.rfft2(extended, axes=(1, 2))
        del extended
        spectrum /= base if shifts is None else (
            base + shifts[first:first + batch, None, None])
        block[...] = xp.fft.irfft2(
            spectrum, s=(2 * nx, ny), axes=(1, 2))[:, :nx, :]
        del spectrum


def solve_dirichletx_periody(
    rhs: Array,
    *,
    off: Any,
    diag: Array,
    theta_bc: float | None = None,
    tridiag_solver: TridiagSolver = solve_const_offdiag_batched,
    xp: Any | None = None,
) -> Array:
    """Solve Helmholtz-like system with Dirichlet x and periodic y.

    Parameters
    ----------
    rhs
        Right-hand side, shape ``(Nx, Ny)``.
    off
        Scalar lower/upper x off-diagonal coefficient after y FFT.
    diag
        Diagonal coefficient for each y Fourier mode, shape ``(Ny,)``.
    theta_bc
        Value at both physical walls. Defaults to zero.
    tridiag_solver
        Batched tridiagonal solver. Defaults to the readable reference
        ``solve_const_offdiag_batched``. GPU workflows may pass
        ``solve_const_offdiag_batched_fast``.
    """

    xp = _xp_from(rhs, diag, xp=xp)

    if rhs.ndim != 2:
        raise ValueError("rhs must have shape (Nx, Ny)")
    if diag.ndim != 1:
        raise ValueError("diag must have shape (Ny,)")
    if rhs.shape[1] != diag.shape[0]:
        raise ValueError("rhs.shape[1] must equal diag.shape[0]")

    rhs2 = rhs.astype(rhs.dtype, copy=True)

    nx = rhs.shape[0]
    if nx < 2:
        raise ValueError("Need at least two x cells")
    bc = 0.0 if theta_bc is None else theta_bc
    rhs2[0] -= 2 * off * bc
    rhs2[-1] -= 2 * off * bc
    if tridiag_solver is None:
        tridiag_solver = solve_const_offdiag_batched
    if (getattr(xp, "__name__", None) == "cupy"
            and tridiag_solver is solve_const_offdiag_batched
            and rhs2.dtype.kind == "f"):
        _solve_reflected_batches(rhs2[None], off=off, diag=diag, shifts=None, xp=xp)
        return rhs2
    if xp is np and tridiag_solver is solve_const_offdiag_batched:
        # Sine eigenvectors at half-cell offsets implement odd reflection.
        from scipy.fft import dst, idst, rfft, irfft
        spectrum = dst(rfft(rhs2, axis=1), type=2, axis=0)
        modes = np.cos(np.pi * np.arange(1, nx + 1) / nx)
        spectrum /= diag[:spectrum.shape[1]] + 2 * off * modes[:, None]
        return irfft(idst(spectrum, type=2, axis=0), n=rhs.shape[1], axis=1)

    # Reflection adds -off at both endpoint diagonals. Solve for the
    # response to the left endpoint in the same batch. Its reflection
    # gives the right response, leaving a symmetric 2 by 2 correction.
    batch = fft_y(rhs2, xp=xp).T.copy()
    endpoint = xp.zeros_like(batch)
    endpoint[:, 0] = -off
    solved = _call_tridiag_solver(
        tridiag_solver, off, xp.concatenate((diag, diag)), off,
        xp.concatenate((batch, endpoint)), xp=xp)
    u, v = xp.split(solved, 2)
    a, b = 1 + v[:, 0], v[:, -1]
    det = a*a - b*b
    left = (a*u[:, 0] - b*u[:, -1]) / det
    right = (a*u[:, -1] - b*u[:, 0]) / det
    u -= v * left[:, None] + v[:, ::-1] * right[:, None]
    return real_ifft_y(u.T, dtype=rhs2.dtype, xp=xp)


def theta_drive(
    theta: Array,
    intensity: Array,
    *,
    b: float,
    bi: float,
    xp: Any | None = None,
) -> Array:
    """Nonlinear director drive ``(b + bi I) sin(2 theta)``."""

    xp = _xp_from(theta, intensity, xp=xp)
    return (float(b) + float(bi) * intensity) * xp.sin(2.0 * theta)


def static_director_residual(
    theta: Array,
    intensity: Array,
    *,
    theta_bc: float = 0.0,
    b: float,
    bi: float,
    dx: float,
    dy: float,
    xp: Any | None = None,
) -> Array:
    """Return the canonical static director-equation residual.

    The residual is

    ``laplacian(theta) + (b + bi * intensity) * sin(2 * theta)``.

    Includes both wall-adjacent cells.
    """

    xp = _xp_from(theta, intensity, xp=xp)
    if theta.ndim != 2 or intensity.ndim != 2:
        raise ValueError("theta and intensity must have shape (Nx, Ny)")
    if theta.shape != intensity.shape:
        raise ValueError("theta and intensity shapes must match")

    # Evaluate diagnostics in float64, matching the trusted strict-static
    # residual while retaining the solver's exact stencil and coordinates.
    theta_residual = theta.astype(xp.float64, copy=False)
    intensity_residual = intensity.astype(xp.float64, copy=False)
    lap = laplacian_dirichletx_periody(
        theta_residual,
        dx,
        dy,
        theta_bc=theta_bc,
        xp=xp,
    )
    residual = lap + theta_drive(
        theta_residual,
        intensity_residual,
        b=b,
        bi=bi,
        xp=xp,
    )
    return residual


def static_director_residual_metrics(
    theta: Array,
    intensity: Array,
    *,
    theta_bc: float = 0.0,
    b: float,
    bi: float,
    dx: float,
    dy: float,
    xp: Any | None = None,
) -> dict[str, float]:
    """Return all-cell RMS and maximum norms of the canonical residual."""

    xp = _xp_from(theta, intensity, xp=xp)
    residual = static_director_residual(
        theta,
        intensity,
        b=b,
        bi=bi,
        dx=dx,
        dy=dy,
        theta_bc=theta_bc,
        xp=xp,
    )
    rms = xp.sqrt(xp.mean(residual * residual))
    maximum = xp.max(xp.abs(residual))
    if hasattr(xp, "asnumpy"):
        rms = xp.asnumpy(rms)
        maximum = xp.asnumpy(maximum)
    return {
        "residual_rms": float(rms),
        "residual_max": float(maximum),
    }


def cn_predictor_step(
    theta: Array,
    intensity: Array,
    *,
    theta_bc: float = 0.0,
    b: float,
    bi: float,
    dt: float,
    mobility: float,
    dx: float,
    dy: float,
    s: Any,
    off: Any,
    diag: Array,
    clamp: tuple[float, float] | None = None,
    tridiag_solver: TridiagSolver = solve_const_offdiag_batched,
    xp: Any | None = None,
) -> Array:
    """One explicit-nonlinearity Crank-Nicolson predictor step."""

    xp = _xp_from(theta, intensity, diag, xp=xp)
    dtype = theta.dtype

    I = intensity.astype(dtype, copy=False)
    lap = laplacian_dirichletx_periody(theta, dx, dy, theta_bc=theta_bc, xp=xp).astype(dtype, copy=False)
    drive = theta_drive(theta, I, b=b, bi=bi, xp=xp).astype(dtype, copy=False)

    dt_over_m = np.dtype(dtype).type(float(dt) / float(mobility))
    rhs = theta + s * lap + dt_over_m * drive


    out = solve_dirichletx_periody(
        rhs,
        off=off,
        diag=diag,
        theta_bc=theta_bc,
        tridiag_solver=tridiag_solver,
        xp=xp,
    )

    if clamp is not None:
        out = xp.clip(out, clamp[0], clamp[1])

    return out


__all__ = [
    "TridiagSolver",
    "prepare_ie_operator",
    "prepare_cn_operator",
    "laplacian_dirichletx_periody",
    "solve_dirichletx_periody",
    "theta_drive",
    "static_director_residual",
    "static_director_residual_metrics",
    "cn_predictor_step",
]
