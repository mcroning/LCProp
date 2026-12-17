"""Numerical grid specifications and builders."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from typing import Any

import numpy as np

from lcprop.core.context import GridSpec

Array = Any


@dataclass(frozen=True)
class RuntimeGrid:
    """Backend arrays and derived spacings for algorithms/builders."""

    spec: GridSpec
    xp: Any
    real_dtype: Any

    Nx: int
    Ny: int
    Nz: int

    dx_um: float
    dy_um: float
    dz_um: float

    x_um: Array
    y_um: Array
    fx_um: Array
    fy_um: Array
    fxy2_um: Array

    def summary(self) -> dict[str, float | int | str]:
        return {
            "Nx": self.Nx,
            "Ny": self.Ny,
            "Nz": self.Nz,
            "dx_um": float(self.dx_um),
            "dy_um": float(self.dy_um),
            "dz_um": float(self.dz_um),
            "x_aperture_um": float(self.spec.x_aperture_um),
            "y_aperture_um": float(self.spec.y_aperture_um),
            "z_length_um": float(self.spec.z_length_um),
            "real_dtype": str(np.dtype(self.real_dtype)),
        }


def round_nz(z_length_um: float, dz_um: float) -> int:
    """Return Nz from z length and dz, requiring at least one slice."""
    from .context import integral_slices
    return integral_slices(z_length_um, dz_um)


@dataclass(frozen=True)
class GridMetadata:
    """Scalar geometry only; no coordinate, frequency, or scientific arrays."""

    spec: GridSpec
    Nx: int
    Ny: int
    Nz: int
    dx_um: float
    dy_um: float
    dz_um: float


def grid_metadata(spec: GridSpec) -> GridMetadata:
    """Derive presentation/runtime geometry using the existing z convention."""

    spec.validate()
    nx, ny = int(spec.Nx), int(spec.Ny)
    return GridMetadata(
        spec=spec, Nx=nx, Ny=ny,
        Nz=round_nz(spec.z_length_um, spec.dz_um),
        dx_um=float(spec.x_aperture_um) / nx,
        dy_um=float(spec.y_aperture_um) / ny,
        dz_um=float(spec.dz_um),
    )


def make_grid(
    spec: GridSpec,
    *,
    xp: Any = np,
    real_dtype: Any = np.float32,
) -> RuntimeGrid:
    """Build a runtime grid from GridSpec."""

    metadata = grid_metadata(spec)
    Nx, Ny, Nz = metadata.Nx, metadata.Ny, metadata.Nz
    dx_um, dy_um, dz_um = metadata.dx_um, metadata.dy_um, metadata.dz_um

    x_um = (
        (xp.arange(Nx, dtype=real_dtype) - Nx / 2) * dx_um + 0.5 * dx_um
    ).astype(real_dtype, copy=False)

    y_um = (
        (xp.arange(Ny, dtype=real_dtype) - Ny / 2) * dy_um + 0.5 * dy_um
    ).astype(real_dtype, copy=False)

    fx_um = xp.fft.fftfreq(Nx, d=dx_um).astype(real_dtype, copy=False)
    fy_um = xp.fft.fftfreq(Ny, d=dy_um).astype(real_dtype, copy=False)
    fxy2_um = (fx_um[:, None] ** 2 + fy_um[None, :] ** 2).astype(
        real_dtype,
        copy=False,
    )

    return RuntimeGrid(
        spec=spec,
        xp=xp,
        real_dtype=real_dtype,
        Nx=Nx,
        Ny=Ny,
        Nz=Nz,
        dx_um=dx_um,
        dy_um=dy_um,
        dz_um=dz_um,
        x_um=x_um,
        y_um=y_um,
        fx_um=fx_um,
        fy_um=fy_um,
        fxy2_um=fxy2_um,
    )


_LC_COMPATIBILITY_EXPORTS = {"from_cell"}


def __getattr__(name: str):
    """Resolve historical LC conveniences from their canonical owner."""

    if name not in _LC_COMPATIBILITY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module("lcprop.lc.normalization"), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | _LC_COMPATIBILITY_EXPORTS)


__all__ = ["GridMetadata", "grid_metadata", "RuntimeGrid", "from_cell", "make_grid", "round_nz"]
