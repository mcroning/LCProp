"""Liquid-crystal coordinate and legacy time normalization.

The shared runtime grid describes the physical numerical laboratory.  This
module derives the nondimensional coordinates and spacings used specifically
by the LC director equations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from lcprop.core.context import GridSpec
from lcprop.core.grid import RuntimeGrid


DIRECTOR_GRID = "cell_centres_reflected_dirichlet_v1"


@dataclass(frozen=True)
class LCSpatialNormalization:
    """Director samples coincide with the optical cell centres."""

    u: Any
    v: Any
    du: float
    dv: float

    def summary(self) -> dict[str, float]:
        """Return the LC-normalized spacings used by director algorithms."""

        return {"du": float(self.du), "dv": float(self.dv)}


def make_lc_spatial_normalization(grid: RuntimeGrid) -> LCSpatialNormalization:
    """Derive LC-normalized coordinates from a shared physical runtime grid."""

    half_thickness_um = max(
        1.0e-300,
        float(grid.spec.x_aperture_um) / 2.0,
    )
    du = float(grid.dx_um) / half_thickness_um
    dv = float(grid.dy_um) / half_thickness_um
    return LCSpatialNormalization(
        u=grid.x_um / half_thickness_um,
        v=grid.y_um / half_thickness_um,
        du=du,
        dv=dv,
    )


def lc_grid_summary(
    grid: RuntimeGrid,
    normalization: LCSpatialNormalization | None = None,
) -> dict[str, float | int | str]:
    """Return physical grid provenance augmented by LC solver spacings."""

    resolved = normalization or make_lc_spatial_normalization(grid)
    return {
        **grid.summary(), **resolved.summary(),
        "director_grid": DIRECTOR_GRID,
        "dw": 2.0 * grid.dz_um / grid.spec.x_aperture_um,
        "gamma_z_units": "dimensionless",
        "dark_equilibrium": "discrete_reflected_v1",
        "requested_length_um": grid.spec.z_length_um,
        "effective_length_um": grid.Nz * grid.dz_um,
    }


def from_cell(
    *,
    Nx: int,
    Ny: int,
    dz_um: float,
    thickness_um: float,
    y_aperture_um: float,
    interaction_length_um: float,
) -> GridSpec:
    """Construct a physical grid specification from LC-cell geometry."""

    return GridSpec(
        Nx=Nx,
        Ny=Ny,
        dz_um=dz_um,
        x_aperture_um=thickness_um,
        y_aperture_um=y_aperture_um,
        z_length_um=interaction_length_um,
    )


@dataclass(frozen=True)
class TimeSpec:
    """Legacy LC normalized material-time discretization choices.

    Active LC workflows use ``TimeDependentSolverOptions``.  This retained
    value object preserves the historical ``lcprop.core.context.TimeSpec``
    import while making its LC ownership explicit.
    """

    dt: float = 7.5e-4
    Nt: int = 20

    def validate(self) -> None:
        if self.dt <= 0.0:
            raise ValueError("dt must be positive")
        if self.Nt < 0:
            raise ValueError("Nt must be nonnegative")


__all__ = [
    "LCSpatialNormalization",
    "TimeSpec",
    "from_cell",
    "lc_grid_summary",
    "make_lc_spatial_normalization",
]
