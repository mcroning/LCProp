"""LC scalar angular-spectrum envelope dispersion (carrier removed).

The local index response remains a split phase screen. This is a forward
scalar split-step model, not a vector Maxwell or back-reflection solver.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from lcprop.optics.substeps import OpticalSubstepPlan, resolve_optical_substeps


def beta_symbol(fxy2, *, wavelength_um, n_ref, xp=None):
    """Return envelope beta and the retained propagating-mode mask."""
    xp = np if xp is None else xp
    wavelength_um, n_ref = float(wavelength_um), float(n_ref)
    if not math.isfinite(wavelength_um) or wavelength_um <= 0:
        raise ValueError("wavelength_um must be finite and positive")
    if not math.isfinite(n_ref) or n_ref <= 0:
        raise ValueError("n_ref must be finite and positive")
    r = (wavelength_um / n_ref)**2 * xp.asarray(fxy2, dtype=xp.float64)
    mask = r <= 1.0
    # Rationalization avoids cancellation near the on-axis carrier.
    beta = -(2 * math.pi * n_ref / wavelength_um) * r / (1 + xp.sqrt(xp.maximum(1-r, 0)))
    return xp.where(mask, beta, 0.0), mask


def angular_spectrum_kernel(fxy2, *, dz, wavelength, n_ref, xp=None):
    """Construct a signed-distance kernel; never amplify evanescent modes."""
    xp = np if xp is None else xp
    if not math.isfinite(float(dz)):
        raise ValueError("dz must be finite")
    beta, mask = beta_symbol(fxy2, wavelength_um=wavelength, n_ref=n_ref, xp=xp)
    dtype = xp.complex64 if fxy2.dtype == xp.float32 else xp.complex128
    return xp.where(mask, xp.exp(1j * float(dz) * beta), 0).astype(dtype)


@dataclass(frozen=True)
class LCOpticalSubstepPlan(OpticalSubstepPlan):
    n_ref: float

    def diagnostics(self):
        return {**super().diagnostics(),
                "lc_optical_dispersion": "scalar_angular_spectrum",
                "lc_optical_phase_convention": "carrier_removed",
                "lc_optical_evanescent_policy": "filtered",
                "lc_optical_n_ref": self.n_ref}


def build_optical_substep_kernel(fxy2, *, dz_um, propagation_wavelength_um,
                                active_wavelengths_um, n_ref, enabled,
                                dn_max_est, max_phase_per_substep_rad,
                                max_substeps, xp=None):
    plan = resolve_optical_substeps(
        dz_um=dz_um, wavelengths_um=active_wavelengths_um, enabled=enabled,
        dn_max_est=dn_max_est, max_phase_per_substep_rad=max_phase_per_substep_rad,
        max_substeps=max_substeps)
    plan = LCOpticalSubstepPlan(**vars(plan), n_ref=float(n_ref))
    kernel = angular_spectrum_kernel(fxy2, dz=plan.dz_sub_um,
                                    wavelength=propagation_wavelength_um,
                                    n_ref=n_ref, xp=xp)
    return plan, kernel


OPTICAL_MODEL_ID = "lc_scalar_angular_spectrum_n_o_carrier_removed_v1"

def validate_optical_continuation(grid_summary):
    if grid_summary.get("lc_optical_model") != OPTICAL_MODEL_ID:
        raise ValueError("LC checkpoint uses a different or unrecorded optical model; "
                         "start a new run rather than mixing Fresnel and angular-spectrum steps")
    from .normalization import DIRECTOR_GRID
    if grid_summary.get("director_grid") != DIRECTOR_GRID:
        raise ValueError("Incompatible director grid in LC checkpoint. Use the original solver to resume.")
