"""Shared grid specification with historical LC compatibility exports.

``GridSpec`` is the canonical material-neutral API in this module. The LC
names exposed through ``__getattr__`` and ``__all__`` are retained for import
compatibility; new LC code should import them from :mod:`lcprop.lc`.
"""

from dataclasses import dataclass
import math
from numbers import Integral, Real
from importlib import import_module


def integral_slices(length: float, step: float) -> int:
    """Require the requested step to cover the domain to binary64 precision."""
    length, step = float(length), float(step)
    if not (math.isfinite(length) and math.isfinite(step) and length > 0 and step > 0):
        raise ValueError("z_length_um and dz_um must be finite and positive")
    ratio = length / step
    if not math.isfinite(ratio) or ratio > 2**53:
        raise ValueError("Unrepresentable longitudinal slice count")
    n = max(1, round(ratio))
    reached = n * step
    if (not math.isfinite(reached) or
            abs(reached - length) > 2 * max(math.ulp(length), math.ulp(reached))):
        raise ValueError(
            f"z_length_um must contain an integral number of dz_um steps. "
            f"For {n} slices use dz_um={length / n:.17g}."
        )
    return n


@dataclass(frozen=True)
class GridSpec:
    """Human-facing transverse/z discretization choices."""

    Nx: int = 256
    Ny: int = 256
    dz_um: float = 5.0
    x_aperture_um: float = 75.0
    y_aperture_um: float = 100.0
    z_length_um: float = 3000.0

    def validate(self) -> None:
        for name in ("Nx", "Ny"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 1:
                raise ValueError("Nx and Ny must be integers > 1")
        for name in ("dz_um", "x_aperture_um", "y_aperture_um", "z_length_um"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(value)
                or value <= 0.0
            ):
                raise ValueError(f"{name} must be finite and positive")
        integral_slices(self.z_length_um, self.dz_um)


_LC_COMPATIBILITY_EXPORTS = {"BiasSpec", "LCContext", "LCMaterial"}
_LC_COMPATIBILITY_EXPORTS.add("TimeSpec")


def __getattr__(name: str):
    if name not in _LC_COMPATIBILITY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name = (
        "lcprop.lc.normalization" if name == "TimeSpec" else "lcprop.lc.specs"
    )
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | _LC_COMPATIBILITY_EXPORTS)


__all__ = [
    "BiasSpec",
    "GridSpec",
    "LCContext",
    "LCMaterial",
    "TimeSpec",
]
