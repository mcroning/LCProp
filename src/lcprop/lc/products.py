"""LC-owned presentation adapters for liquid-crystal workflow results."""

from __future__ import annotations

from lcprop.core.context import integral_slices
from dataclasses import asdict, replace
from typing import Any

import numpy as np

from lcprop.core.backend import asnumpy
from lcprop.lc.diagnostics import (
    residual_theta_static,
    theta_metrics,
    theta_update_metrics,
)
from lcprop.lc.static_torque_balance import (
    StaticTorqueBalanceData,
    build_static_torque_balance_data,
    plot_static_torque_balance,
)
from lcprop.optics.farfield import direction_cosine_spectrum
from lcprop.optics.splitstep import total_intensity
from lcprop.products.data_model import (
    CurveCollection,
    CurveData,
    DiagnosticCollection,
    DiagnosticData,
    FieldCollection,
    Geometry,
    RunData,
    make_field,
)


_FAR_FIELD_LOG_FLOOR_DB = -120.0


def _geometry_from_grid_summary(grid_summary: dict) -> Geometry:
    nx = int(grid_summary["Nx"])
    ny = int(grid_summary["Ny"])
    # Some result objects historically omitted/staled Nz; use physical length as a fallback.
    dx = float(grid_summary["dx_um"])
    dy = float(grid_summary["dy_um"])
    dz = float(grid_summary.get("dz_um", 1.0))

    nz_from_summary = int(grid_summary.get("Nz", 0) or 0)
    z_length_um = grid_summary.get("z_length_um")
    if z_length_um is not None and dz > 0.0:
        nz_from_length = max(1, int(round(float(z_length_um) / dz)))
    else:
        nz_from_length = 0
    nz = max(nz_from_summary, nz_from_length, 1)

    x = (np.arange(nx) - 0.5 * (nx - 1)) * dx
    y = (np.arange(ny) - 0.5 * (ny - 1)) * dy
    # Retained LC z stacks contain slice-midpoint material/intensity values.
    z = (np.arange(nz) + 0.5) * dz

    return Geometry(x=x, y=y, z=z, units="um")



def _intensity_from_A(A, *, coherent: bool = False, coherence_groups=None):
    return asnumpy(
        total_intensity(
            A,
            coherent=coherent,
            coherence_groups=coherence_groups,
        )
    )


def _result_coherence(result) -> tuple[bool, tuple[str, ...] | None]:
    """Return legacy and grouped coherence metadata from a workflow result."""

    summary = getattr(result, "launch_summary", {})
    groups = summary.get("coherence_groups")
    return summary.get("coherence") == "coherent", None if groups is None else tuple(groups)


def _result_power_diagnostics(result) -> dict[str, Any]:
    """Separate normalized field integrals from physical power diagnostics."""
    physical = getattr(result, "launch_summary", {}).get("power_normalization")
    prefix = "scalar_lineage_axial_current" if physical else "physical_power"
    return {
        "power_qualification": ("sum of channel scalar reference currents; excludes coherent cross terms; not anisotropic/vector Poynting power" if physical else "legacy normalized power"),
        "power_normalization": physical,
        "normalized_field_integral_initial": result.power_initial,
        "normalized_field_integral_final": result.power_final,
        f"{prefix}_initial_mW": getattr(result, "physical_power_initial_mW", None),
        f"{prefix}_final_mW": getattr(result, "physical_power_final_mW", None),
    }


def _result_base_request(result):
    """Return the underlying propagation request when retained on a result."""

    request = getattr(result, "request", None)
    if request is None:
        request = getattr(getattr(result, "checkpoint", None), "request", None)
    while request is not None and hasattr(request, "base"):
        request = request.base
    return request


def _far_field_products(
    result,
    A,
    geometry: Geometry,
    *,
    refractive_index: float | None = None,
):
    """Build portable output far-field products from canonical result metadata."""

    request = _result_base_request(result)
    if request is None or not getattr(request, "beams", None):
        return []
    channels = tuple(request.beams.channels)
    if not channels:
        return []

    coherent, coherence_groups = _result_coherence(result)
    if coherence_groups is None and coherent:
        coherence_groups = tuple("coherent" for _ in channels)
    resolved_refractive_index = (
        float(request.material.no)
        if refractive_index is None
        else float(refractive_index)
    )
    spectrum = direction_cosine_spectrum(
        asnumpy(A),
        dx_um=float(geometry.dx()),
        dy_um=float(geometry.dy()),
        wavelength_um=float(channels[0].wavelength_um),
        refractive_index=resolved_refractive_index,
        coherence_groups=coherence_groups,
        xp=np,
    )
    far_field = np.asarray(spectrum.intensity)
    peak = float(np.max(far_field)) if far_field.size else 0.0
    if peak > 0.0:
        far_field_db = 10.0 * np.log10(
            np.maximum(far_field / peak, 10.0 ** (_FAR_FIELD_LOG_FLOOR_DB / 10.0))
        )
    else:
        far_field_db = np.full_like(far_field, _FAR_FIELD_LOG_FLOOR_DB)
    coordinates = {
        "s_x": np.asarray(spectrum.s_x),
        "s_y": np.asarray(spectrum.s_y),
    }
    angular_units = {"s_x": "1", "s_y": "1"}
    return [
        (
            "far_field_intensity",
            make_field(
                "far_field_intensity",
                "Output Far-Field Intensity",
                far_field,
                ("s_x", "s_y"),
                "far_field_intensity",
                angular_units,
                quantity="direction_cosine_power_density",
                value_unit="normalized power / direction-cosine²",
                colormap="magma",
                coordinates=coordinates,
            ),
        ),
        (
            "far_field_log_db",
            make_field(
                "far_field_log_db",
                "Output Far Field (dB relative to peak)",
                far_field_db,
                ("s_x", "s_y"),
                "far_field_log",
                angular_units,
                quantity="relative_direction_cosine_power_density",
                value_unit="dB",
                colormap="magma",
                coordinates=coordinates,
            ),
        ),
    ]


def _far_field_metadata(
    result,
    *,
    refractive_index: float | None = None,
) -> dict[str, Any]:
    request = _result_base_request(result)
    if request is None or not getattr(request, "beams", None):
        return {}
    channels = tuple(request.beams.channels)
    if not channels:
        return {}
    resolved_refractive_index = (
        float(request.material.no)
        if refractive_index is None
        else float(refractive_index)
    )
    return {
        "far_field_coordinates": (
            "in-medium direction cosines s=(wavelength/n_ref)*f"
        ),
        "far_field_reference_wavelength_um": float(channels[0].wavelength_um),
        "far_field_reference_refractive_index": resolved_refractive_index,
        "far_field_normalization": (
            "integral I_far ds_x ds_y equals the coherence-aware near-field "
            "intensity integral"
        ),
        "far_field_log_floor_db": _FAR_FIELD_LOG_FLOOR_DB,
    }


def _as_zxy_stack(field, geometry: Geometry):
    data = asnumpy(field)
    if data.ndim == 3:
        return data
    if data.ndim != 2:
        raise ValueError(f"Expected 2-D or 3-D field, got shape {data.shape}")
    nz = 1 if geometry.z is None else len(np.asarray(geometry.z))
    return np.repeat(data[None, :, :], nz, axis=0)



def from_static_result(result) -> RunData:
    geometry = _geometry_from_grid_summary(result.grid_summary)
    theta_stack = _as_zxy_stack(result.theta_final, geometry)
    if theta_stack.shape[0] == 0:
        coherent, coherence_groups = _result_coherence(result)
        A_initial = getattr(result, "A_initial", None)
        if A_initial is None:
            raise ValueError("static result does not contain the input optical field")
        geometry = replace(geometry, z=np.asarray(geometry.z)[:0])
        return RunData(
            workflow="static",
            geometry=geometry,
            fields=FieldCollection([
                ("input_intensity", make_field(
                    "input_intensity", "Input Plane Intensity",
                    _intensity_from_A(
                        A_initial,
                        coherent=coherent,
                        coherence_groups=coherence_groups,
                    ),
                    ("x", "y"), "intensity", {"x": "um", "y": "um"},
                    quantity="normalized_intensity", value_unit="1/µm²",
                )),
            ]),
            diagnostics=DiagnosticCollection([
                ("summary", DiagnosticData("summary", "Summary", {
                    "status": getattr(result, "status", "stopped"),
                    "completed_slices": 0,
                    "total_slices": getattr(result, "total_slices", 0),
                    "z_reached_um": getattr(result, "z_reached_um", 0.0),
                    "grid": result.grid_summary,
                })),
            ]),
        )
    geometry = replace(geometry, z=np.asarray(geometry.z)[: theta_stack.shape[0]])
    coherent, coherence_groups = _result_coherence(result)
    theta_bias_2d = asnumpy(result.theta_bias)
    delta_theta_stack = theta_stack - theta_bias_2d[None, :, :]

    A_initial = getattr(result, "A_initial", None)
    if A_initial is None:
        raise ValueError("static result does not contain the input optical field")
    intensity_stack = getattr(result, "intensity_stack", None)
    if intensity_stack is None:
        raise ValueError("static result does not contain a z-dependent intensity volume")

    stopped = getattr(result, "status", "completed") == "stopped"
    output_z = getattr(result, "z_reached_um", None)
    final_intensity_label = (
        "Intensity at current z" if stopped else "Output Plane Intensity"
    )
    final_delta_theta_label = (
        "Δθ at current z" if stopped else "Output Plane Δθ"
    )
    fields = [
        ("input_intensity", make_field("input_intensity", "Input Plane Intensity", _intensity_from_A(A_initial, coherent=coherent, coherence_groups=coherence_groups), ("x", "y"), "intensity", {"x": "um", "y": "um"}, quantity="normalized_intensity", value_unit="1/µm²")),
        ("final_intensity", make_field("final_intensity", final_intensity_label, _intensity_from_A(result.A_final, coherent=coherent, coherence_groups=coherence_groups), ("x", "y"), "intensity", {"x": "um", "y": "um"}, quantity="normalized_intensity", value_unit="1/µm²", coordinates={"selected_z_um": output_z})),
        ("input_delta_theta", make_field("input_delta_theta", "Input Plane Δθ", delta_theta_stack[0], ("x", "y"), "theta_delta", {"x": "um", "y": "um"}, quantity="theta", value_unit="rad")),
        ("output_delta_theta", make_field("output_delta_theta", final_delta_theta_label, delta_theta_stack[-1], ("x", "y"), "theta_delta", {"x": "um", "y": "um"}, quantity="theta", value_unit="rad")),
        ("intensity_stack", make_field("intensity_stack", "Intensity", asnumpy(intensity_stack), ("z", "x", "y"), "intensity", {"z": "um", "x": "um", "y": "um"}, "longitudinal", quantity="normalized_intensity", value_unit="1/µm²")),
        ("delta_theta_stack", make_field("delta_theta_stack", "Δθ", delta_theta_stack, ("z", "x", "y"), "theta_delta", {"z": "um", "x": "um", "y": "um"}, "longitudinal", quantity="theta", value_unit="rad")),
    ]
    fields.extend(_far_field_products(result, result.A_final, geometry))

    slice_summaries = tuple(getattr(result, "slice_summaries", ()) or ())
    iteration_records = tuple(getattr(result, "iteration_records", ()) or ())
    curves = CurveCollection()
    convergence_rows = []
    for item in slice_summaries:
        convergence_rows.append({
            "z_index": item.z_index,
            "z_um": item.z_um,
            "converged": item.converged,
            "iterations": item.relaxation_iterations,
            "optical_passes": item.optical_passes,
            "final_residual_rms": item.final_residual_rms,
            "final_residual_max": item.final_residual_max,
            "delta_theta_rms": item.final_delta_theta_rms,
            "delta_theta_max": item.final_delta_theta_max,
            "theta_max": item.theta_max,
            "termination_reason": item.termination_reason,
        })

    if slice_summaries:
        z_um = np.asarray([item.z_um for item in slice_summaries], dtype=float)
        curve_specs = (
            ("static_final_residual_rms", "Final Residual RMS", "residual RMS", [item.final_residual_rms for item in slice_summaries], "log"),
            ("static_final_residual_max", "Final Residual Max", "residual max", [item.final_residual_max for item in slice_summaries], "log"),
            ("static_relaxation_iterations", "Relaxation Iterations", "iterations", [item.relaxation_iterations for item in slice_summaries], "linear"),
            ("static_theta_max", "Theta Max", "theta max", [item.theta_max for item in slice_summaries], "linear"),
        )
        for key, display_name, y_label, values, y_scale in curve_specs:
            curves.add(key, CurveData(
                key,
                display_name,
                z_um,
                np.asarray(values, dtype=float),
                "z",
                y_label,
                {"z": "um", "theta max": "rad"},
                y_scale=y_scale,
            ))

    summary_values = {
        **_result_power_diagnostics(result),
        **_far_field_metadata(result),
        "method": result.method,
        "n_steps": result.n_steps,
        "status": getattr(result, "status", "completed"),
        "scientific_status": (
            "not_converged"
            if getattr(result, "all_slices_converged", None) is False
            else "converged"
            if getattr(result, "all_slices_converged", None) is True
            else "not_applicable"
        ),
        "completed_slices": getattr(result, "completed_slices", theta_stack.shape[0]),
        "total_slices": getattr(result, "total_slices", result.grid_summary.get("Nz")),
        "z_reached_um": getattr(result, "z_reached_um", None),
        "intensity_volume_sampling": "accepted slice midpoint (average of entrance and exit plane intensities)",
        "grid": result.grid_summary,
        "all_slices_converged": getattr(result, "all_slices_converged", None),
        "max_final_residual_rms": getattr(result, "max_final_residual_rms", None),
        "median_final_residual_rms": getattr(result, "median_final_residual_rms", None),
        "rms_over_z_final_residual": getattr(result, "rms_over_z_final_residual", None),
        "max_final_residual_max": getattr(result, "max_final_residual_max", None),
        "worst_slice_index": getattr(result, "worst_slice_index", None),
    }
    diagnostics = [
        ("summary", DiagnosticData("summary", "Summary", summary_values)),
    ]
    if slice_summaries:
        diagnostics.append((
            "static_convergence",
            DiagnosticData(
                "static_convergence",
                "Static Convergence by Slice",
                {"rows": convergence_rows},
            ),
        ))
    if iteration_records:
        diagnostics.append((
            "static_iteration_history",
            DiagnosticData(
                "static_iteration_history",
                "Static Iteration History",
                {"rows": [asdict(item) for item in iteration_records]},
            ),
        ))

    return RunData(
        workflow="static",
        geometry=geometry,
        fields=FieldCollection(fields),
        curves=curves,
        diagnostics=DiagnosticCollection(diagnostics),
    )


def from_static_live_state(state: dict[str, Any]) -> RunData:
    """Expose only the immutable input and latest completed static slice."""

    geometry = _geometry_from_grid_summary(state["grid_summary"])
    completed = int(state["completed_slices"])
    geometry = replace(geometry, z=np.asarray(geometry.z)[:completed])
    groups = tuple(state["launch_summary"].get("coherence_groups", ())) or None
    bias = np.asarray(state["theta_bias"])
    fields = FieldCollection([
        ("input_intensity", make_field(
            "input_intensity", "Input Plane Intensity",
            _intensity_from_A(state["A_initial"], coherence_groups=groups),
            ("x", "y"), "intensity", {"x": "um", "y": "um"},
            quantity="normalized_intensity", value_unit="1/µm²",
        )),
        ("final_intensity", make_field(
            "final_intensity", "Intensity at current z",
            _intensity_from_A(state["A_current"], coherence_groups=groups),
            ("x", "y"), "intensity", {"x": "um", "y": "um"},
            coordinates={"selected_z_um": completed * state["grid_summary"]["dz_um"]},
            quantity="normalized_intensity", value_unit="1/µm²",
        )),
        ("input_delta_theta", make_field(
            "input_delta_theta", "Input Plane Δθ",
            np.asarray(state["theta_input"]) - bias,
            ("x", "y"), "theta_delta", {"x": "um", "y": "um"},
            quantity="theta", value_unit="rad",
        )),
        ("output_delta_theta", make_field(
            "output_delta_theta", "Δθ at current z",
            np.asarray(state["theta_current"]) - bias,
            ("x", "y"), "theta_delta", {"x": "um", "y": "um"},
            quantity="theta", value_unit="rad",
        )),
    ])
    return RunData(workflow="static", geometry=geometry, fields=fields)


def _resolved_static_reference(static_reference, *, fallback=None):
    reference = fallback if static_reference is None else static_reference
    if reference is None:
        raise ValueError(
            "TD-from-static display requires its immutable static reference"
        )
    required = (
        "intensity_stack",
        "theta_stack",
        "theta_bias",
        "output_plane_intensity",
    )
    missing = [
        name
        for name in required
        if name not in reference or reference[name] is None
    ]
    if missing:
        raise ValueError(
            "TD-from-static display reference is missing: " + ", ".join(missing)
        )
    return reference


def _timedependent_width_curves(
    times,
    x_widths,
    y_widths,
) -> CurveCollection:
    """Build cumulative-time transverse RMS-width products."""

    cumulative_time = np.asarray(times, dtype=float)
    sigma_x = np.asarray(x_widths, dtype=float)
    sigma_y = np.asarray(y_widths, dtype=float)
    curves = CurveCollection()
    if not (
        cumulative_time.size
        and cumulative_time.size == sigma_x.size == sigma_y.size
    ):
        return curves
    curves.add(
        "beam_x_rms_width",
        CurveData(
            "beam_x_rms_width",
            "Beam x RMS width",
            cumulative_time,
            sigma_x,
            "Cumulative TD time",
            "x RMS width",
            {"Cumulative TD time": "", "x RMS width": "µm"},
        ),
    )
    curves.add(
        "beam_y_rms_width",
        CurveData(
            "beam_y_rms_width",
            "Beam y RMS width",
            cumulative_time,
            sigma_y,
            "Cumulative TD time",
            "y RMS width",
            {"Cumulative TD time": "", "y RMS width": "µm"},
        ),
    )
    return curves


def from_timedependent_result(
    result,
    *,
    td_from_static: bool = False,
    static_reference=None,
) -> RunData:
    geometry = _geometry_from_grid_summary(result.grid_summary)
    theta_stack = asnumpy(result.theta_final)
    theta_bias = asnumpy(result.theta_bias)
    delta_theta_stack = theta_stack - theta_bias[None, :, :]
    coherent, coherence_groups = _result_coherence(result)
    theta_initial = getattr(result, "theta_initial", None)
    A_initial = getattr(result, "A_initial", None)
    initial_intensity_stack = getattr(result, "initial_intensity_stack", None)
    final_intensity_stack = getattr(result, "final_intensity_stack", None)
    if theta_initial is None or A_initial is None:
        raise ValueError("time-dependent result does not contain its initial state")
    if initial_intensity_stack is None or final_intensity_stack is None:
        raise ValueError("time-dependent result does not contain initial and final intensity volumes")

    theta_initial_stack = asnumpy(theta_initial)
    initial_delta_theta_stack = theta_initial_stack - theta_bias[None, :, :]
    # The 2-D TD delta-theta products use the longitudinal pane's default
    # selected plane. The full volumes remain available for every z slice.
    selected_z_index = theta_stack.shape[0] // 2
    stopped = getattr(result, "status", "completed") == "cancelled"
    output_z = result.grid_summary.get("effective_length_um")
    final_intensity_label = "Intensity at Stop" if stopped else "Final Intensity"
    final_delta_theta_label = "Δθ at Stop" if stopped else "Final Δθ"

    if td_from_static:
        reference = _resolved_static_reference(
            static_reference,
            fallback={
                "intensity_stack": initial_intensity_stack,
                "theta_stack": theta_initial,
                "theta_bias": theta_bias,
                "output_plane_intensity": getattr(
                    result, "initial_output_plane_intensity", None
                ),
            },
        )
        static_intensity_stack = np.asarray(reference["intensity_stack"])
        static_theta_stack = np.asarray(reference["theta_stack"])
        static_bias = np.asarray(reference["theta_bias"])
        static_delta_theta_stack = static_theta_stack - static_bias[None, :, :]
        if static_intensity_stack.shape != theta_stack.shape:
            raise ValueError(
                "initial static intensity reference shape does not match TD grid"
            )
        if static_theta_stack.shape != theta_stack.shape:
            raise ValueError(
                "initial static theta reference shape does not match TD grid"
            )
        final_intensity_label = (
            "Output Plane Intensity at Stop"
            if stopped
            else "Final Output Plane Intensity"
        )
        final_delta_theta_label = (
            "Output Plane Δθ at Stop"
            if stopped
            else "Final Output Plane Δθ"
        )
        fields = [
            ("initial_static_output_intensity", make_field(
                "initial_static_output_intensity",
                "Initial Static Output Plane Intensity",
                np.asarray(reference["output_plane_intensity"]),
                ("x", "y"), "intensity", {"x": "um", "y": "um"},
                quantity="normalized_intensity", value_unit="1/µm²",
                coordinates={"selected_z_um": output_z},
            )),
            ("final_intensity", make_field(
                "final_intensity", final_intensity_label,
                _intensity_from_A(
                    result.A_final,
                    coherent=coherent,
                    coherence_groups=coherence_groups,
                ),
                ("x", "y"), "intensity", {"x": "um", "y": "um"},
                quantity="normalized_intensity", value_unit="1/µm²",
                coordinates={"selected_z_um": output_z},
            )),
            ("initial_static_output_delta_theta", make_field(
                "initial_static_output_delta_theta",
                "Initial Static Output Plane Δθ",
                static_delta_theta_stack[-1],
                ("x", "y"), "theta_delta", {"x": "um", "y": "um"},
                quantity="theta", value_unit="rad",
            )),
            ("final_delta_theta", make_field(
                "final_delta_theta", final_delta_theta_label,
                delta_theta_stack[-1],
                ("x", "y"), "theta_delta", {"x": "um", "y": "um"},
                quantity="theta", value_unit="rad",
            )),
            ("initial_static_intensity_stack", make_field(
                "initial_static_intensity_stack", "Initial Static Intensity",
                static_intensity_stack, ("z", "x", "y"), "intensity",
                {"z": "um", "x": "um", "y": "um"}, "longitudinal",
                quantity="normalized_intensity", value_unit="1/µm²",
            )),
            ("initial_static_delta_theta_stack", make_field(
                "initial_static_delta_theta_stack", "Initial Static Delta Theta",
                static_delta_theta_stack, ("z", "x", "y"), "theta_delta",
                {"z": "um", "x": "um", "y": "um"}, "longitudinal",
                quantity="theta", value_unit="rad",
            )),
            ("final_intensity_stack", make_field(
                "final_intensity_stack",
                "Intensity at Stop" if stopped else "Final Intensity",
                asnumpy(final_intensity_stack),
                ("z", "x", "y"), "intensity",
                {"z": "um", "x": "um", "y": "um"}, "longitudinal",
                quantity="normalized_intensity", value_unit="1/µm²",
            )),
            ("final_delta_theta_stack", make_field(
                "final_delta_theta_stack",
                "Delta Theta at Stop" if stopped else "Final Delta Theta",
                delta_theta_stack,
                ("z", "x", "y"), "theta_delta",
                {"z": "um", "x": "um", "y": "um"}, "longitudinal",
                quantity="theta", value_unit="rad",
            )),
        ]
    else:
        fields = [
        ("initial_intensity", make_field("initial_intensity", "Initial Intensity", _intensity_from_A(A_initial, coherent=coherent, coherence_groups=coherence_groups), ("x", "y"), "intensity", {"x": "um", "y": "um"}, quantity="normalized_intensity", value_unit="1/µm²")),
        ("final_intensity", make_field("final_intensity", final_intensity_label, _intensity_from_A(result.A_final, coherent=coherent, coherence_groups=coherence_groups), ("x", "y"), "intensity", {"x": "um", "y": "um"}, quantity="normalized_intensity", value_unit="1/µm²", coordinates={"selected_z_um": output_z})),
        ("initial_delta_theta", make_field("initial_delta_theta", "Initial Δθ", initial_delta_theta_stack[selected_z_index], ("x", "y"), "theta_delta", {"x": "um", "y": "um"}, quantity="theta", value_unit="rad", source_volume_key="initial_delta_theta_stack")),
        ("final_delta_theta", make_field("final_delta_theta", final_delta_theta_label, delta_theta_stack[selected_z_index], ("x", "y"), "theta_delta", {"x": "um", "y": "um"}, quantity="theta", value_unit="rad", source_volume_key="final_delta_theta_stack")),
        ("initial_intensity_stack", make_field("initial_intensity_stack", "Initial Intensity", asnumpy(initial_intensity_stack), ("z", "x", "y"), "intensity", {"z": "um", "x": "um", "y": "um"}, "longitudinal", quantity="normalized_intensity", value_unit="1/µm²")),
        ("final_intensity_stack", make_field("final_intensity_stack", "Intensity at Stop" if stopped else "Final Intensity", asnumpy(final_intensity_stack), ("z", "x", "y"), "intensity", {"z": "um", "x": "um", "y": "um"}, "longitudinal", quantity="normalized_intensity", value_unit="1/µm²")),
        ("initial_delta_theta_stack", make_field("initial_delta_theta_stack", "Initial Delta Theta", initial_delta_theta_stack, ("z", "x", "y"), "theta_delta", {"z": "um", "x": "um", "y": "um"}, "longitudinal", quantity="theta", value_unit="rad")),
        ("final_delta_theta_stack", make_field("final_delta_theta_stack", "Delta Theta at Stop" if stopped else "Final Delta Theta", delta_theta_stack, ("z", "x", "y"), "theta_delta", {"z": "um", "x": "um", "y": "um"}, "longitudinal", quantity="theta", value_unit="rad")),
        ]

    fields.extend(_far_field_products(result, result.A_final, geometry))

    width_curves = _timedependent_width_curves(
        getattr(result, "width_times", ()),
        getattr(result, "beam_x_rms_width_um", ()),
        getattr(result, "beam_y_rms_width_um", ()),
    )
    return RunData(
        workflow="timedependent",
        geometry=geometry,
        fields=FieldCollection(fields),
        curves=width_curves,
        diagnostics=DiagnosticCollection([
            ("summary", DiagnosticData(
                "summary",
                "Summary",
                {
                    **_result_power_diagnostics(result),
                    **_far_field_metadata(result),
                    "Nt": result.Nt,
                    "status": getattr(result, "status", "completed"),
                    "completed_steps": getattr(result, "completed_steps", result.Nt),
                    "requested_steps": getattr(result, "requested_steps", result.Nt),
                    "current_time": getattr(result, "current_time", None),
                    "current_time_semantics": "cumulative nondimensional TD simulation time",
                    "segment_start_time": getattr(result, "segment_start_time", 0.0),
                    "segment_elapsed_time": getattr(result, "segment_elapsed_time", None),
                    "cumulative_time": getattr(result, "cumulative_time", getattr(result, "current_time", None)),
                    "prior_completed_steps": getattr(result, "prior_completed_steps", 0),
                    "segment_completed_steps": getattr(result, "segment_completed_steps", result.Nt),
                    "cumulative_completed_steps": getattr(result, "cumulative_completed_steps", getattr(result, "completed_steps", result.Nt)),
                    "method": result.method,
                    "grid": result.grid_summary,
                    "has_initial_A": A_initial is not None,
                    "has_initial_theta": theta_initial is not None,
                    "transverse_delta_theta_z_index": selected_z_index,
                    "intensity_volume_sampling": "slice midpoint (average of entrance and exit plane intensities)",
                    "td_source_intensity_retained_on_result": getattr(result, "initial_source_intensity_stack", None) is not None,
                    "beam_width_history_sampling": (
                        "initial state plus every recorded completed TD step"
                    ),
                    "beam_width_recording_stride": getattr(
                        result, "width_recording_stride", 1
                    ),
                    "beam_width_time_axis": "cumulative nondimensional TD time",
                    "initial_condition_source": (
                        "static result"
                        if td_from_static
                        else getattr(result, "provenance", {}).get(
                            "initial_source_kind",
                            "default or explicit TD state",
                        )
                    ),
                    "provenance": getattr(result, "provenance", {}),
                },
            ))
        ]),
    )


def from_timedependent_live_state(
    state: dict[str, Any],
    *,
    td_from_static: bool = False,
    static_reference=None,
) -> RunData:
    """Expose the latest completed TD-step state without result construction."""

    geometry = _geometry_from_grid_summary(state["grid_summary"])
    groups = tuple(state["launch_summary"].get("coherence_groups", ())) or None
    bias = np.asarray(state["theta_bias"])
    theta_initial = np.asarray(state["theta_initial"])
    theta_current = np.asarray(state["theta_current"])
    width_curves = _timedependent_width_curves(
        state.get("width_times", ()),
        state.get("beam_x_rms_width_um", ()),
        state.get("beam_y_rms_width_um", ()),
    )
    iz = theta_current.shape[0] // 2
    if td_from_static:
        reference = _resolved_static_reference(
            static_reference,
            fallback={
                "intensity_stack": state["initial_intensity_stack"],
                "theta_stack": state["theta_initial"],
                "theta_bias": state["theta_bias"],
                "output_plane_intensity": state[
                    "initial_output_plane_intensity"
                ],
            },
        )
        static_theta = np.asarray(reference["theta_stack"])
        static_bias = np.asarray(reference["theta_bias"])
        fields = FieldCollection([
            ("initial_static_output_intensity", make_field(
                "initial_static_output_intensity",
                "Initial Static Output Plane Intensity",
                np.asarray(reference["output_plane_intensity"]),
                ("x", "y"), "intensity", {"x": "um", "y": "um"},
                quantity="normalized_intensity", value_unit="1/µm²",
                coordinates={"selected_z_um": state["grid_summary"].get("effective_length_um")},
            )),
            ("final_intensity", make_field(
                "final_intensity", "Current Output Plane Intensity",
                np.asarray(state["output_plane_intensity"]),
                ("x", "y"), "intensity", {"x": "um", "y": "um"},
                quantity="normalized_intensity", value_unit="1/µm²",
                coordinates={"selected_z_um": state["grid_summary"].get("effective_length_um")},
            )),
            ("initial_static_output_delta_theta", make_field(
                "initial_static_output_delta_theta",
                "Initial Static Output Plane Δθ",
                static_theta[-1] - static_bias,
                ("x", "y"), "theta_delta", {"x": "um", "y": "um"},
                quantity="theta", value_unit="rad",
            )),
            ("final_delta_theta", make_field(
                "final_delta_theta", "Current Output Plane Δθ",
                theta_current[-1] - bias,
                ("x", "y"), "theta_delta", {"x": "um", "y": "um"},
                quantity="theta", value_unit="rad",
            )),
            ("initial_static_intensity_stack", make_field(
                "initial_static_intensity_stack", "Initial Static Intensity",
                np.asarray(reference["intensity_stack"]),
                ("z", "x", "y"), "intensity",
                {"z": "um", "x": "um", "y": "um"}, "longitudinal",
                quantity="normalized_intensity", value_unit="1/µm²",
            )),
            ("initial_static_delta_theta_stack", make_field(
                "initial_static_delta_theta_stack", "Initial Static Delta Theta",
                static_theta - static_bias[None, :, :],
                ("z", "x", "y"), "theta_delta",
                {"z": "um", "x": "um", "y": "um"}, "longitudinal",
                quantity="theta", value_unit="rad",
            )),
            ("final_intensity_stack", make_field(
                "final_intensity_stack", "Intensity at current t",
                np.asarray(state["current_intensity_stack"]),
                ("z", "x", "y"), "intensity",
                {"z": "um", "x": "um", "y": "um"}, "longitudinal",
                quantity="normalized_intensity", value_unit="1/µm²",
            )),
            ("final_delta_theta_stack", make_field(
                "final_delta_theta_stack", "Delta Theta at current t",
                theta_current - bias[None, :, :],
                ("z", "x", "y"), "theta_delta",
                {"z": "um", "x": "um", "y": "um"}, "longitudinal",
                quantity="theta", value_unit="rad",
            )),
        ])
        return RunData(
            workflow="timedependent",
            geometry=geometry,
            fields=fields,
            curves=width_curves,
        )

    fields = FieldCollection([
        ("initial_intensity", make_field(
            "initial_intensity", "Initial Intensity",
            _intensity_from_A(state["A_initial"], coherence_groups=groups),
            ("x", "y"), "intensity", {"x": "um", "y": "um"},
            quantity="normalized_intensity", value_unit="1/µm²",
        )),
        ("final_intensity", make_field(
            "final_intensity", "Intensity at current t",
            _intensity_from_A(state["A_current"], coherence_groups=groups),
            ("x", "y"), "intensity", {"x": "um", "y": "um"},
            coordinates={"selected_z_um": state["grid_summary"].get("effective_length_um")},
            quantity="normalized_intensity", value_unit="1/µm²",
        )),
        ("initial_delta_theta", make_field(
            "initial_delta_theta", "Initial Δθ",
            theta_initial[iz] - bias,
            ("x", "y"), "theta_delta", {"x": "um", "y": "um"},
            quantity="theta", value_unit="rad",
        )),
        ("final_delta_theta", make_field(
            "final_delta_theta", "Δθ at current t",
            theta_current[iz] - bias,
            ("x", "y"), "theta_delta", {"x": "um", "y": "um"},
            quantity="theta", value_unit="rad",
        )),
        ("initial_intensity_stack", make_field(
            "initial_intensity_stack", "Initial Intensity",
            np.asarray(state["initial_intensity_stack"]),
            ("z", "x", "y"), "intensity",
            {"z": "um", "x": "um", "y": "um"}, "longitudinal",
            quantity="normalized_intensity", value_unit="1/µm²",
        )),
        ("initial_delta_theta_stack", make_field(
            "initial_delta_theta_stack", "Initial Delta Theta",
            theta_initial - bias[None, :, :],
            ("z", "x", "y"), "theta_delta",
            {"z": "um", "x": "um", "y": "um"}, "longitudinal",
            quantity="theta", value_unit="rad",
        )),
        ("final_intensity_stack", make_field(
            "final_intensity_stack", "Intensity at current t",
            np.asarray(state["current_intensity_stack"]),
            ("z", "x", "y"), "intensity",
            {"z": "um", "x": "um", "y": "um"}, "longitudinal",
            quantity="normalized_intensity", value_unit="1/µm²",
        )),
        ("final_delta_theta_stack", make_field(
            "final_delta_theta_stack", "Delta Theta at current t",
            theta_current - bias[None, :, :],
            ("z", "x", "y"), "theta_delta",
            {"z": "um", "x": "um", "y": "um"}, "longitudinal",
            quantity="theta", value_unit="rad",
        )),
    ])
    return RunData(
        workflow="timedependent",
        geometry=geometry,
        fields=fields,
        curves=width_curves,
    )


def _soliton_profile_products(result):
    grid_summary = result.metrics.get("grid")
    if grid_summary is None:
        request = _result_base_request(result)
        grid = getattr(request, "grid", None)
        if grid is not None:
            grid_summary = {
                "Nx": int(grid.Nx),
                "Ny": int(grid.Ny),
                "Nz": integral_slices(grid.z_length_um, grid.dz_um),
                "dx_um": float(grid.x_aperture_um) / int(grid.Nx),
                "dy_um": float(grid.y_aperture_um) / int(grid.Ny),
                "dz_um": float(grid.dz_um),
                "z_length_um": float(grid.z_length_um),
            }
        else:
            A = asnumpy(result.A)
            nx, ny = A.shape[-2], A.shape[-1]
            grid_summary = {
                "Nx": nx,
                "Ny": ny,
                "Nz": 1,
                "dx_um": 1.0,
                "dy_um": 1.0,
                "dz_um": 1.0,
            }
    geometry = _geometry_from_grid_summary(grid_summary)
    theta_2d = asnumpy(result.theta)
    intensity = asnumpy(result.intensity)
    intensity_label = (
        "Soliton result at Stop"
        if getattr(result, "status", "completed") == "stopped"
        else "Completed soliton result"
    )
    fields = [
        ("final_intensity", make_field("final_intensity", intensity_label, intensity, ("x", "y"), "intensity", {"x": "um", "y": "um"}, quantity="normalized_intensity", value_unit="1/um²")),
        ("theta", make_field("theta", "Output Plane Theta", theta_2d, ("x", "y"), "theta", {"x": "um", "y": "um"}, quantity="theta", value_unit="rad")),
    ]
    return geometry, fields


def from_soliton_result(result) -> RunData:
    geometry, fields = _soliton_profile_products(result)
    soliton_n_ref = result.metrics.get("n_ref")
    fields.extend(
        _far_field_products(
            result,
            result.A,
            geometry,
            refractive_index=soliton_n_ref,
        )
    )

    curves = CurveCollection()
    history = getattr(result, "history", None) or getattr(result, "samples", None) or []
    if history:
        outer = np.asarray([r["outer"] for r in history])
        curves.add("residual_rms", CurveData(
            "residual_rms",
            "Residual RMS",
            outer,
            np.asarray([r.get("residual_rms", np.nan) for r in history]),
            "outer",
            "residual_rms",
        ))
        curves.add("beta_history", CurveData(
            "beta_history",
            "Beta history",
            outer,
            np.asarray([r.get("beta", np.nan) for r in history]),
            "outer",
            "beta",
        ))

    from lcprop.lc.soliton_presentation import qualification
    qualification_summary, _gates = qualification(result)
    summary = dict(result.metrics)
    summary.update(qualification_summary)
    summary["mode"] = getattr(result, "mode", "00")
    summary.update(
        _far_field_metadata(result, refractive_index=soliton_n_ref)
    )

    return RunData(
        workflow="soliton",
        geometry=geometry,
        fields=FieldCollection(fields),
        curves=curves,
        diagnostics=DiagnosticCollection([
            ("summary", DiagnosticData("summary", "Summary", summary)),
            ("convergence_gates", _qualification_diagnostics([(0, result)])),
        ]),
    )




def _qualification_diagnostics(results):
    from lcprop.lc.soliton_presentation import qualification, CONTINUATION_NOTE
    rows = []
    for member_id, result in results:
        _summary, gates = qualification(result)
        rows.extend({"member": member_id, **gate} for gate in gates)
    return DiagnosticData("convergence_gates", "Convergence gates", {
        "rows": rows, "interpretation": CONTINUATION_NOTE,
    })


def from_soliton_existence_result(result) -> RunData:
    from lcprop.lc.soliton_presentation import enrich_sample
    rows = list(getattr(result, "samples", []) or [])
    if type(result).__name__ == "SolitonExistenceResult":
        rows = [enrich_sample(row, member)[0] for row, member in
                zip(rows, result.results)] if len(rows) == len(result.results) else rows
    curves = CurveCollection()

    if rows:
        P = np.asarray([
            r.get("requested_power_mW", r.get("value", np.nan))
            for r in rows
        ], dtype=float)
        for key, label in [
            ("beta", "Beta"),
            ("theta_max", "Theta max"),
            ("Imax", "Imax"),
            ("residual_rms", "Residual RMS"),
            ("residual_max", "Residual max"),
            ("field_rel", "Field relative change"),
            ("overlap_abs", "Mode overlap"),
            ("dtheta_rms", "Theta update RMS"),
            ("elapsed_s", "Elapsed time"),
            ("converged", "Solver converged within configured limits"),
        ]:
            y = np.asarray([r.get(key, np.nan) for r in rows], dtype=float)
            curves.add(key, CurveData(
                key,
                label,
                P,
                y,
                "P",
                label,
                {"P": "mW"},
            ))
        widths = np.column_stack((
            np.asarray([r.get("sx_um", np.nan) for r in rows], dtype=float),
            np.asarray([r.get("sy_um", np.nan) for r in rows], dtype=float),
        ))
        curves.add("transverse_rms_widths", CurveData(
            "transverse_rms_widths",
            "Transverse RMS widths",
            P,
            widths,
            "P",
            "RMS width",
            {"P": "mW", "RMS width": "µm"},
            series_labels=("x", "y"),
        ))

    summary = dict(getattr(result, "metrics", {}) or {})
    summary.setdefault("n_rows", len(rows))
    summary.setdefault("kind", getattr(result, "kind", type(result).__name__))
    summary.setdefault("mode", getattr(result, "mode", summary.get("mode", "00")))

    fields = FieldCollection()
    geometry = Geometry()
    member_results = ()
    if type(result).__name__ == "SolitonExistenceResult":
        member_results = getattr(result, "results", ()) or ()
    for index, member_result in enumerate(member_results):
        member_geometry, member_fields = _soliton_profile_products(member_result)
        profile_fields = dict(member_fields)
        if geometry.x is None:
            geometry = member_geometry
        power = member_result.metrics.get(
            "requested_power_mW",
            rows[index].get("requested_power_mW", np.nan)
            if index < len(rows)
            else np.nan,
        )
        power_text = np.format_float_positional(
            float(power),
            precision=12,
            trim="-",
        )
        for source_key, suffix, label in (
            ("final_intensity", "intensity", f"Soliton at {power_text} mW"),
            ("theta", "theta", f"Soliton θ at {power_text} mW"),
        ):
            source = profile_fields.get(source_key)
            if source is None:
                continue
            key = f"existence_{index}_{suffix}"
            fields.add(key, replace(source, key=key, display_name=label))

    return RunData(
        workflow="soliton_existence",
        geometry=geometry,
        fields=fields,
        curves=curves,
        diagnostics=DiagnosticCollection([
            ("summary", DiagnosticData("summary", "Summary", summary)),
            ("table", DiagnosticData("table", "Samples", {"rows": rows})),
            ("convergence_gates", _qualification_diagnostics(enumerate(member_results))),
        ]),
    )


# Conversion for generic parameter sweep result, reusing soliton existence result logic.
def from_parameter_sweep_result(result) -> RunData:
    """Convert a generic parameter sweep result into GUI products."""
    rows = [dict(row) for row in (getattr(result, "samples", ()) or ())]
    metrics_by_index = {
        int(member.requested_index): member.result.metrics
        for member in (getattr(result, "members", ()) or ())
        if member.status == "completed" and member.result is not None
    }
    for position, row in enumerate(rows):
        metrics = metrics_by_index.get(int(row.get("i", position)))
        if metrics is None:
            results = getattr(result, "results", ()) or ()
            if position < len(results):
                metrics = getattr(results[position], "metrics", {})
        if metrics is None:
            continue
        for key in ("sx_um", "sy_um"):
            if row.get(key) is None:
                row[key] = metrics.get(key)

    from lcprop.lc.soliton_presentation import enrich_sample
    member_results_by_index = {
        int(member.requested_index): member.result
        for member in getattr(result, "members", ()) if member.result is not None
    }
    for position, row in enumerate(rows):
        member_result = member_results_by_index.get(int(row.get("i", position)))
        if member_result is None and not getattr(result, "members", ()):
            retained = getattr(result, "results", ())
            member_result = retained[position] if position < len(retained) else None
        if member_result is not None and hasattr(member_result, "converged"):
            rows[position] = enrich_sample(row, member_result)[0]
            member_results_by_index[int(row.get("i", position))] = member_result
    curve_result = replace(result, samples=rows)
    run_data = from_soliton_existence_result(curve_result)
    fields = FieldCollection()
    geometry = run_data.geometry
    member_rows = []
    for member in getattr(result, "members", ()):
        member_rows.append({
            "requested_index": member.requested_index,
            "requested_power_mW": member.requested_power_mW,
            "status": member.status,
            "converged": member.converged,
            "beta": member.beta,
            "residual_rms": member.residual_rms,
            "residual_max": member.residual_max,
            "error_text": member.error_text,
            "completion_order": member.completion_order,
        })
        if member.result is not None:
            member_rows[-1], _gates = enrich_sample(member_rows[-1], member.result)
            for key in ("field_rel", "overlap_abs", "dtheta_rms"):
                member_rows[-1][key] = member.result.metrics.get(key)
        else:
            member_rows[-1]["solver_status"] = {
                "failed": "Execution failure", "cancelled": "Stopped / cancelled",
                "not_started": "Not started",
            }.get(member.status, member.status)
            member_rows[-1]["termination_reason"] = member.error_text or member.status
        if member.status != "completed" or member.result is None:
            continue
        member_geometry, member_fields = _soliton_profile_products(member.result)
        if geometry.x is None:
            geometry = member_geometry
        profile_fields = dict(member_fields)
        intensity = profile_fields.get("final_intensity")
        if intensity is None:
            continue
        power_text = np.format_float_positional(
            float(member.requested_power_mW),
            precision=12,
            trim="-",
        )
        key = f"sweep_{member.requested_index}_intensity"
        fields.add(
            key,
            replace(
                intensity,
                key=key,
                display_name=f"Soliton at {power_text} mW",
            ),
        )
        theta = profile_fields.get("theta")
        if theta is not None:
            theta_key = f"sweep_{member.requested_index}_theta"
            fields.add(
                theta_key,
                replace(
                    theta,
                    key=theta_key,
                    display_name=f"Soliton θ at {power_text} mW",
                ),
            )

    diagnostics = run_data.diagnostics
    diagnostics.add("convergence_gates", _qualification_diagnostics(member_results_by_index.items()))
    diagnostics.add(
        "members",
        DiagnosticData(
            "members",
            "Sweep members",
            {"rows": member_rows},
        ),
    )

    return RunData(
        workflow="parameter_sweep",
        geometry=geometry,
        fields=fields,
        curves=run_data.curves,
        diagnostics=diagnostics,
    )

def to_run_data(result, **kwargs) -> RunData:
    name = type(result).__name__
    if name == "StaticRunResult":
        return from_static_result(result)
    if name == "TimeDependentRunResult":
        return from_timedependent_result(result, **kwargs)
    if kwargs:
        raise TypeError(
            f"display options are not supported for result type: {name}"
        )
    if name == "SolitonResult":
        return from_soliton_result(result)
    if name == "SolitonExistenceResult":
        return from_soliton_existence_result(result)
    if name == "ParameterSweepResult":
        return from_parameter_sweep_result(result)
    raise TypeError(f"Unsupported result type: {name}")


__all__ = [
    "from_static_result",
    "from_static_live_state",
    "from_timedependent_result",
    "from_timedependent_live_state",
    "from_soliton_result",
    "from_soliton_existence_result",
    "from_parameter_sweep_result",
    "to_run_data",
    "StaticTorqueBalanceData",
    "build_static_torque_balance_data",
    "plot_static_torque_balance",
    "residual_theta_static",
    "theta_metrics",
    "theta_update_metrics",
]
