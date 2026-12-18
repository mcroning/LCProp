from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
import math

import numpy as np
import pytest

from lcprop.core.backend import BackendSpec
from lcprop.core.beams import BeamChannel, BeamStack
from lcprop.core.context import GridSpec
from lcprop.optics.boundaries import TransverseBoundarySpec
from lcprop.lc import LC_MATERIAL_ID
from lcprop.lc.requests import (
    OutputOptions,
    RuntimeOptions,
    StaticRunRequest,
    StaticSolverOptions,
    StaticWorkflowOptions,
    TimeDependentRunRequest,
    TimeDependentSolverOptions,
)
from lcprop.lc.transport_codec import (
    LC_STATIC_TRANSPORT_CODEC,
    decode_lc_static_transport_request,
    encode_lc_static_transport_request,
)
from lcprop.lc.persistence.static import (
    STATIC_CHECKPOINT_SCHEMA_VERSION,
    StaticCheckpoint,
    load_static_checkpoint,
    save_static_checkpoint,
    static_request_fingerprint,
)
from lcprop.lc.persistence.timedependent import (
    TD_CHECKPOINT_SCHEMA_VERSION,
    TimeDependentCheckpoint,
    load_timedependent_checkpoint,
    save_timedependent_checkpoint,
)
from lcprop.lc.specs import BiasSpec, LCMaterial
from lcprop.persistence import (
    EXPERIMENT_FORMAT,
    EXPERIMENT_SCHEMA_VERSION,
    ExperimentFormatError,
    ExperimentMaterialError,
    ExperimentPayloadError,
    ExperimentPresentationError,
    ExperimentRuntimeStateError,
    ExperimentSchemaError,
    ExperimentWorkflowError,
    load_experiment,
    save_experiment,
)
from lcprop.persistence.experiments import (
    ExperimentCodecRegistry,
    ExperimentRequestCodec,
    decode_beam_stack,
    encode_beam_stack,
    read_experiment_file,
    write_experiment_file,
)
from lcprop.pr.specs import (
    PRMaterialSpec,
    PRRunRequest,
    PRSolverOptions,
    PR_MATERIAL_ID,
    PR_SEMI_IMPLICIT_INTEGRATOR,
    PR_TIMEDEPENDENT_WORKFLOW,
)
from lcprop.pr.static import PRStaticSolverOptions
from lcprop.pr.static_workflow import (
    PRStaticRunRequest,
    PRStaticWorkflowOptions,
    PR_STATIC_WORKFLOW,
)
from lcprop.pr.static_transport_codec import (
    PR_STATIC_TRANSPORT_CODEC,
    decode_pr_static_transport_request,
    encode_pr_static_transport_request,
)
from lcprop.pr.timedependent_transport_codec import (
    PR_TIMEDEPENDENT_TRANSPORT_CODEC,
    decode_pr_timedependent_transport_request,
    encode_pr_timedependent_transport_request,
)
from lcprop.pr.scattering import (
    PR_CANONICAL_SCATTERING_V2,
    PRCanonicalScatteringSpec,
)
from lcprop.pr.transverse.static import (
    PRTransverseDiscreteStaticCorrectorOptions,
    PRTransverseStaticMaterialSolverOptions,
)
from lcprop.pr.transverse.static_workflow import (
    PRTransverseStaticRunRequest,
    PRTransverseStaticWorkflowOptions,
    PR_TRANSVERSE_STATIC_WORKFLOW,
)
from lcprop.pr.transverse.specs import (
    PRTransverseRunRequest,
    PRTransverseSolverOptions,
    PR_TRANSVERSE_TIMEDEPENDENT_WORKFLOW,
)
from lcprop.pr.transverse.timedependent_transport_codec import (
    PR_TRANSVERSE_TIMEDEPENDENT_TRANSPORT_CODEC,
    decode_pr_transverse_timedependent_transport_request,
    encode_pr_transverse_timedependent_transport_request,
)
from lcprop.pr.transverse.transport_codec import (
    PR_TRANSVERSE_STATIC_TRANSPORT_CODEC,
    decode_pr_transverse_static_transport_request,
    encode_pr_transverse_static_transport_request,
)
from lcprop.transport.codecs import PortablePayload, TransportCodecRegistry
from lcprop.transport.defaults import default_transport_registry
from lcprop.transport.envelopes import TransportCodecError
from lcprop.transport.io import read_request_package, write_request_package


def _angle_q() -> tuple[float, float]:
    tx = math.tan(0.031)
    ty = math.tan(-0.017)
    norm = math.sqrt(1.0 + tx * tx + ty * ty)
    k_launch = 2.0 * math.pi / 0.633
    return k_launch * tx / norm, k_launch * ty / norm


def _launchplane_stack():
    model = pytest.importorskip("launchplane.model")
    return model.BeamStackDefinition(
        beams=(
            model.BeamDefinition(
                name='angle-originated',
                wavelength_um=0.633,
                power_mW=1.25,
                x_um=-3.0,
                y_um=4.0,
                phase_rad=0.2,
                coherence_group='laser-a',
                w1_um=7.0,
                w2_um=8.0,
                theta_ext_rad=math.atan(math.hypot(math.tan(0.031), math.tan(-0.017))),
                phi_rad=math.atan2(math.tan(-0.017), math.tan(0.031)) % (2 * math.pi),
                n_ext=1.0,
            ),
            model.BeamDefinition(
                name='legacy-phase-slope',
                wavelength_um=0.532,
                power_mW=0.75,
                x_um=6.0,
                y_um=-2.0,
                phase_rad=-0.3,
                coherence_group='laser-b',
                w1_um=9.0,
                w2_um=10.0,
                theta_ext_rad=math.asin(math.hypot(0.712345678901234, -0.412345678901234) * 0.532 / (2 * math.pi)),
                phi_rad=math.atan2(-0.412345678901234, 0.712345678901234) % (2 * math.pi),
            ),
            model.BeamDefinition(
                name='disabled-editor-beam',
                coherence_group='unused',
                enabled=False,
                theta_ext_rad=math.asin(math.hypot(1.1, 0.0) * 0.633 / (2 * math.pi)),
                phi_rad=math.atan2(0.0, 1.1) % (2 * math.pi),
            ),
        )
    )


def _beams():
    qx, qy = _angle_q()
    return BeamStack(
        channels=(
            BeamChannel(
                name='angle-originated',
                wavelength_um=0.633,
                power_mW=1.25,
                x0_um=-3.0,
                y0_um=4.0,
                phase_rad=0.2,
                coherence_group='laser-a',
                w1_um=7.0,
                w2_um=8.0,
                theta_ext_rad=math.atan(math.hypot(math.tan(0.031), math.tan(-0.017))),
                phi_rad=math.atan2(math.tan(-0.017), math.tan(0.031)) % (2 * math.pi),
            ),
            BeamChannel(
                name='legacy-phase-slope',
                wavelength_um=0.532,
                power_mW=0.75,
                x0_um=6.0,
                y0_um=-2.0,
                phase_rad=-0.3,
                coherence_group='laser-b',
                w1_um=9.0,
                w2_um=10.0,
                theta_ext_rad=math.asin(math.hypot(0.712345678901234, -0.412345678901234) * 0.532 / (2 * math.pi)),
                phi_rad=math.atan2(-0.412345678901234, 0.712345678901234) % (2 * math.pi),
            ),
        )
    )


def _lc_beams():
    """Return the equal-wavelength stack supported by LC propagation."""

    beams = _beams()
    reference = beams.channels[0].wavelength_um
    return replace(
        beams,
        channels=tuple(
            replace(channel, wavelength_um=reference)
            for channel in beams.channels
        ),
    )


def test_obsolete_canonical_beam_payload_requires_recreation():
    payload = encode_beam_stack(_beams())
    for channel in payload["channels"]:
        channel.pop("n_ext")
    with pytest.raises(ValueError, match="physical launch"):
        decode_beam_stack(payload)


def _presentation() -> dict:
    serialization = pytest.importorskip("launchplane.serialization")
    return {
        "beam_editor": {
            "provider": "launchplane",
            "schema_version": 1,
            "beam_stack": serialization.beam_stack_to_dict(
                _launchplane_stack()
            ),
        }
    }


def _grid() -> GridSpec:
    return GridSpec(
        Nx=32,
        Ny=24,
        dz_um=3.25,
        x_aperture_um=80.0,
        y_aperture_um=90.0,
        z_length_um=130.0,
    )


def _lc_static_request() -> StaticRunRequest:
    return StaticRunRequest(
        grid=_grid(),
        material=LCMaterial(
            name="roundtrip-lc",
            ne=1.71,
            no=1.49,
            K=8.2e-12,
            delta_epsilon=12.5,
        ),
        bias=BiasSpec(
            V_bias=1.2,
            theta_bc=0.1,
            theta_min=0.0,
            theta_max=1.4,
            theta_center=0.7,
            b_override=2.3,
        ),
        beams=_lc_beams(),
        solver=StaticSolverOptions(
            workflow=StaticWorkflowOptions(
                strategy="local_self_consistent",
                theta_solver="picard_cn",
                optics_solver="splitstep",
                coupling="self_consistent",
            ),
            max_iterations=17,
            tolerance_rms=2e-6,
            tolerance_max=3e-5,
            static_residual_rms_tol=4e-4,
            static_residual_max_tol=5e-3,
            static_delta_theta_rms_tol=6e-6,
            static_delta_theta_max_tol=7e-5,
            static_max_relax_iterations=19,
            static_max_coupled_passes=11,
            record_iteration_history=False,
        ),
        output=OutputOptions(run_dir=None, save_slices=False, save_full=True),
        runtime=RuntimeOptions(
            precision="float32",
            optical_substeps_enabled=False,
            optical_dn_max_est=0.031,
            optical_max_phase_per_substep_rad=0.21,
            optical_max_substeps=23,
        ),
    )


def _lc_timedependent_request() -> TimeDependentRunRequest:
    return TimeDependentRunRequest(
        grid=_grid(),
        material=_lc_static_request().material,
        bias=_lc_static_request().bias,
        beams=_lc_beams(),
        solver=TimeDependentSolverOptions(
            workflow=StaticWorkflowOptions(
                strategy="local_self_consistent",
                theta_solver="picard_cn",
                optics_solver="splitstep",
                coupling="self_consistent",
            ),
            Nt=29,
            dt=0.000321,
            gamma_z=0.17,
            max_picard_iter=7,
            tolerance_update=8e-7,
        ),
        output=OutputOptions(run_dir=None, save_slices=True, save_full=True),
        runtime=RuntimeOptions(
            precision="float64",
            optical_substeps_enabled=True,
            optical_dn_max_est=0.025,
            optical_max_phase_per_substep_rad=0.19,
            optical_max_substeps=31,
        ),
    )


def _pr_material() -> PRMaterialSpec:
    return PRMaterialSpec(
        dark_intensity=0.02,
        uniform_background_intensity=0.3,
        applied_field=1.7,
        gain_length_product=-4.2,
        refractive_index=2.41,
        relative_permittivity=2400.0,
        mobile_charge_density_m3=7.1e22,
        temperature_K=295.0,
        characteristic_wavenumber_per_um_override=0.123,
    )


def _pr_static_request() -> PRStaticRunRequest:
    return PRStaticRunRequest(
        grid=_grid(),
        beams=_beams(),
        material=_pr_material(),
        solver=PRStaticWorkflowOptions(
            material_solver=PRStaticSolverOptions(
                max_iterations=27,
                residual_rms_tolerance=2e-8,
                residual_max_tolerance=3e-7,
                max_backtracks=13,
                minimum_step_scale=2.0**-15,
                armijo_fraction=2e-4,
            ),
            max_coupled_passes=12,
            residual_rms_tolerance=4e-7,
            residual_max_tolerance=5e-6,
            max_backtracks=11,
            minimum_step_scale=2.0**-14,
            armijo_fraction=3e-4,
            optical_substeps=5,
            replay_rtol=6e-6,
            replay_atol=7e-7,
            record_iteration_history=False,
        ),
        backend=BackendSpec(backend="numpy", precision="float32", verbose=False),
    )


def _pr_timedependent_request() -> PRRunRequest:
    return PRRunRequest(
        grid=_grid(),
        beams=_beams(),
        material=_pr_material(),
        solver=PRSolverOptions(
            Nt=37,
            dt_normalized=0.0125,
            optical_substeps=7,
            integrator=PR_SEMI_IMPLICIT_INTEGRATOR,
        ),
        backend=BackendSpec(backend="auto", precision="float64", verbose=True),
        scattering=PRCanonicalScatteringSpec(
            epsilon=0.015,
            transverse_correlation_um=0.8,
            realization_seed=98765,
            canonical_dz_um=3.25,
            algorithm_version=PR_CANONICAL_SCATTERING_V2,
        ),
    )


def _pr_transverse_static_request() -> PRTransverseStaticRunRequest:
    coherent_beams = BeamStack(
        channels=tuple(
            replace(channel, coherence_group="pr-laser")
            for channel in _beams().channels
        ),
        coherence="coherent",
    )
    return PRTransverseStaticRunRequest(
        grid=_grid(),
        beams=coherent_beams,
        material=replace(_pr_material(), applied_field=0.0),
        solver=PRTransverseStaticWorkflowOptions(
            material_solver=PRTransverseStaticMaterialSolverOptions(
                max_newton_iterations=19,
                max_pcg_iterations=73,
                pcg_relative_tolerance=2.0e-8,
                pcg_absolute_tolerance=3.0e-12,
                pcg_near_gate_relative_tolerance=4.0e-7,
                pcg_near_gate_absolute_tolerance=5.0e-9,
                equilibrium_rms_tolerance=6.0e-9,
                equilibrium_max_tolerance=7.0e-8,
                td_rhs_rms_tolerance=8.0e-8,
                td_rhs_max_tolerance=9.0e-7,
                max_backtracks=14,
                minimum_step_scale=2.0**-18,
                armijo_fraction=3.0e-4,
            ),
            discrete_corrector=PRTransverseDiscreteStaticCorrectorOptions(
                max_newton_iterations=7,
                max_gmres_iterations=91,
                gmres_restart=17,
                gmres_relative_tolerance_float64=2.0e-9,
                gmres_relative_tolerance_float32=3.0e-4,
                max_backtracks=13,
                minimum_step_scale=2.0**-17,
                armijo_fraction=4.0e-4,
            ),
            max_coupled_iterations=23,
            equilibrium_rms_tolerance=2.0e-8,
            equilibrium_max_tolerance=3.0e-7,
            td_rhs_rms_tolerance=4.0e-8,
            td_rhs_max_tolerance=5.0e-7,
            max_backtracks=10,
            minimum_step_scale=2.0**-13,
            armijo_fraction=5.0e-4,
            optical_substeps=6,
            replay_rtol=7.0e-6,
            replay_atol=8.0e-7,
            record_iteration_history=False,
        ),
        backend=BackendSpec(backend="cupy", precision="float32", verbose=True),
        scattering=PRCanonicalScatteringSpec(
            epsilon=0.02,
            transverse_correlation_um=0.4,
            realization_seed=123456,
            canonical_dz_um=3.25,
            algorithm_version=PR_CANONICAL_SCATTERING_V2,
        ),
    )


def _pr_transverse_timedependent_request() -> PRTransverseRunRequest:
    static = _pr_transverse_static_request()
    return PRTransverseRunRequest(
        grid=static.grid,
        beams=static.beams,
        material=static.material,
        transport=static.transport,
        dielectric=static.dielectric,
        boundary=static.boundary,
        projection=static.projection,
        solver=PRTransverseSolverOptions(
            Nt=31,
            dt_normalized=0.004,
            optical_substeps=6,
        ),
        backend=BackendSpec(
            backend="cupy",
            precision="float32",
            verbose=False,
        ),
        scattering=static.scattering,
        launch_elements=static.launch_elements,
    )


@pytest.mark.parametrize(
    ("material_id", "workflow_id", "request_factory"),
    (
        (LC_MATERIAL_ID, "static", _lc_static_request),
        (LC_MATERIAL_ID, "timedependent", _lc_timedependent_request),
        (PR_MATERIAL_ID, PR_STATIC_WORKFLOW, _pr_static_request),
        (PR_MATERIAL_ID, PR_TIMEDEPENDENT_WORKFLOW, _pr_timedependent_request),
        (
            PR_MATERIAL_ID,
            PR_TRANSVERSE_STATIC_WORKFLOW,
            _pr_transverse_static_request,
        ),
        (
            PR_MATERIAL_ID,
            PR_TRANSVERSE_TIMEDEPENDENT_WORKFLOW,
            _pr_transverse_timedependent_request,
        ),
    ),
)
def test_initial_request_codecs_round_trip_exactly(
    tmp_path,
    material_id,
    workflow_id,
    request_factory,
):
    request = replace(
        request_factory(),
        optical_boundary=TransverseBoundarySpec(
            mode="sponge",
            width_fraction=0.2,
            attenuation_per_um=0.075,
            profile_order=3,
        ),
    )
    path = tmp_path / f"{workflow_id}.lcprop.json"

    assert save_experiment(
        request,
        path,
        material_id=material_id,
        workflow_id=workflow_id,
    ) == path
    loaded = load_experiment(path, expected_material_id=material_id)

    assert loaded.request == request
    assert loaded.material_id == material_id
    assert loaded.workflow_id == workflow_id
    assert loaded.presentation_payload == {}
    document = json.loads(path.read_text(encoding="utf-8"))
    assert document["format"] == EXPERIMENT_FORMAT
    assert document["schema_version"] == EXPERIMENT_SCHEMA_VERSION
    assert document["request_payload"]["beams"]["channels"][0][
        "theta_ext_rad"
    ] == request.beams.channels[0].theta_ext_rad
    assert document["request_payload"]["beams"]["channels"][1][
        "theta_ext_rad"
    ] == request.beams.channels[1].theta_ext_rad
    assert path.read_text(encoding="utf-8").endswith("\n")
    assert not (tmp_path / f"{workflow_id}.lcprop.json.tmp").exists()


@pytest.mark.parametrize(
    ("material_id", "workflow_id", "request_factory"),
    (
        (LC_MATERIAL_ID, "static", _lc_static_request),
        (LC_MATERIAL_ID, "timedependent", _lc_timedependent_request),
        (PR_MATERIAL_ID, PR_STATIC_WORKFLOW, _pr_static_request),
        (PR_MATERIAL_ID, PR_TIMEDEPENDENT_WORKFLOW, _pr_timedependent_request),
        (
            PR_MATERIAL_ID,
            PR_TRANSVERSE_STATIC_WORKFLOW,
            _pr_transverse_static_request,
        ),
        (
            PR_MATERIAL_ID,
            PR_TRANSVERSE_TIMEDEPENDENT_WORKFLOW,
            _pr_transverse_timedependent_request,
        ),
    ),
)
def test_previous_experiment_schema_without_optical_boundary_defaults_to_periodic(
    tmp_path,
    material_id,
    workflow_id,
    request_factory,
):
    path = tmp_path / f"legacy-{workflow_id}-boundary.lcprop.json"
    save_experiment(
        request_factory(),
        path,
        material_id=material_id,
        workflow_id=workflow_id,
    )
    document = json.loads(path.read_text(encoding="utf-8"))
    if material_id == PR_MATERIAL_ID:
        # PR schema 4 introduced optical_boundary; schema 5 subsequently
        # introduced the reduced-TD material-response axis.
        document["request_payload"]["schema_version"] = 3
        if workflow_id == PR_TIMEDEPENDENT_WORKFLOW:
            del document["request_payload"]["material_response"]
            del document["request_payload"]["scattering"]
    else:
        document["request_payload"]["schema_version"] -= 1
    del document["request_payload"]["optical_boundary"]
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValueError, match="unsupported .* experiment request schema"):
        load_experiment(path, expected_material_id=material_id)


def test_reduced_td_schema_five_without_scattering_migrates_to_none(tmp_path):
    path = tmp_path / "legacy-reduced-td-scattering.lcprop.json"
    request = _pr_timedependent_request()
    save_experiment(
        request,
        path,
        material_id=PR_MATERIAL_ID,
        workflow_id=PR_TIMEDEPENDENT_WORKFLOW,
    )
    document = json.loads(path.read_text(encoding="utf-8"))
    document["request_payload"]["schema_version"] = 5
    del document["request_payload"]["scattering"]
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValueError, match="unsupported PR experiment request schema"):
        load_experiment(path, expected_material_id=PR_MATERIAL_ID)


@pytest.mark.parametrize(
    ("material_id", "workflow_id", "request_factory"),
    (
        (LC_MATERIAL_ID, "static", _lc_static_request),
        (PR_MATERIAL_ID, PR_STATIC_WORKFLOW, _pr_static_request),
    ),
)
def test_current_experiment_schema_requires_optical_boundary(
    tmp_path,
    material_id,
    workflow_id,
    request_factory,
):
    path = tmp_path / f"current-{workflow_id}-missing-boundary.lcprop.json"
    save_experiment(
        request_factory(),
        path,
        material_id=material_id,
        workflow_id=workflow_id,
    )
    document = json.loads(path.read_text(encoding="utf-8"))
    del document["request_payload"]["optical_boundary"]
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ExperimentPayloadError, match="missing.*optical_boundary"):
        load_experiment(path, expected_material_id=material_id)


@pytest.mark.parametrize(
    ("request_factory", "encode", "decode"),
    (
        (
            _lc_static_request,
            encode_lc_static_transport_request,
            decode_lc_static_transport_request,
        ),
        (
            _pr_static_request,
            encode_pr_static_transport_request,
            decode_pr_static_transport_request,
        ),
        (
            _pr_timedependent_request,
            encode_pr_timedependent_transport_request,
            decode_pr_timedependent_transport_request,
        ),
        (
            _pr_transverse_static_request,
            encode_pr_transverse_static_transport_request,
            decode_pr_transverse_static_transport_request,
        ),
        (
            _pr_transverse_timedependent_request,
            encode_pr_transverse_timedependent_transport_request,
            decode_pr_transverse_timedependent_transport_request,
        ),
    ),
)
@pytest.mark.parametrize(
    "optical_boundary",
    (
        TransverseBoundarySpec(mode="tukey", tukey_alpha=0.35),
        TransverseBoundarySpec(
            mode="sponge",
            width_fraction=0.2,
            attenuation_per_um=0.075,
            profile_order=3,
        ),
    ),
)
def test_nonperiodic_optical_boundary_round_trips_through_transport(
    request_factory,
    encode,
    decode,
    optical_boundary,
):
    request = replace(
        request_factory(),
        optical_boundary=optical_boundary,
    )

    encoded = encode(request)
    restored = decode(encoded.payload.metadata, encoded.payload.arrays)

    assert restored == request


@pytest.mark.parametrize(
    ("request_factory", "codec"),
    (
        (_lc_static_request, LC_STATIC_TRANSPORT_CODEC),
        (_pr_static_request, PR_STATIC_TRANSPORT_CODEC),
        (_pr_timedependent_request, PR_TIMEDEPENDENT_TRANSPORT_CODEC),
        (_pr_transverse_static_request, PR_TRANSVERSE_STATIC_TRANSPORT_CODEC),
        (
            _pr_transverse_timedependent_request,
            PR_TRANSVERSE_TIMEDEPENDENT_TRANSPORT_CODEC,
        ),
    ),
)
def test_previous_transport_codec_without_optical_boundary_migrates_to_periodic(
    tmp_path,
    request_factory,
    codec,
):
    request = request_factory()
    current_registry = default_transport_registry()
    current_codec = current_registry.codec(*codec.key)

    def encode_previous(value):
        encoded = current_codec.encode_request(value)
        metadata = dict(encoded.payload.metadata)
        del metadata["optical_boundary"]
        return replace(
            encoded,
            payload=PortablePayload(metadata, encoded.payload.arrays),
        )

    previous_registry = TransportCodecRegistry()
    previous_registry.register(
        replace(
            current_codec,
            request_codec_version=current_codec.request_codec_version - 1,
            encode_request=encode_previous,
            compatible_request_codec_versions=(),
        )
    )
    write_request_package(
        tmp_path,
        registry=previous_registry,
        material_id=current_codec.material_id,
        workflow_id=current_codec.workflow_id,
        request=request,
        run_id="previous-codec",
        execution_target="local",
    )

    restored = read_request_package(
        tmp_path,
        registry=current_registry,
    ).request

    assert restored.optical_boundary == TransverseBoundarySpec()


@pytest.mark.parametrize(
    ("request_factory", "codec"),
    (
        (_lc_static_request, LC_STATIC_TRANSPORT_CODEC),
        (_pr_static_request, PR_STATIC_TRANSPORT_CODEC),
        (_pr_timedependent_request, PR_TIMEDEPENDENT_TRANSPORT_CODEC),
        (_pr_transverse_static_request, PR_TRANSVERSE_STATIC_TRANSPORT_CODEC),
        (
            _pr_transverse_timedependent_request,
            PR_TRANSVERSE_TIMEDEPENDENT_TRANSPORT_CODEC,
        ),
    ),
)
def test_future_transport_codec_version_is_rejected(
    tmp_path,
    request_factory,
    codec,
):
    future_registry = TransportCodecRegistry()
    future_registry.register(
        replace(
            codec,
            request_codec_version=codec.request_codec_version + 1,
            compatible_request_codec_versions=(),
        )
    )
    write_request_package(
        tmp_path,
        registry=future_registry,
        material_id=codec.material_id,
        workflow_id=codec.workflow_id,
        request=request_factory(),
        run_id="future-codec",
        execution_target="local",
    )

    with pytest.raises(TransportCodecError, match="unsupported request codec"):
        read_request_package(tmp_path, registry=default_transport_registry())


def _lc_static_checkpoint(boundary: TransverseBoundarySpec) -> StaticCheckpoint:
    request = replace(_lc_static_request(), optical_boundary=boundary)
    spatial = (request.grid.Nx, request.grid.Ny)
    return StaticCheckpoint(
        request=request,
        next_slice_index=0,
        completed_slices=0,
        z_reached_um=0.0,
        A_next=np.zeros((len(request.beams.channels), *spatial), np.complex128),
        theta_seed=np.zeros(spatial, np.float64),
        theta_stack=np.zeros((0, *spatial), np.float64),
        intensity_stack=np.zeros((0, *spatial), np.float64),
        theta_intensity_stack=None,
        slice_summaries=(),
        iteration_records=(),
        relax_steps=0,
        grid_summary={},
        launch_summary={},
        normalized_power_initial=0.0,
        physical_power_initial_mW=0.0,
        A_dtype="complex128",
        theta_dtype="float64",
        status="stopped",
        request_fingerprint=static_request_fingerprint(request),
    )


def _lc_timedependent_checkpoint(
    boundary: TransverseBoundarySpec,
) -> TimeDependentCheckpoint:
    request = replace(_lc_timedependent_request(), optical_boundary=boundary)
    spatial = (request.grid.Nx, request.grid.Ny)
    return TimeDependentCheckpoint(
        request=request,
        theta=np.zeros((1, *spatial), np.float64),
        A0=np.zeros((len(request.beams.channels), *spatial), np.complex128),
        completed_steps=0,
        requested_steps=0,
        current_time=0.0,
        grid_summary={},
        theta_dtype="float64",
        A0_dtype="complex128",
        status="completed",
    )


@pytest.mark.parametrize(
    ("checkpoint_factory", "save", "load", "schema_version"),
    (
        (
            _lc_static_checkpoint,
            save_static_checkpoint,
            load_static_checkpoint,
            STATIC_CHECKPOINT_SCHEMA_VERSION,
        ),
        (
            _lc_timedependent_checkpoint,
            save_timedependent_checkpoint,
            load_timedependent_checkpoint,
            TD_CHECKPOINT_SCHEMA_VERSION,
        ),
    ),
)
def test_current_lc_checkpoint_preserves_nonperiodic_boundary(
    tmp_path,
    checkpoint_factory,
    save,
    load,
    schema_version,
):
    boundary = TransverseBoundarySpec(
        mode="sponge",
        width_fraction=0.2,
        attenuation_per_um=0.075,
        profile_order=3,
    )
    save(checkpoint_factory(boundary), tmp_path)

    restored = load(tmp_path)

    assert restored.schema_version == schema_version == 2
    assert restored.request.optical_boundary == boundary


@pytest.mark.parametrize(
    ("checkpoint_factory", "save", "load"),
    (
        (_lc_static_checkpoint, save_static_checkpoint, load_static_checkpoint),
        (
            _lc_timedependent_checkpoint,
            save_timedependent_checkpoint,
            load_timedependent_checkpoint,
        ),
    ),
)
def test_previous_lc_checkpoint_migrates_missing_boundary_to_periodic(
    tmp_path,
    checkpoint_factory,
    save,
    load,
):
    save(checkpoint_factory(TransverseBoundarySpec()), tmp_path)
    request_path = tmp_path / "request.json"
    provenance_path = tmp_path / "provenance.json"
    request_document = json.loads(request_path.read_text(encoding="utf-8"))
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    request_document["schema_version"] = 1
    provenance["schema_version"] = 1
    del request_document["request"]["optical_boundary"]
    if "request_fingerprint" in provenance:
        canonical = json.dumps(
            request_document["request"],
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        provenance["request_fingerprint"] = hashlib.sha256(canonical).hexdigest()
    request_path.write_text(json.dumps(request_document), encoding="utf-8")
    provenance_path.write_text(json.dumps(provenance), encoding="utf-8")

    restored = load(tmp_path)

    assert restored.schema_version == 2
    assert restored.request.optical_boundary == TransverseBoundarySpec()


@pytest.mark.parametrize(
    ("checkpoint_factory", "save", "load"),
    (
        (_lc_static_checkpoint, save_static_checkpoint, load_static_checkpoint),
        (
            _lc_timedependent_checkpoint,
            save_timedependent_checkpoint,
            load_timedependent_checkpoint,
        ),
    ),
)
def test_future_lc_checkpoint_schema_is_rejected(
    tmp_path,
    checkpoint_factory,
    save,
    load,
):
    save(checkpoint_factory(TransverseBoundarySpec()), tmp_path)
    for filename in ("request.json", "provenance.json"):
        path = tmp_path / filename
        document = json.loads(path.read_text(encoding="utf-8"))
        document["schema_version"] = 999
        path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValueError, match="unsupported .* checkpoint schema version"):
        load(tmp_path)


def test_pr_static_auto_tolerance_policy_round_trips_as_none(tmp_path):
    request = replace(
        _pr_static_request(),
        solver=PRStaticWorkflowOptions(
            material_solver=None,
            residual_rms_tolerance=None,
            residual_max_tolerance=None,
            replay_rtol=None,
            replay_atol=None,
        ),
    )
    path = tmp_path / "auto-tolerances.lcprop.json"

    save_experiment(
        request,
        path,
        material_id=PR_MATERIAL_ID,
        workflow_id=PR_STATIC_WORKFLOW,
    )
    loaded = load_experiment(path)

    assert loaded.request == request
    assert loaded.request.solver.material_solver is None
    assert loaded.request.solver.residual_rms_tolerance is None


def test_pr_transverse_static_malformed_profile_is_rejected_clearly(tmp_path):
    path = tmp_path / "transverse-static-malformed.lcprop.json"
    save_experiment(
        _pr_transverse_static_request(),
        path,
        material_id=PR_MATERIAL_ID,
        workflow_id=PR_TRANSVERSE_STATIC_WORKFLOW,
    )
    document = json.loads(path.read_text(encoding="utf-8"))
    document["request_payload"]["transport"]["profile_id"] = "unknown-profile"
    _write_document(path, document)

    with pytest.raises(ExperimentPayloadError, match="transport profile"):
        load_experiment(path)


def test_registry_accepts_future_workflow_without_shared_io_changes(tmp_path):
    @dataclass(frozen=True)
    class DummyRequest:
        value: int

    codec = ExperimentRequestCodec(
        material_id="future-material",
        workflow_id="soliton",
        request_type=DummyRequest,
        encode_request=lambda request: {
            "schema_version": 1,
            "value": request.value,
        },
        decode_request=lambda payload: DummyRequest(value=int(payload["value"])),
    )
    registry = ExperimentCodecRegistry()
    registry.register(codec)
    path = tmp_path / "future.lcprop.json"

    write_experiment_file(
        path,
        DummyRequest(41),
        material_id="future-material",
        workflow_id="soliton",
        registry=registry,
    )
    loaded = read_experiment_file(path, registry=registry)

    assert loaded.request == DummyRequest(41)
    assert registry.codecs == (codec,)
    with pytest.raises(ExperimentWorkflowError, match="future-workflow"):
        registry.codec("future-material", "future-workflow")


def test_launchplane_presentation_round_trip_preserves_modes_and_disabled_beam(
    tmp_path,
):
    request = _pr_timedependent_request()
    path = tmp_path / "presentation.lcprop.json"

    save_experiment(
        request,
        path,
        material_id=PR_MATERIAL_ID,
        workflow_id=PR_TIMEDEPENDENT_WORKFLOW,
        presentation_payload=_presentation(),
    )
    loaded = load_experiment(path)

    assert loaded.presentation_payload == _presentation()
    beams = loaded.presentation_payload["beam_editor"]["beam_stack"]["beams"]
    assert beams[0]["n_ext"] == 1.0
    assert beams[1]["n_ext"] == 1.0
    assert "tilt_x_rad_per_um" not in beams[0]
    assert "launch_input_mode" not in beams[0]
    assert beams[2]["enabled"] is False


def test_launchplane_presentation_cannot_override_canonical_q(tmp_path):
    request = _pr_timedependent_request()
    presentation = _presentation()
    presentation["beam_editor"]["beam_stack"]["beams"][0][
        "theta_ext_rad"
    ] += 0.01

    with pytest.raises(ExperimentPresentationError, match="disagree"):
        save_experiment(
            request,
            tmp_path / "mismatch.lcprop.json",
            material_id=PR_MATERIAL_ID,
            workflow_id=PR_TIMEDEPENDENT_WORKFLOW,
            presentation_payload=presentation,
        )

    path = tmp_path / "tampered-presentation.lcprop.json"
    save_experiment(
        request,
        path,
        material_id=PR_MATERIAL_ID,
        workflow_id=PR_TIMEDEPENDENT_WORKFLOW,
        presentation_payload=_presentation(),
    )
    document = json.loads(path.read_text(encoding="utf-8"))
    document["presentation_payload"]["beam_editor"]["beam_stack"]["beams"][
        0
    ]["theta_ext_rad"] += 0.01
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ExperimentPresentationError, match="disagree"):
        load_experiment(path)


@pytest.mark.parametrize(
    ("request_obj", "material_id", "workflow_id", "field"),
    (
        (
            replace(_lc_static_request(), initial_A=np.zeros((1, 2, 2))),
            LC_MATERIAL_ID,
            "static",
            "initial_A",
        ),
        (
            replace(_lc_timedependent_request(), initial_theta=np.zeros((2, 2))),
            LC_MATERIAL_ID,
            "timedependent",
            "initial_theta",
        ),
        (
            replace(_pr_static_request(), initial_E=np.zeros((1, 2, 2))),
            PR_MATERIAL_ID,
            PR_STATIC_WORKFLOW,
            "initial_E",
        ),
        (
            replace(_pr_timedependent_request(), initial_A=np.zeros((1, 2, 2))),
            PR_MATERIAL_ID,
            PR_TIMEDEPENDENT_WORKFLOW,
            "initial_A",
        ),
        (
            replace(
                _pr_transverse_static_request(),
                initial_psi=np.zeros((1, 2, 2)),
            ),
            PR_MATERIAL_ID,
            PR_TRANSVERSE_STATIC_WORKFLOW,
            "initial_psi",
        ),
        (
            replace(
                _pr_transverse_timedependent_request(),
                initial_psi=np.zeros((1, 2, 2)),
            ),
            PR_MATERIAL_ID,
            PR_TRANSVERSE_TIMEDEPENDENT_WORKFLOW,
            "initial_psi",
        ),
    ),
)
def test_runtime_state_is_rejected_instead_of_silently_omitted(
    tmp_path,
    request_obj,
    material_id,
    workflow_id,
    field,
):
    with pytest.raises(ExperimentRuntimeStateError, match=field):
        save_experiment(
            request_obj,
            tmp_path / "runtime-state.lcprop.json",
            material_id=material_id,
            workflow_id=workflow_id,
        )


def test_machine_local_lc_output_directory_is_rejected(tmp_path):
    request = replace(
        _lc_static_request(),
        output=replace(_lc_static_request().output, run_dir=tmp_path / "run"),
    )

    with pytest.raises(ExperimentRuntimeStateError, match="run_dir"):
        save_experiment(
            request,
            tmp_path / "output-path.lcprop.json",
            material_id=LC_MATERIAL_ID,
            workflow_id="static",
        )


def test_material_mismatch_precedes_request_decoder(tmp_path):
    calls = []

    @dataclass(frozen=True)
    class Request:
        value: int

    registry = ExperimentCodecRegistry()
    registry.register(
        ExperimentRequestCodec(
            material_id="pr",
            workflow_id="workflow",
            request_type=Request,
            encode_request=lambda request: {"value": request.value},
            decode_request=lambda payload: calls.append(payload) or Request(1),
        )
    )
    path = tmp_path / "wrong-material.lcprop.json"
    write_experiment_file(
        path,
        Request(1),
        material_id="pr",
        workflow_id="workflow",
        registry=registry,
    )

    with pytest.raises(ExperimentMaterialError, match="expected material_id 'lc'"):
        read_experiment_file(
            path,
            registry=registry,
            expected_material_id="lc",
        )
    assert calls == []


def _write_document(path, document) -> None:
    path.write_text(json.dumps(document), encoding="utf-8")


def _valid_document(tmp_path):
    path = tmp_path / "valid.lcprop.json"
    save_experiment(
        _pr_timedependent_request(),
        path,
        material_id=PR_MATERIAL_ID,
        workflow_id=PR_TIMEDEPENDENT_WORKFLOW,
    )
    return path, json.loads(path.read_text(encoding="utf-8"))


def test_invalid_envelopes_and_payloads_are_rejected(tmp_path):
    malformed = tmp_path / "malformed.lcprop.json"
    malformed.write_text("{not json", encoding="utf-8")
    with pytest.raises(ExperimentFormatError, match="malformed"):
        load_experiment(malformed)

    path, document = _valid_document(tmp_path)
    document["format"] = "not-lcprop"
    _write_document(path, document)
    with pytest.raises(ExperimentFormatError, match="format marker"):
        load_experiment(path)

    path, document = _valid_document(tmp_path)
    document["schema_version"] = 999
    _write_document(path, document)
    with pytest.raises(ExperimentSchemaError, match="999"):
        load_experiment(path)

    path, document = _valid_document(tmp_path)
    document["workflow_id"] = "future_pr_workflow"
    _write_document(path, document)
    with pytest.raises(ExperimentWorkflowError, match="future_pr_workflow"):
        load_experiment(path)

    path, document = _valid_document(tmp_path)
    document["material_id"] = "unknown-material"
    _write_document(path, document)
    with pytest.raises(ExperimentMaterialError, match="unknown-material"):
        load_experiment(path)

    path, document = _valid_document(tmp_path)
    document["request_payload"]["schema_version"] = 999
    _write_document(path, document)
    with pytest.raises(ExperimentSchemaError, match="999"):
        load_experiment(path)

    path, document = _valid_document(tmp_path)
    del document["request_payload"]["grid"]
    _write_document(path, document)
    with pytest.raises(ExperimentPayloadError, match="missing.*grid"):
        load_experiment(path)

    path, document = _valid_document(tmp_path)
    document["request_payload"]["grid"]["Nx"] = "not-an-integer"
    _write_document(path, document)
    with pytest.raises(ExperimentPayloadError, match="invalid PR"):
        load_experiment(path)


def test_missing_required_envelope_field_is_rejected(tmp_path):
    path, document = _valid_document(tmp_path)
    del document["material_id"]
    _write_document(path, document)

    with pytest.raises(ExperimentFormatError, match="material_id"):
        load_experiment(path)


def test_lc_power_convention_migration():
    from lcprop.lc.experiment_codec import (
        encode_lc_static_request, decode_lc_static_request,
        encode_lc_timedependent_request, decode_lc_timedependent_request,
    )
    from lcprop.lc.coupling import resolved_bi

    for req, encode, decode in (
        (_lc_static_request(), encode_lc_static_request, decode_lc_static_request),
        (_lc_timedependent_request(), encode_lc_timedependent_request,
         decode_lc_timedependent_request),
    ):
        payload = encode(req)
        assert decode(payload).material.optical_power_convention == "ordinary_index_v1"
        del payload["material"]["optical_power_convention"]
        legacy = decode(payload)
        assert legacy.material.optical_power_convention == "legacy_v1"
        assert decode(encode(legacy)).material == legacy.material
        assert encode(legacy)["beams"] == payload["beams"]
        assert resolved_bi(req.grid, req.material, req.beams) * req.material.no == pytest.approx(
            resolved_bi(legacy.grid, legacy.material, legacy.beams)
        )


def test_untagged_lc_checkpoint_material_preserves_legacy_drive():
    from lcprop.lc.persistence import static, timedependent

    for codec, request in ((static, _lc_static_request()),
                           (timedependent, _lc_timedependent_request())):
        saved = codec._request_to_dict(request)
        del saved["material"]["optical_power_convention"]
        old = codec._request_from_dict(saved)
        assert old.material.optical_power_convention == "legacy_v1"
        assert old.material != request.material
        if codec is static:
            assert static.static_request_fingerprint(old) != static.static_request_fingerprint(request)
