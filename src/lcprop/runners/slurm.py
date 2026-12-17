"""Material-neutral Slurm orchestration for portable LCProp operations."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import signal
import subprocess
import time
from typing import Callable, Iterable, Protocol
from uuid import uuid4

from lcprop.runners.base import RunnerResult, WorkflowOperation
from lcprop.transport.io import read_result_package, write_request_package
from lcprop.transport.result_policy import FULL_RESULT_POLICY, normalize_result_policy
from lcprop.transport.envelopes import TransportVerificationError
from lcprop.transport.status import (
    RemoteRunState,
    RemoteRunStatus,
    scheduler_state_to_remote_state,
    transition_remote_status,
)


POST_RESULT_CLEANUP_TIMEOUT_SECONDS = 30.0


def valid_endpoint(host: str) -> bool:
    part = r"[A-Za-z0-9_][A-Za-z0-9_.-]*"
    return isinstance(host, str) and bool(re.fullmatch(fr"(?:{part}@)?{part}", host))


def _check_endpoint(host):
    if not valid_endpoint(host):
        raise ValueError("host must be an SSH hostname or user@hostname")


def _save_receipt(path, data):
    temporary = path.with_suffix(f".{uuid4().hex}.tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)



class RemoteExecutionError(RuntimeError):
    """One categorized remote-execution failure after submission."""

    def __init__(self, category: str, reason: str) -> None:
        self.category = category
        self.reason = reason
        super().__init__(f"{category}: {reason}")


class RemoteRunCancelled(RemoteExecutionError):
    """The scheduler confirmed cancellation of one submitted job."""

    def __init__(self, job_id: str, *, reason: str | None = None) -> None:
        super().__init__(
            "cancelled",
            reason or f"Slurm job {job_id} was cancelled",
        )


class _LocalRetrievalCancelled(RuntimeError):
    """The user cancelled only the local result-transfer subprocess."""


@dataclass(frozen=True)
class SlurmResourceProfile:
    name: str
    partition: str
    qos: str
    time_limit: str
    cpus: int
    memory_gb: int
    gpus: int = 0
    setup_commands: tuple[str, ...] = ()
    gres: str | None = None
    require_cupy: bool = False
    minimum_device_count: int | None = None
    expected_device_pattern: str | None = None

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_. -]+", self.name):
            raise ValueError("resource profile name contains unsupported characters")
        if not self.partition.strip() or not self.qos.strip():
            raise ValueError("resource profile identifiers must be non-empty")
        for field in (self.partition, self.qos):
            if not re.fullmatch(r"[A-Za-z0-9_.:@/+,-]+", field):
                raise ValueError("partition and qos must be safe Slurm identifiers")
        if not re.fullmatch(r"\d{1,3}:\d{2}:\d{2}", self.time_limit):
            raise ValueError("time_limit must use HH:MM:SS")
        _hours, minutes, seconds = (int(value) for value in self.time_limit.split(":"))
        if minutes >= 60 or seconds >= 60:
            raise ValueError("time_limit minutes and seconds must be less than 60")
        quantities = (self.cpus, self.memory_gb, self.gpus)
        if any(isinstance(value, bool) or not isinstance(value, int) for value in quantities):
            raise ValueError("Slurm resource quantities must be integers")
        if self.cpus < 1 or self.memory_gb < 1 or self.gpus < 0:
            raise ValueError("invalid Slurm resource quantity")
        if not isinstance(self.require_cupy, bool):
            raise ValueError("require_cupy must be boolean")
        if self.gres is not None:
            if self.gpus < 1:
                raise ValueError("gres requires a positive GPU count")
            if not re.fullmatch(r"[A-Za-z0-9_.:+,=-]+", self.gres):
                raise ValueError("gres contains unsupported characters")
        if self.gpus > 0 and not self.require_cupy:
            raise ValueError(
                "GPU resource profiles require require_cupy=true because CuPy is "
                "LCProp's only supported GPU scientific backend"
            )
        if self.require_cupy and self.gpus < 1:
            raise ValueError("require_cupy requires a GPU resource")
        if self.minimum_device_count is not None:
            if (
                isinstance(self.minimum_device_count, bool)
                or not isinstance(self.minimum_device_count, int)
                or self.gpus < 1
                or self.minimum_device_count < 1
                or self.minimum_device_count > self.gpus
            ):
                raise ValueError("minimum_device_count requires a GPU resource")
        if self.expected_device_pattern is not None:
            if self.gpus < 1:
                raise ValueError("expected_device_pattern requires a GPU resource")
            try:
                re.compile(self.expected_device_pattern)
            except re.error as exc:
                raise ValueError("expected_device_pattern is not valid regex") from exc
        for command in self.setup_commands:
            if not command.strip() or "\n" in command or "\r" in command or "\0" in command:
                raise ValueError("setup commands must be non-empty single lines")


_SAFE_REMOTE_PATH = re.compile(r"/[A-Za-z0-9._/+@%=:,-]*")


def validate_remote_path(value: str) -> str:
    """Validate one absolute POSIX path for current unquoted SSH/shell use."""

    if not isinstance(value, str) or not _SAFE_REMOTE_PATH.fullmatch(value):
        raise ValueError(
            "remote paths must be absolute POSIX paths containing only ASCII "
            "letters, digits, '/', '.', '_', '-', '+', '@', '%', '=', ':', or ','"
        )
    path = PurePosixPath(value)
    if (
        not path.is_absolute()
        or value.startswith("//")
        or ".." in path.parts
        or str(path) != value
    ):
        raise ValueError("remote paths must be absolute and normalized")
    return str(path)


def _device_pattern_preflight(pattern: str) -> tuple[str, str]:
    """Generate safe Python statements for one validated device regex."""

    return (
        f"expected_pattern={pattern!r}",
        "assert re.search(expected_pattern,name), "
        "f'expected device matching {expected_pattern!r}, got {name}'",
    )


SLURM_NOTIFICATION_EVENTS = ("", "END", "FAIL", "END,FAIL", "BEGIN,END,FAIL")


def validate_slurm_notifications(email: str, events: str) -> None:
    """Validate one optional address and an allowlisted Slurm event selection."""
    if not isinstance(events, str) or events not in SLURM_NOTIFICATION_EVENTS:
        raise ValueError("unsupported Slurm notification events")
    if not isinstance(email, str):
        raise ValueError("notification email must be a string")
    if events and not email:
        raise ValueError("Notification email is required when email notifications are enabled")
    if email and (
        len(email) > 254
        or not re.fullmatch(
            r"[A-Za-z0-9_%+-]+(?:\.[A-Za-z0-9_%+-]+)*@"
            r"[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?"
            r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?)+",
            email,
        )
    ):
        raise ValueError("Notification email must be one plain email address without whitespace")


@dataclass(frozen=True)
class SlurmExecutionConfig:
    host: str
    remote_run_root: str
    remote_python: str
    remote_source_path: str | None
    source_git_sha: str | None
    local_artifact_root: Path
    resource_profiles: tuple[SlurmResourceProfile, ...]
    cluster_profile: str | None = None
    default_resource_profile: str | None = None
    poll_interval: float = 5.0
    cleanup_remote_on_success: bool = True
    notification_email: str = ""
    notification_events: str = ""

    def __post_init__(self) -> None:
        validate_slurm_notifications(self.notification_email, self.notification_events)
        if not valid_endpoint(self.host):
            raise ValueError("host must be an SSH hostname or user@hostname")
        for value in (self.remote_run_root, self.remote_python):
            validate_remote_path(value)
        if bool(self.remote_source_path) != bool(self.source_git_sha):
            raise ValueError(
                "remote_source_path and source_git_sha must be supplied together"
            )
        if self.remote_source_path is not None:
            validate_remote_path(self.remote_source_path)
        if self.source_git_sha is not None and not re.fullmatch(
            r"[0-9a-f]{40}", self.source_git_sha
        ):
            raise ValueError("source_git_sha must be an exact 40-character SHA")
        if self.cluster_profile is not None and not re.fullmatch(
            r"[A-Za-z0-9_.-]+", self.cluster_profile
        ):
            raise ValueError("cluster_profile contains unsupported characters")
        if self.poll_interval <= 0:
            raise ValueError("poll_interval must be positive")
        if not isinstance(self.cleanup_remote_on_success, bool):
            raise ValueError("cleanup_remote_on_success must be boolean")
        names = [profile.name for profile in self.resource_profiles]
        if not names:
            raise ValueError("at least one resource profile is required")
        if len(set(names)) != len(names):
            raise ValueError("resource profile names must be unique")
        if (
            self.default_resource_profile is not None
            and self.default_resource_profile not in names
        ):
            raise ValueError("default_resource_profile is not registered")

    def profile(self, name: str) -> SlurmResourceProfile:
        matches = [value for value in self.resource_profiles if value.name == name]
        if len(matches) != 1:
            raise KeyError(f"unknown Slurm resource profile {name!r}")
        return matches[0]


class RemoteTransport(Protocol):
    def ssh_with_timeout(self, host: str, *arguments: str, timeout: float) -> str: ...
    def ssh(self, host: str, *arguments: str) -> str: ...
    def upload(self, host: str, local: Path, remote: str) -> None: ...
    def download(self, host: str, remote: str, local: Path) -> None: ...


class SubprocessRemoteTransport:
    """Small SSH/SCP adapter with literal remote argv and no credential storage."""

    @staticmethod
    def _ssh_command(host: str, *arguments: str) -> list[str]:
        _check_endpoint(host)
        # OpenSSH joins command arguments for the remote POSIX shell; it does
        # not transmit argv boundaries. Serialize once at this boundary.
        if not arguments or not arguments[0] or any("\0" in arg for arg in arguments):
            raise ValueError("SSH requires a nonempty command and NUL-free arguments")
        return ["ssh", "-o", "BatchMode=yes", host, shlex.join(arguments)]

    @staticmethod
    def _run(arguments: list[str]) -> str:
        completed = subprocess.run(
            arguments, check=True, text=True, capture_output=True,
            timeout=60 if arguments[0] == "ssh" else None
        )
        return completed.stdout.strip()

    def ssh(self, host: str, *arguments: str) -> str:
        return self._run(self._ssh_command(host, *arguments))

    def ssh_with_timeout(self, host: str, *arguments: str, timeout: float) -> str:
        from lcprop.runners.cleanup_process import run_cleanup_command
        return run_cleanup_command(self._ssh_command(host, *arguments), timeout=timeout)

    def upload(self, host: str, local: Path, remote: str) -> None:
        _check_endpoint(host)
        self._run(["scp", "-q", "-r", str(local), f"{host}:{remote}"])

    def download(self, host: str, remote: str, local: Path) -> None:
        _check_endpoint(host)
        local.mkdir(parents=True, exist_ok=True)
        self._run(["scp", "-q", "-r", f"{host}:{remote}", str(local)])

    def download_with_progress(
        self,
        host: str,
        remote: str,
        local: Path,
        progress_callback,
        *,
        cancellation_check=None,
    ) -> None:
        """Download one tree while reporting bounded, observational progress."""

        _check_endpoint(host)
        local.mkdir(parents=True, exist_ok=True)
        try:
            total = int(self.ssh(host, "du", "-sb", remote).split()[0])
        except (IndexError, TypeError, ValueError, subprocess.SubprocessError):
            total = None
        baseline = sum(
            path.stat().st_size for path in local.rglob("*") if path.is_file()
        )
        started = time.monotonic()
        process = subprocess.Popen(
            ["scp", "-q", "-r", f"{host}:{remote}", str(local)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        def local_progress() -> tuple[int, str]:
            files = [path for path in local.rglob("*") if path.is_file()]
            transferred = max(
                0, sum(path.stat().st_size for path in files) - baseline
            )
            current = (
                str(max(files, key=lambda path: path.stat().st_mtime).relative_to(local))
                if files
                else remote
            )
            return transferred, current

        while process.poll() is None:
            if cancellation_check is not None and cancellation_check():
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=2.0)
                except ProcessLookupError:
                    pass
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait(timeout=2.0)
                finally:
                    process.communicate()
                raise _LocalRetrievalCancelled(
                    "local result retrieval was cancelled"
                )
            transferred, current = local_progress()
            elapsed = max(time.monotonic() - started, 1e-9)
            progress_callback(transferred, total, transferred / elapsed, current)
            time.sleep(0.25)
        stdout, stderr = process.communicate()
        if process.returncode:
            raise subprocess.CalledProcessError(
                process.returncode, process.args, output=stdout, stderr=stderr
            )
        transferred, current = local_progress()
        elapsed = max(time.monotonic() - started, 1e-9)
        progress_callback(transferred, total, transferred / elapsed, current)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_execution_provenance(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid execution provenance: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError("execution provenance must be a JSON object")
    device = value.get("device")
    if not isinstance(device, str) or not device.strip():
        raise ValueError("execution provenance has no device identity")
    return value


def _verified_result_provenance(decoded) -> tuple[str, dict]:
    """Return material-neutral backend provenance from a verified result."""

    envelope = decoded.envelope
    return (
        envelope.scientific_backend_resolved,
        dict(envelope.device_summary or {}),
    )


class SlurmRunner:
    """Execute registered operations remotely through the transport contract."""

    name = "Slurm"
    supports_parallel_sweeps = False

    def __init__(
        self,
        config: SlurmExecutionConfig,
        operations: Iterable[WorkflowOperation] = (),
        *,
        transport: RemoteTransport | None = None,
        source_deployment_manager=None,
        registry,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        operation_values = tuple(operations)
        self._operations = {operation.key: operation for operation in operation_values}
        if len(self._operations) != len(operation_values):
            raise ValueError("duplicate operation registration")
        self._transport = SubprocessRemoteTransport() if transport is None else transport
        self._source_deployment_manager = source_deployment_manager
        self._pending_source_submission = None
        self._registry = registry
        self._sleep = sleep

    def preflight_source(self) -> None:
        """Check automatic source locally, without staging or remote probes."""
        # A fresh GUI preflight begins a new attempt, abandoning any unused one.
        self.abandon_source_submission()
        from lcprop.runners.source_deployment import (
            SourceDeploymentError, resolve_git_source,
        )

        if self.config.remote_source_path is not None:
            return  # Existing explicit pre-staged source route.
        manager = self._source_deployment_manager
        if manager is None:
            return  # Execution retains its existing missing-source validation.
        local_source = getattr(manager, "local_source", None)
        if local_source is None:
            return  # A custom deployment manager owns its source contract.
        try:
            if hasattr(manager, "preflight"):
                self._pending_source_submission = manager.preflight()
            else:
                resolve_git_source(local_source)
        except SourceDeploymentError as exc:
            if exc.category == "source_not_git_checkout":
                raise SourceDeploymentError(
                    exc.category,
                    "This source provider needs a clean LCProp Git checkout. "
                    "Automatic installed-package deployment requires a supported "
                    "non-editable distribution owning the active LCProp import. "
                    "For an explicitly selected source, use a runner configured with "
                    "local_source pointing to a clean checkout, or the supported "
                    "pre-staged LCPROP_SLURM_SOURCE_PATH and "
                    "LCPROP_SLURM_SOURCE_SHA pair. The profile's Remote source root "
                    "is a destination, not a local checkout selector.",
                ) from exc
            raise

    def abandon_source_submission(self) -> None:
        """Explicitly discard an attempt that never entered run_registered."""
        self._pending_source_submission = None

    @property
    def registered_operations(self) -> tuple[WorkflowOperation, ...]:
        return tuple(self._operations.values())

    def register_operation(self, operation: WorkflowOperation) -> None:
        if operation.key in self._operations:
            raise ValueError(f"operation already registered for {operation.key!r}")
        self._operations[operation.key] = operation

    def cleanup_remote_run(
        self,
        run_id: str,
        remote_run_path: str,
        *,
        remote_source_path: str | None = None,
    ) -> str:
        """Delete exactly one validated per-run tree without following symlinks."""

        target = _validated_remote_run_cleanup_target(
            remote_run_root=self.config.remote_run_root,
            run_id=run_id,
            remote_run_path=remote_run_path,
            remote_source_path=remote_source_path,
        )
        return self._transport.ssh_with_timeout(
            self.config.host, "rm", "-rf", "--", target,
            timeout=POST_RESULT_CLEANUP_TIMEOUT_SECONDS,
        )

    def _script(
        self,
        remote_run: str,
        profile: SlurmResourceProfile,
        *,
        remote_source_path: str | None = None,
        artifact_digest: str | None = None,
    ) -> str:
        source_path = remote_source_path or self.config.remote_source_path
        if source_path is None:
            raise ValueError("remote source must be resolved before script construction")
        lines = [
            "#!/bin/bash",
            f"#SBATCH --partition={profile.partition}",
            f"#SBATCH --qos={profile.qos}",
            f"#SBATCH --time={profile.time_limit}",
            f"#SBATCH --cpus-per-task={profile.cpus}",
            f"#SBATCH --mem={profile.memory_gb}G",
            f"#SBATCH --output={remote_run}/stdout.txt",
            f"#SBATCH --error={remote_run}/stderr.txt",
        ]
        if self.config.notification_events:
            lines.extend((
                f"#SBATCH --mail-user={self.config.notification_email}",
                f"#SBATCH --mail-type={self.config.notification_events}",
            ))
        if profile.gpus:
            if profile.gres is not None:
                lines.append(f"#SBATCH --gres={profile.gres}")
            else:
                lines.append(f"#SBATCH --gpus={profile.gpus}")
        lines.append("set -euo pipefail")
        lines.extend(profile.setup_commands)
        lines.append(f"export PYTHONPATH={source_path}/src")
        if artifact_digest is not None:
            from lcprop.runners.distribution_deployment import VERIFY_PROGRAM
            lines.append("export PYTHONDONTWRITEBYTECODE=1")
            lines.append(f"cd {source_path}")
            lines.append(
                f"{self.config.remote_python} -I -S -c {shlex.quote(VERIFY_PROGRAM)} "
                f"{source_path} {artifact_digest}"
            )

        if profile.gpus:
            minimum = profile.minimum_device_count or profile.gpus
            pattern = profile.expected_device_pattern
            preflight_parts = [
                "import json,platform,re",
                "import cupy as cp",
                "from lcprop.core.backend import BackendSpec,get_backend",
                "count=cp.cuda.runtime.getDeviceCount()",
                f"assert count>={minimum}, f'expected at least {minimum} CUDA device(s), got {{count}}'",
                "device=cp.cuda.runtime.getDeviceProperties(0)",
                "name=device['name'].decode() if isinstance(device['name'],bytes) else str(device['name'])",
                "backend=get_backend(BackendSpec(backend='cupy',precision='float64',verbose=False))",
                "assert backend.name=='cupy'",
                "record=dict(python=platform.python_version(),cupy=cp.__version__,cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),cuda_driver=cp.cuda.runtime.driverGetVersion(),device=name,device_count=count,preflight_backend=backend.name)",
            ]
            if pattern is not None:
                preflight_parts[-1:-1] = _device_pattern_preflight(pattern)
            preflight_parts.append("print(json.dumps(record,sort_keys=True))")
            preflight = ";".join(preflight_parts)
            if artifact_digest is not None:
                from lcprop.runners.distribution_deployment import BOOTSTRAP_PROGRAM
                command = (
                    f"{self.config.remote_python} -I -S -c "
                    f"{shlex.quote(BOOTSTRAP_PROGRAM + chr(10) + preflight)} "
                    f"{source_path} {artifact_digest}"
                )
            else:
                command = f"{self.config.remote_python} -c {shlex.quote(preflight)}"
            lines.append(f"{command} > {remote_run}/execution_provenance.json")
        executor = (
            f"{self.config.remote_python} -m lcprop.transport.executor "
            f"--run-dir {remote_run}"
        )
        if artifact_digest is not None:
            from lcprop.runners.distribution_deployment import LAUNCH_PROGRAM
            executor = (
                f"{self.config.remote_python} -I -S -c {shlex.quote(LAUNCH_PROGRAM)} "
                f"{source_path} {artifact_digest} {remote_run}"
            )
        if profile.gpus:
            lines.extend([
                "(while true; do nvidia-smi --query-compute-apps=used_gpu_memory "
                "--format=csv,noheader,nounits; sleep 0.2; done) "
                f"> {remote_run}/gpu_memory_samples_mib.txt &",
                "monitor_pid=$!",
                "set +e",
                executor,
                "payload_exit=$?",
                "set -e",
                "kill ${monitor_pid} 2>/dev/null || true",
                "wait ${monitor_pid} 2>/dev/null || true",
                "exit ${payload_exit}",
            ])
        else:
            lines.append(executor)
        return "\n".join(lines) + "\n"

    def run_registered(
        self, material_id: str, workflow_id: str, request, *,
        resource_profile: str | None = None, progress_callback=None,
        cancellation_token=None, result_policy: str = FULL_RESULT_POLICY,
        **_ignored,
    ) -> RunnerResult:
        # Consume the binding exactly once, even if validation/staging later fails.
        binding = self._pending_source_submission
        self._pending_source_submission = None
        return self._run_registered_attempt(
            material_id, workflow_id, request, source_submission=binding,
            resource_profile=resource_profile, progress_callback=progress_callback,
            cancellation_token=cancellation_token, result_policy=result_policy,
            **_ignored,
        )

    def _run_registered_attempt(
        self, material_id: str, workflow_id: str, request, *,
        resource_profile: str | None = None, progress_callback=None,
        cancellation_token=None, result_policy: str = FULL_RESULT_POLICY,
        source_submission=None,
        **_ignored,
    ) -> RunnerResult:
        key = (material_id, workflow_id)
        if key not in self._operations:
            raise KeyError(f"remote operation is not registered for {key!r}")
        profile_name = resource_profile or self.config.default_resource_profile
        if profile_name is None:
            raise ValueError(
                "resource_profile is required when no configuration default exists"
            )
        profile = self.config.profile(profile_name)
        result_policy = normalize_result_policy(result_policy)
        codec = self._registry.codec(material_id, workflow_id)
        if (
            result_policy != FULL_RESULT_POLICY
            and codec.encode_result_projection is None
        ):
            raise ValueError(
                f"operation {key!r} does not support Fast result retrieval"
            )
        requested_backend = getattr(
            getattr(request, "backend", None), "backend", "numpy"
        )
        if requested_backend == "cupy" and (
            profile.gpus < 1 or not profile.require_cupy
        ):
            raise ValueError(
                "requested CuPy backend requires a GPU resource profile with "
                "require_cupy=true"
            )
        from lcprop.runners.source_deployment import (
            SourceDeploymentError,
            explicit_source_deployment,
        )

        run_id = f"lcprop-{uuid4().hex}"
        local_run = self.config.local_artifact_root / run_id
        local_run.mkdir(parents=True, exist_ok=False)
        remote_run = f"{self.config.remote_run_root}/{run_id}"
        status = RemoteRunStatus(
            run_id=run_id, execution_target="slurm",
            state=RemoteRunState.SUBMITTING,
            state_message="Staging request", resource_profile=profile.name,
            scientific_backend_requested=requested_backend,
            remote_artifact_location=remote_run,
            local_artifact_location=str(local_run),
        )
        if progress_callback:
            progress_callback(status)
        try:
            if self.config.remote_source_path is not None:
                source = explicit_source_deployment(
                    remote_source_path=self.config.remote_source_path,
                    source_git_sha=self.config.source_git_sha or "",
                )
                actual_remote_sha = self._transport.ssh(
                    self.config.host,
                    "cat",
                    f"{source.remote_source_path}/.lcprop-source-sha",
                )
                if actual_remote_sha != source.source_git_sha:
                    raise SourceDeploymentError(
                        "snapshot_identity_mismatch",
                        "remote source SHA mismatch: "
                        f"expected {source.source_git_sha}, got {actual_remote_sha}",
                    )
            elif self._source_deployment_manager is not None:
                from lcprop.runners.source_deployment import SourceSubmissionBinding
                if isinstance(source_submission, SourceSubmissionBinding):
                    source = self._source_deployment_manager.resolve_or_stage(binding=source_submission)
                else:
                    source = self._source_deployment_manager.resolve_or_stage()
            else:
                raise SourceDeploymentError(
                    "source_identity_failed",
                    "no automatic source deployment manager or explicit pre-staged "
                    "source override is configured",
                )
        except SourceDeploymentError as exc:
            self._failed_status(
                status,
                exc.category,
                exc,
                progress_callback=progress_callback,
            )
            raise RemoteExecutionError(exc.category, exc.reason) from exc
        deployment_provenance = dict(source.provenance)
        deployment_provenance.update(
            {
                "cluster_profile": self.config.cluster_profile,
                "resource_profile": profile.name,
            }
        )
        write_request_package(
            local_run, registry=self._registry, material_id=material_id,
            workflow_id=workflow_id, request=request, run_id=run_id,
            resource_profile=profile.name,
            provenance=deployment_provenance,
            result_policy=result_policy,
        )
        script = local_run / "launch.sbatch"
        script.write_text(
            self._script(
                remote_run,
                profile,
                remote_source_path=source.remote_source_path,
                artifact_digest=source.provenance.get("source_content_sha256"),
            ),
            encoding="utf-8",
        )
        self._transport.ssh(self.config.host, "mkdir", "-p", remote_run)
        self._transport.upload(self.config.host, local_run / "request", remote_run)
        self._transport.upload(self.config.host, script, f"{remote_run}/launch.sbatch")
        receipt_path = local_run / "slurm.json"
        receipt = dict(run_id=run_id, host=self.config.host, remote_run=remote_run,
                       profile=profile.name, source=source.remote_source_path,
                       digest=hashlib.sha256((local_run / "request/request.json").read_bytes()).hexdigest(),
                       phase="submission_uncertain")
        _save_receipt(receipt_path, receipt)
        try:
            job_id = self._transport.ssh(
                self.config.host, "sbatch", "--parsable", f"{remote_run}/launch.sbatch"
            ).split(";")[0].strip()
            if not re.fullmatch(r"[0-9]+", job_id):
                raise ValueError(f"invalid sbatch job ID {job_id!r}")
        except (OSError, subprocess.SubprocessError, RuntimeError, ValueError) as exc:
            raise RemoteExecutionError(
                "submission", f"Check Slurm for {run_id} before retrying. "
                f"Submission uncertain. Receipt {receipt_path}. {exc}") from exc
        receipt.update(job_id=job_id, submitted_at=_utc_now(), phase="monitoring")
        try:
            _save_receipt(receipt_path, receipt)
        except OSError as exc:
            raise RemoteExecutionError("monitoring", f"Submitted job {job_id} for {run_id}. "
                                       f"Could not save receipt. {exc}") from exc
        return self._monitor(receipt_path, receipt, status, profile, progress_callback,
                             cancellation_token, resumed=False)

    def resume_monitoring(self, run_id, job_id, *, progress_callback=None, cancellation_token=None):
        """Reconnect to a known submission. Never stage, submit or clean up."""
        from lcprop.transport.io import read_request_package

        if not _RUN_ID.fullmatch(run_id):
            raise ValueError("Invalid run ID")
        local_run = self.config.local_artifact_root / run_id
        path = local_run / "slurm.json"
        receipt = json.loads(path.read_text(encoding="utf-8"))
        remote_run = f"{self.config.remote_run_root}/{run_id}"
        if (receipt["run_id"] != run_id or receipt["host"] != self.config.host
                or receipt["remote_run"] != remote_run or receipt["phase"] != "monitoring"
                or receipt["job_id"] != str(job_id) or not re.fullmatch("[0-9]+", str(job_id))
                or (local_run / "output").exists()):
            raise ValueError("Job or run does not match a pending monitoring receipt")
        envelope = read_request_package(local_run, registry=self._registry).envelope
        digest = hashlib.sha256((local_run / "request/request.json").read_bytes()).hexdigest()
        if (envelope.run_id != run_id or envelope.resource_profile != receipt["profile"]
                or receipt["digest"] != digest):
            raise ValueError("Request does not match monitoring receipt")
        profile = self.config.profile(receipt["profile"])
        status = RemoteRunStatus(
            run_id=run_id, execution_target="slurm", state=RemoteRunState.SUBMITTING,
            state_message="Reconnecting", resource_profile=profile.name,
            scientific_backend_requested=envelope.scientific_backend_requested,
            remote_artifact_location=remote_run, local_artifact_location=str(local_run))
        return self._monitor(path, receipt, status, profile, progress_callback,
                             cancellation_token, resumed=True)

    def _monitor(self, receipt_path, receipt, status, profile, progress_callback,
                 cancellation_token, *, resumed):
        run_id, job_id = receipt["run_id"], receipt["job_id"]
        remote_run = receipt["remote_run"]
        local_run = self.config.local_artifact_root / run_id
        status = transition_remote_status(
            status, RemoteRunState.PENDING, remote_job_id=job_id,
            submitted_at=receipt["submitted_at"], state_message="Queued"
        )
        if progress_callback:
            progress_callback(status)

        cancellation_requested = bool(receipt.get("cancel_requested"))
        if cancellation_requested:
            status = transition_remote_status(status, RemoteRunState.CANCEL_REQUESTED)
        misses = 0
        while True:
            if (
                not cancellation_requested
                and cancellation_token is not None
                and cancellation_token.is_cancelled()
            ):
                status = transition_remote_status(status, RemoteRunState.CANCEL_REQUESTED)
                if progress_callback:
                    progress_callback(status)
                self._transport.ssh(self.config.host, "scancel", job_id)
                cancellation_requested = True
                receipt["cancel_requested"] = True
                _save_receipt(receipt_path, receipt)
            try:
                raw = self._transport.ssh_with_timeout(
                    self.config.host, "sacct", "-n", "-X", "-j", job_id,
                    "--format=State,ExitCode", "--parsable2", timeout=30.0
                ).splitlines()
                record = next((line for line in raw if line.strip()), "")
                reason = "empty accounting response"
                if record and not record.split("|", 1)[0].strip():
                    record = ""
            except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
                record, reason = "", str(exc)
            if not record:
                misses += 1
                if misses >= 5:
                    message = (f"Monitoring interrupted for {run_id}, job {job_id}. "
                               f"Reconnect with resume_monitoring. {reason}")
                    if progress_callback:
                        progress_callback(replace(status, state_message=message))
                    raise RemoteExecutionError("monitoring", message)
                self._sleep(min(60, max(1, self.config.poll_interval) * 2**(misses - 1)))
                continue
            misses = 0
            fields = record.split("|")
            scheduler = fields[0].strip()
            exit_code = fields[1].strip() if len(fields) > 1 else None
            mapped = scheduler_state_to_remote_state(scheduler, exit_code=exit_code)
            if status.state == RemoteRunState.CANCEL_REQUESTED and mapped in {
                RemoteRunState.PENDING,
                RemoteRunState.RUNNING,
                RemoteRunState.UNKNOWN,
            }:
                self._sleep(self.config.poll_interval)
                continue
            if (
                mapped == RemoteRunState.SCIENTIFICALLY_FINISHED
                and status.state == RemoteRunState.PENDING
            ):
                status = transition_remote_status(
                    status, RemoteRunState.RUNNING, scheduler_state="RUNNING",
                    started_at=_utc_now(), state_message="Running",
                )
                if progress_callback:
                    progress_callback(status)
            if mapped != status.state:
                status = transition_remote_status(
                    status, mapped, scheduler_state=scheduler,
                    started_at=status.started_at or (_utc_now() if mapped == RemoteRunState.RUNNING else None),
                    scientific_finished_at=_utc_now() if mapped == RemoteRunState.SCIENTIFICALLY_FINISHED else None,
                    state_message=mapped.value.replace("_", " ").title(),
                )
                if progress_callback:
                    progress_callback(status)
            if mapped == RemoteRunState.RUNNING:
                try:
                    progress_text = self._transport.ssh(
                        self.config.host, "cat", f"{remote_run}/progress.json"
                    )
                    remote_progress = json.loads(progress_text)
                    if (
                        not isinstance(remote_progress, dict)
                        or remote_progress.get("schema_version") != 1
                    ):
                        raise ValueError("unsupported progress payload")
                except (
                    OSError,
                    RuntimeError,
                    subprocess.SubprocessError,
                    TypeError,
                    ValueError,
                ):
                    remote_progress = None
                if remote_progress is not None:
                    state_message = str(
                        remote_progress.get("message") or "Running"
                    )
                    progress_metadata = {
                        "structured_progress": remote_progress,
                    }
                    if (
                        status.state_message != state_message
                        or status.progress_metadata != progress_metadata
                    ):
                        status = transition_remote_status(
                            status,
                            RemoteRunState.RUNNING,
                            state_message=state_message,
                            progress_metadata=progress_metadata,
                        )
                        if progress_callback:
                            progress_callback(status)
            if mapped == RemoteRunState.SCIENTIFICALLY_FINISHED:
                break
            if mapped == RemoteRunState.CANCELLED:
                receipt["phase"] = "cancelled"
                _save_receipt(receipt_path, receipt)
                raise RemoteRunCancelled(job_id)
            if mapped in {
                RemoteRunState.FAILED,
                RemoteRunState.TIMEOUT,
                RemoteRunState.OUT_OF_MEMORY,
            }:
                receipt["phase"] = mapped.value
                _save_receipt(receipt_path, receipt)
                raise RemoteExecutionError(
                    "scheduler",
                    f"Slurm job {job_id} ended as {scheduler} ({exit_code})",
                )
            self._sleep(self.config.poll_interval)

        status = transition_remote_status(status, RemoteRunState.RETRIEVING, retrieval_started_at=_utc_now())
        if progress_callback:
            progress_callback(status)
        try:
            output_remote = f"{remote_run}/output"
            progressive_download = getattr(
                self._transport, "download_with_progress", None
            )
            if progressive_download is None:
                self._transport.download(self.config.host, output_remote, local_run)
            else:
                def report_retrieval(transferred, total, rate, current_file):
                    nonlocal status
                    percentage = (
                        None if not total else min(100.0, 100.0 * transferred / total)
                    )
                    status = transition_remote_status(
                        status,
                        RemoteRunState.RETRIEVING,
                        state_message=(
                            f"Retrieving {percentage:.1f}%"
                            if percentage is not None
                            else "Retrieving"
                        ),
                        progress_metadata={
                            "bytes_transferred": int(transferred),
                            "bytes_total": None if total is None else int(total),
                            "percentage": percentage,
                            "current_file": str(current_file),
                            "bytes_per_second": float(rate),
                        },
                    )
                    if progress_callback:
                        progress_callback(status)

                progressive_download(
                    self.config.host,
                    output_remote,
                    local_run,
                    report_retrieval,
                    cancellation_check=(
                        None
                        if cancellation_token is None
                        else cancellation_token.is_cancelled
                    ),
                )
            output_download = local_run / "output"
            nested = output_download / "output"
            if nested.is_dir():
                nested.rename(local_run / "output.retrieved")
                output_download.rmdir()
                (local_run / "output.retrieved").rename(output_download)
            execution_provenance = {}
            if profile.gpus:
                self._transport.download(
                    self.config.host,
                    f"{remote_run}/execution_provenance.json",
                    local_run,
                )
                execution_provenance = _read_execution_provenance(
                    local_run / "execution_provenance.json"
                )
        except _LocalRetrievalCancelled as exc:
            # The scheduler job has already completed.  This cancellation is
            # deliberately local: preserve the remote package and do not call
            # either scancel or the successful-run cleanup path.
            status = replace(
                status,
                state=RemoteRunState.CANCELLED,
                state_message=(
                    "Local result retrieval cancelled; remote artifacts retained"
                ),
                remote_cleanup_requested=False,
                remote_cleanup_succeeded=False,
                remote_cleanup_target=remote_run,
                remote_artifacts_retained=True,
                failure_reason=f"retrieval_cancelled: {exc}",
                progress_metadata={
                    **(status.progress_metadata or {}),
                    "failure_category": "retrieval_cancelled",
                },
            )
            if progress_callback:
                progress_callback(status)
            raise RemoteRunCancelled(
                job_id,
                reason=(
                    "local result retrieval was cancelled; the completed "
                    f"remote result remains at {remote_run}"
                ),
            ) from exc
        except Exception as exc:
            status = self._failed_status(
                status, "retrieval", exc, progress_callback=progress_callback
            )
            raise RemoteExecutionError("retrieval", str(exc)) from exc
        status = transition_remote_status(status, RemoteRunState.VERIFYING)
        if progress_callback:
            progress_callback(status)
        status = transition_remote_status(status, RemoteRunState.RECONSTRUCTING)
        if progress_callback:
            progress_callback(status)
        try:
            decoded = read_result_package(local_run, registry=self._registry)
        except TransportVerificationError as exc:
            status = self._failed_status(
                status, "verification", exc, progress_callback=progress_callback
            )
            raise RemoteExecutionError("verification", str(exc)) from exc
        except Exception as exc:
            status = self._failed_status(
                status, "reconstruction", exc, progress_callback=progress_callback
            )
            raise RemoteExecutionError("reconstruction", str(exc)) from exc
        operation = self._operations.get(decoded.codec.key)
        if operation is None:
            exc = ValueError(
                f"no registered product adapter for {decoded.codec.key!r}"
            )
            status = self._failed_status(
                status, "product_conversion", exc,
                progress_callback=progress_callback,
            )
            raise RemoteExecutionError("product_conversion", str(exc)) from exc
        try:
            run_data = operation.to_run_data(decoded.result)
        except Exception as exc:
            status = self._failed_status(
                status, "product_conversion", exc,
                progress_callback=progress_callback,
            )
            raise RemoteExecutionError("product_conversion", str(exc)) from exc
        nonconverged = getattr(decoded.result, "all_slices_converged", None) is False
        runner_result = RunnerResult(
            kind=operation.workflow_id,
            result=decoded.result,
            message="Remote solve did not converge" if nonconverged else "Completed remotely",
            run_data=run_data,
            material_id=operation.material_id,
        )
        decoded_backend, device_summary = _verified_result_provenance(decoded)
        device_summary.update(execution_provenance)
        receipt["phase"] = "verified"
        _save_receipt(receipt_path, receipt)
        cleanup_requested = self.config.cleanup_remote_on_success and not resumed
        cleanup_succeeded = None
        cleanup_completed_at = None
        cleanup_error = None
        remote_artifacts_retained = True
        cleanup_diagnostics = None
        cleanup_outcome = "not_requested"
        if cleanup_requested:
            status = transition_remote_status(
                status, RemoteRunState.CLEANING,
                state_message="Cleaning remote artifacts…",
                remote_cleanup_requested=True, remote_cleanup_target=remote_run,
                remote_artifacts_retained=None, remote_cleanup_outcome="in_progress",
            )
            if progress_callback:
                progress_callback(status)
            try:
                cleanup_output = self.cleanup_remote_run(
                    run_id,
                    remote_run,
                    remote_source_path=receipt["source"],
                )
            except Exception as exc:
                cleanup_succeeded = False
                remote_artifacts_retained = None
                cleanup_outcome = (
                    "timed_out" if isinstance(exc, subprocess.TimeoutExpired)
                    else "failed" if isinstance(exc, subprocess.CalledProcessError) and exc.returncode != 255
                    else "indeterminate"
                )
                from lcprop.runners.cleanup_process import cleanup_failure_detail
                cleanup_error, cleanup_diagnostics = cleanup_failure_detail(exc)
                state_message = (
                    f"Completed; remote cleanup {cleanup_outcome}; remote deletion unconfirmed"
                )
            else:
                cleanup_succeeded = True
                cleanup_outcome = "completed"
                cleanup_diagnostics = getattr(cleanup_output, "cleanup_diagnostics", None)
                cleanup_completed_at = _utc_now()
                remote_artifacts_retained = False
                state_message = "Completed; remote artifacts cleaned up"
        else:
            state_message = "Completed; remote artifacts retained"
        if nonconverged:
            state_message = "NOT CONVERGED. " + state_message
        status = transition_remote_status(
            status, RemoteRunState.COMPLETED, completed_at=_utc_now(),
            scientific_backend_resolved=str(decoded_backend),
            device_summary=device_summary or None,
            remote_job_id=job_id, state_message=state_message,
            remote_cleanup_requested=cleanup_requested,
            remote_cleanup_succeeded=cleanup_succeeded,
            remote_cleanup_completed_at=cleanup_completed_at,
            remote_cleanup_target=remote_run,
            remote_artifacts_retained=remote_artifacts_retained,
            remote_cleanup_error=cleanup_error,
            remote_cleanup_outcome=cleanup_outcome,
        )
        if progress_callback:
            progress_callback(status)
        return replace(runner_result, operational_provenance={
            "remote_cleanup": {
                "outcome": cleanup_outcome, "target": remote_run,
                "timeout_seconds": POST_RESULT_CLEANUP_TIMEOUT_SECONDS,
                "succeeded": cleanup_succeeded, "completed_at": cleanup_completed_at,
                "remote_artifacts_retained": remote_artifacts_retained,
                "error": cleanup_error, "diagnostics": cleanup_diagnostics,
            }
        })

    @staticmethod
    def _failed_status(
        status: RemoteRunStatus,
        category: str,
        exc: Exception,
        *,
        progress_callback=None,
    ) -> RemoteRunStatus:
        reason = f"{category}: {type(exc).__name__}: {exc}"
        failed = transition_remote_status(
            status,
            RemoteRunState.FAILED,
            state_message=f"{category.replace('_', ' ').title()} failed",
            failure_reason=reason,
            progress_metadata={"failure_category": category},
        )
        if progress_callback:
            progress_callback(failed)
        return failed


_RUN_ID = re.compile(r"lcprop-[0-9a-f]{32}")


def _validated_remote_run_cleanup_target(
    *,
    remote_run_root: str,
    run_id: str,
    remote_run_path: str,
    remote_source_path: str | None = None,
) -> str:
    """Return the exact safe per-run deletion target or reject it."""

    root = PurePosixPath(validate_remote_path(remote_run_root))
    target = PurePosixPath(validate_remote_path(remote_run_path))
    if str(root) == "/":
        raise ValueError("remote_run_root '/' is not eligible for automatic cleanup")
    if not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id):
        raise ValueError("run_id is not an LCProp-generated run identifier")
    if target == root:
        raise ValueError("refusing to delete remote_run_root itself")
    expected = root / run_id
    if target != expected or target.parent != root or target.name != run_id:
        raise ValueError("cleanup target must be the exact current per-run directory")
    if remote_source_path is not None:
        source = PurePosixPath(validate_remote_path(remote_source_path))
        if source == target or target in source.parents or source in target.parents:
            raise ValueError("cleanup target must be separate from the source snapshot")
    return str(target)


__all__ = [
    "RemoteTransport", "RemoteExecutionError", "RemoteRunCancelled", "SlurmExecutionConfig",
    "SlurmResourceProfile", "SlurmRunner", "validate_remote_path",
    "SubprocessRemoteTransport",
]
