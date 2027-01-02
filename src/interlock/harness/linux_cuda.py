"""Linux CUDA measuring path for remote Colab cards alongside the Windows rig path.

Unlike E5 on Windows (which reads ``\\GPU Adapter Memory(*)\\Shared Usage`` via
PowerShell ``Get-Counter``), Linux CUDA has no WDDM shared-memory counter.
Residency comes from Ollama ``/api/ps`` (``size_vram == size``) and peak VRAM,
total VRAM, driver version, and CUDA version come from NVML (``pynvml`` /
``nvidia-ml-py``) or ``nvidia-smi --query-gpu``.

Failed shapes (``oom``, ``load_refused``, ``timeout``, ``ctx_exceeded``) are
recorded as validated routing rows, never silently skipped. A cell that was not
measured (``sampler_error``, ``generation_aborted``, ``unmeasured``) is recorded the same way and
says nothing about what the card can load.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from importlib import resources
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import Any

from interlock import __version__
from interlock.devices import RemoteDeviceIdentity
from interlock.harness.linux_cuda_env import (
    _ACTIVE_LADDER_STEP,
    _CANONICAL_CARD_VRAM_MIB,
    _CELL_COUNTER,
    _CELL_EPOCH,
    _CPU_KV,
    _CPU_MAPPED,
    _CUDA_HEADER,
    _GPU_KV,
    _KV_SIZE,
    _LADDER_INSTRUCTION,
    _LADDER_WORDS,
    _N_CTX,
    _OFFLOADED,
    _SYSTEM_MEMORY,
    _THROUGHPUT_MODEL_ALIASES,
    CALIBRATION_TIMEOUT_S,
    CELL_DEADLINE_S,
    CELL_WALL_S,
    CGROUP_MEMORY_MAX,
    COLAB_CARD_VRAM_MIB_RANGES,
    FAILURE_CLASSES,
    FORBIDDEN_SHARED_PORTS,
    GENERATE_CONCURRENCIES,
    GENERATE_LADDER_VERSION,
    GENERATE_PROMPT_LENGTHS,
    HOST_RAM_PROJECTION_SAFETY,
    LADDER_CTX_MARGIN,
    LADDER_PROBE_WORDS,
    LADDER_TOKEN_TOLERANCE,
    MEASUREMENT_FAILURE_CLASSES,
    NVIDIA_SMI_ARGV,
    NVIDIA_SMI_TIMEOUT_S,
    PREFILL_TOK_S_CEILING,
    READY_POLL_TIMEOUT_S,
    REQUEST_TIMEOUT_CEILING_S,
    REQUEST_TIMEOUT_DECODE_ALLOWANCE_S,
    REQUEST_TIMEOUT_FACTOR,
    REQUEST_TIMEOUT_FLOOR_S,
    ROW_FAILURE_CLASSES,
    SAMPLER_TIMEOUT_S,
    THROUGHPUT_BATCH_SIZES,
    THROUGHPUT_INPUTS_REL,
    THROUGHPUT_INPUTS_RESOURCE,
    THROUGHPUT_INPUTS_SHA256,
    THROUGHPUT_SEED,
    THROUGHPUT_TASKS,
    THROUGHPUT_TOKEN_LENGTHS,
    UNRECORDED,
    HostRamSafetyError,
    HostRamState,
    LinuxCudaError,
    LinuxGpuReading,
    LinuxShapeFailure,
    StaleCell,
    _check_epoch,
    _default_http_get,
    _default_http_post,
    _default_nvidia_smi_runner,
    _localhost_resolves_only_to_loopback,
    _validate_loopback_ollama_url,
    cgroup_memory_limit_mib,
    compute_abort_mib,
    load_record,
    map_card_name,
    parse_host_ram_safety,
    parse_load_report,
    probe_linux_gpu,
    probe_nvidia_smi,
    probe_nvml,
    project_host_ram,
    validate_loopback_ollama_host,
)
from interlock.harness.linux_cuda_generate import (
    _calibrate_ladder_prompt,
    _cell_nonce,
    _check_fully_resident,
    _evaluated_or_requested,
    _evaluated_tokens,
    _failure_for,
    _measure_generate_cell,
    _note_host_ram_load,
    ladder_prefix,
    ladder_prompt,
    ladder_window,
    measure_linux_ollama_generate,
    run_linux_generate_ladder,
)
from interlock.harness.linux_cuda_rows import (
    _shape_suffix,
    _stamp_load_fields,
    build_linux_failure_row,
    run_linux_fill_card,
    run_linux_throughput_ladder,
)
from interlock.harness.linux_cuda_server import (
    _LOAD_REFUSAL_PHRASES,
    GuardedSampler,
    LinuxOllamaServer,
    _bare_tag,
    _batch_endpoint_and_payload,
    _build_fixed_token_item,
    _load_report,
    _mark_rig_check,
    _nvidia_smi_query,
    _ollama_model_tag,
    _phase,
    _post,
    _ProgressRows,
    _query_ps_entry,
    _relative_spec_posix,
    _sample_during_cell,
    _sample_with_deadline,
    _sampler_evidence,
    _unload_step_models,
    _unloaded_after,
    _with_deadline,
    classify_linux_error,
    measure_linux_ollama_batch,
    measure_linux_ollama_window,
    request_timeout_s,
)
from interlock.harness.linux_cuda_sources import (
    _canonical_quant_from_file_type,
    _default_live_fetch,
    c2_sources_user_agent,
    format_c2_sources,
    format_c2_sources_live,
    resolve_c2_sources,
    verify_c2_sources_live,
)
from interlock.harness.model_manager import OLLAMA_READY_SIGNAL, LoadRecord, OllamaModelManager

# The wheel carries the file as package data (pyproject force-include); a source checkout or an
# editable install has only the committed copy under experiments/.
THROUGHPUT_INPUTS_SOURCE_PATH = Path(__file__).resolve().parents[3] / "experiments" / "c2-throughput" / "inputs.json"


def _throughput_inputs_path() -> Path | Traversable:
    packaged = resources.files("interlock.harness").joinpath(THROUGHPUT_INPUTS_RESOURCE)
    return packaged if packaged.is_file() else THROUGHPUT_INPUTS_SOURCE_PATH


THROUGHPUT_INPUTS_PATH = _throughput_inputs_path()
_CACHED_THROUGHPUT_FIXTURE: dict[str, Any] | None = None


def load_throughput_inputs_fixture(fixture_path: Path | None = None) -> dict[str, Any]:
    """Load and verify the committed per-model throughput inputs fixture."""

    global _CACHED_THROUGHPUT_FIXTURE
    target = fixture_path or THROUGHPUT_INPUTS_PATH
    if fixture_path is None and _CACHED_THROUGHPUT_FIXTURE is not None:
        return _CACHED_THROUGHPUT_FIXTURE
    raw = target.read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    if fixture_path is None and actual_sha != THROUGHPUT_INPUTS_SHA256:
        raise LinuxCudaError(
            f"throughput inputs fixture {target} sha256 mismatch: expected {THROUGHPUT_INPUTS_SHA256}, got {actual_sha}"
        )
    parsed = json.loads(raw.decode("utf-8"))
    if fixture_path is None:
        _CACHED_THROUGHPUT_FIXTURE = parsed
    return parsed


def get_throughput_input_spec(model: str, token_length: int) -> dict[str, Any] | None:
    """Return the exact tokenized input record for ``(model, token_length)`` when present in the committed fixture."""

    fixture = load_throughput_inputs_fixture()
    canonical = _THROUGHPUT_MODEL_ALIASES.get(model, model)
    model_entry = (fixture.get("models") or {}).get(canonical)
    if not isinstance(model_entry, Mapping):
        return None
    inp = (model_entry.get("inputs") or {}).get(str(token_length))
    if not isinstance(inp, Mapping):
        return None
    return {
        "text": str(inp["text"]),
        "prompt_tokens": int(inp["tokens"]),
        "prompt_tokens_with_special": int(inp["tokens_with_special"]),
        "prompt_token_method": "tokenizer_exact",
        "input_fixture_sha256": THROUGHPUT_INPUTS_SHA256,
    }


def _run_spec_fill_card(
    spec: Mapping[str, Any],
    models: list[Mapping[str, Any]],
    rows: list[dict[str, Any]],
    *,
    spec_id: str,
    resolved_spec_rel: str,
    run_id: str,
    date: str,
    remote_device: RemoteDeviceIdentity,
    active_server: LinuxOllamaServer,
    sample_vram_mib: Callable[[], tuple[int, int]],
    abort_fraction: float,
    abort_mib: int,
    engine_version: str,
) -> list[dict[str, Any]]:
    grain = int(spec.get("grain", 2048))
    spill_ratio = float(spec.get("spill_prompt_ratio", 0.5))
    for entry in models:
        card_filter = entry.get("card") or entry.get("device")
        if card_filter and card_filter != remote_device.logical_device:
            continue
        model_tag = str(entry.get("repo_or_tag") or entry.get("model"))
        digest = str(entry.get("revision_or_digest", UNRECORDED))
        trained_ctx = int(entry.get("trained_ctx", 32768))
        quant = str(entry.get("quant", UNRECORDED))
        licence = str(entry.get("licence", UNRECORDED))
        expected_outcome = entry.get("expected_outcome")
        if isinstance(expected_outcome, str) and expected_outcome in FAILURE_CLASSES:
            dev_desc = f"{remote_device.logical_device} ({remote_device.vram_mib} MiB)"
            reason = str(
                entry.get("failure_reason")
                or f"pre-registered {expected_outcome}: {model_tag} ({quant}) exceeds {dev_desc}"
            )
            rows.append(
                build_linux_failure_row(
                    spec_id=spec_id,
                    spec_rel=resolved_spec_rel,
                    run_id=run_id,
                    date=date,
                    task="generate",
                    model=model_tag,
                    revision_or_digest=digest,
                    remote_device=remote_device,
                    failure_class=expected_outcome,
                    reason=reason,
                    num_ctx=grain,
                    abort_mib=abort_mib,
                    engine_version=engine_version,
                    quant=quant,
                    licence=licence,
                )
            )
            continue
        ollama_tag = _ollama_model_tag(model_tag, quant, entry.get("ollama_tag"))
        entry_size_bytes = int(entry["size_bytes"]) if entry.get("size_bytes") is not None else None
        fill_manager = OllamaModelManager(active_server, engine_version=engine_version)

        def _measure_fill_window(
            ctx: int,
            m: str = ollama_tag,
            q: str = quant,
            mgr: OllamaModelManager | None = fill_manager,
            sb: int | None = entry_size_bytes,
        ) -> dict[str, Any]:
            return measure_linux_ollama_window(
                active_server,
                sample_vram_mib,
                model=m,
                num_ctx=ctx,
                quant=q,
                model_manager=mgr,
                size_bytes=sb,
            )

        rows.append(
            run_linux_fill_card(
                spec_id=spec_id,
                spec_rel=resolved_spec_rel,
                run_id=run_id,
                date=date,
                remote_device=remote_device,
                model=model_tag,
                revision_or_digest=digest,
                trained_ctx=trained_ctx,
                abort_fraction=abort_fraction,
                grain=grain,
                spill_prompt_ratio=spill_ratio,
                engine_version=engine_version,
                quant=quant,
                licence=licence,
                model_manager=fill_manager,
                measure_window=_measure_fill_window,
            )
        )
    return rows


def _run_spec_generate_ladder(
    spec: Mapping[str, Any],
    models: list[Mapping[str, Any]],
    rows: list[dict[str, Any]],
    *,
    spec_id: str,
    resolved_spec_rel: str,
    run_id: str,
    date: str,
    remote_device: RemoteDeviceIdentity,
    active_server: LinuxOllamaServer,
    sample_vram_mib: Callable[[], tuple[int, int]],
    abort_fraction: float,
    abort_mib: int,
    engine_version: str,
    host_ram_projection: str,
    host_ram_factor: float,
    progress: Callable[[list[dict[str, Any]]], None],
) -> list[dict[str, Any]]:
    prompt_lengths = tuple(int(x) for x in (spec.get("prompt_lengths") or GENERATE_PROMPT_LENGTHS))
    concurrencies = tuple(int(x) for x in (spec.get("concurrencies") or GENERATE_CONCURRENCIES))
    num_predict = int(spec.get("num_predict", 128))
    for entry in models:
        card_filter = entry.get("card") or entry.get("device")
        if card_filter and card_filter != remote_device.logical_device:
            continue
        model_tag = str(entry.get("repo_or_tag") or entry.get("model"))
        digest = str(entry.get("revision_or_digest", UNRECORDED))
        quant = str(entry.get("quant", UNRECORDED))
        licence = str(entry.get("licence", UNRECORDED))
        expected_outcome = entry.get("expected_outcome")
        if isinstance(expected_outcome, str) and expected_outcome in FAILURE_CLASSES:
            dev_desc = f"{remote_device.logical_device} ({remote_device.vram_mib} MiB)"
            reason = str(
                entry.get("failure_reason")
                or f"pre-registered {expected_outcome}: {model_tag} ({quant}) exceeds {dev_desc}"
            )
            for prompt_len in prompt_lengths:
                for concurrency in concurrencies:
                    rows.append(
                        build_linux_failure_row(
                            spec_id=spec_id,
                            spec_rel=resolved_spec_rel,
                            run_id=run_id,
                            date=date,
                            task="generate",
                            model=model_tag,
                            revision_or_digest=digest,
                            remote_device=remote_device,
                            failure_class=expected_outcome,
                            reason=reason,
                            num_ctx=prompt_len,
                            num_predict=num_predict,
                            prompt_tokens=prompt_len,
                            concurrency=concurrency,
                            host_ram_projection=HostRamState(
                                mode=host_ram_projection, factor=host_ram_factor
                            ).skipped("no load was attempted: a pre-registered refusal"),
                            abort_mib=abort_mib,
                            engine_version=engine_version,
                            quant=quant,
                            licence=licence,
                        )
                    )
            continue
        ollama_tag = _ollama_model_tag(model_tag, quant, entry.get("ollama_tag"))
        entry_size_bytes = int(entry["size_bytes"]) if entry.get("size_bytes") is not None else None
        ladder_state = HostRamState(mode=host_ram_projection, factor=host_ram_factor)
        ladder_manager = OllamaModelManager(active_server, engine_version=engine_version)

        def measure_cell(plen: int, conc: int, m: str = ollama_tag, state: HostRamState = ladder_state):
            return measure_linux_ollama_generate(
                active_server,
                sample_vram_mib,
                model=m,
                prompt_tokens=plen,
                concurrency=conc,
                num_predict=num_predict,
                host_ram=state,
            )

        rows.extend(
            run_linux_generate_ladder(
                spec_id=spec_id,
                spec_rel=resolved_spec_rel,
                run_id=run_id,
                date=date,
                remote_device=remote_device,
                model=model_tag,
                revision_or_digest=digest,
                prompt_lengths=prompt_lengths,
                concurrencies=concurrencies,
                abort_fraction=abort_fraction,
                num_predict=num_predict,
                on_progress=progress,
                recover=getattr(active_server, "restart_after_deadline", None),
                host_ram=ladder_state,
                model_manager=ladder_manager,
                size_bytes=entry_size_bytes,
                engine_version=engine_version,
                quant=quant,
                licence=licence,
                measure_shape=measure_cell,
            )
        )
    return rows


def _run_spec_batch_ladder(
    spec: Mapping[str, Any],
    models: list[Mapping[str, Any]],
    rows: list[dict[str, Any]],
    *,
    spec_id: str,
    resolved_spec_rel: str,
    run_id: str,
    date: str,
    remote_device: RemoteDeviceIdentity,
    active_server: LinuxOllamaServer,
    sample_vram_mib: Callable[[], tuple[int, int]],
    abort_fraction: float,
    abort_mib: int,
    engine_version: str,
    progress: Callable[[list[dict[str, Any]]], None],
) -> list[dict[str, Any]]:
    tasks = tuple(str(t) for t in (spec.get("tasks") or THROUGHPUT_TASKS))
    batch_sizes = tuple(int(b) for b in (spec.get("batch_sizes") or THROUGHPUT_BATCH_SIZES))
    token_lengths = tuple(int(tl) for tl in (spec.get("token_lengths") or THROUGHPUT_TOKEN_LENGTHS))
    for task in tasks:
        task_entries = [
            e
            for e in models
            if str(e.get("task")) == task
            and (
                not (e.get("card") or e.get("device"))
                or (e.get("card") or e.get("device")) == remote_device.logical_device
            )
        ]
        for entry in task_entries:
            model_tag = str(entry.get("repo_or_tag") or entry.get("model"))
            digest = str(entry.get("revision_or_digest", UNRECORDED))
            quant = str(entry.get("quant", UNRECORDED))
            licence = str(entry.get("licence", UNRECORDED))
            expected_outcome = entry.get("expected_outcome")
            if isinstance(expected_outcome, str) and expected_outcome in FAILURE_CLASSES:
                dev_desc = f"{remote_device.logical_device} ({remote_device.vram_mib} MiB)"
                reason = str(
                    entry.get("failure_reason")
                    or f"pre-registered {expected_outcome}: {model_tag} ({quant}) on {dev_desc}"
                )
                for token_len in token_lengths:
                    for batch in batch_sizes:
                        rows.append(
                            build_linux_failure_row(
                                spec_id=spec_id,
                                spec_rel=resolved_spec_rel,
                                run_id=run_id,
                                date=date,
                                task=task,
                                model=model_tag,
                                revision_or_digest=digest,
                                remote_device=remote_device,
                                failure_class=expected_outcome,
                                reason=reason,
                                batch=batch,
                                token_length=token_len,
                                abort_mib=abort_mib,
                                engine_version=engine_version,
                                quant=quant,
                                licence=licence,
                            )
                        )
                continue
            ollama_tag = _ollama_model_tag(model_tag, quant, entry.get("ollama_tag"))
            with _unloaded_after(active_server, ollama_tag):
                rows.extend(
                    run_linux_throughput_ladder(
                        spec_id=spec_id,
                        spec_rel=resolved_spec_rel,
                        run_id=run_id,
                        date=date,
                        remote_device=remote_device,
                        models_by_task={task: (model_tag, digest)},
                        tasks=(task,),
                        batch_sizes=batch_sizes,
                        token_lengths=token_lengths,
                        abort_fraction=abort_fraction,
                        on_progress=progress,
                        engine_version=engine_version,
                        quant=quant,
                        licence=licence,
                        measure_batch=lambda t, b, token_length=510, m=ollama_tag: measure_linux_ollama_batch(
                            active_server,
                            sample_vram_mib,
                            model=m,
                            task=t,
                            batch=b,
                            token_length=token_length,
                        ),
                    )
                )
    return rows


def run_linux_spec(
    spec: Mapping[str, Any],
    *,
    spec_path: Path,
    run_id: str,
    date: str,
    spec_rel: str | None = None,
    remote_device: RemoteDeviceIdentity | None = None,
    sample_vram_mib: Callable[[], tuple[int, int]] | None = None,
    server: LinuxOllamaServer | None = None,
    on_rows: Callable[[list[dict[str, Any]]], None] | None = None,
    host_ram_projection: str = "on",
    host_ram_safety: Any = None,
) -> list[dict[str, Any]]:
    """Execute a ``platform: linux-cuda`` experiment spec and return validated routing rows.

    ``host_ram_projection`` (on or off) and ``host_ram_safety`` (the factor) are checked before the server starts.
    """

    host_ram_factor = parse_host_ram_safety(host_ram_safety)
    HostRamState(mode=host_ram_projection, factor=host_ram_factor)

    if remote_device is None or sample_vram_mib is None:
        probed_device, probed_sampler = probe_linux_gpu()
        remote_device = remote_device or probed_device
        sample_vram_mib = sample_vram_mib or probed_sampler
    if not isinstance(sample_vram_mib, GuardedSampler):
        sample_vram_mib = GuardedSampler(sample_vram_mib)

    owns_server = server is None
    active_server = server or LinuxOllamaServer()
    if owns_server:
        active_server.start()

    try:
        engine_version = active_server.version or UNRECORDED
        spec_id = str(spec["id"])
        resolved_spec_rel = _relative_spec_posix(spec_path, spec_rel)
        mode = str(spec.get("mode") or spec.get("procedure"))
        abort_fraction = float(spec.get("abort_fraction", 0.90))
        abort_mib = compute_abort_mib(remote_device.vram_mib, abort_fraction)
        models = list(spec.get("models") or [])
        rows: list[dict[str, Any]] = _ProgressRows(on_rows)

        def progress(part: list[dict[str, Any]]) -> None:
            if on_rows is not None:
                on_rows([*rows, *part])

        if mode == "fill-card":
            return _run_spec_fill_card(
                spec,
                models,
                rows,
                spec_id=spec_id,
                resolved_spec_rel=resolved_spec_rel,
                run_id=run_id,
                date=date,
                remote_device=remote_device,
                active_server=active_server,
                sample_vram_mib=sample_vram_mib,
                abort_fraction=abort_fraction,
                abort_mib=abort_mib,
                engine_version=engine_version,
            )
        if mode == "generate-ladder":
            return _run_spec_generate_ladder(
                spec,
                models,
                rows,
                spec_id=spec_id,
                resolved_spec_rel=resolved_spec_rel,
                run_id=run_id,
                date=date,
                remote_device=remote_device,
                active_server=active_server,
                sample_vram_mib=sample_vram_mib,
                abort_fraction=abort_fraction,
                abort_mib=abort_mib,
                engine_version=engine_version,
                host_ram_projection=host_ram_projection,
                host_ram_factor=host_ram_factor,
                progress=progress,
            )
        if mode == "batch-ladder":
            return _run_spec_batch_ladder(
                spec,
                models,
                rows,
                spec_id=spec_id,
                resolved_spec_rel=resolved_spec_rel,
                run_id=run_id,
                date=date,
                remote_device=remote_device,
                active_server=active_server,
                sample_vram_mib=sample_vram_mib,
                abort_fraction=abort_fraction,
                abort_mib=abort_mib,
                engine_version=engine_version,
                progress=progress,
            )
        raise LinuxCudaError(f"unsupported linux-cuda mode: {mode!r}")
    finally:
        if owns_server:
            active_server.stop()


__all__ = [
    "CALIBRATION_TIMEOUT_S",
    "CELL_DEADLINE_S",
    "CELL_WALL_S",
    "CGROUP_MEMORY_MAX",
    "COLAB_CARD_VRAM_MIB_RANGES",
    "FAILURE_CLASSES",
    "FORBIDDEN_SHARED_PORTS",
    "GENERATE_CONCURRENCIES",
    "GENERATE_LADDER_VERSION",
    "GENERATE_PROMPT_LENGTHS",
    "HOST_RAM_PROJECTION_SAFETY",
    "LADDER_CTX_MARGIN",
    "LADDER_PROBE_WORDS",
    "LADDER_TOKEN_TOLERANCE",
    "MEASUREMENT_FAILURE_CLASSES",
    "NVIDIA_SMI_ARGV",
    "NVIDIA_SMI_TIMEOUT_S",
    "OLLAMA_READY_SIGNAL",
    "PREFILL_TOK_S_CEILING",
    "READY_POLL_TIMEOUT_S",
    "REQUEST_TIMEOUT_CEILING_S",
    "REQUEST_TIMEOUT_DECODE_ALLOWANCE_S",
    "REQUEST_TIMEOUT_FACTOR",
    "REQUEST_TIMEOUT_FLOOR_S",
    "ROW_FAILURE_CLASSES",
    "SAMPLER_TIMEOUT_S",
    "THROUGHPUT_BATCH_SIZES",
    "THROUGHPUT_INPUTS_PATH",
    "THROUGHPUT_INPUTS_REL",
    "THROUGHPUT_INPUTS_RESOURCE",
    "THROUGHPUT_INPUTS_SHA256",
    "THROUGHPUT_INPUTS_SOURCE_PATH",
    "THROUGHPUT_SEED",
    "THROUGHPUT_TASKS",
    "THROUGHPUT_TOKEN_LENGTHS",
    "UNRECORDED",
    "GuardedSampler",
    "HostRamSafetyError",
    "HostRamState",
    "LinuxCudaError",
    "LinuxGpuReading",
    "LinuxOllamaServer",
    "LinuxShapeFailure",
    "LoadRecord",
    "OllamaModelManager",
    "StaleCell",
    "__version__",
    "build_linux_failure_row",
    "c2_sources_user_agent",
    "cgroup_memory_limit_mib",
    "classify_linux_error",
    "compute_abort_mib",
    "format_c2_sources",
    "format_c2_sources_live",
    "get_throughput_input_spec",
    "hashlib",
    "ladder_prefix",
    "ladder_prompt",
    "ladder_window",
    "load_record",
    "load_throughput_inputs_fixture",
    "map_card_name",
    "measure_linux_ollama_batch",
    "measure_linux_ollama_generate",
    "measure_linux_ollama_window",
    "parse_host_ram_safety",
    "parse_load_report",
    "probe_linux_gpu",
    "probe_nvidia_smi",
    "probe_nvml",
    "project_host_ram",
    "request_timeout_s",
    "resolve_c2_sources",
    "run_linux_fill_card",
    "run_linux_generate_ladder",
    "run_linux_spec",
    "run_linux_throughput_ladder",
    "subprocess",
    "sys",
    "urllib",
    "validate_loopback_ollama_host",
    "verify_c2_sources_live",
    "_ACTIVE_LADDER_STEP",
    "_CACHED_THROUGHPUT_FIXTURE",
    "_CANONICAL_CARD_VRAM_MIB",
    "_CELL_COUNTER",
    "_CELL_EPOCH",
    "_CPU_KV",
    "_CPU_MAPPED",
    "_CUDA_HEADER",
    "_GPU_KV",
    "_KV_SIZE",
    "_LADDER_INSTRUCTION",
    "_LADDER_WORDS",
    "_LOAD_REFUSAL_PHRASES",
    "_N_CTX",
    "_OFFLOADED",
    "_SYSTEM_MEMORY",
    "_THROUGHPUT_MODEL_ALIASES",
    "_ProgressRows",
    "_bare_tag",
    "_batch_endpoint_and_payload",
    "_build_fixed_token_item",
    "_calibrate_ladder_prompt",
    "_canonical_quant_from_file_type",
    "_cell_nonce",
    "_check_epoch",
    "_check_fully_resident",
    "_default_http_get",
    "_default_http_post",
    "_default_live_fetch",
    "_default_nvidia_smi_runner",
    "_evaluated_or_requested",
    "_evaluated_tokens",
    "_failure_for",
    "_load_report",
    "_localhost_resolves_only_to_loopback",
    "_mark_rig_check",
    "_measure_generate_cell",
    "_note_host_ram_load",
    "_nvidia_smi_query",
    "_ollama_model_tag",
    "_phase",
    "_post",
    "_query_ps_entry",
    "_relative_spec_posix",
    "_sample_during_cell",
    "_sample_with_deadline",
    "_sampler_evidence",
    "_shape_suffix",
    "_stamp_load_fields",
    "_throughput_inputs_path",
    "_unload_step_models",
    "_unloaded_after",
    "_validate_loopback_ollama_url",
    "_with_deadline",
]
