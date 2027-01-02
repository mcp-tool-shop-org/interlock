"""Row builders, fill-card bisection, and throughput ladder execution for Linux CUDA."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from interlock.devices import RemoteDeviceIdentity
from interlock.families import stamp_family
from interlock.harness.linux_cuda_env import (
    _ACTIVE_LADDER_STEP,
    CELL_WALL_S,
    GENERATE_LADDER_VERSION,
    MEASUREMENT_FAILURE_CLASSES,
    ROW_FAILURE_CLASSES,
    THROUGHPUT_BATCH_SIZES,
    THROUGHPUT_TASKS,
    UNRECORDED,
    HostRamState,
    LinuxCudaError,
    LinuxShapeFailure,
    _lc_attr,
    compute_abort_mib,
)
from interlock.harness.linux_cuda_server import (
    _mark_rig_check,
    _ProgressRows,
    _unload_step_models,
)
from interlock.harness.model_manager import OllamaModelManager
from interlock.receipt import validate_row


def _stamp_load_fields(
    row: dict[str, Any],
    *,
    size: int | None = None,
    size_vram: int | None = None,
    offload_fraction: float | None = None,
    cold_load_s: float | None = None,
    warm: bool | None = None,
    reloaded: bool | None = None,
    load_signal: str | None = None,
    expires_at: str | None = None,
    load_cap_s: float | None = None,
    last_engine_status: str | None = None,
) -> None:
    """Stamp residency and load-lifecycle fields onto ``row``, ``row['model']``, and ``row['settings']``."""

    if offload_fraction is None and size is not None and size_vram is not None and size > 0:
        offload_fraction = round(size_vram / size, 6)
    model_doc = row.setdefault("model", {})
    settings = row.setdefault("settings", {})
    triple_fields: tuple[tuple[str, Any, Any], ...] = (
        ("size", size, int),
        ("size_vram", size_vram, int),
        ("offload_fraction", offload_fraction, float),
        ("cold_load_s", cold_load_s, float),
        ("warm", warm, bool),
        ("reloaded", reloaded, bool),
    )
    for key, val, caster in triple_fields:
        if val is not None:
            converted = caster(val)
            model_doc[key] = converted
            settings[key] = converted
            row[key] = converted
    for key, val in (("load_signal", load_signal), ("expires_at", expires_at)):
        if val is not None:
            settings[key] = str(val)
            row[key] = str(val)
    if load_cap_s is not None:
        settings["load_cap_s"] = float(load_cap_s)
    if last_engine_status is not None:
        settings["last_engine_status"] = str(last_engine_status)
    if size is not None and size_vram is not None and "gpu_resident" not in row:
        row["gpu_resident"] = bool(size == size_vram)


def _shape_suffix(
    *,
    num_ctx: int | None,
    prompt_tokens: int | None,
    concurrency: int | None,
    batch: int | None,
    token_length: int | None = None,
) -> str:
    parts: list[str] = []
    if num_ctx is not None:
        parts.append(f"ctx{num_ctx}")
    if prompt_tokens is not None:
        parts.append(f"p{prompt_tokens}")
    if token_length is not None:
        parts.append(f"l{token_length}")
    if concurrency is not None:
        parts.append(f"c{concurrency}")
    if batch is not None:
        parts.append(f"b{batch}")
    return ("/" + "-".join(parts)) if parts else ""


def _apply_failure_prompt_settings(
    settings: dict[str, Any],
    *,
    model: str,
    prompt_tokens: int | None,
    prompt_tokens_target: int | None,
    prompt_token_method: str | None,
    token_length: int | None,
) -> None:
    if prompt_tokens is not None:
        settings["prompt_tokens"] = prompt_tokens
        settings["prompt_token_method"] = prompt_token_method or "requested_not_verified"
        settings["prompt_tokens_target"] = prompt_tokens_target if prompt_tokens_target is not None else prompt_tokens
        return
    if token_length is None:
        return
    get_spec = _lc_attr("get_throughput_input_spec", None)
    input_spec = get_spec(model, token_length) if callable(get_spec) else None
    if input_spec is not None:
        settings["prompt_tokens"] = input_spec["prompt_tokens"]
        settings["prompt_tokens_with_special"] = input_spec["prompt_tokens_with_special"]
        settings["prompt_token_method"] = input_spec["prompt_token_method"]
        settings["input_fixture_sha256"] = input_spec["input_fixture_sha256"]
    else:
        settings["prompt_tokens"] = token_length
        settings["prompt_token_method"] = "word_approx_1to1"  # noqa: S105


def _apply_failure_concurrency_settings(
    settings: dict[str, Any],
    *,
    concurrency: int | None,
    num_ctx: int | None,
    num_ctx_sent: int | None,
    request_timeout_s: int | None,
    vram_sampler: str | None,
    vram_sampler_reason: str | None,
    host_ram_projection: dict[str, Any] | None,
) -> None:
    if concurrency is None:
        return
    settings["concurrency"] = concurrency
    settings["request_timeout_s"] = request_timeout_s
    settings["cell_wall_s"] = CELL_WALL_S
    settings["ttft_floor"] = "off"
    settings["host_ram_projection"] = host_ram_projection or HostRamState(mode="off").skipped("")
    if vram_sampler is not None:
        settings["vram_sampler"] = vram_sampler
        settings["vram_sampler_reason"] = vram_sampler_reason
    settings["cell_tokens"] = num_ctx
    if num_ctx_sent is not None:
        settings["num_ctx"] = num_ctx_sent
    settings["num_ctx_source"] = "sent" if num_ctx_sent is not None else "nominal: no request was sent"


def _merge_failure_load_fields(
    load_fields: dict[str, Any],
    *,
    offload: dict[str, Any] | None,
    load_record: Mapping[str, Any] | None,
) -> None:
    if offload is not None:
        if load_fields["size"] is None and offload.get("size") is not None:
            load_fields["size"] = int(offload["size"])
        if load_fields["size_vram"] is None and offload.get("size_vram") is not None:
            load_fields["size_vram"] = int(offload["size_vram"])
    if not isinstance(load_record, Mapping):
        return
    record_map: tuple[tuple[str, str, Any], ...] = (
        ("size", "size", int),
        ("size_vram", "size_vram", int),
        ("offload_fraction", "offload_fraction", float),
        ("cold_load_s", "cold_load_s", float),
        ("warm", "warm", bool),
        ("reloaded", "reloaded", bool),
        ("load_signal", "signal", str),
        ("expires_at", "expires_at", str),
    )
    for dst_key, src_key, caster in record_map:
        if load_fields[dst_key] is None and load_record.get(src_key) is not None:
            load_fields[dst_key] = caster(load_record[src_key])


def build_linux_failure_row(
    *,
    spec_id: str,
    spec_rel: str,
    run_id: str,
    date: str,
    task: str,
    model: str,
    revision_or_digest: str,
    remote_device: RemoteDeviceIdentity,
    failure_class: str,
    reason: str,
    engine_version: str = UNRECORDED,
    quant: str = UNRECORDED,
    licence: str = UNRECORDED,
    num_ctx: int | None = None,
    num_predict: int | None = None,
    batch: int | None = None,
    prompt_tokens: int | None = None,
    prompt_tokens_target: int | None = None,
    prompt_token_method: str | None = None,
    token_length: int | None = None,
    concurrency: int | None = None,
    peak_mib: int | None = None,
    abort_mib: int | None = None,
    offload: dict[str, Any] | None = None,
    request_timeout_s: int | None = None,
    num_ctx_sent: int | None = None,
    vram_sampler: str | None = None,
    vram_sampler_reason: str | None = None,
    host_ram_projection: dict[str, Any] | None = None,
    size: int | None = None,
    size_vram: int | None = None,
    offload_fraction: float | None = None,
    cold_load_s: float | None = None,
    warm: bool | None = None,
    reloaded: bool | None = None,
    load_signal: str | None = None,
    expires_at: str | None = None,
    load_cap_s: float | None = None,
    last_engine_status: str | None = None,
    load_record: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a schema-valid capability/failure row for a failed remote shape."""

    if failure_class not in ROW_FAILURE_CLASSES:
        raise LinuxCudaError(f"invalid failure_class {failure_class!r}")
    if not isinstance(reason, str) or not reason.strip():
        raise LinuxCudaError("failure row requires a non-empty measured reason")
    clean_reason = reason.strip()
    note = clean_reason if clean_reason.startswith(f"{failure_class}:") else f"{failure_class}: {clean_reason}"
    shape_tag = _shape_suffix(
        num_ctx=num_ctx,
        prompt_tokens=prompt_tokens,
        token_length=token_length,
        concurrency=concurrency,
        batch=batch,
    )
    settings: dict[str, Any] = {
        "thinking_level": "off" if task == "generate" else None,
        "num_predict": num_predict,
        "num_ctx": num_ctx,
        "batch": batch,
        "static_shape": f"{batch}x{token_length}" if (batch is not None and token_length is not None) else None,
        "precision": None,
        "failure_class": failure_class,
        "failure_reason": clean_reason,
    }
    if task == "generate" and concurrency is not None:  # a ladder cell; a fill-card row is not one
        settings["ladder_version"] = GENERATE_LADDER_VERSION
    _apply_failure_prompt_settings(
        settings,
        model=model,
        prompt_tokens=prompt_tokens,
        prompt_tokens_target=prompt_tokens_target,
        prompt_token_method=prompt_token_method,
        token_length=token_length,
    )
    _apply_failure_concurrency_settings(
        settings,
        concurrency=concurrency,
        num_ctx=num_ctx,
        num_ctx_sent=num_ctx_sent,
        request_timeout_s=request_timeout_s,
        vram_sampler=vram_sampler,
        vram_sampler_reason=vram_sampler_reason,
        host_ram_projection=host_ram_projection,
    )
    if offload is not None:
        settings["offload"] = offload
    load_fields: dict[str, Any] = {
        "size": size,
        "size_vram": size_vram,
        "offload_fraction": offload_fraction,
        "cold_load_s": cold_load_s,
        "warm": warm,
        "reloaded": reloaded,
        "load_signal": load_signal,
        "expires_at": expires_at,
    }
    _merge_failure_load_fields(load_fields, offload=offload, load_record=load_record)
    if peak_mib is not None:
        settings["peak_mib"] = peak_mib
    if abort_mib is not None:
        settings["abort_mib"] = abort_mib
    row_prefix = f"{spec_id}/{task}/{model}" if task != "generate" else f"{spec_id}/{model}"
    row: dict[str, Any] = {
        "id": f"{row_prefix}/{quant}/{remote_device.card}{shape_tag}/{run_id}",
        "task": task,
        "model": {
            "repo_or_tag": model,
            "revision_or_digest": revision_or_digest,
            "quant": quant,
            "licence": licence,
        },
        "engine": {"name": "ollama", "version": engine_version},
        "device": remote_device.logical_device,
        "remote_device": remote_device.to_dict(),
        "settings": settings,
        "quality": [],
        "latency": {
            "cold_ms": None,
            "warm_p50_ms": None,
            "warm_p95_ms": None,
            "throughput": None,
            "throughput_unit": None,
            "compile_ms": None,
        },
        "date": date,
        "repeats": 1,
        "provisional": False,
        "provenance": {"experiment_spec": spec_rel, "run_id": run_id},
        "outcome": failure_class,
        "notes": note,
    }
    _stamp_load_fields(
        row,
        load_cap_s=load_cap_s,
        last_engine_status=last_engine_status,
        **load_fields,
    )
    stamp_family(row)
    _mark_rig_check(row, remote_device)
    validate_row(row)
    return row


@dataclass
class _FillSearchState:
    best_ctx: int | None = None
    best_reading: Mapping[str, Any] | None = None
    first_cold_load_s: float | None = None
    first_warm: bool | None = None
    any_reloaded: bool = False
    prev_prompt_rate: float | None = None
    last_failure: tuple[str, str, int | None, dict[str, Any]] | None = None
    failed_ctx: int | None = None
    measurement_failed: bool = False

    def note_probe_load(self, probe_doc: Mapping[str, Any]) -> None:
        if self.first_cold_load_s is None and probe_doc.get("cold_load_s") is not None:
            self.first_cold_load_s = float(probe_doc["cold_load_s"])
            if probe_doc.get("warm") is not None:
                self.first_warm = bool(probe_doc["warm"])
        if probe_doc.get("reloaded"):
            self.any_reloaded = True
            if probe_doc.get("cold_load_s") is not None:
                self.first_cold_load_s = float(probe_doc["cold_load_s"])
            self.first_warm = False


def _fill_card_candidates(grain: int, trained_ctx: int) -> list[int]:
    candidates: list[int] = [grain]
    cursor = grain * 2
    while cursor <= trained_ctx:
        candidates.append(cursor)
        cursor *= 2
    top_grain = (trained_ctx // grain) * grain
    if candidates[-1] != top_grain and top_grain > candidates[-1]:
        candidates.append(top_grain)
    return candidates


def _eval_fill_window(
    measure_window: Callable[[int], Mapping[str, Any]],
    candidate: int,
    ref_prompt_rate: float | None,
    *,
    abort_mib: int,
    spill_prompt_ratio: float,
) -> tuple[Mapping[str, Any] | None, tuple[str, str, int | None, dict[str, Any]] | None]:
    try:
        reading = measure_window(candidate)
    except LinuxShapeFailure as exc:
        return None, (exc.failure_class, exc.reason, exc.peak_mib, dict(exc.evidence or {}))
    size = int(reading["size"])
    size_vram = int(reading["size_vram"])
    peak_mib = int(reading["peak_mib"])
    prompt_rate = float(reading["prompt_tok_s"])
    reading_ev = {
        "size": size,
        "size_vram": size_vram,
        "offload_fraction": reading.get("offload_fraction", round(size_vram / size, 6) if size > 0 else None),
        "cold_load_s": reading.get("cold_load_s"),
        "warm": reading.get("warm"),
        "reloaded": reading.get("reloaded"),
        "load_signal": reading.get("load_signal"),
        "expires_at": reading.get("expires_at"),
    }
    if size_vram < size:
        return None, (
            "oom",
            f"partial layer offload at num_ctx {candidate} (size_vram {size_vram} < size {size})",
            peak_mib,
            reading_ev,
        )
    if peak_mib >= abort_mib:
        return None, (
            "oom",
            f"peak {peak_mib} MiB reached abort_mib {abort_mib} MiB at num_ctx {candidate}",
            peak_mib,
            reading_ev,
        )
    if ref_prompt_rate is not None and prompt_rate < spill_prompt_ratio * ref_prompt_rate:
        return None, (
            "oom",
            f"prompt_tok_s {prompt_rate:.1f} fell below {spill_prompt_ratio}x previous {ref_prompt_rate:.1f}",
            peak_mib,
            reading_ev,
        )
    return reading, None


def _bisect_fill_window(
    state: _FillSearchState,
    measure_window: Callable[[int], Mapping[str, Any]],
    *,
    grain: int,
    abort_mib: int,
    spill_prompt_ratio: float,
) -> None:
    if (
        state.measurement_failed
        or state.best_ctx is None
        or state.failed_ctx is None
        or state.failed_ctx - state.best_ctx <= grain
    ):
        return
    low_steps = state.best_ctx // grain
    high_steps = state.failed_ctx // grain
    while high_steps - low_steps > 1:
        mid_steps = (low_steps + high_steps) // 2
        mid_ctx = mid_steps * grain
        reading, failure = _eval_fill_window(
            measure_window,
            mid_ctx,
            state.prev_prompt_rate,
            abort_mib=abort_mib,
            spill_prompt_ratio=spill_prompt_ratio,
        )
        if failure is None and reading is not None:
            state.note_probe_load(reading)
            state.best_ctx = mid_ctx
            state.best_reading = reading
            state.prev_prompt_rate = float(reading["prompt_tok_s"])
            low_steps = mid_steps
        else:
            if failure is not None:
                state.note_probe_load(failure[3])
            state.last_failure = failure
            high_steps = mid_steps
            if failure is not None and failure[0] in MEASUREMENT_FAILURE_CLASSES:
                state.measurement_failed = True
                break


def _build_fill_failure_row(
    state: _FillSearchState,
    *,
    spec_id: str,
    spec_rel: str,
    run_id: str,
    date: str,
    remote_device: RemoteDeviceIdentity,
    model: str,
    revision_or_digest: str,
    grain: int,
    abort_mib: int,
    engine_version: str,
    quant: str,
    licence: str,
) -> dict[str, Any]:
    f_class, f_reason, f_peak, f_ev = state.last_failure or ("load_refused", "no resident window found", None, {})
    return build_linux_failure_row(
        spec_id=spec_id,
        spec_rel=spec_rel,
        run_id=run_id,
        date=date,
        task="generate",
        model=model,
        revision_or_digest=revision_or_digest,
        remote_device=remote_device,
        failure_class=f_class,
        reason=f_reason,
        num_ctx=grain,
        peak_mib=f_peak,
        abort_mib=abort_mib,
        engine_version=engine_version,
        quant=quant,
        licence=licence,
        size=f_ev.get("size"),
        size_vram=f_ev.get("size_vram"),
        offload_fraction=f_ev.get("offload_fraction"),
        cold_load_s=f_ev.get("cold_load_s") if f_ev.get("cold_load_s") is not None else state.first_cold_load_s,
        warm=(
            False
            if (state.any_reloaded or f_ev.get("reloaded"))
            else (f_ev.get("warm") if f_ev.get("warm") is not None else state.first_warm)
        ),
        reloaded=(
            bool(state.any_reloaded or f_ev.get("reloaded"))
            if (state.any_reloaded or f_ev.get("reloaded") is not None)
            else None
        ),
        load_signal=f_ev.get("load_signal"),
        expires_at=f_ev.get("expires_at"),
        load_cap_s=f_ev.get("load_cap_s"),
        last_engine_status=f_ev.get("last_engine_status"),
        load_record=f_ev.get("load_record"),
    )


def _build_fill_success_row(
    state: _FillSearchState,
    best_ctx: int,
    best_reading: Mapping[str, Any],
    *,
    spec_id: str,
    spec_rel: str,
    run_id: str,
    date: str,
    remote_device: RemoteDeviceIdentity,
    model: str,
    revision_or_digest: str,
    abort_mib: int,
    abort_fraction: float,
    engine_version: str,
    quant: str,
    licence: str,
) -> dict[str, Any]:
    decode_tok_s = float(best_reading["decode_tok_s"])
    ttft_ms = float(best_reading["ttft_ms"])
    prompt_tok_s = float(best_reading["prompt_tok_s"])
    peak_mib = int(best_reading["peak_mib"])
    size = int(best_reading["size"])
    size_vram = int(best_reading["size_vram"])
    raw_slots = best_reading.get("slots")
    slots = (
        list(raw_slots)
        if isinstance(raw_slots, list) and len(raw_slots) >= 2
        else [
            {"phase": "warmup", "throughput": decode_tok_s, "latency_ms": ttft_ms, "ttft_ms": ttft_ms},
            {"phase": "repeat", "throughput": decode_tok_s, "latency_ms": ttft_ms, "ttft_ms": ttft_ms},
        ]
    )
    repeats = sum(1 for s in slots if isinstance(s, Mapping) and s.get("phase") == "repeat") or 1
    row: dict[str, Any] = {
        "id": f"{spec_id}/{model}/{quant}/{remote_device.card}-fill/{run_id}",
        "task": "generate",
        "model": {
            "repo_or_tag": model,
            "revision_or_digest": revision_or_digest,
            "quant": quant,
            "licence": licence,
            "size": size,
            "size_vram": size_vram,
        },
        "engine": {"name": "ollama", "version": engine_version},
        "device": remote_device.logical_device,
        "remote_device": remote_device.to_dict(),
        "gpu_resident": True,
        "settings": {
            "thinking_level": "off",
            "num_predict": 1,
            "num_ctx": best_ctx,
            "batch": None,
            "static_shape": None,
            "precision": None,
            "max_resident_ctx": best_ctx,
            "peak_mib": peak_mib,
            "abort_mib": abort_mib,
            "abort_fraction": float(abort_fraction),
            "ttft_ms": ttft_ms,
            "decode_tok_s": decode_tok_s,
            "prompt_tok_s": prompt_tok_s,
        },
        "quality": [],
        "latency": {
            "cold_ms": None,
            "warm_p50_ms": ttft_ms,
            "warm_p95_ms": ttft_ms,
            "throughput": decode_tok_s,
            "throughput_unit": "tok/s",
            "compile_ms": None,
        },
        "artifacts": {"slots": slots},
        "date": date,
        "repeats": repeats,
        "provisional": False,
        "provenance": {"experiment_spec": spec_rel, "run_id": run_id},
        "notes": f"resident up to num_ctx {best_ctx} (peak {peak_mib} MiB < abort {abort_mib} MiB)",
    }
    reloaded = bool(state.any_reloaded or best_reading.get("reloaded"))
    warm = (
        False
        if reloaded
        else (
            state.first_warm
            if state.first_warm is not None
            else (bool(best_reading.get("warm")) if best_reading.get("warm") is not None else False)
        )
    )
    _stamp_load_fields(
        row,
        size=size,
        size_vram=size_vram,
        offload_fraction=best_reading.get("offload_fraction"),
        cold_load_s=(
            state.first_cold_load_s
            if state.first_cold_load_s is not None
            else float(best_reading.get("cold_load_s") or 0.0)
        ),
        warm=warm,
        reloaded=reloaded,
        load_signal=best_reading.get("load_signal"),
        expires_at=best_reading.get("expires_at"),
    )
    stamp_family(row)
    _mark_rig_check(row, remote_device)
    validate_row(row)
    return row


def run_linux_fill_card(
    *,
    spec_id: str,
    spec_rel: str,
    run_id: str,
    date: str,
    remote_device: RemoteDeviceIdentity,
    model: str,
    revision_or_digest: str,
    trained_ctx: int,
    abort_fraction: float,
    grain: int,
    measure_window: Callable[[int], Mapping[str, Any]],
    spill_prompt_ratio: float = 0.5,
    engine_version: str = UNRECORDED,
    quant: str = UNRECORDED,
    licence: str = UNRECORDED,
    model_manager: OllamaModelManager | None = None,
) -> dict[str, Any]:
    """Find the largest resident ``num_ctx`` under ``floor(vram_mib * abort_fraction)`` on Linux CUDA."""

    step_state: dict[str, Any] = {
        "manager": model_manager,
        "quant": quant,
        "loaded_pairs": [],
    }
    step_token = _ACTIVE_LADDER_STEP.set(step_state)
    try:
        abort_mib = compute_abort_mib(remote_device.vram_mib, abort_fraction)
        if grain <= 0 or trained_ctx < grain:
            return build_linux_failure_row(
                spec_id=spec_id,
                spec_rel=spec_rel,
                run_id=run_id,
                date=date,
                task="generate",
                model=model,
                revision_or_digest=revision_or_digest,
                remote_device=remote_device,
                failure_class="ctx_exceeded",
                reason=f"trained_ctx {trained_ctx} is below grain {grain}",
                num_ctx=trained_ctx,
                abort_mib=abort_mib,
                engine_version=engine_version,
                quant=quant,
                licence=licence,
            )
        state = _FillSearchState()
        for candidate in _fill_card_candidates(grain, trained_ctx):
            reading, failure = _eval_fill_window(
                measure_window,
                candidate,
                state.prev_prompt_rate,
                abort_mib=abort_mib,
                spill_prompt_ratio=spill_prompt_ratio,
            )
            if failure is not None or reading is None:
                if failure is not None:
                    state.note_probe_load(failure[3])
                state.last_failure = failure
                state.failed_ctx = candidate
                state.measurement_failed = failure is not None and failure[0] in MEASUREMENT_FAILURE_CLASSES
                break
            state.note_probe_load(reading)
            state.best_ctx = candidate
            state.best_reading = reading
            state.prev_prompt_rate = float(reading["prompt_tok_s"])

        _bisect_fill_window(
            state,
            measure_window,
            grain=grain,
            abort_mib=abort_mib,
            spill_prompt_ratio=spill_prompt_ratio,
        )
        if state.measurement_failed or state.best_ctx is None or state.best_reading is None:
            return _build_fill_failure_row(
                state,
                spec_id=spec_id,
                spec_rel=spec_rel,
                run_id=run_id,
                date=date,
                remote_device=remote_device,
                model=model,
                revision_or_digest=revision_or_digest,
                grain=grain,
                abort_mib=abort_mib,
                engine_version=engine_version,
                quant=quant,
                licence=licence,
            )
        return _build_fill_success_row(
            state,
            state.best_ctx,
            state.best_reading,
            spec_id=spec_id,
            spec_rel=spec_rel,
            run_id=run_id,
            date=date,
            remote_device=remote_device,
            model=model,
            revision_or_digest=revision_or_digest,
            abort_mib=abort_mib,
            abort_fraction=abort_fraction,
            engine_version=engine_version,
            quant=quant,
            licence=licence,
        )
    finally:
        _ACTIVE_LADDER_STEP.reset(step_token)
        _unload_step_models(step_state)


def _build_throughput_row(
    measured: Mapping[str, Any],
    *,
    spec_id: str,
    spec_rel: str,
    run_id: str,
    date: str,
    task: str,
    model: str,
    digest: str,
    remote_device: RemoteDeviceIdentity,
    token_len: int,
    batch: int,
    abort_mib: int,
    engine_version: str,
    task_quant: str,
    task_licence: str,
) -> dict[str, Any]:
    tput = float(measured["throughput"])
    p50 = float(measured["warm_p50_ms"])
    p95 = float(measured.get("warm_p95_ms", p50))
    peak_mib = int(measured["peak_mib"])
    size = int(measured["size"])
    size_vram = int(measured["size_vram"])
    if size_vram < size or peak_mib >= abort_mib:
        reason = (
            f"partial offload ({size_vram} < {size})"
            if size_vram < size
            else f"peak {peak_mib} MiB >= abort_mib {abort_mib} MiB"
        )
        return build_linux_failure_row(
            spec_id=spec_id,
            spec_rel=spec_rel,
            run_id=run_id,
            date=date,
            task=task,
            model=model,
            revision_or_digest=digest,
            remote_device=remote_device,
            failure_class="oom",
            reason=reason,
            batch=batch,
            token_length=token_len,
            peak_mib=peak_mib,
            abort_mib=abort_mib,
            engine_version=engine_version,
            quant=task_quant,
            licence=task_licence,
            size=size,
            size_vram=size_vram,
        )
    raw_slots = measured.get("slots")
    slots = (
        list(raw_slots)
        if isinstance(raw_slots, list) and len(raw_slots) >= 2
        else [
            {"phase": "warmup", "throughput": tput, "latency_ms": p50},
            {"phase": "repeat", "throughput": tput, "latency_ms": p50},
        ]
    )
    repeats = sum(1 for s in slots if isinstance(s, Mapping) and s.get("phase") == "repeat") or 1
    get_spec = _lc_attr("get_throughput_input_spec", None)
    input_spec = get_spec(model, token_len) if callable(get_spec) else None
    row_settings: dict[str, Any] = {
        "thinking_level": None,
        "num_predict": None,
        "num_ctx": None,
        "batch": batch,
        "static_shape": f"{batch}x{token_len}",
        "precision": "fp16",
        "prompt_tokens": input_spec["prompt_tokens"] if input_spec is not None else token_len,
        "prompt_token_method": (
            input_spec["prompt_token_method"] if input_spec is not None else "word_approx_1to1"  # noqa: S105
        ),
        "peak_mib": peak_mib,
        "abort_mib": abort_mib,
    }
    if input_spec is not None:
        row_settings["prompt_tokens_with_special"] = input_spec["prompt_tokens_with_special"]
        row_settings["input_fixture_sha256"] = input_spec["input_fixture_sha256"]
    row: dict[str, Any] = {
        "id": f"{spec_id}/{task}/{model}/{task_quant}/{remote_device.card}/l{token_len}-b{batch}/{run_id}",
        "task": task,
        "model": {
            "repo_or_tag": model,
            "revision_or_digest": digest,
            "quant": task_quant,
            "licence": task_licence,
            "size": size,
            "size_vram": size_vram,
        },
        "engine": {"name": "ollama", "version": engine_version},
        "device": remote_device.logical_device,
        "remote_device": remote_device.to_dict(),
        "gpu_resident": True,
        "settings": row_settings,
        "quality": [],
        "latency": {
            "cold_ms": None,
            "warm_p50_ms": p50,
            "warm_p95_ms": p95,
            "throughput": tput,
            "throughput_unit": "items/s",
            "compile_ms": None,
        },
        "artifacts": {"slots": slots},
        "date": date,
        "repeats": repeats,
        "provisional": False,
        "provenance": {"experiment_spec": spec_rel, "run_id": run_id},
    }
    _stamp_load_fields(row, size=size, size_vram=size_vram)
    stamp_family(row)
    _mark_rig_check(row, remote_device)
    validate_row(row)
    return row


def run_linux_throughput_ladder(
    *,
    spec_id: str,
    spec_rel: str,
    run_id: str,
    date: str,
    remote_device: RemoteDeviceIdentity,
    models_by_task: Mapping[str, tuple[str, str]],
    measure_batch: Callable[..., Mapping[str, Any]],
    tasks: tuple[str, ...] = THROUGHPUT_TASKS,
    batch_sizes: tuple[int, ...] = THROUGHPUT_BATCH_SIZES,
    token_lengths: tuple[int, ...] = (510,),
    abort_fraction: float = 0.90,
    engine_version: str = UNRECORDED,
    quant: str = UNRECORDED,
    licence: str = UNRECORDED,
    on_progress: Callable[[list[dict[str, Any]]], None] | None = None,
    meta_by_task: Mapping[str, tuple[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Sweep embed, rerank, and NLI throughput across token lengths and batch sizes 1, 8, and 32 on Linux CUDA."""

    abort_mib = compute_abort_mib(remote_device.vram_mib, abort_fraction)
    rows: list[dict[str, Any]] = _ProgressRows(on_progress)
    for task in tasks:
        model, digest = models_by_task[task]
        task_quant, task_licence = meta_by_task.get(task, (quant, licence)) if meta_by_task else (quant, licence)
        for token_len in token_lengths:
            for batch in batch_sizes:
                try:
                    try:
                        measured = measure_batch(task, batch, token_length=token_len)
                    except TypeError:
                        measured = measure_batch(task, batch)
                except LinuxShapeFailure as exc:
                    rows.append(
                        build_linux_failure_row(
                            spec_id=spec_id,
                            spec_rel=spec_rel,
                            run_id=run_id,
                            date=date,
                            task=task,
                            model=model,
                            revision_or_digest=digest,
                            remote_device=remote_device,
                            failure_class=exc.failure_class,
                            reason=exc.reason,
                            batch=batch,
                            token_length=token_len,
                            peak_mib=exc.peak_mib,
                            abort_mib=abort_mib,
                            engine_version=engine_version,
                            quant=task_quant,
                            licence=task_licence,
                        )
                    )
                    continue
                rows.append(
                    _build_throughput_row(
                        measured,
                        spec_id=spec_id,
                        spec_rel=spec_rel,
                        run_id=run_id,
                        date=date,
                        task=task,
                        model=model,
                        digest=digest,
                        remote_device=remote_device,
                        token_len=token_len,
                        batch=batch,
                        abort_mib=abort_mib,
                        engine_version=engine_version,
                        task_quant=task_quant,
                        task_licence=task_licence,
                    )
                )
    return rows
