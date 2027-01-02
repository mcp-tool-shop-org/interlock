"""Fill-card exceptions, settle waits, prediction bounds, supervisor resume, and row builder."""

from __future__ import annotations

from typing import Any

from interlock.adapters.base import AdapterError
from interlock.adapters.ollama import UNLOAD_TIMEOUT_NOTE, url_for
from interlock.families import stamp_family
from interlock.guards import GuardError
from interlock.harness.e5 import (
    Observation,
    baseline_is_spilling,
    floor_confirm_shared,
    shared_deltas,
)
from interlock.harness.fill_preflight import (
    _MIB,
    _PRE_CALL_POLL_S,
    _SETTLE_STEP_S,
    ABORT_ERROR,
    INCONCLUSIVE,
    PREDICTED_OVER,
    UNLOAD_SETTLE_S,
    UNRECORDED,
    UNSETTLED,
    FillSeams,
    _optional_int,
)
from interlock.ollama_supervisor import SupervisorStop, retry_budget
from interlock.receipt import validate_row


class _WindowOver(Exception):
    """The sampler reached abort_mib while this window was in flight."""


class _CountRefused(Exception):
    """The cold re-count of a confirmation prefix disagreed with the search."""


class _NoBound(Exception):
    """The next window has no share that can be trusted, so it is not loaded."""


class _UnloadTimeout(Exception):
    """The unload did not return. The model may still be resident."""


class _Repairable(Exception):
    """A transport, timeout, or 5xx. The supervisor hears about it between steps."""

    def __init__(self, kind: str, error: str) -> None:
        super().__init__(error)
        self.kind = kind
        self.error = error


class _Unsettled(Exception):
    """The card did not settle. The model is inconclusive, not a margin ceiling."""

    def __init__(self, error: str) -> None:
        super().__init__(error)
        self.error = error


class _LoadLinesMissing(Exception):
    """This model's first load did not write the lines the row gates on."""


def _refuse_confirm_num_predict(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"confirm_num_predict must be a whole number of at least 1, not {value!r}")
    return value


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) and value.strip() else UNRECORDED


def _count_leaves_loaded(keep_alive: object) -> bool:
    if keep_alive is None:
        return True
    if keep_alive == 0:
        return False
    return not (isinstance(keep_alive, str) and keep_alive.strip().lower() in {"0", "0s", "0m", "0h"})


def _prompt_method(fit: str) -> str:
    return "prompt_eval_count" if fit == "exact" else "prompt_eval_count (shortest prefix at or above)"


def _ollama(adapters: dict):
    try:
        return adapters["ollama"]
    except (KeyError, TypeError) as exc:
        raise GuardError("REFUSED: fill-card needs an ollama adapter") from exc


def _blank_latency(throughput: float | None) -> dict:
    return {
        "cold_ms": None,
        "warm_p50_ms": None,
        "warm_p95_ms": None,
        "throughput": throughput,
        "throughput_unit": "tok/s" if throughput is not None else None,
        "compile_ms": None,
    }


def _residency(models: object, name: str) -> tuple[bool, int | None, int | None]:
    if not isinstance(models, list):
        return False, None, None
    for item in models:
        if not isinstance(item, dict):
            continue
        label = item.get("name") or item.get("model")
        if not isinstance(label, str) or (label != name and not label.startswith(name + ":")):
            continue
        size, vram = item.get("size"), item.get("size_vram")
        if isinstance(size, bool) or isinstance(vram, bool):
            return False, None, None
        if not isinstance(size, int) or not isinstance(vram, int):
            return False, None, None
        return size == vram, size, vram
    return False, None, None


def _over(peak: int | None) -> Observation:
    return Observation(False, peak, error=ABORT_ERROR)


def _measured_points(measured: list[tuple[int, int]]) -> list[tuple[int, int]]:
    points: list[tuple[int, int]] = []
    for seen, mib in measured:
        if points and points[-1][0] == seen:
            points[-1] = (seen, mib)
        else:
            points.append((seen, mib))
    return points


def _one_window_mib(reading: int, ctx_1: int, baseline: int, weights_mib: int, ctx: int) -> int | None:
    if ctx_1 <= 0:
        return None
    share = reading - baseline - weights_mib
    if share <= 0:
        return None
    extra = share * (ctx - ctx_1)
    return reading + (extra + ctx_1 - 1) // ctx_1


def _weights_mib(adapter, model: str) -> int | None:
    reader = getattr(adapter, "tag_size", None)
    if not callable(reader):
        return None
    size = reader(model, "5090")
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        return None
    return (size + _MIB - 1) // _MIB


def _settled_card(seams: FillSeams, abort_mib: int) -> int | None:
    waited = 0.0
    reading: int | None = None
    while True:
        try:
            reading = _optional_int(seams.card_mib())
        except Exception:
            reading = None
        if reading is not None and reading < abort_mib:
            return reading
        if waited >= UNLOAD_SETTLE_S:
            return reading
        seams.sleep(_SETTLE_STEP_S)
        waited += _SETTLE_STEP_S


def _read_dedicated(read) -> int | None:
    try:
        return _optional_int(read())
    except Exception:
        return None


def wait_for_dedicated(
    read, sleep, clock, *, expected: int, tolerance_mib: int, timeout_s: float
) -> tuple[int | None, str | None]:
    start = clock()
    last: int | None = None
    while True:
        reading = _read_dedicated(read)
        if reading is not None:
            last = reading
            if abs(reading - expected) <= tolerance_mib:
                return reading, None
        if clock() - start >= timeout_s:
            return last, UNSETTLED
        sleep(_PRE_CALL_POLL_S)


def wait_until_stable(
    read, sleep, clock, *, tolerance_mib: int, timeout_s: float, first: int | None
) -> tuple[int | None, str | None]:
    start = clock()
    previous = first
    last = first
    while True:
        reading = _read_dedicated(read)
        if reading is not None and previous is not None and abs(reading - previous) <= tolerance_mib:
            return reading, None
        if reading is not None:
            previous = reading
            last = reading
        if clock() - start >= timeout_s:
            return last, UNSETTLED
        sleep(_PRE_CALL_POLL_S)


def _attach_pre_calls(row: dict, pre_calls: list, *, key: str = "pre_call_dedicated_mib") -> None:
    calls = row.get("settings", {}).get("search_calls")
    if not pre_calls or not calls:
        return
    queue = list(pre_calls)
    paired = []
    for call in calls:
        if len(call) >= 6 and call[5] == PREDICTED_OVER:
            continue
        if not queue:
            break
        item = queue[0]
        if item["kind"] != call[0] or item["ctx"] != call[1]:
            continue
        queue.pop(0)
        recorded = {
            "kind": item["kind"],
            "ctx": item["ctx"],
            "mib": item["mib"],
            "resident_ctx": item["resident_ctx"],
            "unloaded": item["unloaded"],
        }
        if "count_ran" in item:
            recorded["count_ran"] = bool(item["count_ran"])
        paired.append(recorded)
    if paired:
        row["settings"][key] = paired


def _predict_mib(measured: list[tuple[int, int]], ctx: int) -> int | None:
    points = _measured_points(measured)
    if len(points) < 2:
        return None
    (left_ctx, left_mib), (right_ctx, right_mib) = points[-2], points[-1]
    span = right_ctx - left_ctx
    if span == 0:
        return None
    rise = right_mib - left_mib
    steps = ctx - right_ctx
    if steps == 0:
        return right_mib
    if rise > 0 and steps > 0:
        return right_mib + (rise * steps + span - 1) // span
    return right_mib + (rise * steps) // span


def _stuck_note(ctx: int | None, reading: int | None) -> str:
    window = "the window" if ctx is None else str(ctx)
    if reading is None:
        return f"{window} had no card reading after the unload"
    return f"{window} stayed at {reading} MiB after the unload"


def _sync_restarts(supervisor, marker) -> None:
    if supervisor is None or marker is None:
        return
    reason = getattr(supervisor, "restarts_disabled", None)
    if reason:
        marker.note_restart_disabled(reason)
    have = marker.restart_records()
    for record in supervisor.restarts:
        data = record.as_dict()
        if data not in have:
            marker.note_restart(data)
            have.append(data)


def _strip_measurement(row: dict) -> None:
    settings = row.setdefault("settings", {})
    for key in (
        "limit",
        "search_calls",
        "prompt_tokens",
        "prompt_token_method",
        "prompt_token_search",
        "prompt_token_cold",
        "dedicated_mib",
        "aborted_windows",
        "after_unload_mib",
        "predicted_over",
        "weights_mib",
        "one_window_bound",
        "slope_predictions",
        "window_gates",
        "pre_call_dedicated_mib",
        "pre_count_dedicated_mib",
        "decode_reason",
    ):
        settings.pop(key, None)
    for key in ("max_resident_ctx", "peak_mib", "ttft_ms", "decode_tok_s", "prompt_tok_s", "shared_mib"):
        settings[key] = None
    row.pop("gpu_resident", None)
    row["latency"] = _blank_latency(None)
    row["aborted"] = True


def _stamp_restarts(rows: list[dict], marker) -> None:
    records = marker.restart_records() if marker is not None else []
    if not records:
        return
    for row in rows:
        row.setdefault("settings", {})["ollama_restarts"] = records
        validate_row(row)


def _join(reason: str, extra: str) -> str:
    if extra:
        return f"{reason}. {extra}" if reason else extra
    return reason


def _resume_fill(supervisor, marker, entry, repair, spec, retries, row) -> str | None:
    if supervisor is None or not repair:
        return None
    kind, error = repair[-1]
    model = entry["model"]
    try:
        decision = supervisor.after_failure(url_for("5090"), model=model, kind=kind)
    except SupervisorStop as exc:
        _sync_restarts(supervisor, marker)
        marker.note_failure(model, error)
        row["notes"] = _join(str(exc), row.get("notes") or "")
        _strip_measurement(row)
        return "stop"
    _sync_restarts(supervisor, marker)
    marker.note_failure(model, error)
    if decision.action != "restarted" or decision.record is None:
        row["notes"] = _join(decision.note or error, row.get("notes") or "")
        _strip_measurement(row)
        return "stop"
    used = retries.get(model, 0)
    if used < retry_budget(spec):
        retries[model] = used + 1
        return "retry"
    if INCONCLUSIVE not in (row.get("notes") or ""):
        row["notes"] = _join(INCONCLUSIVE, row.get("notes") or "")
    _strip_measurement(row)
    return "next"


def _unload(adapter, model: str, *, quiet: bool = True) -> str | None:
    try:
        adapter.unload(model, "5090")
    except AdapterError as exc:
        if str(exc) == UNLOAD_TIMEOUT_NOTE:
            return UNLOAD_TIMEOUT_NOTE
        if quiet:
            return None
        raise
    except Exception:
        if quiet:
            return None
        raise
    return None


def _demote_unchecked_baseline(found) -> None:
    found.max_ctx = None
    found.reason = f"{INCONCLUSIVE}: the baseline may be spilling"
    found.peak_mib = None
    found.tok_s = None
    found.ttft_ms = None
    found.prompt_tok_s = None
    found.shared_mib = None
    found.dedicated_delta = None
    found.calls = [
        (call[0], call[1], call[2], call[3], call[4], "baseline spilling")
        if len(call) > 5 and call[5] == "confirmed"
        else call
        for call in found.calls
    ]


def _apply_spill_baseline(found, host: dict, idle) -> dict:
    floor = floor_confirm_shared(found.calls)
    idle_mib = idle if isinstance(idle, int) and not isinstance(idle, bool) else None
    fields = {
        "idle_shared_mib": idle_mib,
        "baseline_ctx": None if floor is None else floor[0],
        "baseline_shared_mib": None if floor is None else floor[1],
        "baseline_prompt_tok_s": None if floor is None else floor[2],
        "cuda_host_model_mib": host.get("model"),
        "cuda_host_compute_mib": host.get("compute"),
        "cuda_host_output_mib": host.get("output"),
        "cuda_host_sum_mib": host.get("sum"),
        "shared_delta_mib": [] if floor is None else shared_deltas(found.calls, floor[1]),
    }
    if floor is None or idle_mib is None or host.get("sum") is None:
        fields["baseline_check"] = "spilling"
        _demote_unchecked_baseline(found)
        return fields
    spilling = baseline_is_spilling(idle_mib, floor[1], host["sum"])
    fields["baseline_check"] = "spilling" if spilling else "ok"
    if spilling:
        _demote_unchecked_baseline(found)
    return fields


def _attach_row_measurements(
    settings: dict[str, Any],
    *,
    found,
    aborted_windows: list[int] | None,
    after_unload: list[tuple[int | None, int | None]] | None,
    predicted_over: list[int] | None,
    weights_mib: int | None,
    one_window_bound: list[tuple[int, int]] | None,
    slope_predictions: list[dict] | None,
    prompt_meta: tuple[int, str, int, int] | None,
    dedicated: int | None,
) -> None:
    if found is not None:
        settings["limit"] = found.limit
        settings["search_calls"] = [list(call) for call in found.calls]
        if found.dedicated_delta is not None:
            settings["dedicated_delta_mib"] = found.dedicated_delta
        if found.gates:
            settings["window_gates"] = [dict(item) for item in found.gates]
    if aborted_windows:
        settings["aborted_windows"] = list(aborted_windows)
    if after_unload:
        settings["after_unload_mib"] = [{"ctx": ctx, "mib": mib} for ctx, mib in after_unload]
    if predicted_over:
        settings["predicted_over"] = list(predicted_over)
    if weights_mib is not None:
        settings["weights_mib"] = weights_mib
    if one_window_bound:
        settings["one_window_bound"] = [{"ctx": ctx, "mib": mib} for ctx, mib in one_window_bound]
    if slope_predictions:
        settings["slope_predictions"] = [dict(item) for item in slope_predictions]
    if prompt_meta is not None:
        settings["prompt_tokens"] = prompt_meta[0]
        settings["prompt_token_method"] = prompt_meta[1]
        settings["prompt_token_search"] = prompt_meta[2]
        settings["prompt_token_cold"] = prompt_meta[3]
    if dedicated is not None:
        settings["dedicated_mib"] = dedicated


def _attach_row_preflight(settings: dict[str, Any], provenance: dict[str, Any], preflight: dict | None) -> None:
    if not isinstance(preflight, dict):
        return
    settings["adapter_instance"] = preflight["instance"]
    settings["adapter_match_dedicated_mib"] = preflight["dedicated_mib"]
    settings["adapter_match_nvidia_mib"] = preflight["nvidia_mib"]
    settings["preflight_shared_mib"] = preflight["shared_mib"]
    settings["preflight_driver_cuda"] = preflight["driver_cuda"]
    settings["log_source"] = preflight["log_source"]
    settings["exe_source"] = preflight["exe_source"]
    settings["config_flash_attention"] = preflight.get("flash_attention")
    settings["config_kv_cache_type"] = preflight.get("kv_cache_type")
    provenance["git_sha"] = preflight["git_sha"]
    provenance["clean_tree"] = preflight["clean_tree"] is True


def _row(
    spec: dict,
    entry: dict,
    *,
    grant: str | None,
    spec_rel: str,
    run_id: str,
    date: str,
    notes: str,
    aborted: bool,
    version: str,
    driver: str,
    cuda: str,
    baseline: int | None,
    quant: str | None = None,
    default_ctx: int | None = None,
    flash: str = UNRECORDED,
    kv: str = UNRECORDED,
    ggml: str = UNRECORDED,
    found=None,
    prompt_meta: tuple[int, str, int, int] | None = None,
    size_meta: tuple[int, int, bool] | None = None,
    dedicated: int | None = None,
    aborted_windows: list[int] | None = None,
    sample_ms: int | None = None,
    after_unload: list[tuple[int | None, int | None]] | None = None,
    predicted_over: list[int] | None = None,
    weights_mib: int | None = None,
    one_window_bound: list[tuple[int, int]] | None = None,
    slope_predictions: list[dict] | None = None,
    default_context: str = UNRECORDED,
    backend_library: str = UNRECORDED,
    server_reason: str | None = None,
    ggml_reason: str | None = None,
    runner_pid: int | None = None,
    preflight: dict | None = None,
    flash_attn: str | None = None,
) -> dict:
    num_predict = _refuse_confirm_num_predict(spec.get("confirm_num_predict", 1))
    decode = None if found is None else found.tok_s
    decode_reason = None
    if num_predict <= 1:
        decode = None
        decode_reason = f"decode not measured: num_predict {num_predict}"
    settings: dict[str, Any] = {
        "thinking_level": None,
        "num_predict": num_predict,
        "num_ctx": default_ctx,
        "batch": None,
        "static_shape": None,
        "precision": None,
        "grant": grant,
        "max_resident_ctx": None if found is None else found.max_ctx,
        "peak_mib": None if found is None else found.peak_mib,
        "ttft_ms": None if found is None else found.ttft_ms,
        "decode_tok_s": decode,
        "prompt_tok_s": None if found is None else found.prompt_tok_s,
        "shared_mib": None if found is None else found.shared_mib,
        "idle_baseline_mib": baseline,
        "ollama_version": version,
        "cuda_backend": cuda,
        "digest": entry["revision_or_digest"],
        "quantization": quant or entry.get("quant") or UNRECORDED,
        "flash_attention": flash,
        "kv_cache_type": kv,
        "nvidia_driver": driver,
        "ggml_cuda_sha": ggml,
        "default_context": default_context,
        "backend_library": backend_library,
        "shift": spec.get("shift"),
        "truncate": spec.get("truncate"),
    }
    optional_meta = (
        ("decode_reason", decode_reason),
        ("server_facts_reason", server_reason),
        ("ggml_cuda_reason", ggml_reason),
        ("flash_attn", flash_attn.strip() if isinstance(flash_attn, str) and flash_attn.strip() else None),
        ("runner_pid", runner_pid),
        ("sample_ms", sample_ms),
    )
    for k, v in optional_meta:
        if v is not None:
            settings[k] = v
    _attach_row_measurements(
        settings,
        found=found,
        aborted_windows=aborted_windows,
        after_unload=after_unload,
        predicted_over=predicted_over,
        weights_mib=weights_mib,
        one_window_bound=one_window_bound,
        slope_predictions=slope_predictions,
        prompt_meta=prompt_meta,
        dedicated=dedicated,
    )
    provenance: dict[str, Any] = {"experiment_spec": spec_rel, "run_id": run_id}
    _attach_row_preflight(settings, provenance, preflight)
    model_doc: dict[str, Any] = {
        "repo_or_tag": entry["model"],
        "revision_or_digest": entry["revision_or_digest"],
        "quant": quant or entry.get("quant") or UNRECORDED,
        "licence": entry.get("licence") or UNRECORDED,
    }
    if size_meta is not None:
        model_doc["size"] = size_meta[0]
        model_doc["size_vram"] = size_meta[1]
    latency = _blank_latency(decode)
    if decode_reason:
        latency["throughput_reason"] = decode_reason
    row: dict[str, Any] = {
        "id": f"{spec['id']}/{entry['model']}/{run_id}",
        "task": "generate",
        "model": model_doc,
        "engine": {"name": "ollama", "version": version},
        "device": "5090",
        "settings": settings,
        "quality": [],
        "latency": latency,
        "date": date,
        "repeats": 1,
        "provisional": True,
        "provenance": provenance,
        "notes": notes,
    }
    if size_meta is not None:
        row["gpu_resident"] = size_meta[2]
    if aborted:
        row["aborted"] = True
    stamp_family(row)
    validate_row(row)
    return row


def _preflight_row(spec, entry, *, grant, spec_rel, run_id, date, notes, record) -> dict:
    return _row(
        spec,
        entry,
        grant=grant,
        spec_rel=spec_rel,
        run_id=run_id,
        date=date,
        notes=notes,
        aborted=True,
        version=UNRECORDED,
        driver=UNRECORDED,
        cuda=str(record.get("driver_cuda") or UNRECORDED),
        baseline=record.get("nvidia_mib") if isinstance(record.get("nvidia_mib"), int) else None,
        flash=str(record.get("flash_attention") or UNRECORDED),
        kv=str(record.get("kv_cache_type") or UNRECORDED),
        ggml=str(record.get("ggml_sha") or UNRECORDED),
        preflight=record,
    )
