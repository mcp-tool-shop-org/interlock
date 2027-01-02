"""Schedule, prompt-building, cache, evidence, and summary helpers for the experiment runner."""

from __future__ import annotations

import datetime
import os
import re
import shutil
import stat
import sys
from pathlib import Path
from typing import Any

from interlock.adapters.base import (
    COMPILE_REJECTED_CODE,
    COMPILER_MESSAGE_MARKER,
    AdapterError,
    CompileRejected,
    NativeBinaryRejected,
    StepRequest,
    compile_rejected_error,
)
from interlock.adapters.ollama import COUNT_TIMEOUT_NOTE
from interlock.devices import CARD_5090
from interlock.guards import (
    HEARTBEAT_ENV,
    GuardError,
    WatchdogOptOut,
    assess_step,
    require_card_empty,
    require_heartbeat,
    resolve_pinned_model_ref,
)
from interlock.harness.count_budget import roster_timeout
from interlock.harness.e5 import SearchError, fit_prompt, fit_prompt_words
from interlock.harness.runner_dry import RunnerError, _compile_ceiling
from interlock.harness.steady import SlotStream, warmup_trace
from interlock.harness.timing import Slot, TimingError, aba_call, schedule, schedule_aba, summarize
from interlock.ollama_supervisor import failure_kind
from interlock.paths import configured, guard_delete_target, safe_rmtree, validate_segment

PASSTHROUGH = (
    "thinking_level",
    "num_predict",
    "num_ctx",
    "batch",
    "static_shape",
    "precision",
    "keep_alive",
    "prompt",
    "shift",
    "truncate",
    "dynamic_shape",
    "temperature",
    "quant",
    "hf_cache",
    "compile_config",
    "cold_copy",
)
SENSOR_KEYS = ("gpu_temp_c", "sm_clock_mhz", "power_w", "shared_mib", "dedicated_mib")
CALL_CEILING_DEFAULT = 600.0
DELETE_FAILURES_KEPT = 10
STOP_SUFFIX = ".stop"

# Keep imported helper referenced for callers that re-export through runner.py.
_CEILING_REEXPORT = _compile_ceiling


def _ollama_repair_kind(supervisor, arm: dict, error: str) -> str | None:
    """A transport, timeout, or 5xx on an Ollama arm. Other engines are unchanged."""

    if supervisor is None or arm.get("engine") != "ollama":
        return None
    return failure_kind(error)


def hang_error(error: str | None) -> bool:
    """A 60 s hang. The call was stuck and the run stopped watching."""

    return isinstance(error, str) and error.lower().startswith("hang:")


def device_lost_error(error: str | None) -> bool:
    """A driver reset. A hang is not a device loss."""

    if not isinstance(error, str) or not error or hang_error(error):
        return False
    text = error.lower()
    return "ze_result_error_device_lost" in text or "device_lost" in text or "device lost" in text


def native_binary_rejected_error(error: str | None) -> bool:
    """The device refused the compiled binary at execute (ruling #33)."""

    if not isinstance(error, str) or not error or hang_error(error):
        return False
    text = error.lower()
    return "ze_result_error_invalid_native_binary" in text or "0x7800000f" in text


def _call_ceiling(spec: dict) -> float:
    """The per-call ceiling C (ruling #36a). The cold call gets the ceiling."""

    value = spec.get("call_ceiling_s")
    if value is None:
        return CALL_CEILING_DEFAULT
    return float(value)


def _call_bound(slot: Slot, cold_call_s: float | None, ceiling: float) -> float:
    """The slot's per-call bound: the ceiling for a cold, else ``max(60 s, 3 x cold_call_s)``."""

    if slot.phase == "cold" or cold_call_s is None:
        return ceiling
    return min(ceiling, max(60.0, 3.0 * cold_call_s))


def _finish_slot_probe(probe, adapter) -> dict | None:
    """The slot's min/max/mean, after the final reading."""

    if probe is None:
        return None
    summary = probe.close()
    if getattr(adapter, "_slot_probe", None) is probe:
        adapter._slot_probe = None
    return summary


def _cpu_sample():
    """The system CPU load and frequency at a slot edge. ``unrecorded`` when psutil is absent."""

    runner_mod = sys.modules.get("interlock.harness.runner")
    psutil_mod = getattr(runner_mod, "psutil", None) if runner_mod is not None else None
    if psutil_mod is None:
        return "unrecorded"
    try:
        percent = psutil_mod.cpu_percent(interval=0.2)
        freq = psutil_mod.cpu_freq()
        mhz = getattr(freq, "current", None)
        return {
            "cpu_percent": percent,
            "cpu_freq_mhz": mhz if mhz is not None else "unrecorded",
        }
    except Exception:  # pragma: no cover
        return "unrecorded"


def _cpu_percent_max(records: list[dict], arm_id: str):
    """The max sampled CPU percent across an arm's slots, or ``unrecorded``."""

    values = []
    for row in records:
        if row["step_id"] != arm_id:
            continue
        cpu = row.get("cpu") or {}
        for side in ("slot_start", "slot_end"):
            sample = cpu.get(side)
            if isinstance(sample, dict) and isinstance(sample.get("cpu_percent"), (int, float)):
                values.append(sample["cpu_percent"])
    return max(values) if values else "unrecorded"


def _label(slot: Slot) -> str:
    if slot.phase == "cold":
        return f"{slot.step_id} cold"
    return f"{slot.step_id} {slot.phase} {slot.round_index}"


def _shape_key(arm: dict) -> tuple:
    """The capability scope: model x device x static shape (batch and length)."""

    return (arm["model"], arm["device"], arm.get("batch"), arm.get("static_shape"))


def _is_rejection(exc: BaseException, error: str, arm: dict, executed_ok: set[tuple]) -> bool:
    """The native-binary capability bound. All four conditions, or the error aborts."""

    if arm["device"] != "NPU":
        return False
    if not isinstance(exc, NativeBinaryRejected):
        return False
    if not native_binary_rejected_error(error):
        return False
    return _shape_key(arm) not in executed_ok


def _is_compile_rejection(exc: BaseException, error: str, arm: dict) -> bool:
    """The compile-rejected capability bound (ruling on #36)."""

    if arm["device"] != "NPU":
        return False
    if not isinstance(exc, CompileRejected):
        return False
    return compile_rejected_error(error)


def compiler_message(error: str) -> str | None:
    """The compiler's own words: the text after ``Compiler returned msg:``, on one line."""

    _, marker, tail = error.partition(COMPILER_MESSAGE_MARKER)
    if not marker:
        return None
    parts = [line.strip() for line in tail.lstrip(": \t").splitlines()]
    text = " ".join(part for part in parts if part)
    return text or None


def _compile_rejection_evidence(
    arm: dict, error: str, failed_s: float | None, run_id: str, env: dict
) -> dict:
    return {
        "compiler_message": compiler_message(error),
        "code": COMPILE_REJECTED_CODE,
        "npu_driver": env.get("npu_firmware") or "unrecorded",
        "openvino": env.get("openvino") or "unrecorded",
        "time_to_failure_s": failed_s,
        "run_id": run_id,
        "shape": {"batch": arm.get("batch"), "static_shape": arm.get("static_shape")},
    }


def _compile_timeout_evidence(arm: dict, info: dict, run_id: str, env: dict) -> dict:
    peak = info.get("peak_working_set_gb")
    return {
        "elapsed_s": info["elapsed_s"],
        "ceiling_s": info["ceiling_s"],
        "peak_working_set_gb": None if peak is None else round(peak, 2),
        "npu_driver": env.get("npu_firmware") or "unrecorded",
        "openvino": env.get("openvino") or "unrecorded",
        "run_id": run_id,
        "shape": {"batch": arm.get("batch"), "static_shape": arm.get("static_shape")},
    }


def _rejection_evidence(
    arm: dict, error: str, compile_s: float | None, cache_dirs: dict[str, Path], run_id: str, env: dict
) -> dict:
    cache_dir = cache_dirs.get(arm["id"])
    blob_bytes = None
    cache_rel = None
    if cache_dir is not None and cache_dir.is_dir():
        blob_bytes = sum(path.stat().st_size for path in cache_dir.rglob("*") if path.is_file())
        cache_rel = f"compile-cache/{run_id}/{arm['id']}"
    match = re.search(r"0x[0-9a-fA-F]+", error)
    return {
        "error": error,
        "code": match.group(0) if match else None,
        "npu_driver": env.get("npu_firmware") or "unrecorded",
        "shape": {"batch": arm.get("batch"), "static_shape": arm.get("static_shape")},
        "compile_cache_dir": cache_rel,
        "blob_bytes": blob_bytes,
        "compile_ms": None if compile_s is None else compile_s * 1000,
    }


def _reported_outcome(result) -> str | None:
    resolved = result.resolved
    if not isinstance(resolved, dict):
        return None
    outcome = resolved.get("outcome")
    if outcome in ("device_lost", "not run"):
        return outcome
    return None


def _slots(spec: dict, arm_ids: list[str] | None = None) -> list[Slot]:
    order = spec.get("order", "interleaved")
    if order == "blocked" and arm_ids is None:
        return [slot for _block_id, _ids, block_slots in _block_plan(spec) for slot in block_slots]
    if order == "aba":
        return schedule_aba(spec["pairs"], warmups=spec["warmups"], repeats=spec["repeats"])
    ids = arm_ids if arm_ids is not None else [arm["id"] for arm in spec["arms"]]
    return schedule(ids, warmups=spec["warmups"], repeats=spec["repeats"])


def _drift_id(arm_id: str) -> str:
    return f"{arm_id}-drift"


def _drift_arms(spec: dict) -> dict[str, dict]:
    drift = spec.get("drift_block")
    if not drift:
        return {}
    by_id = {arm["id"]: arm for arm in spec["arms"]}
    return {
        _drift_id(arm_id): {**by_id[arm_id], "id": _drift_id(arm_id), "drift_of": arm_id}
        for arm_id in drift["arms"]
    }


def _block_plan(spec: dict) -> list[tuple[str, list[str], list[Slot]]]:
    plan = [(block["id"], list(block["arms"]), _slots(spec, list(block["arms"]))) for block in spec["blocks"]]
    drift = spec.get("drift_block")
    if drift:
        ids = [_drift_id(arm_id) for arm_id in drift["arms"]]
        warm = schedule(ids, warmups=max(1, spec["warmups"]), repeats=drift["repeats"])
        plan.append((drift["id"], ids, [slot for slot in warm if slot.phase != "cold"]))
    return plan


def _request(
    arm: dict,
    spec: dict,
    spec_rel: str,
    cache_dir: Path | None,
    adapter,
    prompt_cache: dict[str, tuple[str, int, str | None, int | None, int | None]],
    bound_s: float | None = None,
) -> StepRequest:
    settings = {key: arm.get(key) for key in PASSTHROUGH}
    if not settings.get("prompt"):
        prompt = _dataset_prompt(arm, spec, adapter, prompt_cache)
        if prompt is not None:
            settings["prompt"] = prompt
    settings["prefix_caching"] = arm.get("prefix_caching", spec.get("prefix_caching"))
    settings["spec"] = spec_rel
    settings["compile_cache"] = spec.get("compile_cache")
    if cache_dir is not None:
        settings["compile_cache_dir"] = str(cache_dir)
    if bound_s is not None:
        settings["call_timeout_s"] = bound_s
    model = (
        resolve_pinned_model_ref(arm["model"], arm.get("revision_or_digest"))
        if arm["engine"] == "openvino"
        else arm["model"]
    )
    return StepRequest(
        step_id=arm["id"],
        task=arm["task"],
        model=model,
        device=arm["device"],
        engine=arm["engine"],
        settings=settings,
    )


def _salted(arm: dict, salts: dict[str, int], request: StepRequest) -> StepRequest:
    if arm.get("prompt_salt") != "per_call":
        return request
    salts["_run"] = salts.get("_run", 0) + 1
    salts[arm["id"]] = salts["_run"]
    settings = dict(request.settings)
    settings["prompt"] = f"[{salts['_run']}] " + str(settings.get("prompt") or "")
    return StepRequest(
        step_id=request.step_id,
        task=request.task,
        model=request.model,
        device=request.device,
        engine=request.engine,
        settings=settings,
    )


def _record(
    slot: Slot,
    result,
    bound_s: float | None = None,
    cold_call_s: float | None = None,
    cpu: dict | None = None,
    sample: dict | None = None,
) -> dict:
    sensors = None
    if isinstance(result.sensors, dict):
        sensors = {key: result.sensors.get(key) for key in SENSOR_KEYS if key in result.sensors}
    return {
        "step_id": slot.step_id,
        "phase": slot.phase,
        "round": slot.round_index,
        "role": slot.role,
        "pair": slot.pair,
        "latency_ms": result.latency_ms,
        "throughput": result.throughput,
        "throughput_unit": result.throughput_unit,
        "prompt_tok_s": result.prompt_tok_s,
        "compile_ms": result.compile_ms,
        "first_call_ms": result.first_call_ms,
        "bound_s": bound_s,
        "cold_call_s": cold_call_s,
        "cpu": cpu,
        "sample": sample,
        "output": result.output,
        "resolved": result.resolved,
        "sensors": sensors,
    }


def _summary(records: list[dict], arm_id: str):
    cold = [row for row in records if row["step_id"] == arm_id and row["phase"] == "cold"]
    repeats = [
        row
        for row in records
        if row["step_id"] == arm_id and row["phase"] == "repeat" and not row.get("cold_after_restart")
    ]
    cold_row = cold[-1] if cold else None
    units = [row["throughput_unit"] for row in repeats if row["throughput"] is not None]
    present = [unit for unit in units if unit]
    if present and (len(set(present)) != 1 or len(present) != len(units)):
        raise TimingError(f"arm {arm_id} reported more than one throughput unit")
    unit = present[0] if present else None
    return summarize(
        None if cold_row is None else cold_row["latency_ms"],
        [row["latency_ms"] for row in repeats if row["latency_ms"] is not None],
        [row["throughput"] for row in repeats if row["throughput"] is not None],
        throughput_unit=unit,
        compile_ms=None if cold_row is None else cold_row["compile_ms"],
        first_call_ms=None if cold_row is None else cold_row["first_call_ms"],
    )


def _resolved(records: list[dict], arm_id: str) -> dict:
    learned: dict = {}
    for row in records:
        if row["step_id"] != arm_id or not isinstance(row["resolved"], dict):
            continue
        for key, value in row["resolved"].items():
            if value is not None:
                learned[key] = value
    return learned


def _artifacts(records: list[dict], arm_id: str) -> dict | None:
    slots = []
    for row in records:
        if row["step_id"] != arm_id:
            continue
        item = {
            "phase": row["phase"],
            "round": row["round"],
            "role": row["role"],
            "pair": row["pair"],
            "latency_ms": row["latency_ms"],
            "throughput": row["throughput"],
            "throughput_unit": row["throughput_unit"],
            "prompt_tok_s": row["prompt_tok_s"],
        }
        for opt_key in ("bound_s", "hook_us", "traced", "prompt_salt", "cpu", "output"):
            if row.get(opt_key) is not None:
                item[opt_key] = row[opt_key]
        for truthy_key in ("call_ids", "sample", "sensors"):
            if row.get(truthy_key):
                item[truthy_key] = row[truthy_key]
        slots.append(item)
    return {"slots": slots} if slots else None


def _genai_summary(records: list[dict], arm_id: str) -> dict:
    values: dict[str, list[float]] = {}
    for row in records:
        if row["step_id"] != arm_id or row["phase"] != "repeat" or not isinstance(row.get("resolved"), dict):
            continue
        genai = row["resolved"].get("genai")
        if not isinstance(genai, dict):
            continue
        for key in ("ttft_ms", "tpot_ms", "input_tokens", "generated_tokens"):
            value = genai.get(key)
            if isinstance(value, (int, float)):
                values.setdefault(key, []).append(float(value))
    out: dict = {}
    for key, series in values.items():
        series.sort()
        mid = len(series) // 2
        median = series[mid] if len(series) % 2 else (series[mid - 1] + series[mid]) / 2
        out[f"{key}_p50" if key.endswith("_ms") else key] = median
    if out:
        out["repeats_counted"] = max(len(series) for series in values.values())
    return out


def _rerun_settings(extra: dict, spec: dict, arm: dict, records: list[dict], stream: SlotStream) -> None:
    uses = (
        isinstance(spec.get("warmups"), dict)
        or bool(arm.get("hf_cache"))
        or bool(arm.get("compile_config"))
        or arm.get("cold_copy") is True
    )
    if not uses:
        return
    extra["hf_cache"] = arm.get("hf_cache") or "archive"
    extra["cold_copy"] = arm.get("cold_copy") is True
    mmap = (arm.get("compile_config") or {}).get("ENABLE_MMAP") if isinstance(arm.get("compile_config"), dict) else None
    if isinstance(mmap, bool):
        extra["ENABLE_MMAP"] = mmap
    learned = _resolved(records, arm["id"])
    storage = learned.get("storage")
    if isinstance(storage, dict):
        extra["storage"] = {
            "drive": storage.get("drive") or "unrecorded",
            "bus": storage.get("bus") or "unrecorded",
            "media": storage.get("media") or "unrecorded",
        }
    drive = learned.get("cold_copy_drive")
    if isinstance(drive, str) and drive:
        extra["cold_copy_drive"] = drive
    if isinstance(spec.get("warmups"), dict):
        extra["warmup_trace"] = warmup_trace(records, arm["id"])
        extra["unsteady"] = not stream.is_steady(arm["id"])


def _extra_settings(
    spec: dict, arm: dict, records: list[dict], run_id: str, removed: set[str], cache_report: dict | None = None
) -> dict:
    settings: dict[str, Any] = {"compile_cache": spec.get("compile_cache")}
    if arm.get("task") == "generate" and arm.get("engine") == "openvino":
        learned = _resolved(records, arm["id"]).get("prefix_caching")
        settings["prefix_caching"] = learned if learned is not None else "library default (unknown)"
    if spec.get("compile_cache") == "fresh":
        settings["compile_cache_dir"] = f"compile-cache/{run_id}/{arm['id']}"
        settings["compile_cache_deleted"] = arm["id"] in removed
        if cache_report is not None:
            settings["compile_cache_cleared_at_start"] = arm["id"] in cache_report["cleared"]
            failures = cache_report["failures"].get(arm["id"])
            if failures:
                settings["compile_cache_delete_failures"] = failures
    if spec.get("order") == "aba":
        calls = []
        for pair in spec.get("pairs", []):
            if pair["paired"] != arm["id"]:
                continue
            measure = arm.get("measure", "latency_ms")
            calls.append(
                {
                    "pair": pair["id"],
                    **aba_call(
                        _series(records, pair["alone"], pair["id"], "alone-before", measure),
                        _series(records, pair["alone"], pair["id"], "alone-after", measure),
                        _series(records, pair["paired"], pair["id"], "paired", measure),
                        band=spec["band"],
                    ),
                }
            )
        if calls:
            settings["aba"] = calls
    return settings


def _series(records: list[dict], arm_id: str, pair: str, role: str, measure: str) -> list[float]:
    key = "throughput" if measure == "decode_tok_s" else "latency_ms"
    return [
        row[key]
        for row in records
        if row["phase"] == "repeat"
        and row["step_id"] == arm_id
        and row["pair"] == pair
        and row["role"] == role
        and row[key] is not None
    ]


def _companion(arm: dict, arms: dict, slot: Slot) -> dict | None:
    companion_id = arm.get("companion")
    if not companion_id or slot.role in {"alone-before", "alone-after", "cold"}:
        return None
    if slot.role in {"paired", "measure"}:
        return arms[companion_id]
    return None


def _session(
    adapters: dict,
    arm: dict,
    action: str,
    spec: dict,
    spec_rel: str,
    cache_dir: Path | None,
    prompt_cache: dict[str, tuple[str, int, str | None, int | None, int | None]],
    bound_s: float | None = None,
) -> None:
    adapter = adapters[arm["engine"]]
    method = getattr(adapter, f"{action}_session", None)
    if not callable(method):
        raise RunnerError(
            f"{arm['engine']} has no {action}_session. "
            "The harness owns companion sessions and does not fake one."
        )
    method(_request(arm, spec, spec_rel, cache_dir, adapter, prompt_cache, bound_s=bound_s))


def _count_settings(arm: dict) -> dict:
    return {
        key: arm[key]
        for key in ("thinking_level", "num_ctx", "keep_alive", "temperature", "shift", "truncate")
        if key in arm
    }


def _keep_alive_unloads(value: object) -> bool:
    if value == 0:
        return True
    return isinstance(value, str) and value.strip().lower() in {"0", "0s", "0m", "0h"}


def _count_leaves_loaded(arm: dict) -> bool:
    if arm.get("keep_alive") is None:
        return True
    return not _keep_alive_unloads(arm.get("keep_alive"))


def _ollama_prompt_method(fit: str) -> str:
    return "prompt_eval_count" if fit == "exact" else "prompt_eval_count (shortest prefix at or above)"


def _count_ollama_prompt(
    arm: dict, spec: dict, adapter, counter, seed: str, target: int
) -> tuple[str, int, str | None, int | None, int | None]:
    model = arm["model"]
    count_timeout = roster_timeout(adapter, spec)

    def count(text: str) -> int:
        return counter(model, text, settings=_count_settings(arm), device=arm["device"], timeout=count_timeout)

    text, tokens, fit = fit_prompt_words(seed, target, count)
    if _count_leaves_loaded(arm):
        adapter.unload(model, arm["device"])
    cold_tokens = count(text)
    if cold_tokens != tokens:
        if _count_leaves_loaded(arm):
            adapter.unload(model, arm["device"])
        raise RunnerError(
            f"{arm['id']}: Ollama token count refused: "
            f"the search counted {tokens} and a cold load counted {cold_tokens}"
        )
    if _count_leaves_loaded(arm):
        adapter.unload(model, arm["device"])
    return (text, cold_tokens, _ollama_prompt_method(fit), tokens, cold_tokens)


def _dataset_prompt(
    arm: dict,
    spec: dict,
    adapter,
    prompt_cache: dict[str, tuple[str, int, str | None, int | None, int | None]],
) -> str | None:
    dataset = spec.get("dataset") if isinstance(spec.get("dataset"), dict) else None
    if not isinstance(dataset, dict):
        return None
    seed = dataset.get("seed")
    if not isinstance(seed, str):
        return None
    target = dataset.get("target_tokens")
    if isinstance(target, bool) or not isinstance(target, int):
        return seed
    model = arm["model"]
    cached = prompt_cache.get(model)
    if cached is not None:
        return cached[0]
    counter = getattr(adapter, "count_tokens", None)
    if not callable(counter):
        raise RunnerError(f"{arm['id']}: dataset.target_tokens is {target} and {arm['engine']} cannot count tokens")
    try:
        if arm["engine"] == "ollama":
            cached = _count_ollama_prompt(arm, spec, adapter, counter, seed, target)
        else:
            text = fit_prompt(seed, target, lambda piece: counter(model, piece))
            cached = (text, counter(model, text), None, None, None)
        prompt_cache[model] = cached
    except SearchError as exc:
        raise RunnerError(str(exc)) from exc
    except AdapterError as exc:
        if str(exc) == COUNT_TIMEOUT_NOTE:
            raise RunnerError(f"{arm['id']}: {COUNT_TIMEOUT_NOTE}") from exc
        raise RunnerError(f"{arm['id']}: {arm['engine']} token count failed: {exc}") from exc
    return cached[0]


def _prompt_counts(arm: dict, prompt_cache: dict[str, tuple[str, int, str | None, int | None, int | None]]) -> dict:
    cached = prompt_cache.get(arm["model"])
    if cached is None:
        return {}
    _text, prompt_tokens, method, search_tokens, cold_tokens = cached
    counts: dict[str, Any] = {"prompt_tokens": prompt_tokens}
    if method:
        counts["prompt_token_method"] = method
    if search_tokens is not None:
        counts["prompt_token_search"] = search_tokens
    if cold_tokens is not None:
        counts["prompt_token_cold"] = cold_tokens
    length = _static_length(arm.get("static_shape"))
    if length is not None:
        counts["truncated_tokens"] = max(0, prompt_tokens - length)
    return counts


def _static_length(shape: object) -> int | None:
    if not isinstance(shape, str) or "x" not in shape.lower():
        return None
    length = shape.lower().split("x", 1)[1]
    if not length.isdigit():
        return None
    value = int(length)
    return value if value > 0 else None


def _cache_dirs(
    spec: dict, root: Path, run_id: str, arms: dict, cleared: set[str] | None = None
) -> dict[str, Path]:
    if spec.get("compile_cache") != "fresh":
        return {}
    try:
        validate_segment(run_id, label="run_id")
    except ValueError as exc:
        raise GuardError(f"REFUSED: {exc}") from exc
    cache_root = root / "compile-cache"
    dirs = {}
    for arm_id in arms:
        try:
            validate_segment(arm_id, label="arm_id")
            path = cache_root / run_id / arm_id
            guard_delete_target(path, root=cache_root)
        except ValueError as exc:
            raise GuardError(f"REFUSED: unsafe compile-cache path for {arm_id!r}: {exc}") from exc
        if path.is_dir() and any(path.iterdir()):
            failures = _rmtree_clearing_readonly(path, root=cache_root)
            if path.is_dir() and any(path.iterdir()):
                detail = f": {failures[0]}" if failures else ""
                raise GuardError(
                    f"REFUSED: compile-cache/{run_id}/{arm_id} is not empty and could not be cleared{detail}. "
                    "A fresh-cache arm must start on an empty directory; delete it and run again."
                )
            if cleared is not None:
                cleared.add(arm_id)
        path.mkdir(parents=True, exist_ok=True)
        dirs[arm_id] = path
    return dirs


def _rmtree_clearing_readonly(path: Path, *, root: Path | None = None) -> list[str]:
    failures: list[str] = []

    def onexc(func, target, exc) -> None:
        try:
            os.chmod(target, stat.S_IWRITE)
            func(target)
        except OSError as err:
            try:
                name = Path(target).relative_to(path).as_posix()
            except ValueError:
                name = Path(target).name
            failures.append(f"{name}: {type(err).__name__}: {err.strerror or 'failed'}")

    effective_root = path.parent if root is None else root
    try:
        safe_rmtree(path, root=effective_root, onexc=onexc, rmtree=shutil.rmtree)
    except ValueError as exc:
        raise GuardError(f"REFUSED: {exc}") from exc
    if len(failures) > DELETE_FAILURES_KEPT:
        extra = len(failures) - DELETE_FAILURES_KEPT
        failures = failures[:DELETE_FAILURES_KEPT] + [f"and {extra} more"]
    return failures


def _drop_caches(cache_dirs: dict[str, Path], *, root: Path | None = None) -> tuple[set[str], dict[str, list[str]]]:
    gone = set()
    failures: dict[str, list[str]] = {}
    for arm_id, path in cache_dirs.items():
        effective_root = path.parent if root is None else root
        try:
            guard_delete_target(path, root=effective_root)
        except ValueError as exc:
            failures[arm_id] = [f"refused: {exc}"]
            continue
        problems = _rmtree_clearing_readonly(path, root=effective_root) if path.exists() else []
        if not path.exists() and not path.is_symlink():
            gone.add(arm_id)
        elif not problems:
            problems = ["the directory is still there after the delete"]
        if problems:
            failures[arm_id] = problems
    return gone, failures


def _check_run_id(run_id: str) -> None:
    try:
        validate_segment(run_id, label="run_id")
    except ValueError as exc:
        raise RunnerError("run_id must be a single name") from exc


def _debug_only(tracer, rows: list[dict]) -> None:
    if tracer is not None and tracer.mode != "off":
        for row in rows:
            row["descriptive"] = True


def _unload(adapters: dict, arms: dict) -> None:
    seen = set()
    first_error: Exception | None = None
    for arm in arms.values():
        key = (arm["engine"], arm["model"], arm["device"])
        if key in seen:
            continue
        seen.add(key)
        try:
            adapters[arm["engine"]].unload(arm["model"], arm["device"])
        except Exception as exc:
            if first_error is None:
                first_error = exc
    if first_error is not None:
        raise first_error


def _guard_flags(spec: dict, grant: str | None, npu_session: str | None, cpu_window: str | None) -> None:
    devices = set()
    for arm in spec["arms"]:
        devices.add(arm["device"])
        if arm.get("companion_device"):
            devices.add(arm["companion_device"])
    needs = spec["needs"]
    for device in sorted(devices):
        assess_step(
            device=device,
            grant=grant,
            npu_session=npu_session,
            cpu_window=cpu_window,
            cpu_heavy=needs["cpu_window"] and device == "CPU",
        )


def check_flags(spec: dict, grant: str | None, npu_session: str | None, cpu_window: str | None) -> None:
    if spec["procedure"] == "interleaved":
        _guard_flags(spec, grant, npu_session, cpu_window)
        return
    needs = spec["needs"]
    if needs["grant"]:
        assess_step(device="5090", grant=grant)
    if needs["npu_session"]:
        assess_step(device="NPU", npu_session=npu_session)
    if needs["cpu_window"]:
        assess_step(device="CPU", cpu_window=cpu_window, cpu_heavy=True)


def heartbeat_path(override: Path | WatchdogOptOut | None = None) -> Path | WatchdogOptOut | None:
    if override is not None:
        return override
    found = configured(HEARTBEAT_ENV, "heartbeat")
    return None if found is None else Path(found)


def _refuse_repo_interpreter(root: Path, python_path: Path) -> None:
    try:
        python_path.resolve().relative_to(root.resolve())
    except ValueError:
        return
    raise GuardError(
        "REFUSED: the interpreter is inside the repository checkout. Device "
        "runs use the pinned environment outside the repo; run with "
        "UV_PROJECT_ENVIRONMENT set, not the in-repo .venv."
    )


def _uses_5090(spec: dict) -> bool:
    return any(
        arm["device"] == CARD_5090 or arm.get("companion_device") == CARD_5090
        for arm in spec["arms"]
    )


def _card_probe(adapters: dict, spec: dict):
    engine = next(
        arm["engine"]
        for arm in spec["arms"]
        if arm["device"] == CARD_5090 or arm.get("companion_device") == CARD_5090
    )
    probe = getattr(adapters[engine], "loaded_models", None)
    if not callable(probe):
        raise GuardError(f"REFUSED: the {engine} adapter cannot report the card state")
    return probe


def _card_guards(probe, path: Path | WatchdogOptOut | None, now: float) -> None:
    runner_mod = sys.modules.get("interlock.harness.runner")
    hb_fn = getattr(runner_mod, "require_heartbeat", require_heartbeat) if runner_mod is not None else require_heartbeat
    hb_fn(path, now)
    require_card_empty(probe())


def _iso(epoch: float) -> str:
    return datetime.datetime.fromtimestamp(epoch, tz=datetime.UTC).isoformat(timespec="seconds")


def _start_state(hooks, uses_5090: bool) -> dict[str, Any] | str:
    try:
        state = hooks.state_sampler(uses_5090)
        return state if isinstance(state, dict) else "unrecorded"
    except Exception:
        return "unrecorded"


def _row_path(row: dict, path: str):
    value: Any = row
    for part in path.split("."):
        if not isinstance(value, dict):
            return None
        value = value.get(part)
    return value


def _spec_devices(spec: dict) -> set[str]:
    if "arms" in spec:
        devices = {arm["device"] for arm in spec["arms"]}
        devices.update(arm["companion_device"] for arm in spec["arms"] if arm.get("companion_device"))
        return devices
    return {
        entry["device"]
        for entry in (spec.get("models") or [])
        if isinstance(entry, dict) and entry.get("device")
    }
