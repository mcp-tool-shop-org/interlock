"""E4b's run: its own Ollama, per-slot warm-up, refusals, and the pilot.

The spec is the contract (experiments/e4b/spec.yaml). This module enforces the
rules the loader used to ignore. Tests pass fakes. Nothing here opens a GPU
or a shared Ollama port unless a caller builds the live seams and runs them.

The 5090 companion is a generate loop. A paired NPU or iGPU slot waits until
that loop has finished one steady warm decode and the next decode is underway,
then runs the Intel warm and measure. Stopping the loop does not unload
qwen3. The model loads once at block start and unloads once, with keep_alive 0,
at block end. An unload in the middle would reload it and refuse the next slot.

The run-owned server inherits the process environment with every OLLAMA_* and
LLAMA_ARG_* key removed, then the recorded host, models directory and debug
flag. Before it starts, the watchdog heartbeat and an empty card are required.
A dirty worktree at the start refuses before any device starts. After the
first load, the run refuses unless this start's log names cuda_v13,
size_vram equals size, and the digest matches the spec pin. Flash attention
and the KV cache type on the header come from that load. The environment
value is kept as config_flash_attention. A missing load line refuses before
any measured slot.

Live seams sample the GPU through NVML, then nvidia-smi, and the CPU through
typeperf. The burn's threads stop when the burn returns, including on abort.
Probes time out after 10 s and a generate after 300 s. A pilot call with no
within-call clock range is missing; the pilot needs at least 18 good calls.
The prompt is a counting prefix, not E4's repeated sentence. A token-repeat
500 is a short decode. Each call records how its time was spent.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from interlock.guards import (
    require_grant,
    require_npu_session,
)
from interlock.harness.e4b_pilot import (
    _analyze,
    _collect_5090,
    _partial_pairs,
    _phase_times,
    _slot_row,
    _stop_started,
    _teardown_block_server,
    _triplet_values,
    run_pilot,
)
from interlock.harness.e4b_probes import (
    _HOME_PREFIX,
    CLOCK_STEP_MHZ,
    CPU_PERFORMANCE,
    CPU_UTILITY,
    GENERATE_TIMEOUT_S,
    LOAD_REFUSE_S,
    OWNED,
    PILOT_CALLS,
    PILOT_CLOCK_RULE,
    PILOT_MIN_GOOD,
    PROBE_TIMEOUT_S,
    CpuBurn,
    E4bError,
    LiveGpuSample,
    RepeatLimit,
    SampleRecord,
    _digest_hex,
    _first_number,
    _flash_flag,
    _is_repeat_limit,
    _json_object,
    _LiveCpuSample,
    _load_facts,
    _log_text,
    _number,
    _ps_entry,
    _public_status_line,
    _record_probe_error,
    _repeat_spent,
    _require_load_lines,
    _require_owned_server,
    _require_ready,
    _stop_burn,
    call_time_spent,
    capture_run,
    card_models_at_ceiling,
    collect_series,
    counting_prompt,
    is_steady,
    live_sample_cpu,
    live_sample_gpu,
    note_vram,
    ollama_pin,
    parse_nvidia_smi,
    parse_typeperf,
    prepare_prompt,
    prove_owned_server,
    read_git,
    read_nvml,
    refusal_reason,
    refuse_dirty_worktree,
    round_up_mhz,
    sample_gpu,
    segment_names_cuda_v13,
    slot_refusal,
    smi_query,
    typeperf_once,
)
from interlock.harness.e4b_runtime import (
    IntelLane,
    LiveSeams,
    _await_sustained,
    _covering_call,
    _finish_companion_call,
    _http_timeout,
    _refuse_base,
    _run_5090_companion,
    _stop_kind,
    build_live_seams,
    count_owned,
    generate_loop,
    normalize_ollama,
    owned_generate,
    owned_probe,
    spawn_ollama,
    sustain_5090_companion,
    threaded_sample,
    unload_owned,
    urllib_exchange,
    warm_5090,
)
from interlock.harness.e4b_schedule import (
    _PORT_LIKE_VALUE,
    _UNSAFE_SERVER_CONFIG_KEYS,
    _check_run_id,
    _clear_readonly,
    _clock_now,
    _clock_range,
    _clocks_missing,
    _delete_caches,
    _git_at_start,
    _header,
    _make_cache,
    _mean,
    _measurement,
    _note_cleanup,
    _park,
    _probe,
    _probe_arm,
    _prompt_line,
    _require_amended,
    _rows_of,
    _safe_caches,
    _sample_note,
    _sanitize_server_config_line,
    _server_config_line,
    _sha256,
    _trace,
    _write_jsonl,
    _write_series,
    dry_text,
    parse_pairs,
    pilot_destination,
    pilot_summary,
    resolve_pairs,
    run_burn,
    schedule_e4b,
)
from interlock.harness.e4b_stats import effect
from interlock.harness.lifecycle import refuse_strays, require_free, resolve_run_id, utc_now
from interlock.harness.ollama_serve import resolve_pin

__all__ = [
    "CLOCK_STEP_MHZ",
    "CPU_PERFORMANCE",
    "CPU_UTILITY",
    "GENERATE_TIMEOUT_S",
    "LOAD_REFUSE_S",
    "OWNED",
    "PILOT_CALLS",
    "PILOT_CLOCK_RULE",
    "PILOT_MIN_GOOD",
    "PROBE_TIMEOUT_S",
    "CpuBurn",
    "E4bError",
    "IntelLane",
    "LiveGpuSample",
    "LiveSeams",
    "RepeatLimit",
    "SampleRecord",
    "build_live_seams",
    "call_time_spent",
    "capture_run",
    "card_models_at_ceiling",
    "collect_series",
    "count_owned",
    "counting_prompt",
    "dry_text",
    "execute_block",
    "generate_loop",
    "is_steady",
    "live_sample_cpu",
    "live_sample_gpu",
    "normalize_ollama",
    "note_vram",
    "ollama_pin",
    "owned_generate",
    "owned_probe",
    "parse_nvidia_smi",
    "parse_pairs",
    "parse_typeperf",
    "perform_slot",
    "pilot_destination",
    "pilot_summary",
    "prepare_prompt",
    "prove_owned_server",
    "read_git",
    "read_nvml",
    "refusal_reason",
    "refuse_dirty_worktree",
    "resolve_pairs",
    "resolve_pin",
    "round_up_mhz",
    "run_block",
    "run_burn",
    "run_from_cli",
    "run_pilot",
    "sample_gpu",
    "schedule_e4b",
    "segment_names_cuda_v13",
    "shutil",
    "slot_refusal",
    "smi_query",
    "spawn_ollama",
    "subprocess",
    "sustain_5090_companion",
    "threaded_sample",
    "typeperf_once",
    "unload_owned",
    "urllib_exchange",
    "warm_5090",
    "_HOME_PREFIX",
    "_LiveCpuSample",
    "_PORT_LIKE_VALUE",
    "_UNSAFE_SERVER_CONFIG_KEYS",
    "_await_sustained",
    "_check_run_id",
    "_clear_readonly",
    "_clock_now",
    "_clock_range",
    "_clocks_missing",
    "_covering_call",
    "_delete_caches",
    "_digest_hex",
    "_finish_companion_call",
    "_first_number",
    "_flash_flag",
    "_git_at_start",
    "_header",
    "_http_timeout",
    "_is_repeat_limit",
    "_json_object",
    "_load_facts",
    "_log_text",
    "_make_cache",
    "_mean",
    "_measurement",
    "_note_cleanup",
    "_number",
    "_park",
    "_probe",
    "_probe_arm",
    "_prompt_line",
    "_ps_entry",
    "_public_status_line",
    "_record_probe_error",
    "_refuse_base",
    "_repeat_spent",
    "_require_amended",
    "_require_load_lines",
    "_require_owned_server",
    "_require_ready",
    "_rows_of",
    "_run_5090_companion",
    "_safe_caches",
    "_sample_note",
    "_sanitize_server_config_line",
    "_server_config_line",
    "_sha256",
    "_stop_burn",
    "_stop_kind",
    "_trace",
    "_write_jsonl",
    "_write_series",
]


@dataclass
class _SlotAttemptState:
    started: bool = False
    phase_now: str = "start"
    cpu_start: Any = None
    utility: Any = None
    cpu_end: Any = None
    warm: dict[str, Any] = field(default_factory=lambda: {"ok": False, "attempts": []})
    measured: dict[str, Any] | None = None
    companion_calls: list[Any] = field(default_factory=list)
    open_call: Any = None
    measure_span: tuple[float, float] | None = None
    companion_unsteady: bool = False
    judged: dict[str, Any] | None = None


def _start_slot_companion(
    seams,
    companion: dict | None,
    prompt: str,
    measurement: dict,
    state: _SlotAttemptState,
) -> None:
    if companion is None:
        return
    _trace(seams, ("start_companion", companion["id"]))
    seams.start_companion(companion, prompt=prompt)
    state.started = True
    if companion.get("device") != "5090":
        return
    state.phase_now = "companion"
    sustained = _await_sustained(seams, companion, prompt, measurement)
    calls = sustained.get("calls")
    state.companion_calls = calls if isinstance(calls, list) else []
    state.open_call = sustained.get("open")
    if not sustained.get("ok"):
        state.companion_unsteady = True


def _warm_slot_arm(
    seams,
    arm: dict,
    prompt: str,
    measurement: dict,
    enforce_steady: bool,
    state: _SlotAttemptState,
) -> bool | None:
    if state.companion_unsteady:
        state.warm = {"ok": False, "attempts": []}
        return None
    state.phase_now = "warm"
    if arm["device"] == "5090":
        state.warm = warm_5090(seams, arm, prompt, measurement, enforce=enforce_steady)
        return True if not enforce_steady else bool(state.warm["ok"])
    _trace(seams, ("warm", arm["id"], arm.get("num_predict")))
    seams.call(arm, num_predict=arm.get("num_predict"), measured=False, kind="warm", prompt=prompt)
    state.warm = {"ok": True, "attempts": []}
    return None


def _finish_slot_companion(
    seams,
    companion: dict | None,
    prompt: str,
    phase: str,
    state: _SlotAttemptState,
) -> tuple[dict | None, bool]:
    if companion is None:
        return None, False
    state.phase_now = "companion"
    kind = _stop_kind(companion)
    _trace(seams, ("stop_companion", companion["id"], kind))
    seams.stop_companion(companion, kind=kind)
    state.started = False
    _finish_companion_call(seams, companion, state.open_call, prompt)
    state.judged = _covering_call(state.companion_calls, state.measure_span)
    if isinstance(state.judged, dict) and isinstance(state.judged.get("result"), dict):
        return state.judged["result"], False
    if companion.get("device") == "5090" and not state.companion_unsteady and phase != "cold":
        # No 5090 companion call spans the Intel measurement: refuse rather than judge the latest
        # call, which is what block 2 did (R&D on #92).
        return None, True
    if not state.companion_unsteady:
        return seams.companion_report(companion), False
    return None, False


def _resolve_slot_reason(
    arm: dict,
    measured: dict,
    companion: dict | None,
    report: dict | None,
    *,
    phase: str,
    companion_unsteady: bool,
    not_covering: bool,
    tolerance,
    steady_ok: bool | None,
    enforce_steady: bool,
) -> str | None:
    if companion_unsteady and phase != "cold":
        return "clock_not_steady"
    if not_covering:
        return "companion_not_covering"
    if phase == "cold":
        return None
    return slot_refusal(
        arm,
        measured,
        companion_arm=companion,
        companion=report if isinstance(report, dict) else None,
        tolerance=tolerance,
        steady_ok=steady_ok if arm["device"] == "5090" and enforce_steady else None,
        num_predict=arm.get("num_predict"),
    )


def perform_slot(
    seams,
    arm: dict,
    *,
    arms: dict,
    prompt: str,
    measurement: dict,
    role: str,
    pair: str | None,
    repeat: int,
    root: Path,
    run_id: str,
    attempts: int,
    enforce_steady: bool,
    phase: str,
) -> dict:
    """One slot. A 5090 companion is sustained before an Intel warm-up."""

    tolerance = measurement.get("clock_tolerance_mhz")
    seams.phase = phase
    companion = None
    if role == "paired":
        companion_id = arm.get("companion")
        companion = arms.get(companion_id) if companion_id else None
        if companion is None:
            raise E4bError(f"paired arm {arm['id']} needs a companion arm")
    events = 0
    final = None
    reasons: list[str] = []
    attempt_time: list[dict] = []
    for _attempt in range(attempts):
        state = _SlotAttemptState()
        try:
            _start_slot_companion(seams, companion, prompt, measurement, state)
            state.cpu_start = seams.sample_cpu("performance")
            state.utility = seams.sample_cpu("utility") if arm["device"] == "5090" else None
            steady_ok = _warm_slot_arm(seams, arm, prompt, measurement, enforce_steady, state)
            if not state.companion_unsteady and steady_ok is not False:
                state.phase_now = "measure"
                measure_began = _clock_now(seams)
                _trace(seams, ("measure-start", arm["id"], role))
                state.measured = dict(
                    seams.call(
                        arm,
                        num_predict=arm.get("num_predict"),
                        measured=True,
                        kind="measure",
                        prompt=prompt,
                    )
                )
                state.measure_span = (measure_began, _clock_now(seams))
            state.cpu_end = seams.sample_cpu("performance")
            report, not_covering = _finish_slot_companion(seams, companion, prompt, phase, state)
            measured = state.measured if state.measured is not None else {
                "value": None,
                "clocks_mhz": None,
                "power_w": None,
            }
            reason = _resolve_slot_reason(
                arm,
                measured,
                companion,
                report,
                phase=phase,
                companion_unsteady=state.companion_unsteady,
                not_covering=not_covering,
                tolerance=tolerance,
                steady_ok=steady_ok,
                enforce_steady=enforce_steady,
            )
            attempt_time.extend(_phase_times(state.warm, measured))
            if reason:
                events += 1
                reasons.append(reason)
            final = _slot_row(
                arm,
                role,
                pair,
                repeat,
                measured,
                reason,
                events,
                reasons,
                state.cpu_start,
                state.cpu_end,
                state.utility,
                root,
                run_id,
                state.warm,
                attempt_time,
                state.judged,
            )
            if not reason:
                break
        except Exception as exc:
            if not _is_repeat_limit(exc):
                _stop_started(seams, companion, state.started)
                raise
            _stop_started(seams, companion, state.started)
            attempt_time.extend(_phase_times(state.warm, None))
            attempt_time.append(_repeat_spent(exc, state.phase_now))
            events += 1
            reasons.append("short_decode")
            measured = state.measured if state.measured is not None else {
                "value": None,
                "clocks_mhz": None,
                "power_w": None,
                "eval_count": 0,
            }
            final = _slot_row(
                arm,
                role,
                pair,
                repeat,
                measured,
                "short_decode",
                events,
                reasons,
                state.cpu_start,
                state.cpu_end,
                state.utility,
                root,
                run_id,
                state.warm,
                attempt_time,
            )
    if final is None:
        raise E4bError("the slot did not run")
    return final


def _triplet(seams, item, arms, prompt, measurement, root, run_id, *, attempts: int, enforce_steady: bool) -> dict:
    roles = (
        ("alone-before", item["alone"]),
        ("paired", item["paired"]),
        ("alone-after", item["alone"]),
    )
    slots = []
    added = 0
    for role, arm_id in roles:
        if added >= 2:
            slots.append(
                {
                    "arm": arm_id,
                    "role": role,
                    "pair": item["pair"],
                    "repeat": item["repeat"],
                    "skipped": True,
                    "value": None,
                    "refusal_events": 0,
                }
            )
            continue
        slot = perform_slot(
            seams,
            arms[arm_id],
            arms=arms,
            prompt=prompt,
            measurement=measurement,
            role=role,
            pair=item["pair"],
            repeat=item["repeat"],
            root=root,
            run_id=run_id,
            attempts=attempts,
            enforce_steady=enforce_steady,
            phase="repeat",
        )
        added += slot["refusal_events"]
        slots.append(slot)
    values = _triplet_values(slots)
    delta = None
    if values is not None and added < 2:
        delta = effect(values[0], values[2], values[1])
    return {"slots": slots, "events": added, "effect": delta}


def _run_probe(seams, probe_arm, prompt, measurement, root, run_id, repeat, footprints, durations) -> dict:
    target = _mean(footprints)
    duration = durations[-1] if durations else 0.0
    burn: dict[str, Any]
    if target is None:
        burn = {
            "threads": 0,
            "matched": False,
            "duration_s": duration,
            "utility_target": None,
            "samples": [],
            "gpu_calls": 0,
        }
    else:
        burn = run_burn(
            target_utility=target,
            duration_s=duration,
            sample_utility=lambda: seams.sample_cpu("utility"),
            sample_performance=lambda: seams.sample_cpu("performance"),
            sleep=seams.sleep,
            start_threads=seams.start_threads,
        )
    slot = perform_slot(
        seams,
        probe_arm,
        arms={probe_arm["id"]: probe_arm},
        prompt=prompt,
        measurement=measurement,
        role="probe",
        pair=None,
        repeat=repeat,
        root=root,
        run_id=run_id,
        attempts=1,
        enforce_steady=True,
        phase="probe",
    )
    return {
        "kind": "e4b-probe",
        "id": probe_arm["id"],
        "repeat": repeat,
        "gate": False,
        "threads": burn["threads"],
        "matched": burn["matched"],
        "duration_s": burn["duration_s"],
        "utility_target": burn["utility_target"],
        "samples": burn["samples"],
        "gpu_calls": 0,
        "igpu_latency_ms": slot.get("value"),
        "slot": slot,
    }


def _extend_pair(seams, pair, arms, prompt, measurement, root, run_id, *, start_repeat: int, extra: int) -> list[dict]:
    found = []
    for offset in range(extra):
        item = {
            "kind": "triplet",
            "pair": pair["id"],
            "repeat": start_repeat + offset,
            "alone": pair["alone"],
            "paired": pair["paired"],
        }
        found.append(
            _triplet(seams, item, arms, prompt, measurement, root, run_id, attempts=2, enforce_steady=True)
        )
    return found


def execute_block(spec: dict, seams, *, root: Path, run_id: str, pairs: list[str] | None = None) -> dict:
    """The measured block. Refusals, the estimate, and the burn probe land on the receipt."""

    try:
        return _execute_block_loop(spec, seams, root=root, run_id=run_id, pairs=pairs)
    except BaseException as exc:
        # KeyboardInterrupt is an abort too. The rows finished so far travel with it.
        snap = getattr(_execute_block_loop, "last_partial", None)
        cast(Any, _execute_block_loop).last_partial = None
        if isinstance(snap, dict):
            cast(Any, exc).e4b_partial = snap
        raise


def _finalize_pair_record(
    seams,
    pair: dict,
    state: dict,
    arms: dict,
    prompt: str,
    measurement: dict,
    root: Path,
    run_id: str,
    *,
    band: float,
    resamples: int,
    repeats: int,
    extra: int,
) -> dict:
    if state["events"] >= 2:
        record = _analyze([], band=band, resamples=resamples, allow_extension=False)
        record["d_i"] = list(state["effects"])
        record["verdict"] = "inconclusive"
        record["refusal_events"] = state["events"]
    else:
        record = _analyze(
            state["effects"], band=band, resamples=resamples, allow_extension=len(state["effects"]) == 10
        )
        if record["verdict"] == "extend" and extra > 0:
            more = _extend_pair(
                seams, pair, arms, prompt, measurement, root, run_id, start_repeat=repeats, extra=extra
            )
            added_events = 0
            for done in more:
                added_events += done["events"]
                state["slots"].extend(done["slots"])
                if done["effect"] is not None and added_events < 2 and state["events"] + added_events < 2:
                    state["effects"].append(done["effect"])
            state["events"] += added_events
            record = _analyze(state["effects"], band=band, resamples=resamples, allow_extension=False)
            record["extension_used"] = True
            if state["events"] >= 2:
                record["verdict"] = "inconclusive"
        else:
            record["extension_used"] = False
        record["refusal_events"] = state["events"]
    record["kind"] = "e4b-pair"
    record["pair"] = pair["id"]
    record["slots"] = state["slots"]
    return record


def _execute_block_loop(spec: dict, seams, *, root: Path, run_id: str, pairs: list[str] | None = None) -> dict:
    chosen, _recorded = resolve_pairs(spec, pairs)
    spec = dict(spec)
    spec["pairs"] = chosen
    measurement = _measurement(spec)
    prompt = prepare_prompt(spec, seams.count_tokens)
    arms = {arm["id"]: arm for arm in spec["arms"]}
    repeats = int(spec["repeats"])
    band = float(spec["band"])
    resamples = int(getattr(seams, "resamples", 50000))
    items = schedule_e4b(spec, repeats)
    per_pair: dict[str, dict] = {
        pair["id"]: {"effects": [], "events": 0, "slots": [], "triplets": []} for pair in spec["pairs"]
    }
    cold: list[dict[str, Any]] = []
    probes: list[dict[str, Any]] = []
    footprints: list[float] = []
    durations: list[float] = []
    probe_arm = _probe_arm(spec)
    for item in items:
        cast(Any, _execute_block_loop).last_partial = {
            "prompt": prompt,
            "cold": list(cold),
            "pairs": _partial_pairs(spec, per_pair),
            "probes": list(probes),
        }
        if item["kind"] == "cold":
            cold.append(
                perform_slot(
                    seams,
                    arms[item["arm"]],
                    arms=arms,
                    prompt=prompt,
                    measurement=measurement,
                    role="cold",
                    pair=None,
                    repeat=0,
                    root=root,
                    run_id=run_id,
                    attempts=1,
                    enforce_steady=True,
                    phase="cold",
                )
            )
            continue
        if item["kind"] == "probe":
            if probe_arm is None:
                raise E4bError("E4b names the igpu-after-cpu-burn probe")
            probes.append(
                _run_probe(seams, probe_arm, prompt, measurement, root, run_id, item["repeat"], footprints, durations)
            )
            continue
        state = per_pair[item["pair"]]
        if state["events"] >= 2:
            continue
        done = _triplet(seams, item, arms, prompt, measurement, root, run_id, attempts=2, enforce_steady=True)
        state["events"] += done["events"]
        state["slots"].extend(done["slots"])
        state["triplets"].append(done)
        if state["events"] < 2 and done["effect"] is not None:
            state["effects"].append(done["effect"])
        _collect_5090(done["slots"], footprints, durations)
    extension_limit = int(spec.get("extension_repeats") or repeats)
    extra = extension_limit - repeats
    pairs_out = [
        _finalize_pair_record(
            seams,
            pair,
            per_pair[pair["id"]],
            arms,
            prompt,
            measurement,
            root,
            run_id,
            band=band,
            resamples=resamples,
            repeats=repeats,
            extra=extra,
        )
        for pair in spec["pairs"]
    ]
    cast(Any, _execute_block_loop).last_partial = None
    return {"prompt": prompt, "cold": cold, "pairs": pairs_out, "probes": probes}


def run_block(
    spec: dict,
    seams,
    *,
    root: Path,
    run_id: str,
    repo: Path,
    git: dict | None = None,
    quarantine: Path | None = None,
    pairs: list[str] | None = None,
) -> list[dict]:
    """One E4b block. The server's process tree stops on the way out, including on abort."""

    _check_run_id(run_id)
    _require_amended(spec)
    recorded_pairs = None
    if pairs is not None:
        _chosen, recorded_pairs = resolve_pairs(spec, pairs)
    require_free(root, run_id, quarantine)
    refuse_strays(root)
    receipt = root / "receipts" / f"{run_id}.jsonl"
    # Before caches, the server, and the receipt. The header keeps this read.
    recorded = _git_at_start(seams, repo, git)
    refuse_dirty_worktree(recorded)
    started_at = utc_now()
    arms = {arm["id"]: arm for arm in spec["arms"]}
    caches = [_make_cache(root, run_id, arm_id) for arm_id in arms]
    rows: list[dict] = []
    started = False
    aborted = False
    running = None
    prompt = ""
    error: BaseException | None = None
    trace: str | None = None
    cleanup_errors: list[str] = []
    _require_ready(seams)
    try:
        with seams.server as running:
            started = True
            _probe(seams, "GET", "/api/version")
            _probe(seams, "GET", "/api/ps")
            body_error: BaseException | None = None
            try:
                seams.load_resident()
                _require_owned_server(spec, seams, running)
                seams.load_facts = _require_load_lines(seams, running)
                body = execute_block(spec, seams, root=root, run_id=run_id, pairs=pairs)
                rows = _rows_of(body)
                prompt = body["prompt"]
            except BaseException as exc:
                body_error = exc
                raise
            finally:
                _teardown_block_server(seams, body_error, cleanup_errors)
    except BaseException as exc:
        aborted = True
        error = exc
        trace = traceback.format_exc()
        partial = getattr(exc, "e4b_partial", None)
        if isinstance(partial, dict):
            rows = _rows_of(partial)
            prompt = partial.get("prompt") or prompt
    finally:
        # The receipt lands before cleanup. Cleanup cannot raise past it.
        if started and running is not None:
            header = _header(
                spec, seams, repo, running, caches, prompt, aborted=aborted, git=recorded, pairs=recorded_pairs
            )
            header["run_id"] = run_id
            if cleanup_errors:
                header["cleanup_errors"] = cleanup_errors
            try:
                _write_jsonl(receipt, [header, *rows])
            except OSError:
                if error is None:
                    raise
            else:
                _note_cleanup(receipt, _safe_caches(root, caches))
                if aborted:
                    sha = recorded.get("git_sha") if isinstance(recorded, dict) else None
                    _park(root, run_id, sha=sha, started=started_at, exc=error, trace=trace, quarantine=quarantine)
        else:
            _safe_caches(root, caches)
    if error is not None:
        raise error
    return rows


def run_from_cli(
    spec: dict,
    *,
    spec_path: Path,
    root: Path,
    repo: Path,
    grant: str | None,
    npu_session: str | None,
    run_id: str | None,
    pilot: bool,
    seams,
    notes: str = "",
    quarantine: Path | None = None,
    pairs: list[str] | None = None,
    heartbeat=None,
) -> list | dict:
    """Flag checks, then the pilot or the block. Null tolerances refuse before any device.

    ``heartbeat`` is the watchdog heartbeat file, or the ``--no-watchdog`` marker; None means look it up
    (``WATCHDOG_HEARTBEAT`` or ``[paths] heartbeat``) and refuse when it is not configured.
    """

    from interlock.harness.lock import require_unmodified

    require_unmodified(repo, spec_path)
    if pairs is not None:
        if pilot:
            raise E4bError("--pairs is for the block, not the pilot")
        resolve_pairs(spec, pairs)
    require_grant(grant, uses_5090=True)
    if not pilot:
        require_npu_session(npu_session, device="NPU")
        require_npu_session(npu_session, device="iGPU")
        _require_amended(spec)
    # Stray series and a taken name are refused here, before a device starts.
    name = resolve_run_id(
        root,
        base="e4b-pilot" if pilot else "e4b-block",
        explicit=run_id,
        setting=quarantine,
    )
    if seams is None:
        seams = build_live_seams(root, name, spec, pilot=pilot, heartbeat=heartbeat)
    # One read, before any device. The pilot document and the block receipt keep it.
    recorded = seams.git(repo) if getattr(seams, "git", None) else None
    if pilot:
        return run_pilot(spec, seams, root=root, run_id=name, repo=repo, git=recorded, quarantine=quarantine)
    rows = run_block(spec, seams, root=root, run_id=name, repo=repo, git=recorded, quarantine=quarantine, pairs=pairs)
    if notes:
        receipt = root / "receipts" / f"{name}.jsonl"
        if receipt.is_file():
            lines = [json.loads(line) for line in receipt.read_text(encoding="utf-8").splitlines() if line]
            if lines:
                lines[0]["notes"] = notes
                _write_jsonl(receipt, lines)
    return rows
