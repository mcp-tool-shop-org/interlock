"""Pilot execution and slot/block helper functions for E4b."""

from __future__ import annotations

import json
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from interlock.guards import NO_WATCHDOG, NO_WATCHDOG_NOTE
from interlock.harness.e4b_probes import (
    CLOCK_STEP_MHZ,
    PILOT_CALLS,
    PILOT_CLOCK_RULE,
    PILOT_MIN_GOOD,
    E4bError,
    _is_repeat_limit,
    _repeat_spent,
    _require_load_lines,
    _require_owned_server,
    _require_ready,
    call_time_spent,
    note_vram,
    prepare_prompt,
    refuse_dirty_worktree,
)
from interlock.harness.e4b_runtime import _stop_kind, warm_5090
from interlock.harness.e4b_schedule import (
    _check_run_id,
    _clock_range,
    _clocks_missing,
    _git_at_start,
    _mean,
    _measurement,
    _park,
    _probe,
    _safe_caches,
    _sample_note,
    _trace,
    _write_series,
    pilot_destination,
    pilot_summary,
)
from interlock.harness.e4b_stats import bootstrap_median, decide
from interlock.harness.lifecycle import refuse_strays, require_free, utc_now


def _stop_started(seams, companion, started: bool) -> None:
    if not started or companion is None:
        return
    kind = _stop_kind(companion)
    _trace(seams, ("stop_companion", companion["id"], kind))
    try:
        seams.stop_companion(companion, kind=kind)
    except Exception as exc:
        if not _is_repeat_limit(exc):
            raise


def _phase_times(warm, measured) -> list[dict]:
    rows = [call_time_spent(item, kind="warm") for item in (warm or {}).get("attempts") or []]
    if isinstance(measured, dict) and (
        measured.get("value") is not None or measured.get("eval_count") is not None
    ):
        rows.append(call_time_spent(measured, kind="measure"))
    return rows


def _slot_row(
    arm,
    role,
    pair,
    repeat,
    measured,
    reason,
    events,
    reasons,
    cpu_start,
    cpu_end,
    utility,
    root,
    run_id,
    warm,
    attempt_time=None,
    companion_call=None,
) -> dict:
    clocks = measured.get("clocks_mhz") if isinstance(measured.get("clocks_mhz"), list) else []
    power = measured.get("power_w") if isinstance(measured.get("power_w"), list) else []
    series_rel = None
    if arm["device"] == "5090" and clocks:
        series = root / "receipts" / f"{run_id}-series" / f"{pair or 'cold'}-{repeat}-{role}-{arm['id']}.jsonl"
        _write_series(series, clocks, power)
        series_rel = series.relative_to(root).as_posix()
    row = {
        "arm": arm["id"],
        "role": role,
        "pair": pair,
        "repeat": repeat,
        "value": measured.get("value"),
        "refusal": reason,
        "refusal_events": events,
        "attempt_reasons": list(reasons),
        "load_duration_s": measured.get("load_duration_s"),
        "eval_count": measured.get("eval_count"),
        "truncated_tokens": measured.get("truncated_tokens"),
        "clock_range_mhz": _clock_range(clocks),
        "cpu_perf_start": cpu_start,
        "cpu_perf_end": cpu_end,
        "cpu_utility": utility,
        "elapsed_s": measured.get("elapsed_s"),
        "series": series_rel,
        "warm_attempts": len(warm.get("attempts") or []),
        "time_spent": list(attempt_time or []),
        "analysis": role != "cold",
    }
    if isinstance(companion_call, dict):
        raw_result = companion_call.get("result")
        c_result: dict[str, Any] = raw_result if isinstance(raw_result, dict) else {}
        c_clocks = c_result.get("clocks_mhz")
        row["companion_clock_range_mhz"] = _clock_range(c_clocks if isinstance(c_clocks, list) else None)
        row["companion_call_started_s"] = companion_call.get("started_s")
        row["companion_call_ended_s"] = companion_call.get("ended_s")
        row["companion_call_part"] = companion_call.get("part")
    return row


def _triplet_values(slots: list[dict]) -> tuple[float, float, float] | None:
    by_role = {slot.get("role"): slot for slot in slots}
    needed = ("alone-before", "paired", "alone-after")
    picked = []
    for role in needed:
        slot = by_role.get(role)
        if slot is None or slot.get("skipped") or slot.get("refusal") or slot.get("value") is None:
            return None
        picked.append(slot["value"])
    return picked[0], picked[1], picked[2]


def _analyze(effects: list[float], *, band: float, resamples: int, allow_extension: bool) -> dict:
    if not effects:
        return {
            "d_i": [],
            "hodges_lehmann": None,
            "low": None,
            "high": None,
            "achieved": None,
            "verdict": "inconclusive",
            "side": None,
            "straddles": False,
            "extension_used": False,
            "bootstrap": None,
        }
    decision = decide(effects, band=band, allow_extension=allow_extension)
    decision["bootstrap"] = bootstrap_median(effects, resamples=resamples, seed=20261012)
    return decision


def _partial_pairs(spec: dict, per_pair: dict) -> list[dict]:
    """Slots that finished before a stop. No verdict: the header carries aborted."""

    rows = []
    for pair in spec["pairs"]:
        state = per_pair[pair["id"]]
        if not state["slots"] and not state["effects"]:
            continue
        rows.append(
            {
                "kind": "e4b-pair",
                "pair": pair["id"],
                "slots": state["slots"],
                "d_i": list(state["effects"]),
                "refusal_events": state["events"],
            }
        )
    return rows


def _collect_5090(slots: list[dict], footprints: list[float], durations: list[float]) -> None:
    for slot in slots:
        if slot.get("skipped") or slot.get("role") == "cold":
            continue
        if slot.get("cpu_utility") is not None and slot.get("arm", "").startswith("5090"):
            footprints.append(float(slot["cpu_utility"]))
        if slot.get("arm", "").startswith("5090") and slot.get("elapsed_s") is not None and slot.get("role") != "cold":
            durations.append(float(slot["elapsed_s"]))


def _teardown_block_server(seams, body_error: BaseException | None, cleanup_errors: list[str]) -> None:
    if body_error is None:
        try:
            seams.unload_resident()
        finally:
            _probe(seams, "GET", "/api/version")
        return
    # A cleanup error must not replace the abort or drop its partial rows.
    try:
        seams.unload_resident()
    except Exception as exc:
        cleanup_errors.append(f"unload_resident: {exc}")
    try:
        _probe(seams, "GET", "/api/version")
    except Exception as exc:
        cleanup_errors.append(f"GET /api/version: {exc}")


@dataclass
class _PilotState:
    ranges: list[float] = field(default_factory=list)
    full: list[bool] = field(default_factory=list)
    warm_short: int = 0
    missing: int = 0
    call_intervals: list[float] = field(default_factory=list)
    spent_rows: list[dict] = field(default_factory=list)


def _run_pilot_call(seams, arm: dict, prompt: str, measurement: dict, index: int, state: _PilotState) -> None:
    try:
        warm = warm_5090(seams, arm, prompt, measurement, enforce=False)
    except Exception as exc:
        if not _is_repeat_limit(exc):
            raise
        state.missing += 1
        state.spent_rows.append({"call": index, "missing": True, "phases": [_repeat_spent(exc, "warm")]})
        return
    if not warm["attempts"] or float(warm["attempts"][-1].get("elapsed_s") or 0) + 1e-9 < float(
        measurement["warmup_min_s"]
    ):
        state.warm_short += 1
    try:
        measured = dict(
            seams.call(arm, num_predict=arm.get("num_predict"), measured=True, kind="measure", prompt=prompt)
        )
    except Exception as exc:
        if not _is_repeat_limit(exc):
            raise
        state.missing += 1
        phases = [call_time_spent(item, kind="warm") for item in warm.get("attempts") or []]
        phases.append(_repeat_spent(exc, "measure"))
        state.spent_rows.append({"call": index, "missing": True, "phases": phases})
        return
    interval = measured.get("sample_interval_s")
    if isinstance(interval, (int, float)) and not isinstance(interval, bool):
        state.call_intervals.append(float(interval))
    phases = [call_time_spent(item, kind="warm") for item in warm.get("attempts") or []]
    phases.append(call_time_spent(measured, kind="measure"))
    clocks = measured.get("clocks_mhz")
    if not isinstance(clocks, list) or _clocks_missing(clocks):
        state.missing += 1
        state.spent_rows.append({"call": index, "missing": True, "reason": "missing clock", "phases": phases})
        return
    state.spent_rows.append({"call": index, "missing": False, "phases": phases})
    state.ranges.append(float(max(clocks) - min(clocks)))
    count = measured.get("eval_count")
    predict = arm.get("num_predict")
    state.full.append(
        isinstance(count, int)
        and not isinstance(count, bool)
        and isinstance(predict, int)
        and not isinstance(predict, bool)
        and count >= predict
    )


def _park_aborted_pilot(
    *,
    seams,
    root: Path,
    run_id: str,
    destination: Path,
    calls: int,
    state: _PilotState,
    recorded: dict,
    cleanup_errors: list[str],
    started_at: str,
    stopped: list[Any],
    quarantine: Path | None,
) -> None:
    parked = {
        "kind": "e4b-pilot",
        "run_id": run_id,
        "aborted": True,
        "calls": calls,
        "good_calls": len(state.ranges),
        "missing_calls": state.missing,
        "ranges_mhz": state.ranges,
        "time_spent": state.spent_rows,
        "git_sha": recorded.get("git_sha"),
        "clean_tree": recorded.get("clean_tree"),
    }
    if cleanup_errors:
        parked["cleanup_errors"] = cleanup_errors
    if getattr(seams, "heartbeat", None) is NO_WATCHDOG:
        parked["watchdog"] = NO_WATCHDOG_NOTE
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(parked, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    _safe_caches(root, [f"compile-cache/{run_id}"])
    sha = recorded.get("git_sha") if isinstance(recorded, dict) else None
    _park(root, run_id, sha=sha, started=started_at, exc=stopped[0], trace=stopped[1], quarantine=quarantine)


def _build_pilot_document(
    *,
    seams,
    running,
    arm: dict,
    measurement: dict,
    run_id: str,
    calls: int,
    state: _PilotState,
    recorded: dict,
) -> dict:
    from interlock.harness.ollama_serve import receipt_environment

    summary = pilot_summary(state.ranges, state.full, step=float(measurement.get("clock_step_mhz") or CLOCK_STEP_MHZ))
    document = {
        "kind": "e4b-pilot",
        "run_id": run_id,
        "aborted": False,
        "calls": calls,
        "num_predict": arm.get("num_predict"),
        "warmup_num_predict": measurement.get("warmup_num_predict"),
        "warmups_under_min_s": state.warm_short,
        "ranges_mhz": state.ranges,
        "git_sha": recorded.get("git_sha"),
        "clean_tree": recorded.get("clean_tree"),
        "argv": list(getattr(running, "argv", []) or []),
        "environment": receipt_environment(dict(getattr(running, "environment", {}) or {})),
        "version_start": getattr(running, "version_start", None),
        "version_stop": getattr(running, "version_stop", None),
    }
    document.update(summary)
    document["calls"] = calls
    document["good_calls"] = len(state.ranges)
    document["missing_calls"] = state.missing
    document["time_spent"] = state.spent_rows
    document["pilot_clock_rule"] = PILOT_CLOCK_RULE
    note = _sample_note(seams)
    if note["sample_interval_s"] is None and state.call_intervals:
        note["sample_interval_s"] = _mean(state.call_intervals)
    document.update(note)
    document.update(note_vram(getattr(seams, "vram", None)))
    if getattr(seams, "heartbeat", None) is NO_WATCHDOG:
        document["watchdog"] = NO_WATCHDOG_NOTE
    return document


def run_pilot(
    spec: dict,
    seams,
    *,
    root: Path,
    run_id: str,
    repo: Path,
    calls: int = PILOT_CALLS,
    git: dict | None = None,
    quarantine: Path | None = None,
) -> dict:
    """5090-alone only. Rows go to pilot-e4b/ and never into receipts/ or the table."""

    _check_run_id(run_id)
    require_free(root, run_id, quarantine)
    refuse_strays(root)
    destination = pilot_destination(root, run_id)
    arm = next((item for item in spec["arms"] if item["id"] == "5090-alone"), None)
    if arm is None:
        raise E4bError("the pilot measures 5090-alone")
    # Before the server and before pilot-e4b/ is written. The document keeps this read.
    recorded = _git_at_start(seams, repo, git)
    refuse_dirty_worktree(recorded)
    measurement = _measurement(spec)
    state = _PilotState()
    started_at = utc_now()
    stopped: list[Any] = []
    cleanup_errors: list[str] = []
    _require_ready(seams)
    with seams.server as running:
        _probe(seams, "GET", "/api/version")
        _probe(seams, "GET", "/api/ps")
        try:
            seams.load_resident()
            _require_owned_server(spec, seams, running)
            seams.load_facts = _require_load_lines(seams, running)
            # The prompt is counted on the run-owned server, so only once it is up and proven.
            prompt = prepare_prompt(spec, seams.count_tokens)
            for index in range(calls):
                _run_pilot_call(seams, arm, prompt, measurement, index, state)
        except BaseException as exc:
            stopped.append(exc)
            stopped.append(traceback.format_exc())
        finally:
            if stopped:
                try:
                    seams.unload_resident()
                except Exception as exc:
                    cleanup_errors.append(f"unload_resident: {exc}")
            else:
                seams.unload_resident()
    if stopped:
        _park_aborted_pilot(
            seams=seams,
            root=root,
            run_id=run_id,
            destination=destination,
            calls=calls,
            state=state,
            recorded=recorded,
            cleanup_errors=cleanup_errors,
            started_at=started_at,
            stopped=stopped,
            quarantine=quarantine,
        )
        raise stopped[0]
    needed = PILOT_MIN_GOOD if calls >= PILOT_MIN_GOOD else calls
    if len(state.ranges) < needed:
        raise E4bError(
            f"the pilot has {len(state.ranges)} good calls and {state.missing} missing; "
            f"it needs at least {needed}. {PILOT_CLOCK_RULE}"
        )
    document = _build_pilot_document(
        seams=seams,
        running=running,
        arm=arm,
        measurement=measurement,
        run_id=run_id,
        calls=calls,
        state=state,
        recorded=recorded,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(document, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    _safe_caches(root, [f"compile-cache/{run_id}"])
    return document
