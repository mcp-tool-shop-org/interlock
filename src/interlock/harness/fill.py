"""Live fill-card run. The search in :mod:`interlock.harness.e5` decides.

One model at a time. The grant, the heartbeat and an empty card are checked
before that model's ``/api/show``. Tests pass fakes. The real nvidia-smi and
counter readers run only when a caller builds :func:`real_fill_seams`.
"""

from __future__ import annotations

import datetime
import subprocess
from pathlib import Path

from interlock.adapters.ollama import url_for
from interlock.cli import announce_run
from interlock.guards import WatchdogOptOut, require_card_empty, require_grant, require_heartbeat
from interlock.harness.fill_measure import (
    _apply_spill_baseline,
    _attach_pre_calls,
    _blank_latency,
    _count_leaves_loaded,
    _CountRefused,
    _demote_unchecked_baseline,
    _join,
    _LoadLinesMissing,
    _measured_points,
    _ModelMeasurer,
    _NoBound,
    _ollama,
    _one_window_mib,
    _over,
    _predict_mib,
    _preflight_row,
    _prompt_method,
    _read_dedicated,
    _refuse_confirm_num_predict,
    _Repairable,
    _residency,
    _resume_fill,
    _row,
    _settled_card,
    _stamp_restarts,
    _strip_measurement,
    _stuck_note,
    _sync_restarts,
    _text,
    _unload,
    _UnloadTimeout,
    _Unsettled,
    _weights_mib,
    _WindowOver,
    wait_for_dedicated,
    wait_until_stable,
)
from interlock.harness.fill_preflight import (
    _BACKEND_LINE,
    _CUDA_HEADER,
    _CUDA_HOST,
    _ENV_IN_LOG,
    _FLASH_ARG,
    _FLASH_STATE,
    _HOST_11434,
    _KV_TYPES,
    _LISTENER_PARENT_SCRIPT,
    _MIB,
    _PRE_CALL_POLL_S,
    _REDIRECT,
    _SETTLE_STEP_S,
    ABORT_ERROR,
    ADAPTER_DEDICATED,
    ADAPTER_SHARED,
    DRIVER_ARGV,
    EXE_ENV,
    INCONCLUSIVE,
    LOG_ENV,
    MEMORY_ARGV,
    NVIDIA_SMI_ARGV,
    PREDICTED_OVER,
    UNLOAD_SETTLE_S,
    UNRECORDED,
    UNSETTLED,
    CardSampler,
    FillPreflightError,
    FillSeams,
    _adapters_within,
    _as_set,
    _capture,
    _command_stdout,
    _configured_dll,
    _cooked_mib,
    _host_is_11434,
    _instance_mib,
    _ollama_version,
    _optional_int,
    _optional_reader,
    _powershell_counter,
    _read_configured_log,
    _read_text,
    _runner_pid,
    _window_readings,
    adapter_usage,
    config_facts,
    driver_cuda,
    facts_from_log,
    first_line,
    format_preflight,
    ggml_cuda_sha256,
    install_relative,
    judge_preflight,
    listener_exe,
    listener_log,
    live_run,
    load_line_facts,
    log_redirect,
    match_adapter_instance,
    parse_counter_text,
    parse_mib,
    pin_failure,
    quiet_fill_seams,
    real_fill_seams,
    resolve_fill_paths,
    runner_pid,
    window_delta,
)
from interlock.harness.receipts import write_receipt
from interlock.ollama_supervisor import SupervisorStop, failure_kind
from interlock.receipt import CAPABILITY_OUTCOMES, validate_row

# Keep re-exported modules/helpers referenced so callers and monkeypatches resolve on fill.
_FILL_REEXPORTS = (
    _BACKEND_LINE,
    _CUDA_HEADER,
    _CUDA_HOST,
    _ENV_IN_LOG,
    _FLASH_ARG,
    _FLASH_STATE,
    _HOST_11434,
    _KV_TYPES,
    _LISTENER_PARENT_SCRIPT,
    _MIB,
    _PRE_CALL_POLL_S,
    _REDIRECT,
    _SETTLE_STEP_S,
    ABORT_ERROR,
    ADAPTER_DEDICATED,
    ADAPTER_SHARED,
    DRIVER_ARGV,
    EXE_ENV,
    INCONCLUSIVE,
    LOG_ENV,
    MEMORY_ARGV,
    NVIDIA_SMI_ARGV,
    PREDICTED_OVER,
    UNLOAD_SETTLE_S,
    UNRECORDED,
    UNSETTLED,
    CardSampler,
    _adapters_within,
    _apply_spill_baseline,
    _as_set,
    _attach_pre_calls,
    _blank_latency,
    _capture,
    _command_stdout,
    _configured_dll,
    _cooked_mib,
    _count_leaves_loaded,
    _CountRefused,
    _demote_unchecked_baseline,
    _host_is_11434,
    _instance_mib,
    _LoadLinesMissing,
    _measured_points,
    _NoBound,
    _ollama_version,
    _one_window_mib,
    _optional_int,
    _optional_reader,
    _over,
    _powershell_counter,
    _predict_mib,
    _prompt_method,
    _read_configured_log,
    _read_dedicated,
    _read_text,
    _Repairable,
    _residency,
    _row,
    _runner_pid,
    _settled_card,
    _stuck_note,
    _text,
    _UnloadTimeout,
    _Unsettled,
    _weights_mib,
    _window_readings,
    _WindowOver,
    adapter_usage,
    config_facts,
    driver_cuda,
    facts_from_log,
    first_line,
    ggml_cuda_sha256,
    install_relative,
    judge_preflight,
    listener_exe,
    listener_log,
    live_run,
    load_line_facts,
    log_redirect,
    match_adapter_instance,
    parse_counter_text,
    parse_mib,
    pin_failure,
    quiet_fill_seams,
    real_fill_seams,
    resolve_fill_paths,
    runner_pid,
    subprocess,
    wait_for_dedicated,
    wait_until_stable,
    window_delta,
)


def _iso(epoch: float) -> str:
    return datetime.datetime.fromtimestamp(epoch, tz=datetime.UTC).isoformat(timespec="seconds")


def _measure_model(
    spec: dict,
    entry: dict,
    adapter,
    seams: FillSeams,
    *,
    grant: str | None,
    spec_rel: str,
    run_id: str,
    date: str,
    notes: str,
    supervisor=None,
    repair: list | None = None,
) -> dict:
    return _ModelMeasurer(
        spec,
        entry,
        adapter,
        seams,
        grant=grant,
        spec_rel=spec_rel,
        run_id=run_id,
        date=date,
        notes=notes,
        supervisor=supervisor,
        repair=repair,
    ).run()


def _run_preflight_once(
    spec: dict,
    entry: dict,
    seams: FillSeams,
    root: Path,
    rows: list[dict],
    *,
    grant: str | None,
    spec_rel: str,
    run_id: str,
    date: str,
    notes: str,
) -> None:
    if getattr(seams, "preflight_done", False):
        return
    seams.preflight_done = True
    reader = getattr(seams, "preflight", None)
    if not callable(reader):
        return
    try:
        record = reader(spec, root)
    except FillPreflightError as exc:
        kept = exc.record if isinstance(exc.record, dict) else None
        if kept is not None:
            rows.append(
                _preflight_row(
                    spec,
                    entry,
                    grant=grant,
                    spec_rel=spec_rel,
                    run_id=run_id,
                    date=date,
                    notes=_join(str(exc), notes),
                    record=kept,
                )
            )
        from interlock.harness.runner import RunnerError

        raise RunnerError(str(exc)) from exc
    print(format_preflight(record), end="")
    seams.preflight_record = record


def _confirm_post_model_row(
    row: dict,
    entry: dict,
    supervisor,
    marker,
    pending_retry: set[str],
) -> str | None:
    if not row.get("aborted"):
        if supervisor is not None:
            try:
                supervisor.confirm_backend()
            except SupervisorStop as exc:
                _sync_restarts(supervisor, marker)
                marker.note_failure(entry["model"], str(exc))
                row["notes"] = _join(str(exc), row.get("notes") or "")
                _strip_measurement(row)
                return str(exc)
        if entry["model"] in pending_retry:
            row["settings"]["retried"] = True
            pending_retry.discard(entry["model"])
        if supervisor is not None and supervisor.consume_cold_after_restart():
            row["settings"]["cold_after_restart"] = True
    return None


def _finalize_fill_receipts(rows: list[dict], root: Path, run_id: str, marker, tracer) -> None:
    if not rows:
        return
    _stamp_restarts(rows, marker)
    if tracer is not None:
        for row in rows:
            tag = (row.get("model") or {}).get("repo_or_tag")
            if row.get("outcome") not in CAPABILITY_OUTCOMES and tag:
                row.setdefault("artifacts", {}).update(tracer.artifacts(tag))
    write_receipt(root, run_id, rows)


def _measure_roster_entry(
    spec: dict,
    entry: dict,
    roster: list[dict],
    adapter,
    seams: FillSeams,
    *,
    grant: str | None,
    spec_rel: str,
    run_id: str,
    date: str,
    notes: str,
    supervisor,
    models: list[str] | None,
    tracer,
    repair: list[tuple[str, str]],
) -> dict:
    if supervisor is not None:
        supervisor.begin_measurement()
    if tracer is not None:
        tracer.begin_slot(arm=entry["model"], index=f"fill:{entry['model']}")
    try:
        row = _measure_model(
            spec,
            entry,
            adapter,
            seams,
            grant=grant,
            spec_rel=spec_rel,
            run_id=run_id,
            date=date,
            notes=notes,
            supervisor=supervisor,
            repair=repair,
        )
    finally:
        extra = _unload(adapter, entry["model"])
        if supervisor is not None:
            supervisor.end_measurement()
        if tracer is not None:
            tracer.end_slot()
    if models is not None:
        row.setdefault("settings", {})["models"] = [item["model"] for item in roster]
        validate_row(row)
    if extra and extra not in (row.get("notes") or ""):
        row["notes"] = _join(row.get("notes") or "", extra)
        row["aborted"] = True
    if extra and supervisor is not None:
        unload_kind = failure_kind(extra)
        if unload_kind:
            repair.append((unload_kind, extra))
    return row


def run_fill_card(
    spec: dict,
    *,
    adapters: dict,
    seams: FillSeams,
    grant: str | None,
    root: Path,
    spec_rel: str,
    run_id: str,
    date: str,
    heartbeat: Path | WatchdogOptOut | None,
    wall,
    marker,
    notes: str = "",
    supervisor=None,
    models: list[str] | None = None,
    tracer=None,
) -> list[dict]:
    """Measure each roster model. Unload at the end of the model and on any exit."""

    _refuse_confirm_num_predict(spec.get("confirm_num_predict", 1))
    rows: list[dict] = []
    stop_note = None
    retries: dict[str, int] = {}
    pending_retry: set[str] = set()
    roster = (
        list(spec["models"])
        if models is None
        else [entry for entry in spec["models"] if entry["model"] in set(models)]
    )
    record_checked = False
    index = 0
    try:
        while index < len(roster):
            entry = roster[index]
            if supervisor is not None and not record_checked:
                supervisor.check_start_record(url_for("5090"))
                if supervisor.restarts_disabled:
                    marker.note_restart_disabled(supervisor.restarts_disabled)
                record_checked = True
            require_grant(grant, uses_5090=True)
            require_heartbeat(heartbeat, wall())
            adapter = _ollama(adapters)
            require_card_empty(adapter.loaded_models())
            _run_preflight_once(
                spec, entry, seams, root, rows, grant=grant, spec_rel=spec_rel, run_id=run_id, date=date, notes=notes
            )
            marker.entered = True
            repair: list[tuple[str, str]] = []
            row = _measure_roster_entry(
                spec,
                entry,
                roster,
                adapter,
                seams,
                grant=grant,
                spec_rel=spec_rel,
                run_id=run_id,
                date=date,
                notes=notes,
                supervisor=supervisor,
                models=models,
                tracer=tracer,
                repair=repair,
            )
            resumed = _resume_fill(supervisor, marker, entry, repair, spec, retries, row)
            if resumed == "retry":
                pending_retry.add(entry["model"])
                continue
            if resumed == "stop":
                rows.append(row)
                stop_note = row.get("notes") or "fill-card step failed"
                break
            if resumed == "next":
                rows.append(row)
                index += 1
                continue
            confirm_err = _confirm_post_model_row(row, entry, supervisor, marker, pending_retry)
            rows.append(row)
            if confirm_err is not None:
                stop_note = confirm_err
                break
            if row.get("aborted"):
                stop_note = row.get("notes") or "fill-card step failed"
                break
            index += 1
    finally:
        try:
            _finalize_fill_receipts(rows, root, run_id, marker, tracer)
        finally:
            if marker.entered:
                marker.close(_iso(wall()))
    if stop_note:
        from interlock.harness.runner import RunnerError

        raise RunnerError(stop_note)
    announce_run(rows, finished=True)
    return rows
