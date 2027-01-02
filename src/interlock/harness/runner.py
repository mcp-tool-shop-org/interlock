"""Dry-run a committed spec, or run one against adapters the caller supplies.

The command-line dry-run does not stat the heartbeat, does not call an adapter,
and does not launch offrig. A library run with fake adapters is how the timing
math and the receipt shape are tested. The command's real path is run_spec:
every guard (interpreter, procedure, flag, committed blob, card state) refuses
before an adapter is built or called; then run_interleaved measures.
"""

from __future__ import annotations

import datetime
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any

from interlock.adapters.registry import for_engine
from interlock.guards import (
    NO_WATCHDOG,
    NO_WATCHDOG_NOTE,
    GuardError,
    WatchdogOptOut,
    require_heartbeat,
)
from interlock.harness.fill import quiet_fill_seams, real_fill_seams, run_fill_card
from interlock.harness.interleaved_session import _InterleavedSession
from interlock.harness.lock import require_unmodified
from interlock.harness.marker import RunMarker
from interlock.harness.receipts import (
    reset_run_tree_state,
    set_run_tree_state,
    write_receipt,
)
from interlock.harness.runner_dry import (
    RunnerError,
    _compile_ceiling,
    _prompt_built_at_runtime,
    _storage_lines,
    devices_not_started,
    dry_run,
    parse_models,
    parse_quants,
    resolve_models,
    resolve_quants,
)
from interlock.harness.runner_helpers import (
    CALL_CEILING_DEFAULT,
    DELETE_FAILURES_KEPT,
    PASSTHROUGH,
    SENSOR_KEYS,
    STOP_SUFFIX,
    _artifacts,
    _block_plan,
    _cache_dirs,
    _call_bound,
    _call_ceiling,
    _card_guards,
    _card_probe,
    _check_run_id,
    _companion,
    _compile_rejection_evidence,
    _compile_timeout_evidence,
    _count_leaves_loaded,
    _count_settings,
    _cpu_percent_max,
    _cpu_sample,
    _dataset_prompt,
    _debug_only,
    _drift_arms,
    _drift_id,
    _drop_caches,
    _extra_settings,
    _finish_slot_probe,
    _genai_summary,
    _guard_flags,
    _is_compile_rejection,
    _is_rejection,
    _iso,
    _keep_alive_unloads,
    _label,
    _ollama_prompt_method,
    _ollama_repair_kind,
    _prompt_counts,
    _record,
    _refuse_repo_interpreter,
    _rejection_evidence,
    _reported_outcome,
    _request,
    _rerun_settings,
    _resolved,
    _rmtree_clearing_readonly,
    _row_path,
    _salted,
    _series,
    _session,
    _shape_key,
    _slots,
    _spec_devices,
    _start_state,
    _static_length,
    _summary,
    _unload,
    _uses_5090,
    check_flags,
    compiler_message,
    device_lost_error,
    hang_error,
    heartbeat_path,
    native_binary_rejected_error,
)
from interlock.harness.spec import load_spec
from interlock.harness.tree_guard import guard_run_tree, origin_main_ahead_warning
from interlock.harness.watch import WatchHooks

try:  # the CPU-window evidence of ruling #36's addendum; never a step failure
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

# Keep re-exported modules/helpers referenced so callers and monkeypatches continue to resolve on runner.
_RUNNER_REEXPORTS = (
    CALL_CEILING_DEFAULT,
    DELETE_FAILURES_KEPT,
    PASSTHROUGH,
    SENSOR_KEYS,
    STOP_SUFFIX,
    _artifacts,
    _block_plan,
    _cache_dirs,
    _call_bound,
    _call_ceiling,
    _check_run_id,
    _companion,
    _compile_ceiling,
    _compile_rejection_evidence,
    _compile_timeout_evidence,
    _count_leaves_loaded,
    _count_settings,
    _cpu_percent_max,
    _cpu_sample,
    _dataset_prompt,
    _debug_only,
    _drift_arms,
    _drift_id,
    _drop_caches,
    _extra_settings,
    _finish_slot_probe,
    _genai_summary,
    _guard_flags,
    _is_compile_rejection,
    _is_rejection,
    _keep_alive_unloads,
    _label,
    _ollama_prompt_method,
    _ollama_repair_kind,
    _prompt_built_at_runtime,
    _prompt_counts,
    _record,
    _rejection_evidence,
    _reported_outcome,
    _request,
    _rerun_settings,
    _resolved,
    _rmtree_clearing_readonly,
    _row_path,
    _salted,
    _series,
    _session,
    _shape_key,
    _slots,
    _start_state,
    _static_length,
    _storage_lines,
    _summary,
    _unload,
    compiler_message,
    device_lost_error,
    devices_not_started,
    dry_run,
    hang_error,
    native_binary_rejected_error,
    parse_models,
    parse_quants,
    psutil,
    require_heartbeat,
    shutil,
    threading,
)


def real_adapters(spec: dict) -> dict:
    """One registry adapter per engine the spec names. Construction touches no device."""

    return {engine: for_engine(engine) for engine in sorted({arm["engine"] for arm in spec["arms"]})}


def run_interleaved(
    adapters: dict,
    *,
    grant: str | None,
    npu_session: str | None,
    cpu_window: str | None,
    root: Path,
    repo: Path,
    spec_path: Path,
    run_id: str,
    date: str,
    env: dict | None = None,
    notes: str = "",
    wall=None,
    watch: WatchHooks | None = None,
    marker: RunMarker | None = None,
    supervisor=None,
    tracer=None,
) -> list[dict]:
    """Run a committed interleaved spec."""

    return _InterleavedSession(
        adapters,
        grant=grant,
        npu_session=npu_session,
        cpu_window=cpu_window,
        root=root,
        repo=repo,
        spec_path=spec_path,
        run_id=run_id,
        date=date,
        env=env,
        notes=notes,
        wall=wall,
        watch=watch,
        marker=marker,
        supervisor=supervisor,
        tracer=tracer,
    ).execute()


def _validate_run_spec_options(
    spec: dict,
    *,
    models: list[str] | None,
    quants: list[str] | None,
    host_ram_projection: str | None,
    host_ram_safety: str | float | None,
    trace: str,
) -> tuple[list[dict] | None, list[str] | None]:
    chosen_models = None
    recorded_models = None
    if models is not None:
        if spec.get("procedure") != "fill-card" and spec.get("platform") != "linux-cuda":
            raise RunnerError("--models is for a fill-card spec")
        chosen_models, recorded_models = resolve_models(spec, models)
    if quants is not None:
        if spec.get("platform") != "linux-cuda":
            raise RunnerError("--quants is for a linux-cuda spec")
        roster = chosen_models if chosen_models is not None else resolve_models(spec, None)[0]
        chosen_models = resolve_quants(roster, quants)
    if host_ram_projection is not None or host_ram_safety is not None:
        from interlock.harness.linux_cuda import HostRamState, parse_host_ram_safety

        if spec.get("platform") != "linux-cuda":
            raise RunnerError("--host-ram-projection and --host-ram-safety are for a linux-cuda spec")
        HostRamState(mode=host_ram_projection or "on", factor=parse_host_ram_safety(host_ram_safety))
    if trace == "off" and any("trace" in arm for arm in spec.get("arms") or [] if isinstance(arm, dict)):
        raise RunnerError("REFUSED: this spec traces some arms and not others; run it with --trace relay or events")
    if trace != "off" and spec.get("id") == "E4b":
        raise RunnerError(f"REFUSED: --trace {trace} is not wired for E4b; run this spec with --trace off")
    return chosen_models, recorded_models


def _check_output_collisions(root: Path, name: str) -> None:
    if (root / "receipts" / f"{name}.jsonl").exists():
        raise GuardError(f"REFUSED: receipts/{name}.jsonl already exists; pass --run-id for another name")
    for suffix in ("atof", "events"):
        if (root / "logs" / f"{name}.{suffix}.jsonl").exists():
            raise GuardError(
                f"REFUSED: logs/{name}.{suffix}.jsonl already exists from an earlier traced attempt; "
                "pass --run-id for another name"
            )


def _dispatch_linux_cuda(
    spec: dict,
    *,
    chosen_models: list[dict] | None,
    spec_path: Path,
    spec_rel: str,
    root: Path,
    name: str,
    stamp: str,
    seams: Any,
    marker: RunMarker,
    wall,
    host_ram_projection: str | None,
    host_ram_safety: str | float | None,
) -> list[dict]:
    from interlock.harness.linux_cuda import (
        LinuxOllamaServer,
        probe_linux_gpu,
        run_linux_spec,
        validate_loopback_ollama_host,
    )

    linux_spec = dict(spec)
    if chosen_models is not None:
        linux_spec["models"] = chosen_models
    seam_map = seams if isinstance(seams, dict) else {}
    seam_host = seam_map.get("host", "127.0.0.1:11441")
    validate_loopback_ollama_host(seam_host)
    remote_dev = seam_map.get("remote_device")
    vram_sampler = seam_map.get("sample_vram_mib")
    if remote_dev is None or vram_sampler is None:
        probed_dev, probed_sampler = probe_linux_gpu(
            nvml_module=seam_map.get("nvml"), runner=seam_map.get("runner"), pool=seam_map.get("pool")
        )
        remote_dev = remote_dev or probed_dev
        vram_sampler = vram_sampler or probed_sampler
    server = seam_map.get("server")
    owns_srv = False
    if server is None and any(k in seam_map for k in ("popen", "http_get", "http_post", "host", "log_path")):
        server = LinuxOllamaServer(
            host=seam_host,
            log_path=seam_map.get("log_path", root / "logs" / f"{name}.ollama.log"),
            popen=seam_map.get("popen"),
            http_get=seam_map.get("http_get"),
            http_post=seam_map.get("http_post"),
        )
        server.start()
        owns_srv = True
    def _persist_progress(done: list[dict[str, Any]]) -> None:
        write_receipt(root, name, done)

    marker.entered = True
    close_reason: str | None = None
    try:
        rows = run_linux_spec(
            linux_spec,
            spec_path=spec_path,
            spec_rel=spec_rel,
            run_id=name,
            date=stamp,
            remote_device=remote_dev,
            sample_vram_mib=vram_sampler,
            server=server,
            on_rows=_persist_progress,
            host_ram_projection=host_ram_projection or "on",
            host_ram_safety=host_ram_safety,
        )
        write_receipt(root, name, rows)
        return rows
    except BaseException as exc:
        close_reason = str(exc) or type(exc).__name__
        raise
    finally:
        try:
            if owns_srv and server is not None:
                server.stop()
        finally:
            marker.close(_iso(wall()), close_reason)


def _dispatch_fill_card(
    spec: dict,
    *,
    adapters: dict | None,
    seams: Any,
    grant: str | None,
    root: Path,
    spec_rel: str,
    name: str,
    stamp: str,
    heartbeat: Path | WatchdogOptOut | None,
    wall,
    marker: RunMarker,
    notes: str,
    supervisor: Any,
    recorded_models: list[str] | None,
    trace: str,
) -> list[dict]:
    injected = adapters is not None
    if adapters is None:
        adapters = {"ollama": for_engine("ollama")}
    chosen = seams if seams is not None else (quiet_fill_seams() if injected else real_fill_seams(adapters["ollama"]))
    from interlock.calltrace import Tracer, instrument, release

    tracer = Tracer(root=root, run_id=name, mode=trace)
    with tracer:
        instrument(adapters, tracer)
        try:
            return run_fill_card(
                spec,
                adapters=adapters,
                seams=chosen,
                grant=grant,
                root=root,
                spec_rel=spec_rel,
                run_id=name,
                date=stamp,
                heartbeat=heartbeat_path(heartbeat),
                wall=wall,
                marker=marker,
                notes=notes,
                supervisor=supervisor,
                models=recorded_models,
                tracer=tracer,
            )
        finally:
            release(adapters)


def _dispatch_interleaved(
    spec: dict,
    *,
    adapters: dict | None,
    grant: str | None,
    npu_session: str | None,
    cpu_window: str | None,
    root: Path,
    spec_path: Path,
    name: str,
    stamp: str,
    notes: str,
    heartbeat: Path | WatchdogOptOut | None,
    wall,
    watch: WatchHooks | None,
    marker: RunMarker,
    supervisor: Any,
    trace: str,
) -> list[dict]:
    if adapters is None:
        adapters = real_adapters(spec)
    from interlock.calltrace import Tracer, instrument, release

    per_arm = any("trace" in arm for arm in spec["arms"])
    tracer = Tracer(root=root, run_id=name, mode=trace, per_arm=per_arm)
    with tracer:
        instrument(adapters, tracer)
        try:
            if _uses_5090(spec):
                _card_guards(_card_probe(adapters, spec), heartbeat_path(heartbeat), wall())
            return run_interleaved(
                adapters,
                grant=grant,
                npu_session=npu_session,
                cpu_window=cpu_window,
                root=root,
                repo=root,
                spec_path=spec_path,
                run_id=name,
                date=stamp,
                notes=notes,
                wall=wall,
                watch=watch,
                marker=marker,
                supervisor=supervisor,
                tracer=tracer,
            )
        finally:
            release(adapters)


def run_spec(
    spec_path: Path,
    *,
    root: Path,
    grant: str | None = None,
    npu_session: str | None = None,
    cpu_window: str | None = None,
    run_id: str | None = None,
    date: str | None = None,
    notes: str = "",
    adapters: dict | None = None,
    heartbeat: Path | WatchdogOptOut | None = None,
    wall=None,
    python_path: str | None = None,
    watch: WatchHooks | None = None,
    seams=None,
    supervisor=None,
    pilot: bool = False,
    e4b_seams=None,
    quarantine: Path | None = None,
    pairs: list[str] | None = None,
    models: list[str] | None = None,
    trace: str = "off",
    quants: list[str] | None = None,
    host_ram_projection: str | None = None,
    host_ram_safety: str | float | None = None,
    allow_dirty: bool = False,
    on_warning=None,
) -> list[dict] | dict:
    """Run a committed spec. Every refusal lands before device contact."""

    _refuse_repo_interpreter(root, Path(python_path or sys.executable))
    spec = load_spec(spec_path)
    if heartbeat is NO_WATCHDOG:
        notes = f"{notes}. {NO_WATCHDOG_NOTE}" if notes else NO_WATCHDOG_NOTE
    chosen_models, recorded_models = _validate_run_spec_options(
        spec,
        models=models,
        quants=quants,
        host_ram_projection=host_ram_projection,
        host_ram_safety=host_ram_safety,
        trace=trace,
    )
    if spec.get("id") == "E4b":
        from interlock.harness.e4b import run_from_cli

        return run_from_cli(
            spec,
            spec_path=spec_path,
            root=root,
            repo=root,
            grant=grant,
            npu_session=npu_session,
            run_id=run_id,
            pilot=pilot,
            seams=e4b_seams,
            notes=notes,
            quarantine=quarantine,
            pairs=pairs,
            heartbeat=heartbeat,
        )
    if pilot:
        from interlock.harness.e4b import E4bError

        raise E4bError("--pilot is only for E4b")
    check_flags(spec, grant, npu_session, cpu_window)
    blob = require_unmodified(root, spec_path)
    tree_record = guard_run_tree(root, allow_dirty=allow_dirty)
    warning = origin_main_ahead_warning(root)
    if warning:
        (on_warning or (lambda msg: print(msg, file=sys.stderr)))(warning)
    stamp = date or datetime.date.today().isoformat()
    name = run_id or f"{spec['id'].lower()}-{stamp}"
    _check_output_collisions(root, name)
    wall = wall or time.time
    if supervisor is not None:
        if grant and not getattr(supervisor, "grant", None):
            supervisor.grant = grant
        if getattr(supervisor, "heartbeat", None) is None and heartbeat is not None:
            supervisor.heartbeat = heartbeat
    spec_rel = spec_path.resolve().relative_to(root.resolve()).as_posix()
    devices = (
        _spec_devices(spec)
        if spec.get("platform") == "linux-cuda"
        else ({"5090"} if spec["procedure"] == "fill-card" else _spec_devices(spec))
    )
    marker = RunMarker(root, name, spec_rel=spec_rel, spec_blob=blob, devices=devices, start=_iso(wall()))
    marker.note_tree(tree_record)
    marker.write()
    tree_token = set_run_tree_state(
        {"head_commit": tree_record["head_commit"], "tree_clean": tree_record["tree_clean"]}
    )
    try:
        if spec.get("platform") == "linux-cuda":
            return _dispatch_linux_cuda(
                spec,
                chosen_models=chosen_models,
                spec_path=spec_path,
                spec_rel=spec_rel,
                root=root,
                name=name,
                stamp=stamp,
                seams=seams,
                marker=marker,
                wall=wall,
                host_ram_projection=host_ram_projection,
                host_ram_safety=host_ram_safety,
            )
        if spec["procedure"] == "fill-card":
            return _dispatch_fill_card(
                spec,
                adapters=adapters,
                seams=seams,
                grant=grant,
                root=root,
                spec_rel=spec_rel,
                name=name,
                stamp=stamp,
                heartbeat=heartbeat,
                wall=wall,
                marker=marker,
                notes=notes,
                supervisor=supervisor,
                recorded_models=recorded_models,
                trace=trace,
            )
        if spec["procedure"] != "interleaved":
            raise GuardError(
                f"REFUSED: a {spec['procedure']!r} spec has no run path; this command runs interleaved specs"
            )
        return _dispatch_interleaved(
            spec,
            adapters=adapters,
            grant=grant,
            npu_session=npu_session,
            cpu_window=cpu_window,
            root=root,
            spec_path=spec_path,
            name=name,
            stamp=stamp,
            notes=notes,
            heartbeat=heartbeat,
            wall=wall,
            watch=watch,
            marker=marker,
            supervisor=supervisor,
            trace=trace,
        )
    finally:
        reset_run_tree_state(tree_token)
        if not marker.entered:
            marker.discard()
