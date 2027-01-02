"""Generate cell measurement and generate-ladder sweep for Linux CUDA."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from interlock.devices import RemoteDeviceIdentity
from interlock.families import stamp_family
from interlock.harness.linux_cuda_calibrate import (
    _calibrate_ladder_prompt,
    _cell_nonce,
    _check_fully_resident,
    _evaluated_or_requested,
    _evaluated_tokens,
    _failure_for,
    ladder_prefix,
    ladder_prompt,
    ladder_window,
)
from interlock.harness.linux_cuda_env import (
    _ACTIVE_LADDER_STEP,
    _CELL_EPOCH,
    CALIBRATION_TIMEOUT_S,
    CELL_DEADLINE_S,
    CELL_WALL_S,
    GENERATE_CONCURRENCIES,
    GENERATE_LADDER_VERSION,
    GENERATE_PROMPT_LENGTHS,
    PREFILL_TOK_S_CEILING,
    REQUEST_TIMEOUT_DECODE_ALLOWANCE_S,
    UNRECORDED,
    HostRamState,
    LinuxShapeFailure,
    _lc_attr,
    cgroup_memory_limit_mib,
    compute_abort_mib,
    load_record,
    project_host_ram,
)
from interlock.harness.linux_cuda_rows import _stamp_load_fields, build_linux_failure_row
from interlock.harness.linux_cuda_server import (
    LinuxOllamaServer,
    _load_report,
    _mark_rig_check,
    _phase,
    _post,
    _ProgressRows,
    _query_ps_entry,
    _sample_during_cell,
    _sampler_evidence,
    _unload_step_models,
    _with_deadline,
    request_timeout_s,
)
from interlock.harness.model_manager import OLLAMA_READY_SIGNAL, LoadRecord, OllamaModelManager
from interlock.receipt import validate_row

__all__ = [
    "_calibrate_ladder_prompt",
    "_cell_nonce",
    "_check_fully_resident",
    "_evaluated_or_requested",
    "_evaluated_tokens",
    "_failure_for",
    "_measure_generate_cell",
    "_note_host_ram_load",
    "ladder_prefix",
    "ladder_prompt",
    "ladder_window",
    "measure_linux_ollama_generate",
    "run_linux_generate_ladder",
]


def measure_linux_ollama_generate(
    server: LinuxOllamaServer,
    sample_vram_mib: Callable[[], tuple[int, int]],
    *,
    model: str,
    prompt_tokens: int,
    concurrency: int,
    num_predict: int = 128,
    repeats: int = 3,
    clock: Callable[[], float] = time.perf_counter,
    host_ram: HostRamState | None = None,
    cgroup_path: Path | None = None,
    model_manager: OllamaModelManager | None = None,
    quant: str = UNRECORDED,
    size_bytes: int | None = None,
) -> dict[str, Any]:
    """Measure one cell, and say which sampler the cell used (and why the run switched) in the result or the failure."""

    outer_epoch = _CELL_EPOCH.get()
    projection: dict[str, Any] = {}
    try:
        result = _measure_generate_cell(
            server,
            sample_vram_mib,
            model=model,
            prompt_tokens=prompt_tokens,
            concurrency=concurrency,
            num_predict=num_predict,
            repeats=repeats,
            clock=clock,
            host_ram=host_ram,
            cgroup_path=cgroup_path,
            projection=projection,
            model_manager=model_manager,
            quant=quant,
            size_bytes=size_bytes,
        )
    except LinuxShapeFailure as exc:
        exc.evidence = {**(exc.evidence or {}), **_sampler_evidence(sample_vram_mib)}
        if projection:
            exc.evidence.setdefault("host_ram_projection", projection)
        raise
    finally:
        _CELL_EPOCH.set(outer_epoch)
    measured = {**result, **_sampler_evidence(sample_vram_mib)}
    if projection:
        measured["host_ram_projection"] = projection
    return measured


def _note_host_ram_load(
    host_ram: HostRamState | None, server: Any, *, cell: str, num_ctx: int, slots: int
) -> None:
    """Make this cell's load the run's last one, when the server log shows it printed its KV size."""

    if host_ram is None or host_ram.mode != "on":
        return
    record = load_record(_load_report(server), cell=cell, num_ctx_req=num_ctx, slots_req=slots)
    if record is not None:
        host_ram.prev_load = record


def _resolve_cell_step_state(
    server: LinuxOllamaServer,
    clock: Callable[[], float],
    *,
    model: str,
    model_manager: OllamaModelManager | None,
    quant: str,
    size_bytes: int | None,
) -> tuple[OllamaModelManager | None, str, int | None]:
    step_state = _ACTIVE_LADDER_STEP.get()
    active_manager = model_manager
    eff_quant = quant
    eff_size_bytes = size_bytes
    if active_manager is None and step_state is not None:
        if step_state.get("manager") is None:
            step_state["manager"] = OllamaModelManager(server, clock=clock)
        active_manager = step_state["manager"]
        if eff_quant == UNRECORDED and step_state.get("quant"):
            eff_quant = str(step_state["quant"])
        if eff_size_bytes is None and step_state.get("size_bytes") is not None:
            eff_size_bytes = int(step_state["size_bytes"])
    if active_manager is not None and step_state is not None:
        step_state.setdefault("loaded_pairs", []).append((active_manager, model))
    return active_manager, eff_quant, eff_size_bytes


def _check_cell_host_ram(
    host_ram: HostRamState | None,
    projection: dict[str, Any],
    *,
    cell: str,
    num_ctx: int,
    slots: int,
    cgroup_path: Path | None,
) -> None:
    if host_ram is None:
        return
    if host_ram.mode != "on":
        projection.update(host_ram.skipped(""))
        return
    host_ram.cells += 1
    prev = host_ram.prev_load
    if prev is None:
        projection.update(
            host_ram.skipped("first load of run" if host_ram.cells == 1 else "no earlier load with a size line")
        )
        return
    verdict, reason = project_host_ram(
        prev,
        num_ctx_next=num_ctx,
        slots_next=slots,
        factor=host_ram.factor,
        cgroup_max_mib=cgroup_memory_limit_mib(cgroup_path),
    )
    projection.update(verdict)
    if reason is not None:
        _phase(f"{cell}: refused before its load: {reason}")
        raise LinuxShapeFailure("oom", reason, peak_mib=None, evidence={"host_ram_projection": verdict})


def _prepare_cell_server_and_load(
    server: LinuxOllamaServer,
    sample_vram_mib: Callable[[], tuple[int, int]],
    *,
    active_manager: OllamaModelManager | None,
    host_ram: HostRamState | None,
    model: str,
    eff_quant: str,
    eff_size_bytes: int | None,
    prompt_tokens: int,
    concurrency: int,
    num_ctx: int,
    slots: int,
    cell: str,
    calibration_budget: dict[str, Any],
) -> tuple[int, Any, LoadRecord | None]:
    restarts_before = getattr(server, "restarts", 0)
    ensure_parallel = getattr(server, "ensure_parallel", None)
    if callable(ensure_parallel):
        ensure_parallel(max(1, concurrency))
    parallel_restarted = getattr(server, "restarts", 0) != restarts_before
    begin_cell = getattr(server, "begin_cell", None)
    if callable(begin_cell):
        begin_cell()
    epoch = getattr(server, "epoch", None)
    _phase(f"{cell}: start, sampling VRAM")
    used_before, _ = _sample_during_cell(sample_vram_mib)
    peak_mib = used_before
    load_rec: LoadRecord | None = None
    if active_manager is not None:
        try:
            if parallel_restarted and hasattr(active_manager, "forget") and not active_manager.still_loaded(model):
                active_manager.forget(model)
            load_rec = active_manager.ensure_loaded(model, eff_quant, num_ctx, size_bytes=eff_size_bytes)
        except BaseException as exc:
            _note_host_ram_load(host_ram, server, cell=f"p{prompt_tokens} c{concurrency}", num_ctx=num_ctx, slots=slots)
            raise _failure_for(server, exc, peak_mib, calibration_budget) from exc
    return peak_mib, epoch, load_rec


def _check_cell_wall_and_slots(
    server: LinuxOllamaServer,
    *,
    cell: str,
    cell_started: float,
    clock: Callable[[], float],
    concurrency: int,
    repeats: int,
    verify_s: float,
    peak_mib: int,
    budget: dict[str, Any],
) -> tuple[int, str]:
    pass_s = math.ceil(max(1, concurrency) * verify_s) + REQUEST_TIMEOUT_DECODE_ALLOWANCE_S
    projected_s = (1 + max(1, repeats)) * pass_s
    _phase(
        f"{cell}: calibrated in {clock() - cell_started:.1f} s (verify {verify_s:.1f} s); projected {projected_s} s "
        f"for {1 + max(1, repeats)} passes"
    )
    if projected_s > CELL_WALL_S:
        raise LinuxShapeFailure(
            "timeout",
            f"projected {projected_s} s > cell wall {CELL_WALL_S} s; not run "
            f"({1 + max(1, repeats)} passes of about {pass_s} s, from a {verify_s:.1f} s verify call at "
            f"concurrency {concurrency})",
            peak_mib=peak_mib,
            evidence=budget,
        )
    reported_slots = getattr(server, "effective_slots", lambda: None)()
    if isinstance(reported_slots, int) and not isinstance(reported_slots, bool):
        if reported_slots < concurrency:
            raise LinuxShapeFailure(
                "unmeasured",
                f"the server ran {reported_slots} slot(s) for concurrency {concurrency}; the requests would queue",
                peak_mib=peak_mib,
                evidence=budget,
            )
        return reported_slots, "llama-server log"
    return max(1, concurrency), "requested OLLAMA_NUM_PARALLEL (not read from the server log)"


def _run_generate_pass(
    pass_no: int,
    phase: str,
    total_passes: int,
    *,
    cell: str,
    workers: int,
    evaluated: int,
    num_predict: int,
    call_once: Callable[[int], dict[str, Any]],
    clock: Callable[[], float],
    sample_vram_mib: Callable[[], tuple[int, int]],
    peak_mib: int,
) -> tuple[dict[str, Any], list[float], int]:
    first = pass_no * workers + 1
    _phase(f"{cell}: pass {pass_no + 1} of {total_passes} ({phase}) sent")
    started = clock()
    if workers == 1:
        pass_resps = [call_once(first)]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pass_resps = list(pool.map(call_once, range(first, first + workers)))
    wall_s = max(clock() - started, 1e-9)
    _phase(f"{cell}: pass {pass_no + 1} answered in {wall_s:.1f} s, sampling VRAM")
    used_now, _ = _sample_during_cell(sample_vram_mib)
    peak_mib = max(peak_mib, used_now)
    prefill_ns = [int(r.get("prompt_eval_duration") or 0) for r in pass_resps]
    if min(prefill_ns) <= 0:
        raise LinuxShapeFailure("unmeasured", "Ollama reported no prompt_eval_duration; the prefill is unknown")
    prefill_tok_s = evaluated / (min(prefill_ns) / 1_000_000_000.0)
    if prefill_tok_s > PREFILL_TOK_S_CEILING:
        raise LinuxShapeFailure(
            "unmeasured",
            f"a prefill of {evaluated} tokens in {min(prefill_ns) / 1e6:.2f} ms is {prefill_tok_s:,.0f} tok/s, "
            f"over the {PREFILL_TOK_S_CEILING:,.0f} tok/s ceiling: the prompt came from llama-server's cache",
            peak_mib=peak_mib,
        )
    eval_counts = [max(1, int(r.get("eval_count") or num_predict)) for r in pass_resps]
    eval_durations_ns = [int(r.get("eval_duration") or 0) for r in pass_resps]
    total_ns = [int(r.get("total_duration") or 0) for r in pass_resps]
    if min(total_ns) <= 0 or min(eval_durations_ns) <= 0:
        raise LinuxShapeFailure(
            "unmeasured", "Ollama reported no total_duration or eval_duration; the decode window is unknown"
        )
    load_ns = [int(r.get("load_duration") or 0) for r in pass_resps]
    rates = [
        count / (duration / 1_000_000_000.0)
        for count, duration in zip(eval_counts, eval_durations_ns, strict=True)
    ]
    decode_window_s = max(
        (max(total_ns) - min(t - e for t, e in zip(total_ns, eval_durations_ns, strict=True))) / 1e9, 1e-9
    )
    ttft_ns = [t - e - ld for t, e, ld in zip(total_ns, eval_durations_ns, load_ns, strict=True)]
    overhead_ns = [
        t - ld - p - e for t, ld, p, e in zip(total_ns, load_ns, prefill_ns, eval_durations_ns, strict=True)
    ]
    record = {
        "phase": phase,
        "throughput": round(sum(eval_counts) / decode_window_s, 3),
        "end_to_end_tok_s": round(sum(eval_counts) / wall_s, 3),
        "latency_ms": round(wall_s * 1000.0, 3),
        "ttft_ms": round((sum(ttft_ns) / len(ttft_ns)) / 1_000_000.0, 3),
        "prefill_ms": round((sum(prefill_ns) / len(prefill_ns)) / 1_000_000.0, 3),
        "overhead_ms": round((sum(overhead_ns) / len(overhead_ns)) / 1_000_000.0, 3),
        "tokens": sum(eval_counts),
        "requests": workers,
    }
    return record, rates if phase == "repeat" else [], peak_mib


def _measure_generate_cell(
    server: LinuxOllamaServer,
    sample_vram_mib: Callable[[], tuple[int, int]],
    *,
    model: str,
    prompt_tokens: int,
    concurrency: int,
    num_predict: int = 128,
    repeats: int = 3,
    clock: Callable[[], float] = time.perf_counter,
    host_ram: HostRamState | None = None,
    cgroup_path: Path | None = None,
    projection: dict[str, Any] | None = None,
    model_manager: OllamaModelManager | None = None,
    quant: str = UNRECORDED,
    size_bytes: int | None = None,
) -> dict[str, Any]:
    """Measure one ``(prompt_tokens, concurrency)`` cell on a running ``LinuxOllamaServer``."""

    num_ctx = ladder_window(prompt_tokens, num_predict)
    slots = max(1, concurrency)
    cell = f"cell p{prompt_tokens} c{concurrency}"
    active_manager, eff_quant, eff_size_bytes = _resolve_cell_step_state(
        server, clock, model=model, model_manager=model_manager, quant=quant, size_bytes=size_bytes
    )
    if projection is None:
        projection = {}
    _check_cell_host_ram(host_ram, projection, cell=cell, num_ctx=num_ctx, slots=slots, cgroup_path=cgroup_path)

    sent: dict[str, Any] = {"num_ctx_sent": num_ctx}
    calibration_budget: dict[str, Any] = {**sent, "request_timeout_s": CALIBRATION_TIMEOUT_S}
    peak_mib, epoch, load_rec = _prepare_cell_server_and_load(
        server,
        sample_vram_mib,
        active_manager=active_manager,
        host_ram=host_ram,
        model=model,
        eff_quant=eff_quant,
        eff_size_bytes=eff_size_bytes,
        prompt_tokens=prompt_tokens,
        concurrency=concurrency,
        num_ctx=num_ctx,
        slots=slots,
        cell=cell,
        calibration_budget=calibration_budget,
    )
    _CELL_EPOCH.set(epoch)
    cell_started = clock()
    nonce = _cell_nonce(model, prompt_tokens, concurrency)
    if load_rec is not None:
        calibration_budget["load_record"] = load_rec.to_dict()
    _phase(f"{cell}: calibrating (num_ctx {num_ctx}, {concurrency} slot(s))")
    try:
        words, evaluated, verify_s = _calibrate_ladder_prompt(server, model, prompt_tokens, num_ctx, nonce, concurrency)
    except BaseException as exc:
        _note_host_ram_load(host_ram, server, cell=f"p{prompt_tokens} c{concurrency}", num_ctx=num_ctx, slots=slots)
        raise _failure_for(server, exc, peak_mib, calibration_budget) from exc
    _note_host_ram_load(host_ram, server, cell=f"p{prompt_tokens} c{concurrency}", num_ctx=num_ctx, slots=slots)

    budget_s = request_timeout_s(concurrency, verify_s)
    budget: dict[str, Any] = {**sent, "request_timeout_s": budget_s}
    if load_rec is not None:
        budget["load_record"] = load_rec.to_dict()
    slot_count, slot_source = _check_cell_wall_and_slots(
        server,
        cell=cell,
        cell_started=cell_started,
        clock=clock,
        concurrency=concurrency,
        repeats=repeats,
        verify_s=verify_s,
        peak_mib=peak_mib,
        budget=budget,
    )
    workers = max(1, concurrency)
    passes = ("warmup", *("repeat" for _ in range(max(1, repeats))))
    slot_records: list[dict[str, Any]] = []
    per_request: list[float] = []
    prefix_fn = _lc_attr("ladder_prefix", ladder_prefix)

    def _call_once(index: int) -> dict[str, Any]:
        _CELL_EPOCH.set(epoch)
        payload = {
            "model": model,
            "prompt": ladder_prompt(words, prefix_fn(nonce, index)),
            "stream": False,
            "options": {"num_ctx": num_ctx, "num_predict": num_predict, "temperature": 0.0},
        }
        resp = _post(server, "/api/generate", payload, budget_s)
        if isinstance(resp, Mapping) and resp.get("error"):
            raise RuntimeError(str(resp["error"]))
        return dict(resp) if isinstance(resp, Mapping) else {}

    try:
        for pass_no, phase in enumerate(passes):
            rec, rates, peak_mib = _run_generate_pass(
                pass_no,
                phase,
                len(passes),
                cell=cell,
                workers=workers,
                evaluated=evaluated,
                num_predict=num_predict,
                call_once=_call_once,
                clock=clock,
                sample_vram_mib=sample_vram_mib,
                peak_mib=peak_mib,
            )
            slot_records.append(rec)
            per_request.extend(rates)
        size, size_vram = _query_ps_entry(server, model)
        _phase(f"{cell}: end, measured")
    except BaseException as exc:
        failure = _failure_for(server, exc, peak_mib, budget)
        if failure.failure_class == "timeout":
            failure.reason = (
                f"did not finish within {budget_s} s (scaled from a {verify_s:.1f} s verify call at concurrency "
                f"{concurrency})"
            )
            failure.args = (f"timeout: {failure.reason}",)
        raise failure from exc

    repeat_slots = [s for s in slot_records if s["phase"] == "repeat"]
    mid = len(repeat_slots) // 2
    offload_fraction = round(size_vram / size, 6) if size > 0 else 0.0
    return {
        "ttft_ms": float(sorted(float(s["ttft_ms"]) for s in repeat_slots)[mid]),
        "prefill_ms": float(sorted(float(s["prefill_ms"]) for s in repeat_slots)[mid]),
        "overhead_ms": float(sorted(float(s["overhead_ms"]) for s in repeat_slots)[mid]),
        "decode_tok_s": float(sorted(float(s["throughput"]) for s in repeat_slots)[mid]),
        "latency_ms": float(sorted(float(s["latency_ms"]) for s in repeat_slots)[mid]),
        "peak_mib": peak_mib,
        "size": size,
        "size_vram": size_vram,
        "offload_fraction": offload_fraction,
        "cold_load_s": load_rec.cold_load_s if load_rec is not None else 0.0,
        "warm": load_rec.warm if load_rec is not None else False,
        "reloaded": load_rec.reloaded if load_rec is not None else False,
        "load_signal": load_rec.signal if load_rec is not None else OLLAMA_READY_SIGNAL,
        "expires_at": load_rec.expires_at if load_rec is not None else None,
        "slots": slot_records,
        "prompt_tokens_evaluated": evaluated,
        "prompt_tokens_target": prompt_tokens,
        "num_ctx_sent": num_ctx,
        "parallel_slots": slot_count,
        "parallel_slots_source": slot_source,
        "throughput_method": "ollama_durations_decode_window",
        "end_to_end_tok_s": round(float(sorted(float(s["end_to_end_tok_s"]) for s in repeat_slots)[mid]), 3),
        "request_timeout_s": budget_s,
        "cell_wall_s": CELL_WALL_S,
        "per_request_decode_tok_s": round(sum(per_request) / len(per_request), 3) if per_request else None,
    }


def _handle_generate_cell_failure(
    exc: LinuxShapeFailure,
    *,
    prompt_len: int,
    concurrency: int,
    recover: Callable[[], None] | None,
    step_state: dict[str, Any],
    model: str,
    spec_id: str,
    spec_rel: str,
    run_id: str,
    date: str,
    revision_or_digest: str,
    remote_device: RemoteDeviceIdentity,
    num_predict: int,
    not_run: dict[str, Any],
    abort_mib: int,
    engine_version: str,
    quant: str,
    licence: str,
) -> tuple[dict[str, Any], bool]:
    _phase(f"cell p{prompt_len} c{concurrency}: end, {exc.failure_class}")
    deadline_fired = bool((exc.evidence or {}).get("cell_deadline"))
    restarted_now = False
    if deadline_fired:
        if recover is not None:
            _phase(f"cell p{prompt_len} c{concurrency}: outer deadline fired; restarting the server")
            recover()
            restarted_now = True
            mgr = step_state.get("manager")
            if mgr is not None and hasattr(mgr, "forget"):
                mgr.forget(model)
        else:
            _phase(
                f"cell p{prompt_len} c{concurrency}: outer deadline fired; no recover hook, server not restarted"
            )
    ev = exc.evidence or {}
    row = build_linux_failure_row(
        spec_id=spec_id,
        spec_rel=spec_rel,
        run_id=run_id,
        date=date,
        task="generate",
        model=model,
        revision_or_digest=revision_or_digest,
        remote_device=remote_device,
        failure_class=exc.failure_class,
        reason=exc.reason,
        num_ctx=prompt_len,
        num_predict=num_predict,
        prompt_tokens=prompt_len,
        concurrency=concurrency,
        offload=ev.get("offload"),
        request_timeout_s=ev.get("request_timeout_s"),
        num_ctx_sent=ev.get("num_ctx_sent"),
        vram_sampler=ev.get("vram_sampler"),
        vram_sampler_reason=ev.get("vram_sampler_reason"),
        host_ram_projection=ev.get("host_ram_projection") or not_run,
        peak_mib=exc.peak_mib,
        abort_mib=abort_mib,
        engine_version=engine_version,
        quant=quant,
        licence=licence,
        load_cap_s=ev.get("load_cap_s"),
        last_engine_status=ev.get("last_engine_status"),
        load_record=ev.get("load_record"),
    )
    return row, restarted_now


def _build_generate_measured_row(
    measured: Mapping[str, Any],
    *,
    prompt_len: int,
    concurrency: int,
    spec_id: str,
    spec_rel: str,
    run_id: str,
    date: str,
    model: str,
    revision_or_digest: str,
    remote_device: RemoteDeviceIdentity,
    num_predict: int,
    not_run: dict[str, Any],
    abort_mib: int,
    engine_version: str,
    quant: str,
    licence: str,
) -> dict[str, Any]:
    ttft_ms = float(measured["ttft_ms"])
    decode_tok_s = float(measured["decode_tok_s"])
    latency_ms = float(measured.get("latency_ms", ttft_ms))
    peak_mib = int(measured["peak_mib"])
    size = int(measured["size"])
    size_vram = int(measured["size_vram"])
    if size_vram < size or peak_mib >= abort_mib:
        reason = (
            f"partial offload ({size_vram} < {size})"
            if size_vram < size
            else f"peak {peak_mib} MiB >= abort_mib {abort_mib} MiB"
        )
        evaluated_tok, tok_method = _evaluated_or_requested(measured, prompt_len)
        return build_linux_failure_row(
            spec_id=spec_id,
            spec_rel=spec_rel,
            run_id=run_id,
            date=date,
            task="generate",
            model=model,
            revision_or_digest=revision_or_digest,
            remote_device=remote_device,
            failure_class="oom",
            reason=reason,
            num_ctx=prompt_len,
            num_predict=num_predict,
            prompt_tokens=evaluated_tok,
            prompt_tokens_target=prompt_len,
            prompt_token_method=tok_method,
            concurrency=concurrency,
            request_timeout_s=measured.get("request_timeout_s"),
            num_ctx_sent=measured.get("num_ctx_sent"),
            vram_sampler=measured.get("vram_sampler"),
            vram_sampler_reason=measured.get("vram_sampler_reason"),
            host_ram_projection=measured.get("host_ram_projection") or not_run,
            peak_mib=peak_mib,
            abort_mib=abort_mib,
            engine_version=engine_version,
            quant=quant,
            licence=licence,
            size=size,
            size_vram=size_vram,
            offload_fraction=measured.get("offload_fraction"),
            cold_load_s=measured.get("cold_load_s"),
            warm=measured.get("warm"),
            reloaded=measured.get("reloaded"),
            load_signal=measured.get("load_signal"),
            expires_at=measured.get("expires_at"),
        )
    raw_slots = measured.get("slots")
    slots = (
        list(raw_slots)
        if isinstance(raw_slots, list) and len(raw_slots) >= 2
        else [
            {"phase": "warmup", "throughput": decode_tok_s, "latency_ms": latency_ms, "ttft_ms": ttft_ms},
            {"phase": "repeat", "throughput": decode_tok_s, "latency_ms": latency_ms, "ttft_ms": ttft_ms},
        ]
    )
    repeats = sum(1 for s in slots if isinstance(s, Mapping) and s.get("phase") == "repeat") or 1
    evaluated_tokens, token_method = _evaluated_or_requested(measured, prompt_len)
    prefill_ms = float(measured.get("prefill_ms", ttft_ms))
    repeat_prefills: list[float] = []
    for slot in slots:
        if isinstance(slot, Mapping) and slot.get("phase") == "repeat":
            p_val = slot.get("prefill_ms")
            if isinstance(p_val, (int, float)) and not isinstance(p_val, bool):
                repeat_prefills.append(float(p_val))
    prefill_spread = (
        round(max(repeat_prefills) / min(repeat_prefills), 3)
        if repeat_prefills and min(repeat_prefills) > 0
        else None
    )
    row: dict[str, Any] = {
        "id": f"{spec_id}/{model}/{quant}/{remote_device.card}/p{prompt_len}-c{concurrency}/{run_id}",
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
            "num_predict": num_predict,
            "num_ctx": int(measured.get("num_ctx_sent") or prompt_len),
            "cell_tokens": prompt_len,
            "num_ctx_source": "sent" if measured.get("num_ctx_sent") else "nominal: no request was sent",
            "batch": None,
            "static_shape": None,
            "precision": None,
            "prompt_tokens": evaluated_tokens,
            "prompt_tokens_target": prompt_len,
            "prompt_token_method": token_method,
            "ladder_version": GENERATE_LADDER_VERSION,
            "concurrency": concurrency,
            "prefix_caching": "off",
            "request_timeout_s": measured.get("request_timeout_s"),
            "cell_wall_s": CELL_WALL_S,
            "vram_sampler": measured.get("vram_sampler"),
            "vram_sampler_reason": measured.get("vram_sampler_reason"),
            "parallel_slots": measured.get("parallel_slots", concurrency),
            "parallel_slots_source": measured.get("parallel_slots_source", "requested"),
            "throughput_method": measured.get("throughput_method", "ollama_durations_decode_window"),
            "end_to_end_tok_s": measured.get("end_to_end_tok_s"),
            "prefill_ms": prefill_ms,
            "prefill_ms_passes": repeat_prefills,
            "prefill_spread": prefill_spread,
            "ttft_floor": "off",
            "host_ram_projection": measured.get("host_ram_projection") or not_run,
            "overhead_ms": measured.get("overhead_ms"),
            "per_request_decode_tok_s": measured.get("per_request_decode_tok_s"),
            "ttft_ms": ttft_ms,
            "decode_tok_s": decode_tok_s,
            "peak_mib": peak_mib,
            "abort_mib": abort_mib,
        },
        "quality": [],
        "latency": {
            "cold_ms": None,
            "warm_p50_ms": latency_ms,
            "warm_p95_ms": latency_ms,
            "throughput": decode_tok_s,
            "throughput_unit": "tok/s",
            "compile_ms": None,
        },
        "artifacts": {"slots": slots},
        "date": date,
        "repeats": repeats,
        "provisional": False,
        "provenance": {"experiment_spec": spec_rel, "run_id": run_id},
    }
    _stamp_load_fields(
        row,
        size=size,
        size_vram=size_vram,
        offload_fraction=measured.get("offload_fraction"),
        cold_load_s=float(measured.get("cold_load_s") or 0.0),
        warm=bool(measured.get("warm")) if measured.get("warm") is not None else False,
        reloaded=bool(measured.get("reloaded")),
        load_signal=measured.get("load_signal"),
        expires_at=measured.get("expires_at"),
    )
    stamp_family(row)
    _mark_rig_check(row, remote_device)
    validate_row(row)
    return row


def run_linux_generate_ladder(
    *,
    spec_id: str,
    spec_rel: str,
    run_id: str,
    date: str,
    remote_device: RemoteDeviceIdentity,
    model: str,
    revision_or_digest: str,
    measure_shape: Callable[[int, int], Mapping[str, Any]],
    prompt_lengths: tuple[int, ...] = GENERATE_PROMPT_LENGTHS,
    concurrencies: tuple[int, ...] = GENERATE_CONCURRENCIES,
    abort_fraction: float = 0.90,
    num_predict: int = 128,
    engine_version: str = UNRECORDED,
    quant: str = UNRECORDED,
    licence: str = UNRECORDED,
    on_progress: Callable[[list[dict[str, Any]]], None] | None = None,
    recover: Callable[[], None] | None = None,
    host_ram: HostRamState | None = None,
    model_manager: OllamaModelManager | None = None,
    size_bytes: int | None = None,
) -> list[dict[str, Any]]:
    """Sweep generate TTFT and decode tok/s across prompt lengths 512..32k at concurrencies 1, 4, 8."""

    abort_mib = compute_abort_mib(remote_device.vram_mib, abort_fraction)
    host_ram = host_ram or HostRamState(mode="off")
    not_run = host_ram.skipped("the measure function reported no projection")
    rows: list[dict[str, Any]] = _ProgressRows(on_progress)
    restarted = {"pending": False}
    step_state: dict[str, Any] = {
        "manager": model_manager,
        "quant": quant,
        "size_bytes": size_bytes,
        "loaded_pairs": [],
    }

    def append_row(row: dict[str, Any]) -> None:
        if restarted["pending"]:
            row["settings"]["server_restarted_after_deadline"] = True
            restarted["pending"] = False
        rows.append(row)

    def _run_cell(plen: int, conc: int) -> Mapping[str, Any]:
        token = _ACTIVE_LADDER_STEP.set(step_state)
        try:
            return measure_shape(plen, conc)
        finally:
            _ACTIVE_LADDER_STEP.reset(token)

    try:
        for concurrency in concurrencies:
            for prompt_len in sorted(prompt_lengths):
                deadline_s = float(_lc_attr("CELL_DEADLINE_S", CELL_DEADLINE_S))
                try:

                    def _run_this_cell(plen: int = prompt_len, conc: int = concurrency) -> Mapping[str, Any]:
                        return _run_cell(plen, conc)

                    def _deadline_error(
                        plen: int = prompt_len, conc: int = concurrency, limit: float = deadline_s
                    ) -> LinuxShapeFailure:
                        return LinuxShapeFailure(
                            "unmeasured",
                            f"cell p{plen} c{conc} did not finish within its {limit:g} s outer deadline "
                            "(a call did not return)",
                            evidence={"num_ctx_sent": None, "request_timeout_s": None, "cell_deadline": True},
                        )

                    measured = _with_deadline(_run_this_cell, deadline_s, _deadline_error)
                except LinuxShapeFailure as exc:
                    fail_row, restarted_now = _handle_generate_cell_failure(
                        exc,
                        prompt_len=prompt_len,
                        concurrency=concurrency,
                        recover=recover,
                        step_state=step_state,
                        model=model,
                        spec_id=spec_id,
                        spec_rel=spec_rel,
                        run_id=run_id,
                        date=date,
                        revision_or_digest=revision_or_digest,
                        remote_device=remote_device,
                        num_predict=num_predict,
                        not_run=not_run,
                        abort_mib=abort_mib,
                        engine_version=engine_version,
                        quant=quant,
                        licence=licence,
                    )
                    append_row(fail_row)
                    restarted["pending"] = restarted_now
                    if exc.failure_class == "load_failed":
                        return rows
                    continue
                append_row(
                    _build_generate_measured_row(
                        measured,
                        prompt_len=prompt_len,
                        concurrency=concurrency,
                        spec_id=spec_id,
                        spec_rel=spec_rel,
                        run_id=run_id,
                        date=date,
                        model=model,
                        revision_or_digest=revision_or_digest,
                        remote_device=remote_device,
                        num_predict=num_predict,
                        not_run=not_run,
                        abort_mib=abort_mib,
                        engine_version=engine_version,
                        quant=quant,
                        licence=licence,
                    )
                )
        return rows
    finally:
        _unload_step_models(step_state)
