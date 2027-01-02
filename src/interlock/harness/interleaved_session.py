"""Stateful execution engine for interleaved / ABA / blocked benchmark runs."""

from __future__ import annotations

import gc
import sys
import threading
import time
from pathlib import Path
from typing import Any

from interlock.adapters.base import AdapterError, BuildRefused, CompileTracker
from interlock.adapters.ollama import url_for
from interlock.cli import announce_run
from interlock.harness.lock import require_unmodified
from interlock.harness.marker import RunMarker
from interlock.harness.receipts import (
    device_lost_row,
    environment,
    import_receipt,
    measured_row,
    write_receipt,
    write_run,
)
from interlock.harness.runner_dry import RunnerError, _compile_ceiling
from interlock.harness.runner_helpers import (
    STOP_SUFFIX,
    _artifacts,
    _block_plan,
    _cache_dirs,
    _call_bound,
    _call_ceiling,
    _check_run_id,
    _companion,
    _compile_rejection_evidence,
    _compile_timeout_evidence,
    _cpu_percent_max,
    _cpu_sample,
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
    _label,
    _ollama_repair_kind,
    _prompt_counts,
    _record,
    _rejection_evidence,
    _reported_outcome,
    _request,
    _rerun_settings,
    _resolved,
    _row_path,
    _salted,
    _session,
    _shape_key,
    _slots,
    _spec_devices,
    _start_state,
    _summary,
    _unload,
    _uses_5090,
    device_lost_error,
    hang_error,
)
from interlock.harness.spec import load_spec
from interlock.harness.steady import BlockPlan, SlotStream, UntilSteady, call_metric, warmup_policy
from interlock.harness.timing import Slot
from interlock.harness.watch import (
    BUILD_GUARD_PCT,
    RAM_STOP_PCT,
    RELEASE_POLL_S,
    RELEASE_TOLERANCE_BYTES,
    RELEASE_WAIT_S,
    BuildGuard,
    RunWatch,
    WatchHooks,
    read_bytes,
    slot_probe,
)
from interlock.ollama_supervisor import SupervisorStop, retry_budget
from interlock.receipt import CAPABILITY_OUTCOMES, validate_row


def _build_stream(spec: dict, blocked: bool) -> tuple[SlotStream, dict[str | None, list[str]]]:
    policy = warmup_policy(spec)
    if policy is None:
        plan: list[tuple[str | None, list[str], list[Slot]]] = (
            list(_block_plan(spec)) if blocked else [(None, [], _slots(spec))]
        )
        items = [(slot, block_id) for block_id, _ids, block_slots in plan for slot in block_slots]
        return SlotStream(items), {block_id: ids for block_id, ids, _slots_of in plan}
    if blocked:
        blocks = [BlockPlan(block["id"], list(block["arms"]), False, spec["repeats"]) for block in spec["blocks"]]
        drift = spec.get("drift_block")
        if drift:
            blocks.append(BlockPlan(drift["id"], [_drift_id(a) for a in drift["arms"]], True, int(drift["repeats"])))
    else:
        blocks = [BlockPlan(None, [arm["id"] for arm in spec["arms"]], False, spec["repeats"])]
    stream = SlotStream([], UntilSteady(blocks, policy["max"], policy["tolerance"]))
    return stream, {block.id: list(block.arms) for block in blocks}


class _InterleavedSession:
    """Encapsulates mutable state and watcher callbacks for one :func:`run_interleaved` call."""

    def __init__(
        self,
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
    ) -> None:
        _check_run_id(run_id)
        blob = require_unmodified(repo, spec_path)
        spec = load_spec(spec_path)
        if spec["procedure"] != "interleaved":
            raise RunnerError("run_interleaved only runs an interleaved spec")
        spec_rel = spec_path.resolve().relative_to(repo.resolve()).as_posix()
        _guard_flags(spec, grant, npu_session, cpu_window)

        self.adapters = adapters
        self.grant = grant
        self.root = root
        self.spec = spec
        self.spec_rel = spec_rel
        self.run_id = run_id
        self.date = date
        self.notes = notes
        self.supervisor = supervisor
        self.tracer = tracer
        self.wall = wall or time.time
        self.started_at = self.wall()
        self.hooks = watch or WatchHooks()
        self.blocked = spec.get("order") == "blocked"
        self.arms: dict[str, dict] = {arm["id"]: arm for arm in spec["arms"]}
        if self.blocked:
            self.arms.update(_drift_arms(spec))
        self.stream, self.block_arms = _build_stream(spec, self.blocked)
        self.block_of = {arm_id: block_id for block_id, ids in self.block_arms.items() for arm_id in ids}
        self.needed = self.stream.needed

        self.refused: dict[str, str] = {}
        self.stop_all = False
        self.records: list[dict] = []
        self.seen: dict[str, int] = {}
        self.retry_counts: dict[tuple, int] = {}
        self.retried_keys: set[tuple] = set()
        self.finished: list[str] = []
        self.capability: dict[str, str] = {}
        self.off_devices: set[str] = set()
        self.skipped: list[str] = []
        self.executed_ok: set[tuple] = set()
        self.rejected_keys: set[tuple] = set()
        self.rejections: dict[str, dict] = {}
        self.aborted: dict | None = None
        self.current: Slot | None = None
        self.ceiling = _call_ceiling(spec)
        self.cold_calls: dict[str, float] = {}
        self.declined_ids: set[str] = set()
        self.captured = env if env is not None else environment()
        self.cache_report: dict[str, Any] = {"cleared": set(), "failures": {}}
        self.cache_dirs = _cache_dirs(spec, root, run_id, self.arms, self.cache_report["cleared"])
        self.prompt_cache: dict[str, tuple[str, int, str | None, int | None, int | None]] = {}
        self.removed: set[str] = set()
        self.imported = False
        self.per_arm_trace = any("trace" in arm for arm in spec.get("arms") or [])
        if self.per_arm_trace and tracer is not None:
            tracer.set_per_arm(True)
        self.barrier_ms = spec.get("trace_barrier_ms") or 0
        self.salts: dict[str, int] = {}
        self.tracker = CompileTracker(self.hooks.clock)
        self.state_lock = threading.RLock()
        self.halted_by_watch = False
        self.marker = marker or RunMarker(
            root, run_id, spec_rel=spec_rel, spec_blob=blob, devices=_spec_devices(spec), start=_iso(self.started_at)
        )
        self.marker.entered = True
        self.marker.restart(_iso(self.started_at))
        self.start_state = _start_state(self.hooks, _uses_5090(spec))
        self.decision_metric = spec.get("decision_metric")
        self.build_guard = BuildGuard(self.hooks) if self.blocked else None
        self.baseline_used = read_bytes(self.hooks.used_sampler) if self.blocked else None
        self.guard = RunWatch(
            self.tracker,
            self.hooks,
            ceiling_s=_compile_ceiling(spec),
            on_compile_timeout=self._on_compile_timeout,
            on_ram_stop=self._halt,
            stop_pct=RAM_STOP_PCT,
            stop_file=root / "receipts" / f"{run_id}{STOP_SUFFIX}",
            on_operator_stop=self._on_operator_stop,
        )

    def _run_notes(self) -> str:
        extra = "not run: " + ", ".join(self.skipped) if self.skipped else ""
        if self.notes and extra:
            return f"{self.notes}. {extra}"
        return self.notes or extra

    def _bound_settings(self, arm_id: str) -> dict:
        cold_call = self.cold_calls.get(arm_id)
        warm = min(self.ceiling, max(60.0, 3.0 * cold_call)) if cold_call is not None else self.ceiling
        return {"bound_s": {"cold": self.ceiling, "warm": warm}, "cold_call_s": cold_call}

    def _blocked_extra(self, arm_id: str) -> dict:
        if not self.blocked:
            return {}
        extra: dict[str, Any] = {"blocked": {"block_id": self.block_of[arm_id], "build_guard_pct": BUILD_GUARD_PCT}}
        origin = self.arms[arm_id].get("drift_of")
        if origin is not None:
            now = _summary(self.records, arm_id).throughput
            before = _summary(self.records, origin).throughput if origin in self.finished else None
            extra["drift_of"] = origin
            extra["drift"] = {
                "of": origin,
                "warm_throughput": now,
                "original_warm_throughput": before,
                "ratio": now / before if now is not None and before else None,
            }
        return extra

    def _mark_descriptive(self, row: dict, arm_id: str) -> dict:
        if self.arms[arm_id].get("drift_of") is not None:
            row["descriptive"] = True
            validate_row(row)
        return row

    def _restart_marks(self, extra: dict, arm_id: str) -> None:
        samples = [row for row in self.records if row["step_id"] == arm_id]
        if any(row.get("cold_after_restart") for row in samples):
            extra["cold_after_restart"] = True
        if any(row.get("retried") for row in samples):
            extra["retried"] = True

    def _common_extra(self, arm_id: str, records: list[dict], gone: set[str], *, include_rerun: bool) -> dict:
        arm = self.arms[arm_id]
        extra = _extra_settings(self.spec, arm, records, self.run_id, gone, self.cache_report)
        extra.update(_prompt_counts(arm, self.prompt_cache))
        extra.update(self._bound_settings(arm_id))
        extra.update(self._blocked_extra(arm_id))
        if include_rerun:
            _rerun_settings(extra, self.spec, arm, self.records, self.stream)
            self._restart_marks(extra, arm_id)
            genai = _genai_summary(self.records, arm_id)
            if genai:
                extra["genai"] = genai
        extra["cpu_percent_max"] = _cpu_percent_max(self.records, arm_id)
        return extra

    def _finished_row(self, arm_id: str, *, partial: bool, gone: set[str]) -> dict:
        extra = self._common_extra(arm_id, self.records, gone, include_rerun=True)
        row = measured_row(
            spec_id=self.spec["id"],
            arm=self.arms[arm_id],
            summary=_summary(self.records, arm_id),
            repeats=self.spec["repeats"],
            date=self.date,
            spec_rel=self.spec_rel,
            run_id=self.run_id,
            grant=self.grant,
            env=self.captured,
            notes=self._run_notes(),
            resolved=_resolved(self.records, arm_id),
            artifacts=_artifacts(self.records, arm_id),
            extra_settings=extra,
        )
        if partial:
            row["partial"] = True
            validate_row(row)
        return self._mark_descriptive(row, arm_id)

    def _capability_row(self, arm_id: str, *, partial: bool, gone: set[str]) -> dict:
        extra = self._common_extra(arm_id, [], gone, include_rerun=False)
        outcome = self.capability[arm_id]
        evidence = self.rejections.get(arm_id)
        compile_ms = None
        if evidence is not None and outcome == "compile_timeout":
            extra["compile_timeout"] = dict(evidence)
        elif evidence is not None:
            compile_ms = evidence.get("compile_ms")
            extra["rejection"] = {key: value for key, value in evidence.items() if key != "compile_ms"}
        row = device_lost_row(
            spec_id=self.spec["id"],
            arm=self.arms[arm_id],
            repeats=self.spec["repeats"],
            date=self.date,
            spec_rel=self.spec_rel,
            run_id=self.run_id,
            grant=self.grant,
            env=self.captured,
            notes=self._run_notes(),
            extra_settings=extra,
            outcome=outcome,
            partial=partial,
            compile_ms=compile_ms,
        )
        return self._mark_descriptive(row, arm_id)

    def _aborted_row(self, arm_id: str, *, gone: set[str]) -> dict:
        arm = self.arms[arm_id]
        extra = self._common_extra(arm_id, self.records, gone, include_rerun=True)
        cold_done = any(row["step_id"] == arm_id and row["phase"] == "cold" for row in self.records)
        warm_done = sum(1 for row in self.records if row["step_id"] == arm_id and row["phase"] == "repeat")
        extra["abortion"] = {
            "stop_step": self.aborted["step"] if self.aborted is not None else None,
            "error": self.aborted["error"] if self.aborted is not None else None,
            "cold_done": cold_done,
            "repeats_done": warm_done,
            "repeats_required": self.spec["repeats"],
        }
        cold_status = "done" if cold_done else "not done"
        progress = f"aborted: cold {cold_status}, warm repeats {warm_done} of {self.spec['repeats']}"
        base = self._run_notes()
        row = measured_row(
            spec_id=self.spec["id"],
            arm=arm,
            summary=_summary(self.records, arm_id),
            repeats=self.spec["repeats"],
            date=self.date,
            spec_rel=self.spec_rel,
            run_id=self.run_id,
            grant=self.grant,
            env=self.captured,
            notes=f"{progress}. {base}" if base else progress,
            resolved=_resolved(self.records, arm_id),
            artifacts=_artifacts(self.records, arm_id),
            extra_settings=extra,
        )
        row["aborted"] = True
        validate_row(row)
        return self._mark_descriptive(row, arm_id)

    def _rows(self, *, partial: bool, gone: set[str]) -> list[dict]:
        rows = [self._finished_row(arm_id, partial=partial, gone=gone) for arm_id in self.finished]
        rows.extend(self._capability_row(arm_id, partial=partial, gone=gone) for arm_id in self.capability)
        if self.aborted is not None and partial:
            for arm_id, arm in self.arms.items():
                if arm_id in self.finished or arm_id in self.capability or arm_id in self.refused:
                    continue
                in_progress = self.halted_by_watch and self.current is not None and self.current.step_id == arm_id
                unreached = self.stop_all and arm.get("drift_of") is None
                if not in_progress and not unreached and not any(r["step_id"] == arm_id for r in self.records):
                    continue
                rows.append(self._aborted_row(arm_id, gone=gone))
        window = {"start": _iso(self.started_at), "end": _iso(self.wall())}
        restarts = self.marker.restart_records()
        for row in rows:
            if self.tracer is not None and row.get("outcome") not in CAPABILITY_OUTCOMES:
                arm_of_row = row["id"].rsplit("/", 2)[-2]
                row.setdefault("artifacts", {}).update(self.tracer.artifacts(arm_of_row))
            row["settings"]["run_window"] = window
            row["settings"]["start_state"] = self.start_state
            row["settings"]["ram_guard"] = self.guard.ram_guard()
            row["settings"]["compile_ceiling_s"] = self.guard.ceiling_s
            if restarts:
                row["settings"]["ollama_restarts"] = restarts
                validate_row(row)
        return rows

    def _flush_locked(self, *, gone: set[str] | None = None) -> None:
        used = self.removed if gone is None else gone
        self.guard.sample_ram()
        rows = self._rows(partial=True, gone=used)
        _debug_only(self.tracer, rows)
        if rows:
            write_receipt(self.root, self.run_id, rows)
        self.marker.touch(_iso(self.wall()))

    def flush(self, *, gone: set[str] | None = None) -> None:
        with self.state_lock:
            self._flush_locked(gone=gone)

    def _halt(self, error: str, outcome: str | None = None, *, operator: bool = False) -> None:
        held = self.state_lock.acquire(timeout=self.hooks.lock_wait_s)
        try:
            self.halted_by_watch = True
            if operator:
                self.stop_all = True
            self.aborted = {"step": _label(self.current) if self.current is not None else "setup", "error": error}
            if outcome is not None and self.current is not None:
                self._remember(self.arms[self.current.step_id], outcome)
            self._flush_locked()
            self.marker.close(_iso(self.wall()), error if operator else None)
            if (self.root / "receipts" / f"{self.run_id}.jsonl").is_file():
                try:
                    announce_run(import_receipt(self.root, self.run_id), finished=False)
                except Exception:  # noqa: S110  # pragma: no cover
                    pass  # pragma: no cover
        finally:
            if held:
                self.state_lock.release()
            if self.tracer is not None:
                try:
                    self.tracer.mark("halt", error=error, operator=operator)
                    self.tracer.close()
                except Exception as exc:
                    print(f"interlock: the trace could not be closed: {exc}", file=sys.stderr)

    def _on_compile_timeout(self, info: dict) -> None:
        arm = self.arms[self.current.step_id] if self.current is not None else None
        if arm is not None:
            self.rejections[arm["id"]] = _compile_timeout_evidence(arm, info, self.run_id, self.captured)
        error = f"{info['site']} ran {info['elapsed_s']:.0f} s, over the {info['ceiling_s']:.0f} s compile ceiling"
        self._halt(error, "compile_timeout")

    def _on_operator_stop(self, reason: str) -> None:
        self._halt(f"stopped by operator: {reason}", operator=True)

    def _remember(self, arm: dict, outcome: str) -> None:
        arm_id = arm["id"]
        self.records[:] = [row for row in self.records if row["step_id"] != arm_id]
        self.capability[arm_id] = outcome
        if outcome == "device_lost":
            self.off_devices.add(arm["device"])

    def _note(self, slot: Slot) -> None:
        self.skipped.append(_label(slot))

    def _refuse_block(self, block_id: str) -> None:
        gone_ids = [
            arm_id
            for arm_id in self.block_arms[block_id]
            if arm_id not in self.finished and arm_id not in self.capability and arm_id not in self.refused
        ]
        for arm_id in gone_ids:
            self.refused[arm_id] = "memory headroom"
            self.skipped.append(f"{arm_id} (memory headroom)")
        self.records[:] = [row for row in self.records if row["step_id"] not in gone_ids]

    def _released(self) -> bool:
        if self.baseline_used is None:
            return True
        deadline = self.hooks.clock() + RELEASE_WAIT_S
        while True:
            used = read_bytes(self.hooks.used_sampler)
            if used is None or used <= self.baseline_used + RELEASE_TOLERANCE_BYTES:
                return True
            if self.hooks.clock() >= deadline:
                return False
            self.hooks.sleep(RELEASE_POLL_S)

    def _end_block(self, block_id: str) -> None:
        self.flush()
        used_arms: dict[str, dict] = {}
        for arm_id in self.block_arms[block_id]:
            used_arms[arm_id] = self.arms[arm_id]
            companion_id = self.arms[arm_id].get("companion")
            if companion_id:
                used_arms[companion_id] = self.arms[companion_id]
        _unload(self.adapters, used_arms)
        gc.collect()
        if self._released():
            return
        error = f"memory not released after block {block_id}"
        with self.state_lock:
            self.aborted = {"step": f"block {block_id} end", "error": error}
            self.stop_all = True
            self.flush()
        raise RunnerError(error)

    def _record_restarts(self) -> None:
        if self.supervisor is None:
            return
        reason = self.supervisor.restarts_disabled
        if reason:
            self.marker.note_restart_disabled(reason)
        have = self.marker.restart_records()
        for record in self.supervisor.restarts:
            data = record.as_dict()
            if data not in have:
                self.marker.note_restart(data)
                have.append(data)

    def _resume_after_repair(self, slot: Slot, block_id: str | None, arm: dict, kind_name: str, error: str) -> None:
        try:
            decision = self.supervisor.after_failure(url_for(arm["device"]), model=arm["model"], kind=kind_name)
        except SupervisorStop as exc:
            self._record_restarts()
            self.marker.note_failure(_label(slot), error)
            with self.state_lock:
                self.aborted = {"step": _label(slot), "error": str(exc)}
                self.flush()
            raise RunnerError(str(exc)) from exc
        self._record_restarts()
        self.marker.note_failure(_label(slot), error)
        if decision.action != "restarted" or decision.record is None:
            with self.state_lock:
                self.aborted = {"step": _label(slot), "error": decision.note or error}
                self.flush()
            raise RunnerError(decision.note or error)
        key = (slot.step_id, slot.phase, slot.round_index)
        used = self.retry_counts.get(key, 0)
        if used < retry_budget(self.spec):
            self.retry_counts[key] = used + 1
            self.retried_keys.add(key)
            self.stream.queue.appendleft((slot, block_id))
            return
        self.stream.note(slot, None)

    def _should_skip_slot(self, slot: Slot, arm: dict, companion: dict | None) -> bool:
        if arm["id"] in self.refused:
            return True
        if arm.get("drift_of") is not None and arm["drift_of"] not in self.finished:
            if arm["id"] not in self.declined_ids:
                self.declined_ids.add(arm["id"])
                self.skipped.append(f"{arm['id']} (drift of {arm['drift_of']}, which did not finish)")
            return True
        if arm.get("not_run"):
            if arm["id"] not in self.declined_ids:
                self.declined_ids.add(arm["id"])
                self.skipped.append(f"{arm['id']} (the spec says not run: {arm['not_run']})")
            return True
        if _shape_key(arm) in self.rejected_keys or (
            companion is not None and _shape_key(companion) in self.rejected_keys
        ):
            self._note(slot)
            return True
        if arm["device"] in self.off_devices or (companion is not None and companion["device"] in self.off_devices):
            self._note(slot)
            return True
        return False

    def _prime_supervisor(self, arm: dict) -> int | None:
        if self.supervisor is None or arm.get("engine") != "ollama":
            return None
        try:
            ollama_url = url_for(arm["device"])
        except AdapterError:
            return None
        self.supervisor.prime(ollama_url)
        reason = self.supervisor.restarts_disabled
        if reason:
            self.marker.note_restart_disabled(reason)
        return self.supervisor.begin_measurement()

    def _invoke_adapter(
        self, slot: Slot, arm: dict, adapter, bound: float
    ) -> tuple[str, str, Any, float | None, tuple[str, str] | None, Any]:
        compile_s: float | None = None
        pending: tuple[str, str] | None = None
        result = None
        try:
            req = _request(
                arm, self.spec, self.spec_rel, self.cache_dirs.get(arm["id"]), adapter, self.prompt_cache, bound_s=bound
            )
            result = adapter.run(_salted(arm, self.salts, req))
        except AdapterError as exc:
            cpu_end = _cpu_sample()
            error = str(exc)
            if hang_error(error):
                return "hang", error, None, None, None, cpu_end
            if device_lost_error(error):
                return "device_lost", error, None, None, None, cpu_end
            if isinstance(exc, BuildRefused):
                return "memory_headroom", error, None, None, None, cpu_end
            if _is_compile_rejection(exc, error, arm):
                return "compile_rejected", error, None, getattr(exc, "failed_s", None), None, cpu_end
            if _is_rejection(exc, error, arm, self.executed_ok):
                return "native_binary_rejected", error, None, getattr(exc, "compile_s", None), None, cpu_end
            repair = _ollama_repair_kind(self.supervisor, arm, error)
            if repair is None:
                self.aborted = {"step": _label(slot), "error": error}
                self.flush()
                raise
            return "repair", error, None, None, (repair, error), cpu_end

        cpu_end = _cpu_sample()
        reported = _reported_outcome(result)
        if reported in ("device_lost", "not run"):
            return reported, "", result, compile_s, pending, cpu_end
        if not result.ok:
            error = result.error or ""
            if hang_error(error):
                return "hang", error, result, compile_s, None, cpu_end
            if device_lost_error(error):
                return "device_lost", error, result, compile_s, None, cpu_end
            repair = _ollama_repair_kind(self.supervisor, arm, error)
            if repair is not None:
                return "repair", error, result, compile_s, (repair, error), cpu_end
            return "fail", error, result, compile_s, None, cpu_end
        return "ok", "", result, compile_s, None, cpu_end

    def _handle_non_ok(
        self, kind: str, slot: Slot, block_id: str | None, arm: dict, error: str, compile_s: float | None
    ) -> None:
        if kind != "repair":
            self.stream.note(slot, None)
        if kind == "hang":
            self.aborted = {"step": _label(slot), "error": error}
            self._remember(arm, "hang")
            self.flush()
            raise RunnerError(f"step {slot.step_id} failed: {error}")
        if kind == "device_lost":
            self._remember(arm, "device_lost")
            self.flush()
        elif kind == "memory_headroom":
            if block_id is not None:
                self._refuse_block(block_id)
            self.flush()
        elif kind == "compile_rejected":
            self.rejected_keys.add(_shape_key(arm))
            self.rejections[arm["id"]] = _compile_rejection_evidence(arm, error, compile_s, self.run_id, self.captured)
            self._remember(arm, "compile_rejected")
            self.flush()
        elif kind == "native_binary_rejected":
            self.rejected_keys.add(_shape_key(arm))
            self.rejections[arm["id"]] = _rejection_evidence(
                arm, error, compile_s, self.cache_dirs, self.run_id, self.captured
            )
            self._remember(arm, "native_binary_rejected")
            self.flush()
        elif kind == "not run":
            self.off_devices.add(arm["device"])
            self._note(slot)
        elif kind == "fail":
            self.aborted = {"step": _label(slot), "error": error}
            self.flush()
            raise RunnerError(f"step {slot.step_id} failed: {error}")

    def _record_ok_sample(
        self,
        slot: Slot,
        arm: dict,
        result: Any,
        bound: float,
        cpu_start: Any,
        cpu_end: Any,
        probe: Any,
        adapter: Any,
        companion: dict | None,
        started_box: list[bool],
        epoch: int | None,
    ) -> tuple[dict | None, bool]:
        sample: dict | None = _record(
            slot,
            result,
            bound,
            self.cold_calls.get(arm["id"]),
            {"slot_start": cpu_start, "slot_end": cpu_end},
            _finish_slot_probe(probe, adapter),
        )
        if started_box[0] and companion is not None:
            started_box[0] = False
            _session(
                self.adapters,
                companion,
                "stop",
                self.spec,
                self.spec_rel,
                self.cache_dirs.get(companion["id"]),
                self.prompt_cache,
            )
        slot_calls = None
        if self.tracer is not None and sample is not None:
            slot_calls = self.tracer.end_slot()
            sample["call_ids"] = slot_calls["call_ids"]
            sample["hook_us"] = slot_calls["hook_us"]
            if self.per_arm_trace:
                sample["traced"] = arm.get("trace") is True
        if arm.get("prompt_salt") == "per_call" and sample is not None:
            sample["prompt_salt"] = self.salts[arm["id"]]
        if epoch is not None and sample is not None:
            try:
                sample = self.supervisor.keep_sample(epoch, sample)
            except SupervisorStop as exc:
                self.marker.note_failure(_label(slot), str(exc))
                self.aborted = {"step": _label(slot), "error": str(exc)}
                self.flush()
                raise RunnerError(str(exc)) from exc
        if sample is None:
            self.marker.note_failure(_label(slot), "a measurement crossed a restart")
            self.stream.note(slot, None)
            return slot_calls, False
        self._commit_sample(slot, arm, result, sample)
        return slot_calls, True

    def _commit_sample(self, slot: Slot, arm: dict, result: Any, sample: dict) -> None:
        if self.supervisor is not None and self.supervisor.consume_cold_after_restart():
            sample["cold_after_restart"] = True
        if (slot.step_id, slot.phase, slot.round_index) in self.retried_keys:
            sample["retried"] = True
        self.records.append(sample)
        if slot.phase == "cold" and result.latency_ms is not None:
            self.cold_calls[arm["id"]] = result.latency_ms / 1000
        self.executed_ok.add(_shape_key(arm))
        self.seen[slot.step_id] = self.seen.get(slot.step_id, 0) + 1
        if slot.phase == "warmup":
            metric = call_metric(result, self.decision_metric)
            self.stream.note(slot, metric if metric is not None else float("nan"))
        else:
            self.stream.note(slot, None)
        if (
            slot.step_id not in self.finished
            and self.seen[slot.step_id] == self.needed[slot.step_id]
            and not self.stream.accepts_more(slot.step_id)
            and not self.stream.was_dropped(slot.step_id)
        ):
            self.finished.append(slot.step_id)
            self.flush()
            if (
                self.decision_metric
                and _row_path(self._finished_row(slot.step_id, partial=True, gone=self.removed), self.decision_metric)
                is None
            ):
                error = f"decision metric {self.decision_metric} missing on {slot.step_id}"
                self.aborted = {"step": _label(slot), "error": error}
                self.stop_all = True
                self.flush()
                raise RunnerError(error)

    def _run_one_slot(self, slot: Slot, block_id: str | None) -> None:
        arm = self.arms[slot.step_id]
        companion = _companion(arm, self.arms, slot)
        if self._should_skip_slot(slot, arm, companion):
            self.stream.note(slot, None)
            return
        started_box = [False]
        pending: tuple[str, str] | None = None
        bound = _call_bound(slot, self.cold_calls.get(slot.step_id), self.ceiling)
        epoch = self._prime_supervisor(arm)
        if companion is not None:
            _session(
                self.adapters,
                companion,
                "start",
                self.spec,
                self.spec_rel,
                self.cache_dirs.get(companion["id"]),
                self.prompt_cache,
                bound_s=_call_bound(slot, self.cold_calls.get(companion["id"]), self.ceiling),
            )
            started_box[0] = True
        cpu_start = _cpu_sample()
        adapter = self.adapters[arm["engine"]]
        probe = slot_probe(self.hooks)
        if probe is not None:
            adapter._slot_probe = probe
            probe.open()
        if self.tracer is not None:
            pair_tag = f":{slot.pair}" if slot.pair else ""
            self.tracer.begin_slot(arm=arm["id"], index=f"{slot.phase}:{slot.round_index}:{slot.role}{pair_tag}")
            if self.per_arm_trace:
                self.tracer.set_emitting(arm.get("trace") is True)
        slot_calls = None
        try:
            kind, error, result, compile_s, pending, cpu_end = self._invoke_adapter(slot, arm, adapter, bound)
            with self.state_lock:
                if kind == "ok":
                    slot_calls, kept = self._record_ok_sample(
                        slot, arm, result, bound, cpu_start, cpu_end, probe, adapter, companion, started_box, epoch
                    )
                    if not kept:
                        pending = None
                else:
                    self._handle_non_ok(kind, slot, block_id, arm, error, compile_s)
        finally:
            self._cleanup_slot(epoch, probe, adapter, companion, started_box[0], slot_calls)
        if pending is not None:
            self._resume_after_repair(slot, block_id, arm, pending[0], pending[1])

    def _cleanup_slot(self, epoch, probe, adapter, companion, started: bool, slot_calls) -> None:
        if epoch is not None:
            self.supervisor.end_measurement()
        _finish_slot_probe(probe, adapter)
        if started and companion is not None:
            _session(
                self.adapters,
                companion,
                "stop",
                self.spec,
                self.spec_rel,
                self.cache_dirs.get(companion["id"]),
                self.prompt_cache,
            )
        if self.tracer is not None and slot_calls is None:
            self.tracer.end_slot()
        if self.tracer is not None and self.barrier_ms:
            self.tracer.flush()
            gc.collect()
            self.hooks.sleep(self.barrier_ms / 1000)

    def _attach_watchers(self) -> None:
        for adapter in self.adapters.values():
            attach = getattr(adapter, "attach_compile_tracker", None)
            if callable(attach):
                attach(self.tracker)
            attach_build_guard = getattr(adapter, "attach_build_guard", None)
            if self.build_guard is not None and callable(attach_build_guard):
                attach_build_guard(self.build_guard)

    def execute(self) -> list[dict]:
        self._attach_watchers()
        self.guard.start()
        active_block = None
        try:
            try:
                while True:
                    item = self.stream.pop()
                    if item is None:
                        break
                    slot, block_id = item
                    if block_id != active_block:
                        if active_block is not None:
                            self._end_block(active_block)
                        active_block = block_id
                    self.current = slot
                    self._run_one_slot(slot, block_id)
            finally:
                try:
                    _unload(self.adapters, self.arms)
                finally:
                    gone, failures = _drop_caches(self.cache_dirs, root=self.root / "compile-cache")
                    self.removed.update(gone)
                    self.cache_report["failures"].update(failures)
            rows = self._rows(partial=False, gone=self.removed)
            _debug_only(self.tracer, rows)
            if rows:
                write_run(self.root, self.run_id, rows)
            self.imported = True
            announce_run(rows, finished=True)
            return rows
        except BaseException as exc:
            if self.aborted is None:
                self.aborted = {
                    "step": _label(self.current) if self.current is not None else "setup",
                    "error": str(exc) or type(exc).__name__,
                }
            raise
        finally:
            self.guard.stop()
            try:
                receipt = self.root / "receipts" / f"{self.run_id}.jsonl"
                if not self.imported and (receipt.is_file() or self.aborted is not None):
                    self.flush(gone=self.removed)
                    if receipt.is_file():
                        written = import_receipt(self.root, self.run_id)
                        announce_run(written, finished=False)
            finally:
                self.marker.close(_iso(self.wall()))
