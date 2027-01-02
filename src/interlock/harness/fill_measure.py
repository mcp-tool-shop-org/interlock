"""Per-model fill-card measurement engine (_ModelMeasurer)."""

from __future__ import annotations

from typing import Any

from interlock.adapters.base import AdapterError, StepRequest
from interlock.adapters.ollama import (
    COUNT_TIMEOUT_NOTE,
    context_length,
    quantization_level,
    url_for,
)
from interlock.harness.count_budget import roster_timeout
from interlock.harness.e5 import Observation, SearchError, fit_prompt_words, search
from interlock.harness.fill_preflight import (
    ABORT_ERROR,
    INCONCLUSIVE,
    PREDICTED_OVER,
    UNRECORDED,
    CardSampler,
    FillSeams,
    _optional_int,
    _optional_reader,
    _window_readings,
    facts_from_log,
    ggml_cuda_sha256,
    load_line_facts,
    window_delta,
)
from interlock.harness.fill_rows import (
    _apply_spill_baseline,
    _attach_pre_calls,
    _attach_row_measurements,
    _attach_row_preflight,
    _blank_latency,
    _count_leaves_loaded,
    _CountRefused,
    _demote_unchecked_baseline,
    _join,
    _LoadLinesMissing,
    _measured_points,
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
from interlock.ollama_supervisor import (
    ServerFingerprint,
    failure_kind,
    log_byte_size,
    read_log_from,
)

__all__ = [
    "_CountRefused",
    "_LoadLinesMissing",
    "_ModelMeasurer",
    "_NoBound",
    "_Repairable",
    "_UnloadTimeout",
    "_Unsettled",
    "_WindowOver",
    "_apply_spill_baseline",
    "_attach_pre_calls",
    "_attach_row_measurements",
    "_attach_row_preflight",
    "_blank_latency",
    "_count_leaves_loaded",
    "_demote_unchecked_baseline",
    "_join",
    "_measured_points",
    "_ollama",
    "_one_window_mib",
    "_over",
    "_predict_mib",
    "_preflight_row",
    "_prompt_method",
    "_read_dedicated",
    "_refuse_confirm_num_predict",
    "_residency",
    "_resume_fill",
    "_row",
    "_settled_card",
    "_stamp_restarts",
    "_strip_measurement",
    "_stuck_note",
    "_sync_restarts",
    "_text",
    "_unload",
    "_weights_mib",
    "wait_for_dedicated",
    "wait_until_stable",
]


class _ModelMeasurer:
    """State and window-probing logic for a single fill-card roster model."""

    def __init__(
        self,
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
    ) -> None:
        self.spec = spec
        self.entry = entry
        self.adapter = adapter
        self.seams = seams
        self.grant = grant
        self.spec_rel = spec_rel
        self.run_id = run_id
        self.date = date
        self.notes = notes
        self.supervisor = supervisor
        self.repair = repair
        self.model = entry["model"]
        self.version = _text(seams.ollama_version())
        self.driver = _text(seams.driver())
        self.cuda = _text(seams.cuda_backend())
        self.facts = facts_from_log(_optional_reader(seams, "server_log"))
        self.ggml, self.ggml_reason = ggml_cuda_sha256(_optional_reader(seams, "ggml_dll"))
        from interlock.receipt import _reject_home_paths

        _reject_home_paths({key: value for key, value in self.facts.items() if key != "reason"}, "$.settings")
        pid_value = _optional_reader(seams, "runner_pid")
        self.runner = pid_value if isinstance(pid_value, int) and not isinstance(pid_value, bool) else None
        self.chosen: dict[str, Any] = {
            "flash": str(self.facts["flash_attention"]),
            "kv": str(self.facts["kv_cache_type"]),
            "flash_attn": None,
        }
        self.spill_fields: dict[str, Any] = {}
        self.load_state: dict[str, Any] = {"done": False, "offset": 0}
        self.slope_predictions: list[dict] = []
        self.baseline = _optional_int(seams.card_mib())
        self.pre_calls: list[dict] = []
        self.pre_count_calls: list[dict] = []
        self.aborted: list[int] = []
        self.predicted_over: list[int] = []
        self.one_window_bound: list[tuple[int, int]] = []
        self.measured: list[tuple[int, int]] = []
        self.resident_at: dict[int, bool] = {}
        self.after_unload: list[tuple[int | None, int | None]] = []
        self.prompts: dict[int, tuple[int, str, int, int]] = {}
        self.sizes: dict[int, tuple[int, int, bool]] = {}
        self.dedicated_by_ctx: dict[int, int] = {}
        self.shift = spec.get("shift") is False
        self.truncate = spec.get("truncate") is False
        self.current_ctx: int | None = None
        self.hung_note: str | None = None
        self.idle_dedicated = _read_dedicated(seams.dedicated_mib)
        self.model_resident = False
        self.resident_floor: int | None = None
        self.resident_ctx: int | None = None
        self.tolerance = spec.get("settle_tolerance_mib", 512)
        self.timeout_s = float(spec.get("settle_timeout_s", 30))
        sample_ms = spec.get("sample_ms", 200)
        self.sample_ms = (
            200 if isinstance(sample_ms, bool) or not isinstance(sample_ms, int) or sample_ms < 1 else sample_ms
        )
        self.num_predict = _refuse_confirm_num_predict(spec.get("confirm_num_predict", 1))
        self.fraction = float(spec["confirm_prompt_fraction"])
        self.seed = ""
        self.weights_mib: int | None = None
        self.count_timeout: float | None = None
        self.sampler = CardSampler(seams, spec["abort_mib"], self.sample_ms, self._on_abort)

    def _row(self, **kwargs) -> dict:
        kwargs["flash"] = self.chosen["flash"]
        kwargs["kv"] = self.chosen["kv"]
        kwargs["flash_attn"] = self.chosen["flash_attn"]
        kwargs.setdefault("ggml", self.ggml)
        kwargs.setdefault("default_context", str(self.facts["default_context"]))
        kwargs.setdefault("backend_library", str(self.facts["backend_library"]))
        kwargs.setdefault("server_reason", self.facts["reason"])
        kwargs.setdefault("ggml_reason", self.ggml_reason)
        kwargs.setdefault("runner_pid", self.runner)
        kwargs.setdefault("preflight", getattr(self.seams, "preflight_record", None))
        kwargs.setdefault("slope_predictions", self.slope_predictions)
        built = _row(self.spec, self.entry, **kwargs)
        if self.spill_fields:
            built["settings"].update(self.spill_fields)
        _attach_pre_calls(built, self.pre_calls)
        _attach_pre_calls(built, self.pre_count_calls, key="pre_count_dedicated_mib")
        return built

    def _kind(self, error: str) -> str | None:
        return None if self.supervisor is None else failure_kind(error)

    def _remember(self, flash_value: str, kv_value: str) -> None:
        if self.supervisor is None or self.supervisor.recorded is not None:
            return
        if not self.version or self.version == UNRECORDED:
            return
        flash = flash_value or UNRECORDED
        kv = kv_value or UNRECORDED
        sha = ""
        line = ""
        ensure = getattr(self.supervisor, "_ensure_start", None)
        start = ensure() if callable(ensure) else None
        if start is not None:
            if not flash or flash == UNRECORDED:
                flash = start.env.get("OLLAMA_FLASH_ATTENTION") or flash
            if not kv or kv == UNRECORDED:
                kv = start.env.get("OLLAMA_KV_CACHE_TYPE") or kv
        try:
            live = self.supervisor.seams.environment(url_for("5090"))
        except Exception:
            live = None
        if isinstance(live, ServerFingerprint):
            if live.ggml_cuda_sha256 and live.ggml_cuda_sha256 != UNRECORDED:
                sha = live.ggml_cuda_sha256
            if live.backend_line and live.backend_line != UNRECORDED:
                line = live.backend_line
        self.supervisor.remember(
            ServerFingerprint(
                version=self.version,
                flash_attention=flash,
                kv_cache_type=kv,
                ggml_cuda_sha256=sha,
                backend_line=line,
                baseline_mib=self.baseline,
                model=self.model,
            )
        )

    def _inconclusive(self, error: str, **extra) -> dict:
        return self._row(
            grant=self.grant,
            spec_rel=self.spec_rel,
            run_id=self.run_id,
            date=self.date,
            notes=_join(_join(INCONCLUSIVE, error), self.notes),
            aborted=True,
            version=self.version,
            driver=self.driver,
            cuda=self.cuda,
            baseline=self.baseline,
            **extra,
        )

    def _on_abort(self) -> None:
        try:
            cancel = getattr(self.adapter, "cancel", None)
            if callable(cancel):
                cancel()
        finally:
            try:
                note = _unload(self.adapter, self.model)
                if note:
                    self.hung_note = note
            finally:
                self.after_unload.append((self.current_ctx, _settled_card(self.seams, self.spec["abort_mib"])))

    def _stop_if_unload_timed_out(self) -> None:
        note = _unload(self.adapter, self.model, quiet=False)
        if note:
            self.hung_note = note
            raise _UnloadTimeout(note)

    def _count(self, text: str, ctx: int) -> int:
        settings: dict[str, Any] = {"num_ctx": ctx, "temperature": 0}
        if self.shift:
            settings["shift"] = False
        if self.truncate:
            settings["truncate"] = False
        if self.entry.get("keep_alive") is not None:
            settings["keep_alive"] = self.entry["keep_alive"]
        try:
            counted = self.adapter.count_tokens(
                self.model, text, settings=settings, device="5090", timeout=self.count_timeout
            )
        except AdapterError as exc:
            if str(exc) == COUNT_TIMEOUT_NOTE:
                raise _CountRefused(COUNT_TIMEOUT_NOTE) from exc
            if self.sampler.over:
                raise _WindowOver()  # noqa: B904  # pragma: no cover
            kind = self._kind(str(exc))
            if kind:
                raise _Repairable(kind, str(exc))  # noqa: B904  # pragma: no cover
            raise
        if self.sampler.over:
            raise _WindowOver()
        return counted

    def _gate_load_lines(self, kind: str) -> None:
        if kind != "load" or self.load_state["done"]:
            return
        if not isinstance(getattr(self.seams, "preflight_record", None), dict):
            return
        self.load_state["done"] = True
        path = getattr(self.seams, "server_log_path", None)
        segment = ""
        if isinstance(path, str) and path.strip():
            offset = self.load_state["offset"] if isinstance(self.load_state["offset"], int) else 0
            segment = read_log_from(path, offset)
        parsed = load_line_facts(segment)
        if parsed["reason"]:
            raise _LoadLinesMissing(parsed["reason"])
        self.chosen["flash"] = str(parsed["flash_attention"])
        self.chosen["kv"] = str(parsed["kv_cache_type"])
        self.chosen["flash_attn"] = parsed["flash_attn"]
        self.chosen["host"] = {
            "model": parsed["cuda_host_model_mib"],
            "compute": parsed["cuda_host_compute_mib"],
            "output": parsed["cuda_host_output_mib"],
            "sum": parsed["cuda_host_sum_mib"],
        }

    def _mark_count_ran(self, kind: str, ctx: int, ran: bool) -> None:
        if self.pre_calls and self.pre_calls[-1]["kind"] == kind and self.pre_calls[-1]["ctx"] == ctx:
            self.pre_calls[-1]["count_ran"] = ran

    def _note_measured_pre_call(self, kind: str, ctx: int, reading: int | None, *, harness_unloaded: bool) -> None:
        earlier = None
        if self.pre_calls and self.pre_calls[-1]["kind"] == kind and self.pre_calls[-1]["ctx"] == ctx:
            earlier = {
                "kind": self.pre_calls[-1]["kind"],
                "ctx": self.pre_calls[-1]["ctx"],
                "mib": self.pre_calls[-1]["mib"],
                "resident_ctx": self.pre_calls[-1]["resident_ctx"],
                "unloaded": self.pre_calls[-1]["unloaded"],
            }
            self.pre_calls[-1]["mib"] = reading
            self.pre_calls[-1]["resident_ctx"] = ctx
            if harness_unloaded:
                self.pre_calls[-1]["unloaded"] = True
            self.pre_calls[-1]["count_ran"] = True
        if earlier is not None:
            self.pre_count_calls.append(earlier)

    def _prepare_confirm_prompt(self, ctx: int) -> tuple[str | None, bool, Observation | None]:
        harness_unloaded_count = False
        target = max(1, int(ctx * self.fraction))
        try:
            text, tokens, fit = fit_prompt_words(self.seed, target, lambda piece: self._count(piece, ctx))
        except _WindowOver:
            self.aborted.append(ctx)
            return None, False, _over(self.sampler.peak)
        except (SearchError, AdapterError) as exc:
            if self.sampler.over:
                self.aborted.append(ctx)
                return None, False, _over(self.sampler.peak)
            repair_kind = self._kind(str(exc))
            if repair_kind:
                raise _Repairable(repair_kind, str(exc))  # noqa: B904  # pragma: no cover
            return None, False, Observation(False, self.sampler.peak, error=str(exc))
        if _count_leaves_loaded(self.entry.get("keep_alive")):
            self._stop_if_unload_timed_out()
            harness_unloaded_count = True
        try:
            cold_tokens = self._count(text, ctx)
        except _WindowOver:
            self.aborted.append(ctx)
            return None, harness_unloaded_count, _over(self.sampler.peak)
        except AdapterError as exc:
            if self.sampler.over:
                self.aborted.append(ctx)
                return None, harness_unloaded_count, _over(self.sampler.peak)
            repair_kind = self._kind(str(exc))
            if repair_kind:
                raise _Repairable(repair_kind, str(exc))  # noqa: B904  # pragma: no cover
            return None, harness_unloaded_count, Observation(False, self.sampler.peak, error=str(exc))
        if cold_tokens != tokens:
            if _count_leaves_loaded(self.entry.get("keep_alive")):
                self._stop_if_unload_timed_out()
            raise _CountRefused(f"the search counted {tokens} and a cold load counted {cold_tokens}")
        self.prompts[ctx] = (cold_tokens, _prompt_method(fit), tokens, cold_tokens)
        if _count_leaves_loaded(self.entry.get("keep_alive")):
            self._stop_if_unload_timed_out()
            harness_unloaded_count = True
        return text, harness_unloaded_count, None

    def observe(self, ctx: int, kind: str) -> Observation:
        self.current_ctx = ctx
        prompt = self.seed
        harness_unloaded_count = False
        self._mark_count_ran(kind, ctx, kind == "confirm")
        if kind == "confirm":
            built_prompt, harness_unloaded_count, early_obs = self._prepare_confirm_prompt(ctx)
            if early_obs is not None:
                return early_obs
            assert built_prompt is not None  # noqa: S101
            prompt = built_prompt
        settings: dict[str, Any] = {
            "prompt": prompt,
            "num_predict": self.num_predict,
            "num_ctx": ctx,
            "temperature": 0,
        }
        if self.shift:
            settings["shift"] = False
        if self.truncate:
            settings["truncate"] = False
        if kind == "load" and not self.load_state["done"]:
            path = getattr(self.seams, "server_log_path", None)
            if isinstance(path, str) and path.strip():
                self.load_state["offset"] = log_byte_size(path)
        request = StepRequest(f"{kind}-{ctx}", "generate", self.model, "5090", "ollama", settings)
        if kind == "confirm" and self.idle_dedicated is not None:
            reading, reason = wait_for_dedicated(
                self.seams.dedicated_mib,
                self.seams.sleep,
                self.seams.clock,
                expected=self.idle_dedicated,
                tolerance_mib=self.tolerance,
                timeout_s=self.timeout_s,
            )
            if reason:
                raise _Unsettled(reason)
            self._note_measured_pre_call(kind, ctx, reading, harness_unloaded=harness_unloaded_count)
        return self._run_observe_request(ctx, kind, request)

    def _run_observe_request(self, ctx: int, kind: str, request: StepRequest) -> Observation:
        before = _window_readings(self.seams)
        try:
            result = self.adapter.run(request)
        except AdapterError as exc:
            if self.sampler.over:
                self.aborted.append(ctx)
                return _over(self.sampler.peak)
            repair_kind = self._kind(str(exc))
            if repair_kind:
                raise _Repairable(repair_kind, str(exc))  # noqa: B904  # pragma: no cover
            return Observation(False, self.sampler.peak, error=str(exc))
        self._gate_load_lines(kind)
        if self.sampler.over:
            self.aborted.append(ctx)
            return _over(self.sampler.peak)
        if not result.ok:
            error = result.error or "generate failed"
            repair_kind = self._kind(error)
            if repair_kind:
                raise _Repairable(repair_kind, error)
            return Observation(False, self.sampler.peak, error=error)
        resident, size, vram = _residency(self.adapter.loaded_models(), self.model)
        if size is not None and vram is not None:
            self.sizes[ctx] = (size, vram, resident)
        after = _window_readings(self.seams)
        shared_mib, baseline, dedicated_delta = window_delta(before, after)
        if after is not None and after[2] is not None:
            self.dedicated_by_ctx[ctx] = after[2]
        duration = result.prompt_eval_duration_ns
        valid_dur = isinstance(duration, int) and not isinstance(duration, bool) and duration >= 0
        ttft = duration / 1_000_000 if valid_dur else None
        return Observation(
            resident,
            self.sampler.peak,
            tok_s=result.throughput,
            ttft_ms=ttft,
            shared_mib=shared_mib,
            prompt_tok_s=result.prompt_tok_s,
            shared_baseline=baseline,
            baseline_taken=True,
            dedicated_delta=dedicated_delta,
        )

    def _settle_before_call(self) -> tuple[int | None, str | None]:
        reading = _read_dedicated(self.seams.dedicated_mib)
        if not self.model_resident:
            if self.idle_dedicated is None:
                return reading, None
            if reading is not None and abs(reading - self.idle_dedicated) <= self.tolerance:
                return reading, None
            return wait_for_dedicated(
                self.seams.dedicated_mib,
                self.seams.sleep,
                self.seams.clock,
                expected=self.idle_dedicated,
                tolerance_mib=self.tolerance,
                timeout_s=self.timeout_s,
            )
        if (
            self.resident_floor is not None
            and reading is not None
            and abs(reading - self.resident_floor) <= self.tolerance
        ):
            return reading, None
        found, reason = wait_until_stable(
            self.seams.dedicated_mib,
            self.seams.sleep,
            self.seams.clock,
            tolerance_mib=self.tolerance,
            timeout_s=self.timeout_s,
            first=reading,
        )
        if reason is None:
            self.resident_floor = found
        return found, reason

    def _note_resident(self, obs: Observation, ctx: int) -> None:
        if obs.error or not obs.resident:
            self.model_resident = False
            self.resident_floor = None
            self.resident_ctx = None
            return
        self.model_resident = True
        self.resident_ctx = ctx

    def _predict_for_probe(self, ctx: int, kind: str) -> Observation | None:
        resident_points = [point for point in _measured_points(self.measured) if self.resident_at.get(point[0])]
        predicted = None
        if len(resident_points) >= 2:
            predicted = _predict_mib(resident_points, ctx)
            if kind == "load" and predicted is not None:
                (left_ctx, left_mib), (right_ctx, right_mib) = resident_points[-2], resident_points[-1]
                self.slope_predictions.append(
                    {
                        "ctx": ctx,
                        "mib": predicted,
                        "left_ctx": left_ctx,
                        "left_peak_mib": left_mib,
                        "right_ctx": right_ctx,
                        "right_peak_mib": right_mib,
                        "rise_mib": right_mib - left_mib,
                        "span_tokens": right_ctx - left_ctx,
                    }
                )
        elif len(resident_points) == 1 and ctx > resident_points[0][0]:
            ctx_1, reading_1 = resident_points[0]
            if self.weights_mib is None or self.baseline is None or not self.resident_at.get(ctx_1, False):
                raise _NoBound("the second window had no bound")
            predicted = _one_window_mib(reading_1, ctx_1, self.baseline, self.weights_mib, ctx)
            if predicted is None:
                raise _NoBound("the second window had no bound")
            self.one_window_bound.append((ctx, predicted))
        already_resident = kind == "confirm" and self.resident_at.get(ctx, False)
        if not already_resident and predicted is not None and predicted >= self.spec["abort_mib"]:
            if ctx not in self.predicted_over:
                self.predicted_over.append(ctx)
            return Observation(False, predicted, error=PREDICTED_OVER)
        return None

    def probe(self, ctx: int, kind: str) -> Observation:
        self.sampler.wait_for_abort()
        if self.hung_note:
            raise _UnloadTimeout(self.hung_note)
        early = self._predict_for_probe(ctx, kind)
        if early is not None:
            return early
        before = self.resident_ctx
        unloaded = before is not None and before != ctx
        if unloaded:
            note = _unload(self.adapter, self.model, quiet=False)
            if note:
                self.hung_note = note
                raise _UnloadTimeout(note)
            self.model_resident = False
            self.resident_floor = None
            self.resident_ctx = None
        if self.idle_dedicated is not None:
            reading, reason = self._settle_before_call()
            self.pre_calls.append(
                {"kind": kind, "ctx": ctx, "mib": reading, "resident_ctx": before, "unloaded": unloaded}
            )
            if reason:
                raise _Unsettled(reason)
        self.sampler.reset()
        try:
            obs = self.sampler.cover(lambda: self.observe(ctx, kind))
        except _WindowOver:
            self.aborted.append(ctx)
            obs = _over(self.sampler.peak)
        self.sampler.wait_for_abort()
        if self.hung_note:
            raise _UnloadTimeout(self.hung_note)
        if self.sampler.over and obs.error != ABORT_ERROR:
            self.aborted.append(ctx)
            obs = _over(self.sampler.peak)
        self._note_resident(obs, ctx)
        if kind == "load" and isinstance(obs.peak_mib, int) and obs.error != ABORT_ERROR:
            self.measured.append((ctx, obs.peak_mib))
            self.resident_at[ctx] = bool(obs.resident)
            if obs.resident and obs.error != PREDICTED_OVER:
                self.predicted_over[:] = [item for item in self.predicted_over if item != ctx]
        return obs

    def _run_search(self, search_cap: int, quant: str | None, default_ctx: int, flash: str, kv: str):
        common = dict(
            grant=self.grant,
            spec_rel=self.spec_rel,
            run_id=self.run_id,
            date=self.date,
            aborted=True,
            version=self.version,
            driver=self.driver,
            cuda=self.cuda,
            baseline=self.baseline,
            quant=quant,
            default_ctx=default_ctx,
            flash=flash,
            kv=kv,
            ggml=self.ggml,
        )
        try:
            return (
                search(
                    default_ctx=search_cap,
                    probe=self.probe,
                    abort_mib=self.spec["abort_mib"],
                    grain=self.spec["grain"],
                    shared_growth_mib=self.spec["spill_shared_mib"],
                    prompt_ratio=self.spec["spill_prompt_ratio"],
                    shared_gate_from_mib=self.spec["shared_gate_from_mib"],
                    max_ctx=search_cap,
                ),
                None,
            )
        except _Repairable as exc:
            if self.repair is not None:
                self.repair.append((exc.kind, exc.error))
            return None, self._inconclusive(
                exc.error, quant=quant, default_ctx=default_ctx, flash=flash, kv=kv, ggml=self.ggml
            )
        except _Unsettled as exc:
            return None, self._inconclusive(
                exc.error, quant=quant, default_ctx=default_ctx, flash=flash, kv=kv, ggml=self.ggml
            )
        except SearchError as exc:
            return None, self._row(
                **common,
                notes=_join(str(exc), self.notes),
                after_unload=self.after_unload,
                predicted_over=self.predicted_over,
                weights_mib=self.weights_mib,
                one_window_bound=self.one_window_bound,
            )
        except (_NoBound, _UnloadTimeout, _CountRefused) as exc:
            return None, self._row(
                **common,
                notes=_join(str(exc), self.notes),
                after_unload=self.after_unload,
                predicted_over=self.predicted_over,
                aborted_windows=self.aborted,
                sample_ms=self.sample_ms,
                weights_mib=self.weights_mib,
                one_window_bound=self.one_window_bound,
            )
        except _LoadLinesMissing as exc:
            self.chosen["flash"] = UNRECORDED
            self.chosen["kv"] = UNRECORDED
            self.chosen["flash_attn"] = None
            return None, self._row(
                grant=self.grant,
                spec_rel=self.spec_rel,
                run_id=self.run_id,
                date=self.date,
                notes=_join(str(exc), self.notes),
                aborted=True,
                version=self.version,
                driver=self.driver,
                cuda=self.cuda,
                baseline=self.baseline,
                quant=quant,
                default_ctx=default_ctx,
                ggml=self.ggml,
            )

    def run(self) -> dict:
        if self.baseline is not None and self.baseline >= self.spec["abort_mib"]:
            return self._row(
                grant=self.grant,
                spec_rel=self.spec_rel,
                run_id=self.run_id,
                date=self.date,
                notes=_join(f"idle baseline reached abort_mib ({self.baseline} MiB)", self.notes),
                aborted=True,
                version=self.version,
                driver=self.driver,
                cuda=self.cuda,
                baseline=self.baseline,
            )
        try:
            shown = self.adapter.show(self.model, "5090")
            default_ctx = context_length(shown)
            quant = quantization_level(shown)
            flash = str(self.facts["flash_attention"])
            kv = str(self.facts["kv_cache_type"])
        except AdapterError as exc:
            error = str(exc)
            kind = self._kind(error)
            self._remember(UNRECORDED, UNRECORDED)
            if kind and self.repair is not None:
                self.repair.append((kind, error))
                return self._inconclusive(error)
            return self._row(
                grant=self.grant,
                spec_rel=self.spec_rel,
                run_id=self.run_id,
                date=self.date,
                notes=_join(error, self.notes),
                aborted=True,
                version=self.version,
                driver=self.driver,
                cuda=self.cuda,
                baseline=self.baseline,
            )
        self._remember(flash, kv)
        seed = (self.spec.get("dataset") or {}).get("seed")
        if not isinstance(seed, str) or not seed.strip():
            return self._row(
                grant=self.grant,
                spec_rel=self.spec_rel,
                run_id=self.run_id,
                date=self.date,
                notes=_join("a prompt seed is required", self.notes),
                aborted=True,
                version=self.version,
                driver=self.driver,
                cuda=self.cuda,
                baseline=self.baseline,
                quant=quant,
                default_ctx=default_ctx,
                flash=flash,
                kv=kv,
                ggml=self.ggml,
            )
        self.seed = seed
        try:
            self.weights_mib = _weights_mib(self.adapter, self.model)
        except (AdapterError, OSError, TypeError, ValueError, RuntimeError):
            self.weights_mib = None
        self.count_timeout = roster_timeout(self.adapter, self.spec)
        spec_cap = self.spec.get("max_ctx", 1_048_576)
        if isinstance(spec_cap, bool) or not isinstance(spec_cap, int) or spec_cap < 1:
            spec_cap = default_ctx
        found, early_row = self._run_search(min(spec_cap, default_ctx), quant, default_ctx, flash, kv)
        if early_row is not None or found is None:
            assert early_row is not None  # noqa: S101
            return early_row
        host = self.chosen.get("host")
        if isinstance(host, dict):
            record = getattr(self.seams, "preflight_record", None)
            idle = record.get("shared_mib") if isinstance(record, dict) else None
            self.spill_fields.update(_apply_spill_baseline(found, host, idle))
        stuck = [
            _stuck_note(ctx, reading)
            for ctx, reading in self.after_unload
            if reading is None or reading >= self.spec["abort_mib"]
        ]
        recorded = _join(found.reason, self.notes)
        if stuck:
            recorded = _join(recorded, "; ".join(stuck))
        return self._row(
            grant=self.grant,
            spec_rel=self.spec_rel,
            run_id=self.run_id,
            date=self.date,
            notes=recorded,
            aborted=False,
            version=self.version,
            driver=self.driver,
            cuda=self.cuda,
            baseline=self.baseline,
            quant=quant,
            default_ctx=default_ctx,
            flash=flash,
            kv=kv,
            ggml=self.ggml,
            found=found,
            prompt_meta=self.prompts.get(found.max_ctx) if found.max_ctx is not None else None,
            size_meta=self.sizes.get(found.max_ctx) if found.max_ctx is not None else None,
            dedicated=self.dedicated_by_ctx.get(found.max_ctx) if found.max_ctx is not None else None,
            aborted_windows=self.aborted,
            sample_ms=self.sample_ms,
            after_unload=self.after_unload,
            predicted_over=self.predicted_over,
            weights_mib=self.weights_mib,
            one_window_bound=self.one_window_bound,
        )
