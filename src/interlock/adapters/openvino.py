"""The OpenVINO adapter: the Intel lane (CPU, iGPU, NPU).

The harness talks to ``run``, ``unload``, ``start_session`` and
``stop_session``. The registry finds this module by name and calls
``adapter()``. The module imports cleanly without the intel extra; the
missing package surfaces as an AdapterError only when a step or session is
actually requested.
"""

from __future__ import annotations

import contextlib
import gc
import subprocess
import sys
import threading
import time
import warnings
from pathlib import Path
from typing import Any

from interlock.adapters.base import (
    AdapterError,
    CompileRejected,
    NativeBinaryRejected,
    StepRequest,
    StepResult,
    compile_rejected_error,
)
from interlock.adapters.openvino_helpers import (
    _INTEL_RANGE_MESSAGE,
    _LOST_MARKERS,
    _NO_OPENVINO_WHEELS,
    _POOLING,
    _QUANTS,
    _REJECTED_MARKERS,
    _SESSION_NEW_TOKENS,
    EMBED_UNIT,
    GENERATE_UNIT,
    PREFIX_UNCONTROLLED,
    RECORDED_OUTPUT,
    _bound,
    _bounded_call,
    _compile_config,
    _default_tokenizer_loader,
    _directory_tokenizer_loader,
    _dynamic_opt_in,
    _intel_missing,
    _is_device_lost,
    _is_native_binary_rejected,
    _mean,
    _model_dir,
    _note_storage,
    _npu_genai_config,
    _offline_when_hot,
    _pipeline_key,
    _pooling_for,
    _prefix_mode,
    _prefix_recorded,
    _require_static_shape,
    _resolve_snapshot_dir,
    _Settings,
    _tell_probe,
    first_batch,
    normalize,
    pad_like,
    pad_truncate,
    parse_model_ref,
    parse_static_shape,
    pool,
    quant_of,
)
from interlock.devices import DeviceRefused, resolve_device
from interlock.harness.storage import (
    copy_unbuffered,
    default_snapshot_download,
    describe_drive,
    drive_letter,
    fresh_copy_dir,
    hot_snapshot,
)
from interlock.harness.storage import (
    hot_root as _hot_root,
)
from interlock.paths import safe_rmtree

ROBOCOPY_TIMEOUT_S = 600.0


def _remove_cold_copy(path: Path) -> bool:
    if not path.exists() and not path.is_symlink():
        return True
    try:
        safe_rmtree(path, root=path.parent)
        return True
    except (OSError, ValueError):
        return False

try:  # CI has no intel extra; importing this module must still succeed.
    import openvino as ov
except ImportError:  # pragma: no cover
    ov = None

_GENAI_REAL = None

# Keep re-exported private constants/helpers referenced for callers and static linters.
_HELPERS_REEXPORTS = (
    _INTEL_RANGE_MESSAGE,
    _LOST_MARKERS,
    _NO_OPENVINO_WHEELS,
    _POOLING,
    _QUANTS,
    _REJECTED_MARKERS,
    _SESSION_NEW_TOKENS,
    EMBED_UNIT,
    GENERATE_UNIT,
    PREFIX_UNCONTROLLED,
    RECORDED_OUTPUT,
    default_snapshot_download,
    describe_drive,
    drive_letter,
    hot_snapshot,
    sys,
)


def _need_openvino() -> None:
    if ov is None:
        raise AdapterError(_intel_missing("openvino", "is not installed", " to run Intel experiments"))


def _real_genai_module():
    global _GENAI_REAL
    if _GENAI_REAL is None:
        try:
            import openvino_genai as module
        except ImportError as exc:
            raise AdapterError(_intel_missing("openvino-genai", "is needed for generate steps")) from exc
        _GENAI_REAL = module
    return _GENAI_REAL


class OpenvinoAdapter:
    """The Adapter Protocol, implemented over openvino / openvino-genai.

    Test seams, all injectable: ``core`` (an ov.Core stand-in),
    ``tokenizer_loader``, ``genai_module`` and ``clock``.
    """

    def __init__(
        self,
        *,
        core=None,
        tokenizer_loader=None,
        genai_module=None,
        clock=None,
        default_device: str | None = None,
        call_timeout_s: float = 60.0,
        snapshot_download=None,
        copy_tree=None,
        disk_facts=None,
        hot_root: Path | None = None,
    ) -> None:
        self._injected_core = core
        self._tokenizer_loader = tokenizer_loader
        self._genai_module = genai_module
        self.clock = clock or time.perf_counter
        self.default_device = default_device
        self.call_timeout_s = float(call_timeout_s)
        self._snapshot_download = snapshot_download
        self._copy_tree = copy_tree
        self._disk_facts = disk_facts
        self._hot_root = _hot_root() if hot_root is None else hot_root
        self._arm_dirs: dict = {}
        self._cold_copies: list[tuple[str, Path]] = []
        self._tokenizers: dict = {}
        self._compiled: dict = {}
        self._pipelines: dict = {}
        self._session: dict | None = None
        self._poisoned: set = set()  # (model, device) keys that hung once
        self._lost_devices: set = set()  # ov ids that reset this run
        self._core_obj: Any = None
        self.compile_tracker = None  # the harness's watcher reads it (CompileTracker)
        self.build_guard = None  # blocked order's pre-build memory check (BuildGuard)

    def attach_compile_tracker(self, tracker) -> None:
        """Let the harness watch native compiles from outside the call."""

        self.compile_tracker = tracker

    def attach_build_guard(self, guard) -> None:
        """Let a blocked run refuse a build that would not fit and measure each build's step."""

        self.build_guard = guard

    def _building(self, model: str):
        """A context around one pipeline or model build: the pre-build check and the step measure."""

        if self.build_guard is None:
            return contextlib.nullcontext()
        return self.build_guard.building(model)

    def _compiling(self, label: str):
        """A context that tells the watcher a native compile is running."""

        if self.compile_tracker is None:
            return contextlib.nullcontext()
        return self.compile_tracker.compiling(label)

    def count_tokens(self, model: str, text: str) -> int:
        """Tokens of ``text`` on this model's tokenizer, special tokens included."""

        repo, ref = parse_model_ref(model)
        ids, _mask, _token_types = self._encode(self._load_tokenizer(repo, ref), text)
        return len(ids)

    @staticmethod
    def enumerate_devices(core) -> list[dict]:
        """[{"id", "full_name"}] from a Core. This is the resolver's only input."""
        devices = []
        for dev in core.available_devices:
            try:
                name = str(core.get_property(dev, "FULL_DEVICE_NAME"))
            except Exception:
                name = ""
            devices.append({"id": str(dev), "full_name": name})
        return devices

    def _core(self):
        if self._injected_core is not None:
            return self._injected_core
        _need_openvino()
        if getattr(self, "_core_obj", None) is None:
            self._core_obj = ov.Core()
        return self._core_obj

    def _resolve_ov_id(self, device: str) -> str:
        try:
            return resolve_device(device, self.enumerate_devices(self._core())).ov_id
        except DeviceRefused as exc:
            raise AdapterError(str(exc)) from exc

    def _load_tokenizer(self, model: str, revision: str | None, *, directory: Path | None = None):
        """A generate arm passes ``directory`` and is loaded from that snapshot."""

        if directory is not None:
            dir_key = (model, f"dir:{directory}")
            if dir_key not in self._tokenizers:
                loader = self._tokenizer_loader or _directory_tokenizer_loader
                self._tokenizers[dir_key] = loader(str(directory), None)
            return self._tokenizers[dir_key]
        key: tuple[str, str | None] = (model, revision)
        if key not in self._tokenizers:
            loader = self._tokenizer_loader or _default_tokenizer_loader
            self._tokenizers[key] = loader(model, revision)
        return self._tokenizers[key]

    def _model_path(self, model: str, revision: str | None) -> Path:
        """The embedder artifact: a local dir's openvino_model.xml/model.onnx, or a hub download."""
        path = Path(model)
        if path.is_dir():
            for name in ("openvino_model.xml", "model.onnx"):
                cand = path / name
                if cand.exists():
                    return cand
            raise AdapterError(f"{model} has no openvino_model.xml or model.onnx")
        if not isinstance(revision, str) or not revision.strip() or revision.strip().lower() == "unrecorded":
            raise AdapterError(f"refusing unpinned Hugging Face download for {model!r}; pin a revision")
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise AdapterError("huggingface_hub is needed for hub model ids") from exc
        last: Exception | None = None
        for name in ("openvino_model.xml", "model.onnx", "onnx/model.onnx"):
            try:
                artifact = Path(hf_hub_download(model, name, revision=revision.strip()))
            except Exception as exc:
                last = exc
                continue
            if name.endswith(".xml"):
                weights = name[:-4] + ".bin"
                try:
                    hf_hub_download(model, weights, revision=revision.strip())
                except Exception as exc:
                    raise AdapterError(f"{model} artifact {name} has no weights {weights}: {exc}") from exc
            return artifact
        raise AdapterError(f"no embedder artifact found for {model}: {last}")

    def _load_compiled(
        self, file: Path, ov_id: str, static: tuple[int, int] | None, config: dict
    ) -> tuple[object, float]:
        core = self._core()
        graph = core.read_model(str(file))
        if static is not None:
            batch, length = static
            try:
                shapes = {port: [batch, length] for port in graph.inputs if len(port.get_partial_shape()) == 2}
                if shapes:
                    graph.reshape(shapes)
            except Exception as exc:
                raise AdapterError(f"the static shape {batch}x{length} does not fit {file.name}: {exc}") from exc
        t0 = self.clock()
        with self._compiling(f"compile_model {ov_id}"):
            compiled = core.compile_model(graph, ov_id, config or {})
        return compiled, self.clock() - t0

    def _embedder(
        self,
        model: str,
        revision: str | None,
        ov_id: str,
        static: tuple[int, int] | None,
        compile_config: dict,
    ) -> dict:
        key = (model, revision, ov_id, static, tuple(sorted(compile_config.items())))
        entry = self._compiled.get(key)
        if entry is None:
            file = self._model_path(model, revision)
            with self._building(model):
                compiled, compile_s = self._load_compiled(file, ov_id, static, compile_config)
                warm_reload_s = None
                if compile_config.get("CACHE_DIR"):
                    _reload, warm_reload_s = self._load_compiled(file, ov_id, static, compile_config)
            entry = {
                "model": compiled,
                "compile_s": compile_s,
                "warm_reload_s": warm_reload_s,
                "warmed": False,
                "path": str(file),
            }
            self._compiled[key] = entry
        return entry

    def _encode(self, tokenizer, text: str) -> tuple[list[int], list[int], list[int]]:
        out = tokenizer(text, return_attention_mask=True)
        ids = out["input_ids"]
        mask = out.get("attention_mask") or [1] * len(ids)
        tt = out.get("token_type_ids")
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        if hasattr(mask, "tolist"):
            mask = mask.tolist()
        if hasattr(tt, "tolist"):
            tt = tt.tolist()
        while ids and isinstance(ids[0], list):
            ids = ids[0]
        while mask and isinstance(mask[0], list):
            mask = mask[0]
        while tt and isinstance(tt[0], list):
            tt = tt[0]
        ids_i = [int(i) for i in ids]
        tt_i = [int(t) for t in tt] if tt else [0] * len(ids_i)
        return ids_i, [int(m) for m in mask], tt_i

    def _infer_embed(
        self, entry: dict, ids: list[int], mask: list[int], tt: list[int], batch_rows: int, task: str = "embed"
    ) -> list:
        model = entry["model"]
        if hasattr(model, "infer_lists"):  # fake seam; not part of OpenVINO's API
            return model.infer_lists(
                {
                    "input_ids": ids,
                    "attention_mask": mask,
                    "token_type_ids": list(tt),
                    "task": task,
                },
                batch_rows,
            )
        import numpy as np  # real inference implies the intel extra, which ships numpy

        arrays = {
            "input_ids": np.asarray([ids] * batch_rows, dtype=np.int64),
            "attention_mask": np.asarray([mask] * batch_rows, dtype=np.int64),
        }
        if any(port.get_any_name() == "token_type_ids" for port in model.inputs):
            arrays["token_type_ids"] = np.asarray([tt] * batch_rows, dtype=np.int64)
        result = model(arrays)
        return first_batch(np.asarray(result[model.outputs[0]]).tolist())

    def _pipeline(
        self,
        model: str,
        ov_id: str,
        compile_config: dict,
        prefix_caching: str = "default",
        directory: Path | None = None,
        hf_cache: str | None = None,
        cold_copy: bool = False,
    ):
        if directory is None:
            directory = _model_dir(model)
        key = _pipeline_key(model, ov_id, compile_config, prefix_caching, hf_cache, cold_copy, directory)
        entry = self._pipelines.get(key)
        if entry is None:
            if self.build_guard is not None and self._pipelines:
                raise AdapterError(
                    f"a second generate pipeline for {model} on {ov_id} would be resident beside "
                    f"{len(self._pipelines)} already built; blocked order keeps at most one, so split the block"
                )
            genai = self._genai_module or _real_genai_module()
            t0 = self.clock()
            with self._building(model):
                with self._compiling(f"LLMPipeline {ov_id}"):
                    properties = dict(compile_config or {})
                    if prefix_caching in {"on", "off"}:
                        scheduler = genai.SchedulerConfig()
                        scheduler.enable_prefix_caching = prefix_caching == "on"
                        properties["scheduler_config"] = scheduler
                    pipe = genai.LLMPipeline(str(directory), ov_id, properties)
            compile_s = self.clock() - t0
            entry = {"pipe": pipe, "warmed": False, "path": str(directory)}
            self._pipelines[key] = entry
            return pipe, compile_s
        return entry["pipe"], None

    def run(self, request: StepRequest) -> StepResult:
        if request.engine != "openvino":
            raise AdapterError(f"the OpenVINO adapter was handed engine {request.engine!r}")
        s = _Settings(request)
        resolved: dict[str, Any] = {"quant": quant_of(request.model, s.get("quant"))}
        if request.task in ("embed", "nli", "rerank"):
            step = _run_embed
        elif request.task == "generate":
            step = _run_generate
        else:
            raise AdapterError(f"the OpenVINO adapter does not run task {request.task!r}")
        try:
            return step(self, request, s, resolved)
        except AdapterError:
            raise  # a refusal, raised before measuring
        except Exception as exc:
            return StepResult(ok=False, error=str(exc), resolved=resolved or None, sensors=None)

    def _clear_model(self, model: str, device: str | None = None) -> None:
        """Drop the compiled embedders and pipelines for this model; the process keeps nothing."""
        del device
        repo = parse_model_ref(model)[0]
        self._compiled = {k: v for k, v in self._compiled.items() if k[0] != repo and k[0] != model}
        self._pipelines = {k: v for k, v in self._pipelines.items() if k[0] not in (model, repo)}
        for key in list(self._tokenizers):
            if key[0] in (model, repo):
                del self._tokenizers[key]
        deleted: list[Path] = []
        kept: list[tuple[str, Path]] = []
        for owned, path in self._cold_copies:
            if owned == model or parse_model_ref(owned)[0] == repo:
                if _remove_cold_copy(path):
                    deleted.append(path)
                else:
                    kept.append((owned, path))
            else:
                kept.append((owned, path))
        self._cold_copies = kept
        self._arm_dirs = {step: pair for step, pair in self._arm_dirs.items() if pair[0] not in deleted}
        gc.collect()

    def unload(self, model: str, device: str | None = None) -> None:
        if self._session is not None:
            raise AdapterError("a companion session is still running; stop_session before unload")
        self._clear_model(model, device)

    def _run_generate_session(self, request: StepRequest, s: _Settings, ov_id: str, stop: threading.Event, box: dict):
        genai = self._genai_module or _real_genai_module()
        config_map = _compile_config(s)
        with _offline_when_hot(s):
            load_dir, _snapshot = _prepare_dir(self, request, s)
            tokenizer = self._load_tokenizer(request.model, None, directory=load_dir)
            if ov_id == "NPU":
                n_tok = len(self._encode(tokenizer, str(s.get("prompt") or "hello"))[0])
                config_map.update(_npu_genai_config(n_tok, int(s.get("num_predict", 128))))
            pipe, _ = self._pipeline(
                request.model,
                ov_id,
                config_map,
                _prefix_mode(s),
                load_dir,
                s.get("hf_cache") or "archive",
                s.get("cold_copy") is True,
            )
        config = genai.GenerationConfig()
        config.max_new_tokens = _SESSION_NEW_TOKENS
        while not stop.is_set():
            t0 = self.clock()
            bound = _bound(self, s)
            status, _ = _timed_call(
                lambda: pipe.generate(str(s.get("prompt") or "hello"), config),
                bound,
                kind="companion",
                model=request.model,
                device=ov_id,
            )
            if status == "hang":
                box["fault"] = AdapterError(f"hang: companion call exceeded {bound:g} s")
                return
            box["call_s"] = self.clock() - t0

    def _run_embed_session(self, request: StepRequest, s: _Settings, ov_id: str, stop: threading.Event, box: dict):
        repo, ref = parse_model_ref(request.model)
        static = parse_static_shape(s.get("static_shape"))
        _require_static_shape(ov_id, static, s)
        tokenizer = self._load_tokenizer(repo, ref)
        ids, mask, tt = self._encode(tokenizer, str(s.get("prompt") or "hello"))
        if static is not None:
            ids, mask, dropped = pad_truncate(
                ids, static[1], int(getattr(tokenizer, "pad_token_id", 0) or 0)
            )
            box["truncated_tokens"] = dropped
            tt = pad_like(tt, static[1])
        else:
            box["truncated_tokens"] = 0
        entry = self._embedder(repo, ref, ov_id, static, _compile_config(s))
        rows = static[0] if static else int(s.get("batch", 1))
        while not stop.is_set():
            t0 = self.clock()
            bound = _bound(self, s)
            status, _ = _timed_call(
                lambda: self._infer_embed(entry, ids, mask, tt, rows, request.task),
                bound,
                kind="companion",
                model=request.model,
                device=ov_id,
            )
            if status == "hang":
                box["fault"] = AdapterError(f"hang: companion call exceeded {bound:g} s")
                return
            box["call_s"] = self.clock() - t0

    def start_session(self, request: StepRequest) -> None:
        """Begin a companion load; returns while it runs."""
        if self._session is not None:
            raise AdapterError("a companion session is already running; pair one arm at a time")
        s = _Settings(request)
        ov_id = self._resolve_ov_id(request.device)
        stop = threading.Event()
        box: dict[str, Any] = {"fault": None, "call_s": None}

        def loop() -> None:
            try:
                if request.task == "generate":
                    self._run_generate_session(request, s, ov_id, stop, box)
                else:
                    self._run_embed_session(request, s, ov_id, stop, box)
            except Exception as exc:  # surfaced as a refusal on start, or on stop mid-run
                if _is_device_lost(exc):
                    self._lost_devices.add(ov_id)
                box["fault"] = exc

        worker = threading.Thread(target=loop, name=f"interlock-ov-{request.step_id}", daemon=True)
        self._session = {"stop": stop, "worker": worker, "box": box, "model": request.model, "device": ov_id}
        worker.start()
        time.sleep(0.05)
        if box["fault"] is not None:
            stop.set()
            worker.join(timeout=5.0)
            self._session = None
            fault = box["fault"]
            if isinstance(fault, AdapterError):
                raise fault
            raise AdapterError(f"the companion session failed to start: {fault}")

    def stop_session(self, request: StepRequest) -> None:
        """End the companion load. This is not unload; the model stays compiled."""
        sess = self._session
        if sess is None:
            return
        if request.model != sess["model"]:
            raise AdapterError(
                f"stop_session for {request.model!r} while a session for {sess['model']!r} is running"
            )
        sess["stop"].set()
        sess["worker"].join(timeout=10.0)
        if sess["worker"].is_alive():
            warnings.warn(  # pragma: no cover
                "an OpenVINO session thread did not stop within 10 s; it exits with the process",
                RuntimeWarning,
                stacklevel=2,
            )
        self._session = None
        fault = sess["box"]["fault"]
        if isinstance(fault, AdapterError):
            raise fault
        if fault is not None:
            raise AdapterError(f"the companion session failed mid-run: {fault}")


# The run's call tracer (interlock.calltrace), set by the runner. None is off.
_TRACER = None


def set_tracer(tracer) -> None:
    global _TRACER
    _TRACER = tracer


def _timed_call(
    fn, timeout_s: float, *, kind: str = "generate", model: str | None = None, device: str | None = None
):
    """``_bounded_call``, counted and, when tracing, logged."""

    tracer = _TRACER
    if tracer is None:
        return _bounded_call(fn, timeout_s)
    entered = time.perf_counter_ns()
    record = tracer.start(kind, f"openvino/{kind}", model=model, device=device)
    status = "exception"
    sent = time.perf_counter_ns()
    returned = sent
    try:
        result = _bounded_call(fn, timeout_s)
        returned = time.perf_counter_ns()
        status = {"ok": "ok", "hang": "timeout"}.get(result[0], "exception")
        if status == "timeout":
            record.extra["worker_still_running"] = True
        return result
    finally:
        if returned == sent:
            returned = time.perf_counter_ns()
        tracer.end(record, status)
        tracer.charge(record, (sent - entered) + (time.perf_counter_ns() - returned))


def _check_device_availability(self: OpenvinoAdapter, model_key: str, model_label: str, ov_id: str, resolved: dict):
    if ov_id in self._lost_devices:
        resolved["outcome"] = "not run"
        return StepResult(ok=True, resolved=resolved, sensors=None)
    if (model_key, ov_id) in self._poisoned:
        raise AdapterError(
            f"{model_label} on {ov_id} hung earlier in this run; the device pair is poisoned for the run"
        )
    return None


def _compile_embed_entry(
    self: OpenvinoAdapter, repo: str, ref: str | None, ov_id: str, static, s: _Settings, resolved: dict
) -> tuple[dict | None, StepResult | None]:
    build_t0 = self.clock()
    try:
        return self._embedder(repo, ref, ov_id, static, _compile_config(s)), None
    except AdapterError:
        raise
    except Exception as exc:
        if _is_device_lost(exc):
            self._lost_devices.add(ov_id)
            resolved["outcome"] = "device_lost"
            return None, StepResult(ok=True, resolved=resolved, sensors=None)
        if ov_id == "NPU" and compile_rejected_error(str(exc)):
            raise CompileRejected(str(exc), failed_s=self.clock() - build_t0) from exc
        raise


def _build_embed_result(
    entry: dict,
    matrix: list,
    mask: list[int],
    pooling: str,
    ref: str | None,
    tokenizer,
    encoded_len: int,
    dropped: int,
    eos_appended: bool | None,
    rows: int,
    call_s: float,
    compiled_now: bool,
    resolved: dict,
) -> StepResult:
    vec = normalize(pool(matrix, mask, pooling))
    resolved.update(
        revision=ref or "unrecorded",
        pooling=pooling,
        num_ctx=getattr(tokenizer, "model_max_length", None) or "unrecorded",
    )
    resolved["prompt_tokens"] = encoded_len
    resolved["truncated_tokens"] = dropped
    model = entry["model"]
    resolved["token_type_ids_fed"] = bool(
        hasattr(model, "infer_lists")
        or any(port.get_any_name() == "token_type_ids" for port in getattr(model, "inputs", []))
    )
    if eos_appended is not None:
        resolved["eos_appended"] = eos_appended
        resolved["last_row_is_eos"] = eos_appended and dropped == 0
    if rows > 1:
        resolved["batch_fill"] = "repeat"
    kwargs: dict[str, Any] = dict(
        ok=True,
        latency_ms=call_s * 1000,
        throughput=rows / call_s if call_s > 0 else None,
        throughput_unit=EMBED_UNIT,
        output=vec,
        resolved=resolved,
        sensors=None,
    )
    if compiled_now:
        kwargs["compile_ms"] = entry["compile_s"] * 1000
        kwargs["first_call_ms"] = call_s * 1000
        if entry.get("warm_reload_s") is not None:
            resolved["compile_warm_reload_ms"] = entry["warm_reload_s"] * 1000
        entry["warmed"] = True
    return StepResult(**kwargs)


def _run_embed(self: OpenvinoAdapter, request: StepRequest, s: _Settings, resolved: dict) -> StepResult:
    ov_id = self._resolve_ov_id(request.device)
    repo, ref = parse_model_ref(request.model)
    early = _check_device_availability(self, repo, request.model, ov_id, resolved)
    if early is not None:
        return early
    static = parse_static_shape(s.get("static_shape"))
    _require_static_shape(ov_id, static, s)
    if static is None and _dynamic_opt_in(s):
        resolved["dynamic_shape"] = True
    pooling = _pooling_for(request.task, repo)
    tokenizer = self._load_tokenizer(repo, ref)
    ids, mask, tt = self._encode(tokenizer, str(s.get("prompt") or "hello"))
    encoded_len = len(ids)
    eos_appended = None
    if pooling == "last":
        eos_id = getattr(tokenizer, "eos_token_id", None)
        eos_appended = bool(eos_id is not None and ids and ids[-1] == eos_id)
    dropped = 0
    if static is not None:
        ids, mask, dropped = pad_truncate(
            ids,
            static[1],
            int(getattr(tokenizer, "pad_token_id", 0) or 0),
            allow_truncate=bool(s.get("truncate", True)),
        )
        tt = pad_like(tt, static[1])
    rows = static[0] if static is not None else int(s.get("batch", 1))
    entry, early = _compile_embed_entry(self, repo, ref, ov_id, static, s, resolved)
    if early is not None or entry is None:
        return early or StepResult(ok=False, error="compile failed", resolved=resolved, sensors=None)
    compiled_now = not entry["warmed"]
    t0 = self.clock()
    bound = _bound(self, s)
    try:
        status, matrix = _timed_call(
            lambda: self._infer_embed(entry, ids, mask, tt, rows, request.task),
            bound,
            kind="embed",
            model=request.model,
            device=ov_id,
        )
    except Exception as exc:
        if _is_device_lost(exc):
            self._lost_devices.add(ov_id)
            self._compiled = {k: v for k, v in self._compiled.items() if not (k[0] == repo and k[2] == ov_id)}
            resolved["outcome"] = "device_lost"
            return StepResult(ok=True, resolved=resolved, sensors=None)
        if _is_native_binary_rejected(exc):
            raise NativeBinaryRejected(str(exc), compile_s=entry["compile_s"] if compiled_now else None) from exc
        raise
    if status == "hang":
        self._compiled = {k: v for k, v in self._compiled.items() if not (k[0] == repo and k[2] == ov_id)}
        self._poisoned.add((repo, ov_id))
        return StepResult(
            ok=False,
            error=f"hang: no result within {bound:g} s; arm inconclusive, device pair poisoned for the run",
            resolved=resolved or None,
            sensors=None,
        )
    return _build_embed_result(
        entry,
        matrix,
        mask,
        pooling,
        ref,
        tokenizer,
        encoded_len,
        dropped,
        eos_appended,
        rows,
        self.clock() - t0,
        compiled_now,
        resolved,
    )


def _prepare_generate_pipeline(
    self: OpenvinoAdapter, request: StepRequest, s: _Settings, ov_id: str, num_predict: int, prefix: str, resolved: dict
) -> tuple[Any, float | None, tuple | None, StepResult | None]:
    compile_config = _compile_config(s)
    hf_cache = s.get("hf_cache") or "archive"
    cold = s.get("cold_copy") is True
    with _offline_when_hot(s):
        load_dir, snapshot = _prepare_dir(self, request, s)
        _note_storage(self, s, resolved, snapshot, load_dir)
        tokenizer = self._load_tokenizer(request.model, None, directory=load_dir)
        if ov_id == "NPU":
            prompt_tokens = len(self._encode(tokenizer, str(s.get("prompt") or "hello"))[0])
            compile_config.update(_npu_genai_config(prompt_tokens, num_predict))
            resolved["genai_config"] = {
                "MAX_PROMPT_LEN": compile_config["MAX_PROMPT_LEN"],
                "MIN_RESPONSE_LEN": compile_config["MIN_RESPONSE_LEN"],
            }
        build_t0 = self.clock()
        try:
            pipe, compile_s = self._pipeline(
                request.model, ov_id, compile_config, prefix, load_dir, hf_cache, cold
            )
        except AdapterError:
            raise
        except Exception as exc:
            if _is_device_lost(exc):
                self._lost_devices.add(ov_id)
                resolved["outcome"] = "device_lost"
                return None, None, None, StepResult(ok=True, resolved=resolved or None, sensors=None)
            if ov_id == "NPU" and compile_rejected_error(str(exc)):
                raise CompileRejected(str(exc), failed_s=self.clock() - build_t0) from exc
            if ov_id == "NPU":
                resolved["outcome"] = "unsupported length"
                return None, None, None, StepResult(ok=True, resolved=resolved or None, sensors=None)
            raise AdapterError(f"the pipeline for {request.model} on {ov_id} did not build: {exc}") from exc
        key = _pipeline_key(request.model, ov_id, compile_config, prefix, hf_cache, cold, load_dir)
    return pipe, compile_s, key, None


def _build_generate_result(
    self: OpenvinoAdapter,
    request: StepRequest,
    s: _Settings,
    key: tuple,
    out: Any,
    call_s: float,
    compile_s: float | None,
    resolved: dict,
) -> StepResult:
    perf = out.perf_metrics
    text = out.texts[0]
    resolved.update(revision=parse_model_ref(request.model)[1] or "unrecorded")
    try:
        resolved["genai"] = {
            "ttft_ms": _mean(perf.get_ttft()),
            "tpot_ms": _mean(perf.get_tpot()),
            "input_tokens": int(perf.get_num_input_tokens()),
            "generated_tokens": int(perf.get_num_generated_tokens()),
        }
    except Exception as exc:
        resolved["genai"] = {"error": f"perf_metrics unreadable: {type(exc).__name__}: {exc}"}
    if s.get("thinking_level") is not None:
        resolved["thinking_level"] = s.get("thinking_level")
    first = not self._pipelines[key].get("warmed")
    throughput = None
    try:
        throughput = _mean(perf.get_throughput())
    except Exception as exc:
        resolved.setdefault("genai", {})["throughput_error"] = f"{type(exc).__name__}: {exc}"
    kwargs: dict[str, Any] = dict(
        ok=True,
        latency_ms=call_s * 1000,
        throughput=throughput,
        throughput_unit=GENERATE_UNIT,
        output=text,
        resolved=resolved,
        sensors=None,
    )
    if first:
        kwargs["compile_ms"] = (compile_s or 0.0) * 1000
        kwargs["first_call_ms"] = call_s * 1000
        self._pipelines[key]["warmed"] = True
    return StepResult(**kwargs)


def _run_generate(self: OpenvinoAdapter, request: StepRequest, s: _Settings, resolved: dict) -> StepResult:
    ov_id = self._resolve_ov_id(request.device)
    early = _check_device_availability(self, request.model, request.model, ov_id, resolved)
    if early is not None:
        return early
    num_predict = int(s.get("num_predict", 128))
    prefix = _prefix_mode(s)
    resolved["prefix_caching"] = _prefix_recorded(prefix)
    pipe, compile_s, key, early = _prepare_generate_pipeline(self, request, s, ov_id, num_predict, prefix, resolved)
    if early is not None or key is None:
        return early or StepResult(ok=False, error="pipeline build failed", resolved=resolved, sensors=None)
    genai = self._genai_module or _real_genai_module()
    config = genai.GenerationConfig()
    config.max_new_tokens = num_predict
    if s.get("temperature") is not None:
        config.do_sample = True
        config.temperature = float(s.get("temperature"))
    t0 = self.clock()
    bound = _bound(self, s)
    try:
        status, out = _timed_call(
            lambda: pipe.generate([str(s.get("prompt") or "hello")], config),
            bound,
            kind="generate",
            model=request.model,
            device=ov_id,
        )
    except Exception as exc:
        if _is_device_lost(exc):
            self._lost_devices.add(ov_id)
            self._pipelines.pop(key, None)
            resolved["outcome"] = "device_lost"
            return StepResult(ok=True, resolved=resolved, sensors=None)
        if _is_native_binary_rejected(exc):
            raise NativeBinaryRejected(str(exc), compile_s=compile_s) from exc
        raise
    if status == "hang":
        self._pipelines.pop(key, None)
        self._poisoned.add((request.model, ov_id))
        return StepResult(
            ok=False,
            error=f"hang: no result within {bound:g} s; arm inconclusive, device pair poisoned for the run",
            resolved=resolved or None,
            sensors=None,
        )
    return _build_generate_result(self, request, s, key, out, self.clock() - t0, compile_s, resolved)


def _prepare_dir(self: OpenvinoAdapter, request: StepRequest, s: _Settings) -> tuple[Path, Path]:
    """The directory to load, and the snapshot it was copied from."""

    cached = self._arm_dirs.get(request.step_id)
    if cached is not None:
        _tell_probe(self, cached[0])
        return cached
    snapshot = _resolve_snapshot_dir(self, request.model, s)
    _tell_probe(self, snapshot)
    load_dir = snapshot
    if s.get("cold_copy") is True:
        load_dir = _cold_copy(self, request.model, snapshot)
        _tell_probe(self, load_dir)
    self._arm_dirs[request.step_id] = (load_dir, snapshot)
    return load_dir, snapshot


def _cold_copy(self: OpenvinoAdapter, model: str, snapshot: Path) -> Path:
    dest = fresh_copy_dir(snapshot)
    run = self._copy_tree or _run_robocopy
    try:
        copy_unbuffered(snapshot, dest, run)
    except Exception:
        _remove_cold_copy(dest)
        raise
    self._cold_copies.append((model, dest))
    return dest


def _run_robocopy(argv: list[str]):
    return subprocess.run(argv, capture_output=True, text=True, check=False, timeout=ROBOCOPY_TIMEOUT_S)


def adapter(**kwargs) -> OpenvinoAdapter:
    """The registry entry point."""
    return OpenvinoAdapter(**kwargs)
