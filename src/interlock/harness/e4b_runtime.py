"""Owned Ollama transport, companion orchestration, IntelLane, and live seams for E4b."""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from interlock.guards import GuardError, resolve_pinned_model_ref, validate_loopback_http_url
from interlock.harness.e4b_probes import (
    GENERATE_TIMEOUT_S,
    OWNED,
    PROBE_TIMEOUT_S,
    CpuBurn,
    E4bError,
    LiveGpuSample,
    RepeatLimit,
    SampleRecord,
    _e4b_attr,
    _json_object,
    call_time_spent,
    capture_run,
    card_models_at_ceiling,
    collect_series,
    is_steady,
    live_sample_cpu,
    read_git,
)
from interlock.harness.e4b_schedule import _clock_now, _make_cache, _trace
from interlock.harness.ollama_serve import (
    HOST,
    PORT,
    SHARED_PORTS,
    assert_port_free,
    get_json,
    resolve_pin,
    stop_process_tree,
)


def warm_5090(seams, arm: dict, prompt: str, measurement: dict, *, enforce: bool) -> dict:
    """Up to two unmeasured 768-token decodes. Steady is 10 samples inside the band."""

    attempts = []
    every_s = float(measurement["steady_sample_ms"]) / 1000.0
    minimum = float(measurement["warmup_min_s"])
    predict = int(measurement["warmup_num_predict"])
    band = measurement.get("steady_band_mhz")
    count = int(measurement["steady_samples"])
    limit = int(measurement["warmup_max_attempts"])
    ok = False
    for _ in range(limit):
        _trace(seams, ("warm", arm["id"], predict))
        result = dict(
            seams.call(arm, num_predict=predict, measured=False, kind="warm", prompt=prompt)
        )
        clocks = result.get("clocks_mhz")
        if not isinstance(clocks, list):
            elapsed = float(result.get("elapsed_s") or 0)
            series = collect_series(
                sample=seams.sample_gpu,
                sleep=seams.sleep,
                every_s=every_s,
                duration_s=elapsed,
            )
            result["clocks_mhz"] = [item[0] for item in series]
            result["power_w"] = [item[1] for item in series]
            clocks = result["clocks_mhz"]
        raw_elapsed = result.get("elapsed_s")
        elapsed = every_s * max(0, len(clocks) - 1) if raw_elapsed is None else float(raw_elapsed)
        result["elapsed_s"] = elapsed
        steady = float(elapsed) + 1e-9 >= minimum and is_steady(clocks, band=band, count=count)
        result["steady"] = steady
        attempts.append(result)
        if not enforce or steady:
            ok = True
            break
    if not enforce:
        ok = True
    return {"ok": ok, "attempts": attempts, "steady": ok}


def sustain_5090_companion(seams, arm: dict, prompt: str, measurement: dict) -> dict:
    """One steady 5090 warm, then the next decode marked underway.

    The fake path runs this on the caller. The live companion thread uses the
    same ``warm_5090`` rule and signals underway itself, so this is not called
    twice.
    """

    begun = _clock_now(seams)
    warm = warm_5090(seams, arm, prompt, measurement, enforce=True)
    finished = _clock_now(seams)
    calls = [
        {"started_s": begun, "ended_s": finished, "result": attempt, "part": "warm"}
        for attempt in warm["attempts"]
    ]
    if not warm["ok"]:
        return {"ok": False, "reason": "clock_not_steady", "calls": calls, "open": None}
    open_call = {"started_s": _clock_now(seams), "ended_s": None, "result": None, "part": "decode"}
    calls.append(open_call)
    _trace(seams, ("companion-warm-done", arm["id"]))
    _trace(seams, ("companion-decode-start", arm["id"]))
    return {"ok": True, "reason": None, "calls": calls, "open": open_call}


def _await_sustained(seams, arm: dict, prompt: str, measurement: dict) -> dict:
    waiter = getattr(seams, "await_sustained_companion", None)
    if waiter is not None:
        return waiter(arm)
    return sustain_5090_companion(seams, arm, prompt, measurement)


def _finish_companion_call(seams, arm: dict, open_call, prompt: str) -> None:
    """Fill the fake path's open decode. A live thread already holds the generate."""

    if not isinstance(open_call, dict):
        return
    if open_call.get("result") is None and getattr(seams, "await_sustained_companion", None) is None:
        open_call["result"] = dict(
            seams.call(
                arm,
                num_predict=arm.get("num_predict"),
                measured=False,
                kind="companion",
                prompt=prompt,
            )
        )
    if open_call.get("ended_s") is None:
        open_call["ended_s"] = _clock_now(seams)


def _covering_call(calls, span) -> dict | None:
    """The companion call whose time span covers the Intel measured call."""

    if not calls or span is None:
        return None
    start, end = span
    covers = []
    for index, call in enumerate(calls):
        begun = call.get("started_s")
        finished = call.get("ended_s")
        if begun is None or finished is None:
            continue
        if float(begun) <= float(start) + 1e-9 and float(finished) + 1e-9 >= float(end):
            covers.append((float(begun), index, call))
    if not covers:
        return None
    covers.sort()
    return covers[-1][2]


def _stop_kind(companion: dict) -> str:
    # 5090 stays loaded. Ending its companion is the end of the generate loop.
    if companion["device"] == "5090":
        return "end-generate"
    return "unload"


def _refuse_base(base: str) -> None:
    try:
        parts = validate_loopback_http_url(base)
    except GuardError as exc:
        raise E4bError(f"the run-owned server is {HOST}:{PORT} ({exc})") from exc
    port = parts.port
    if port in SHARED_PORTS:
        raise E4bError("11434 and 11490 are never used")
    if port != PORT:
        raise E4bError(f"the run-owned server is {HOST}:{PORT}")


def owned_generate(transport, base: str, arm: dict, prompt: str, num_predict: int | None) -> dict:
    """One generate on the run-owned server. keep_alive -1 leaves qwen3 loaded."""

    _refuse_base(base)
    body = {
        "model": arm["model"],
        "prompt": prompt,
        "stream": False,
        "raw": True,
        "keep_alive": -1,
        "think": False,
        "options": {},
    }
    if num_predict is not None:
        body["options"]["num_predict"] = num_predict
    payload = transport("POST", f"{base}/api/generate", body)
    if not isinstance(payload, dict):
        raise E4bError("Ollama returned a non-object")
    return payload


def unload_owned(transport, base: str, model: str) -> dict:
    """The only keep_alive 0 for qwen3. There is no companion-stop generate."""

    _refuse_base(base)
    body = {"model": model, "prompt": "", "stream": False, "keep_alive": 0}
    payload = transport("POST", f"{base}/api/generate", body)
    if not isinstance(payload, dict):
        raise E4bError("Ollama returned a non-object")
    return payload


def count_owned(transport, base: str, model: str, text: str) -> int:
    """Token count on the run-owned server. num_predict is 1, never 0."""

    _refuse_base(base)
    body = {
        "model": model,
        "prompt": text,
        "stream": False,
        "raw": True,
        "keep_alive": -1,
        "options": {"num_predict": 1},
    }
    payload = transport("POST", f"{base}/api/generate", body)
    count = payload.get("prompt_eval_count") if isinstance(payload, dict) else None
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise E4bError("Ollama did not report prompt_eval_count")
    return count


def normalize_ollama(payload: dict) -> dict:
    """Server fields the refusal rules read. Durations in the fixture are nanoseconds."""

    load_ns = payload.get("load_duration")
    eval_count = payload.get("eval_count")
    eval_ns = payload.get("eval_duration")
    load_s = None
    if isinstance(load_ns, (int, float)) and not isinstance(load_ns, bool):
        load_s = float(load_ns) / 1e9
    value = None
    elapsed = None
    if isinstance(eval_ns, (int, float)) and not isinstance(eval_ns, bool) and eval_ns > 0:
        elapsed = float(eval_ns) / 1e9
        if isinstance(eval_count, int) and not isinstance(eval_count, bool):
            value = eval_count / elapsed
    prompt_eval = payload.get("prompt_eval_count")
    normalized: dict[str, Any] = {
        "value": value,
        "load_duration_s": load_s,
        "eval_count": eval_count if isinstance(eval_count, int) and not isinstance(eval_count, bool) else None,
        "elapsed_s": elapsed,
        "truncated_tokens": None,
        "prompt_eval_count": (
            prompt_eval if isinstance(prompt_eval, int) and not isinstance(prompt_eval, bool) else None
        ),
    }
    normalized["time_spent"] = call_time_spent(payload, kind="generate")
    return normalized


def threaded_sample(invoke, sample, every_s: float, *, intervals: list | None = None) -> dict:
    """Sample while ``invoke`` runs. Tests that need a deterministic series skip this.

    ``intervals`` receives the measured gap between sample starts. A slow probe
    stretches the requested step, and that stretch is what the receipt records.
    """

    series: list[tuple] = []
    gaps: list[float] = []
    stop = threading.Event()

    def loop() -> None:
        previous = None
        while not stop.is_set():
            now = time.perf_counter()
            if previous is not None:
                gaps.append(now - previous)
            previous = now
            series.append(tuple(sample()))
            if stop.wait(every_s):
                break

    thread = threading.Thread(target=loop, name="interlock-e4b-sample", daemon=True)
    thread.start()
    try:
        result = dict(invoke())
    finally:
        stop.set()
        thread.join(timeout=every_s + 1)
    if intervals is not None:
        intervals.extend(gaps)
    if "clocks_mhz" not in result:
        result["clocks_mhz"] = [item[0] for item in series]
        result["power_w"] = [item[1] for item in series]
    if gaps:
        result["sample_interval_s"] = sum(gaps) / len(gaps)
    return result


def generate_loop(arm: dict, post, stop: threading.Event) -> dict:
    """Back-to-back generates until ``stop`` is set. The last payload is the companion report."""

    last: dict = {}
    while not stop.is_set():
        payload = post(arm)
        if isinstance(payload, dict):
            last = payload
        if stop.is_set():
            break
    return last


def _run_5090_companion(
    seams,
    arm: dict,
    prompt: str,
    measurement: dict,
    stop: threading.Event,
    box: dict,
    record_latest,
) -> None:
    """Warm under the 5090 rule, then keep generating. Underway fires as the next decode is entered."""

    begun = time.perf_counter()
    warm = warm_5090(seams, arm, prompt, measurement, enforce=True)
    finished = time.perf_counter()
    for attempt in warm["attempts"]:
        if isinstance(attempt, dict):
            record_latest(attempt)
        box["calls"].append(
            {"started_s": begun, "ended_s": finished, "result": attempt, "part": "warm"}
        )
    if not warm["ok"]:
        box["ok"] = False
        box["reason"] = "clock_not_steady"
        return
    open_call: dict[str, Any] = {"started_s": None, "ended_s": None, "result": None, "part": "decode"}
    box["calls"].append(open_call)
    box["open"] = open_call
    first = True

    def post(item):
        nonlocal first
        started = time.perf_counter()
        if first:
            first = False
            open_call["started_s"] = started
            box["ok"] = True
            _trace(seams, ("companion-warm-done", arm["id"]))
            _trace(seams, ("companion-decode-start", arm["id"]))
            box["event"].set()
        payload = seams.call(
            item,
            num_predict=item.get("num_predict"),
            measured=False,
            kind="companion",
            prompt=prompt,
        )
        ended = time.perf_counter()
        if isinstance(payload, dict):
            record_latest(payload)
        if open_call.get("result") is None:
            open_call["ended_s"] = ended
            open_call["result"] = payload
        else:
            box["calls"].append(
                {"started_s": started, "ended_s": ended, "result": payload, "part": "decode"}
            )
        return payload

    generate_loop(arm, post, stop)


def spawn_ollama(
    argv: list[str],
    environment: dict,
    log_path: Path,
    *,
    popen=subprocess.Popen,
    system: str | None = None,
):
    """The harness's own unelevated child. Logging goes to ``log_path``."""

    system = os.name if system is None else system
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("ab") as handle:
        kwargs: dict[str, Any] = {"env": environment, "stdout": handle, "stderr": subprocess.STDOUT}
        if system == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200)
        else:
            kwargs["start_new_session"] = True
        return popen(argv, **kwargs)


def _http_timeout(url: str) -> float:
    """Probes are short. A generate is allowed a few minutes, then it is a refusal."""

    from urllib.parse import urlsplit

    if urlsplit(url).path == "/api/generate":
        return GENERATE_TIMEOUT_S
    return PROBE_TIMEOUT_S


def urllib_exchange(method: str, url: str, body: dict | None = None) -> dict:
    """The live HTTP call. Tests pass their own transport and never reach this."""

    import urllib.error
    import urllib.request

    try:
        parts = validate_loopback_http_url(url)
    except GuardError as exc:
        raise E4bError(f"REFUSED: {exc}") from exc
    timeout = _http_timeout(url)
    data = None if body is None else json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    request = urllib.request.Request(  # noqa: S310  # validated loopback http:// only
        url, data=data, method=method, headers=headers
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310  # loopback http only
            payload = json.loads(response.read().decode("utf-8"))
    except TimeoutError as exc:
        path = parts.path or url
        raise E4bError(f"REFUSED: {method} {path} timed out after {timeout:g} s") from exc
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        text = raw.decode("utf-8", errors="replace") if isinstance(raw, (bytes, bytearray)) else str(raw or "")
        path = parts.path or url
        if exc.code == 500 and "token repeat limit" in text.lower():
            raise RepeatLimit(
                f"REFUSED: {method} {path} token repeat limit",
                call_time_spent(_json_object(text), kind="generate", reason="token repeat limit"),
            ) from exc
        raise
    if not isinstance(payload, dict):
        raise E4bError("Ollama returned a non-object")
    return payload


cast(Any, urllib_exchange).probe_timeout_s = PROBE_TIMEOUT_S
cast(Any, urllib_exchange).generate_timeout_s = GENERATE_TIMEOUT_S


def owned_probe(base: str, path: str, opener) -> dict:
    """GET only, and only on the run-owned port."""

    _refuse_base(base)
    if path not in {"/api/version", "/api/ps"}:
        raise E4bError("probes only GET /api/version and GET /api/ps")
    return get_json(f"{base}{path}", opener)


class IntelLane:
    """OpenVINO measured calls and companion sessions. The adapter is built on first use."""

    def __init__(self, root: Path, run_id: str, adapter=None):
        self.root = root
        self.run_id = run_id
        self._adapter = adapter
        self._requests: dict[str, object] = {}
        self._last_box: dict = {}

    def adapter(self):
        if self._adapter is None:
            from interlock.adapters.openvino import OpenvinoAdapter

            self._adapter = OpenvinoAdapter()
        return self._adapter

    def request(self, arm: dict, prompt: str):
        from interlock.adapters.base import StepRequest

        cache = self.root / _make_cache(self.root, self.run_id, arm["id"])
        settings = {
            "prompt": prompt,
            "static_shape": arm.get("static_shape"),
            "batch": arm.get("batch") or 1,
            "compile_cache": "fresh",
            "compile_cache_dir": str(cache),
            "thinking_level": arm.get("thinking_level", "off"),
        }
        request = StepRequest(
            step_id=arm["id"],
            task=arm["task"],
            model=resolve_pinned_model_ref(arm["model"], arm.get("revision_or_digest")),
            device=arm["device"],
            engine="openvino",
            settings=settings,
        )
        self._requests[arm["id"]] = request
        return request

    def call(self, arm, *, num_predict, measured, kind, prompt):
        del num_predict, measured, kind
        result = self.adapter().run(self.request(arm, prompt))
        if not getattr(result, "ok", False):
            raise E4bError(getattr(result, "error", None) or "the Intel call failed")
        resolved = result.resolved if isinstance(getattr(result, "resolved", None), dict) else {}
        latency = getattr(result, "latency_ms", None)
        return {
            "value": latency,
            "truncated_tokens": resolved.get("truncated_tokens"),
            "load_duration_s": None,
            "eval_count": None,
            "elapsed_s": None if latency is None else float(latency) / 1000,
        }

    def start(self, arm, *, prompt: str):
        self.adapter().start_session(self.request(arm, prompt))

    def stop(self, arm):
        session = getattr(self.adapter(), "_session", None)
        if isinstance(session, dict) and isinstance(session.get("box"), dict):
            self._last_box = dict(session["box"])
        request = self._requests.get(arm["id"]) or self.request(arm, "")
        self.adapter().stop_session(request)

    def unload(self, arm):
        self.adapter().unload(arm["model"], arm["device"])

    def report(self, arm) -> dict:
        session = getattr(self.adapter(), "_session", None)
        box = session.get("box") if isinstance(session, dict) else None
        if not isinstance(box, dict):
            box = self._last_box
        call_s = box.get("call_s")
        return {
            "value": None if call_s is None else float(call_s) * 1000,
            "truncated_tokens": box.get("truncated_tokens"),
            "load_duration_s": None,
            "eval_count": None,
            "elapsed_s": call_s,
        }


class _LiveCompanionDriver:
    """Thread/lifecycle state for the 5090 and Intel companion seams."""

    def __init__(self, spec: dict, post, lane) -> None:
        self.spec = spec
        self.post = post
        self.lane = lane
        self.seams: LiveSeams | None = None
        self.stop_event = threading.Event()
        self.latest: dict[str, Any] = {}
        self.latest_lock = threading.Lock()
        self.companion_thread: threading.Thread | None = None
        self.sustain_box: dict[str, Any] = {
            "event": threading.Event(),
            "ok": False,
            "reason": None,
            "calls": [],
            "open": None,
            "error": None,
        }

    def _record_latest(self, payload) -> None:
        if not isinstance(payload, dict):
            return
        with self.latest_lock:
            self.latest.clear()
            self.latest.update(payload)

    def _reset_5090_box(self) -> None:
        self.stop_event.clear()
        self.sustain_box["event"].clear()
        self.sustain_box["ok"] = False
        self.sustain_box["reason"] = None
        self.sustain_box["calls"] = []
        self.sustain_box["open"] = None
        self.sustain_box["error"] = None
        with self.latest_lock:
            self.latest.clear()

    def start(self, arm: dict, *, prompt: str = "") -> None:
        if arm.get("device") != "5090":
            self.lane.start(arm, prompt=prompt)
            return
        self._reset_5090_box()

        def run() -> None:
            try:
                _run_5090_companion(
                    self.seams,
                    arm,
                    prompt,
                    self.spec["measurement"],
                    self.stop_event,
                    self.sustain_box,
                    self._record_latest,
                )
            except Exception as exc:
                self.sustain_box["error"] = exc
                with self.latest_lock:
                    self.latest["error"] = exc
            finally:
                self.sustain_box["event"].set()

        thread = threading.Thread(target=run, name="interlock-e4b-companion", daemon=True)
        self.companion_thread = thread
        thread.start()

    def await_sustained(self, arm: dict) -> dict[str, Any]:
        del arm
        limit = int(self.spec["measurement"]["warmup_max_attempts"])
        timeout = (limit + 1) * float(GENERATE_TIMEOUT_S)
        if not self.sustain_box["event"].wait(timeout):
            self.stop_event.set()
            raise E4bError("the 5090 companion did not finish its warm-up")
        error = self.sustain_box.get("error")
        if isinstance(error, BaseException):
            raise error
        return {
            "ok": bool(self.sustain_box["ok"]),
            "reason": self.sustain_box.get("reason"),
            "calls": self.sustain_box.get("calls") or [],
            "open": self.sustain_box.get("open"),
        }

    def stop(self, arm: dict, *, kind: str) -> None:
        if kind == "end-generate":
            self.stop_event.set()
            thread = self.companion_thread
            if thread is not None:
                thread.join(timeout=120)
                if thread.is_alive():
                    raise E4bError("the 5090 companion generate did not finish")
            return
        if arm.get("engine") == "ollama" or arm.get("device") == "5090":
            unload_owned(self.post, OWNED, arm["model"])
            return
        self.lane.stop(arm)
        self.lane.unload(arm)

    def report(self, arm: dict) -> dict[str, Any]:
        if arm.get("device") == "5090" or arm.get("engine") == "ollama":
            with self.latest_lock:
                error = self.latest.get("error")
                if isinstance(error, BaseException):
                    raise error
                if error:
                    raise E4bError(str(error))
                return dict(self.latest)
        return self.lane.report(arm)


def _make_live_call(post, lane, gpu_sample, sampler, record: SampleRecord, every_s: float) -> Callable[..., Any]:
    def sample_during(invoke, sample_fn, every):
        if sampler is threaded_sample:
            return threaded_sample(invoke, sample_fn, every, intervals=record.intervals)
        return sampler(invoke, sample_fn, every)

    def call(arm, *, num_predict, measured, kind, prompt, role=None):
        del role
        if arm.get("engine") == "ollama" or arm.get("device") == "5090":

            def invoke():
                payload = owned_generate(post, OWNED, arm, prompt, num_predict)
                normalized = normalize_ollama(payload)
                normalized["measured"] = measured
                normalized["kind"] = kind
                return normalized

            return sample_during(invoke, gpu_sample, every_s)
        return lane.call(arm, num_predict=num_predict, measured=measured, kind=kind, prompt=prompt)

    return call


def build_live_seams(
    root: Path,
    run_id: str,
    spec: dict,
    *,
    pilot: bool,
    run=None,
    popen=None,
    transport=None,
    opener=None,
    sample=None,
    cpu=None,
    intel=None,
    sampler=threaded_sample,
    vram=None,
    git_run=None,
    bind=None,
    card_mib=None,
    heartbeat=None,
):
    """Wire the run-owned server. Every external call is injectable; the defaults are the live ones."""

    from interlock.adapters.record_fixtures import IDLE_CEILING_MIB, read_card_mib
    from interlock.harness.ollama_serve import Server
    from interlock.harness.runner import heartbeat_path

    runner = run or _e4b_attr("capture_run", capture_run)
    pin = _e4b_attr("resolve_pin", resolve_pin)(runner)
    log_root = root / ("pilot-e4b" if pilot else "logs")
    post = transport or urllib_exchange
    active_opener = opener or (lambda method, url: urllib_exchange(method, url))

    def _open(method: str, url: str):
        return active_opener(method, url)

    server = Server(
        pin,
        opener=_open,
        spawn=lambda argv, environment, log_path: spawn_ollama(
            argv, environment, log_path, popen=popen or subprocess.Popen
        ),
        stop_tree=lambda pid: stop_process_tree(pid),
        log_path=log_root / f"{run_id}.log",
        bind=assert_port_free if bind is None else bind,
    )
    model = next(arm["model"] for arm in spec["arms"] if arm["id"] == "5090-alone")
    read_mib = card_mib if card_mib is not None else read_card_mib
    lane = intel if intel is not None else IntelLane(root, run_id)
    record = SampleRecord()
    gpu_sample = sample if sample is not None else LiveGpuSample(record)
    cpu_sample = cpu if cpu is not None else live_sample_cpu
    burn = CpuBurn()
    every_s = float(spec["measurement"]["steady_sample_ms"]) / 1000.0
    driver = _LiveCompanionDriver(spec, post, lane)
    call = _make_live_call(post, lane, gpu_sample, sampler, record, every_s)
    git_reader = _e4b_attr("read_git", read_git)

    def load_resident() -> None:
        owned_generate(post, OWNED, {"model": model}, "load", 1)

    seams = LiveSeams(
        server=server,
        call=call,
        start_companion=driver.start,
        await_sustained_companion=driver.await_sustained,
        stop_companion=driver.stop,
        companion_report=driver.report,
        sample_cpu=cpu_sample,
        sample_gpu=gpu_sample,
        sleep=time.sleep,
        now=time.perf_counter,
        start_threads=burn.start,
        stop_threads=burn.stop,
        probe=lambda method, path: owned_probe(OWNED, path, _open),
        load_resident=load_resident,
        unload_resident=lambda: unload_owned(post, OWNED, model),
        heartbeat=heartbeat_path(heartbeat),
        wall=time.time,
        card_models=lambda: card_models_at_ceiling(read_mib, ceiling=IDLE_CEILING_MIB),
        count_tokens=lambda text: count_owned(post, OWNED, model, text),
        git=lambda repo: git_reader(repo, git_run or runner),
        vram=read_card_mib if vram is None else vram,
        sample_record=record,
        probe_timeout_s=PROBE_TIMEOUT_S,
        generate_timeout_s=GENERATE_TIMEOUT_S,
        transport=post,
        trace=[],
        resamples=50000,
    )
    driver.seams = seams
    return seams


@dataclass
class LiveSeams:
    """Typed seam container returned by :func:`build_live_seams`."""

    server: Any
    call: Callable[..., Any]
    start_companion: Callable[..., Any]
    await_sustained_companion: Callable[..., Any]
    stop_companion: Callable[..., Any]
    companion_report: Callable[..., dict[str, Any]]
    sample_cpu: Callable[..., Any]
    sample_gpu: Callable[..., Any]
    sleep: Callable[[float], None]
    now: Callable[[], float]
    start_threads: Callable[[int], None]
    stop_threads: Callable[[], None]
    probe: Callable[[str, str], dict[str, Any]]
    load_resident: Callable[[], None]
    unload_resident: Callable[[], Any]
    heartbeat: Any
    wall: Callable[[], float]
    card_models: Callable[[], Any]
    count_tokens: Callable[[str], int]
    git: Callable[[Path], dict[str, Any]]
    vram: Callable[[], Any]
    sample_record: SampleRecord
    probe_timeout_s: float
    generate_timeout_s: float
    transport: Callable[..., Any]
    trace: list[Any] = field(default_factory=list)
    resamples: int = 50000
