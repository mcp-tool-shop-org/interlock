"""Run-owned Linux Ollama server, error classification, guarded VRAM sampler, and shared utilities."""

from __future__ import annotations

import inspect
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from interlock.devices import RemoteDeviceIdentity
from interlock.harness.linux_cuda_env import (
    _ACTIVE_LADDER_STEP,
    NVIDIA_SMI_ARGV,
    NVIDIA_SMI_TIMEOUT_S,
    READY_POLL_TIMEOUT_S,
    REQUEST_TIMEOUT_CEILING_S,
    REQUEST_TIMEOUT_DECODE_ALLOWANCE_S,
    REQUEST_TIMEOUT_FACTOR,
    REQUEST_TIMEOUT_FLOOR_S,
    SAMPLER_TIMEOUT_S,
    THROUGHPUT_SEED,
    UNRECORDED,
    LinuxCudaError,
    LinuxShapeFailure,
    StaleCell,
    _check_epoch,
    _default_http_get,
    _default_http_post,
    _lc_attr,
    parse_load_report,
    validate_loopback_ollama_host,
)
from interlock.harness.model_manager import OLLAMA_READY_SIGNAL, LoadRecord, OllamaModelManager

# Ollama's own wording for a model it will not load, or cannot fit (checked against the 0.40.9 binary). "resource
# limitations" is the runner-crash message, which can come mid-generation, so it is not here.
_LOAD_REFUSAL_PHRASES = (
    "unable to load",
    "error loading model",
    "failed to load model",  # not "failed to load manifest": that is a pull or registry error
    "insufficient memory",
    "not resident",
    "too large for system memory",
)


class LinuxOllamaServer:
    """Run-owned Ollama child process on a Linux VM, started and stopped by the harness."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1:11441",
        log_path: Path = Path("logs/linux-ollama.log"),
        exe: str = "ollama",
        popen: Callable[..., Any] | None = None,
        http_get: Callable[[str], dict[str, Any]] | None = None,
        http_post: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
        ready_timeout_s: float = 30.0,
        poll_interval_s: float = 0.25,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        validate_loopback_ollama_host(host)
        self.host = host
        self.base_url = f"http://{host}"
        self.log_path = log_path
        self.exe = exe
        self.ready_timeout_s = ready_timeout_s
        self.poll_interval_s = poll_interval_s
        self._custom_popen = popen is not None
        self._popen = popen
        self._http_get = http_get
        self._http_post = http_post
        self._custom_post = http_post is not None
        self._sleep = sleep
        self._proc: Any = None
        self._log_handle: Any = None
        self.version: str = UNRECORDED
        self.num_parallel = 1
        self.epoch = 0
        self._log_offset = 0

    @property
    def pid(self) -> int | None:
        return None if self._proc is None else int(self._proc.pid)

    def get(self, path: str) -> dict[str, Any]:
        _check_epoch(self.epoch)
        getter = self._http_get or _lc_attr("_default_http_get", _default_http_get)
        return getter(f"{self.base_url}{path}")

    def post(self, path: str, payload: dict[str, Any], timeout: float | None = None) -> dict[str, Any]:
        _check_epoch(self.epoch)
        if timeout is not None and not self._custom_post:
            poster = _lc_attr("_default_http_post", _default_http_post)
            return poster(f"{self.base_url}{path}", payload, timeout=timeout)
        poster = self._http_post or _lc_attr("_default_http_post", _default_http_post)
        return poster(f"{self.base_url}{path}", payload)

    def _spawn_process(self, env: dict[str, str]) -> Any:
        active_popen = self._popen or subprocess.Popen
        if self._custom_popen:
            return active_popen([self.exe, "serve"], env=env)
        popen_kwargs: dict[str, Any] = {"env": env, "stderr": subprocess.STDOUT}
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200)
        else:
            popen_kwargs["start_new_session"] = True
        with self.log_path.open("ab") as log_handle:
            popen_kwargs["stdout"] = log_handle
            return active_popen([self.exe, "serve"], **popen_kwargs)

    def _poll_get(self, url: str) -> dict[str, Any]:
        if self._http_get is not None:
            return self._http_get(url)
        return _lc_attr("_default_http_get", _default_http_get)(url, timeout=READY_POLL_TIMEOUT_S)

    def _wait_for_ready(self) -> None:
        deadline = time.monotonic() + self.ready_timeout_s
        last_exc: BaseException | None = None
        while True:
            if self._proc is not None and self._proc.poll() is not None:
                raise LinuxCudaError(
                    f"Ollama server exited before becoming ready (exit code {self._proc.poll()})"
                )
            try:
                reply = self._poll_get(f"{self.base_url}/api/version")
                self.version = str(reply.get("version") or UNRECORDED)
                return
            except (OSError, RuntimeError, ValueError) as exc:
                last_exc = exc
                if self._proc is not None and self._proc.poll() is not None:
                    raise LinuxCudaError(
                        f"Ollama server exited before becoming ready (exit code {self._proc.poll()}): {exc}"
                    ) from exc
                if time.monotonic() >= deadline:
                    raise LinuxCudaError(
                        f"Ollama server on {self.host} did not become ready within "
                        f"{self.ready_timeout_s}s: {last_exc}"
                    ) from last_exc
                (self._sleep or time.sleep)(self.poll_interval_s)

    def __enter__(self) -> LinuxOllamaServer:
        validate_loopback_ollama_host(self.host)
        env = dict(os.environ)
        env["OLLAMA_HOST"] = self.host
        env["OLLAMA_NUM_PARALLEL"] = str(self.num_parallel)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_offset = self.log_path.stat().st_size if self.log_path.is_file() else 0
        try:
            self._proc = self._spawn_process(env)
            self._wait_for_ready()
            return self
        except BaseException:
            self.stop()
            raise

    def unload(self, model: str) -> None:
        poster = self._http_post or _lc_attr("_default_http_post", _default_http_post)
        poster(f"{self.base_url}/api/generate", {"model": model, "keep_alive": 0})

    def ensure_parallel(self, slots: int) -> None:
        """Run the server with exactly ``slots`` parallel slots (``OLLAMA_NUM_PARALLEL``), restarting it if needed."""

        if slots < 1:
            raise LinuxCudaError(f"parallel slots must be at least 1, got {slots}")
        if slots == self.num_parallel and self._proc is not None and self._proc.poll() is None:
            return
        running = self._proc is not None
        if running:
            self.stop()
        self.num_parallel = slots
        if running:
            self.start()

    def restart_after_deadline(self) -> None:
        """Restart the harness's own server so no runner request from an abandoned cell survives."""

        self.epoch += 1  # a call from the abandoned cell is stale from here, not only from the next begin_cell()
        self.stop()
        self.start()

    def begin_cell(self) -> None:
        """Start a cell: a new epoch (calls from earlier cells are refused), and read the log from here."""

        self.epoch += 1
        try:
            self._log_offset = self.log_path.stat().st_size
        except OSError:
            self._log_offset = 0

    def load_report(self) -> dict[str, Any]:
        """The latest load's layers, host buffers and system memory, from this process's part of the server log."""

        try:
            with self.log_path.open("rb") as handle:
                handle.seek(self._log_offset)
                text = handle.read().decode("utf-8", errors="replace")
        except OSError:
            return parse_load_report("")
        return parse_load_report(text)

    def effective_slots(self) -> int | None:
        """The slot count llama-server logged for this process (``n_slots`` or ``--parallel``), or None."""

        try:
            with self.log_path.open("rb") as handle:
                handle.seek(self._log_offset)
                text = handle.read().decode("utf-8", errors="replace")
        except OSError:
            return None
        found = re.findall(r"n_slots\s*[=:]\s*(\d+)|(?:--parallel|-np)\s+(\d+)", text)
        if not found:
            return None
        last = found[-1]
        return int(last[0] or last[1])

    def start(self) -> LinuxOllamaServer:
        return self.__enter__()

    def stop(self) -> None:
        self.__exit__(None, None, None)

    def _terminate_running_proc(self, proc: Any) -> None:
        pid = getattr(proc, "pid", None)
        signalled_group = False
        if (
            not self._custom_popen
            and sys.platform != "win32"
            and isinstance(pid, int)
            and not isinstance(pid, bool)
        ):
            try:
                if os.getpgid(pid) == pid:
                    os.killpg(pid, signal.SIGTERM)
                    signalled_group = True
            except OSError:
                signalled_group = False
        if not signalled_group:
            proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            if signalled_group and sys.platform != "win32" and isinstance(pid, int):
                try:
                    os.killpg(pid, signal.SIGKILL)
                except OSError:
                    proc.kill()
            else:
                proc.kill()
            proc.wait()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        proc = self._proc
        try:
            if proc is not None:
                if proc.poll() is None:
                    self._terminate_running_proc(proc)
                else:
                    wait = getattr(proc, "wait", None)
                    if callable(wait):
                        try:
                            wait(timeout=5.0)
                        except (TypeError, subprocess.TimeoutExpired, OSError):
                            pass
        finally:
            if self._log_handle is not None:
                self._log_handle.close()
                self._log_handle = None


def classify_linux_error(exc: BaseException, peak_mib: int | None = None) -> LinuxShapeFailure:
    """Classify an HTTP or runtime error. `load_refused` is for a recognised load or VRAM refusal only."""

    if isinstance(exc, LinuxShapeFailure):
        return exc
    msg = str(exc).strip() or exc.__class__.__name__
    low = msg.lower()
    if "repeat limit" in low or "prediction aborted" in low:
        return LinuxShapeFailure("generation_aborted", msg, peak_mib=peak_mib)
    if (
        isinstance(exc, TimeoutError)
        or "timed out" in low
        or "timeout" in low
        or "deadline exceeded" in low
        or re.search(r"http \d{3}.*after \d+(?:\.\d+)?(?:ms|s|m|h)", low)  # Go's "HTTP 500 after 2m0s"
    ):
        return LinuxShapeFailure("timeout", msg, peak_mib=peak_mib)
    if "longer than the context length" in low or (
        "context" in low and ("exceed" in low or "limit" in low or "too long" in low)
    ):
        return LinuxShapeFailure("ctx_exceeded", msg, peak_mib=peak_mib)
    if "out of memory" in low or "cuda error" in low or re.search(r"\boom\b", low) or "alloc" in low:
        return LinuxShapeFailure("oom", msg, peak_mib=peak_mib)
    if any(phrase in low for phrase in _LOAD_REFUSAL_PHRASES):
        return LinuxShapeFailure("load_refused", msg, peak_mib=peak_mib)
    return LinuxShapeFailure("unmeasured", msg, peak_mib=peak_mib)


def _mark_rig_check(row: dict[str, Any], remote_device: RemoteDeviceIdentity) -> None:
    """A row built with a rig identity is a check of the harness on the rig's own card, never a Colab measurement."""

    if remote_device.not_for_import:
        row["not_for_import"] = True


def _phase(message: str) -> None:
    """One line per phase on stderr (the run's log), so a hang names its own call."""

    stamp = time.strftime("%H:%M:%S", time.gmtime())
    print(f"[interlock {stamp}Z] {message}", file=sys.stderr, flush=True)


def _with_deadline(call: Callable[[], Any], seconds: float, on_expiry: Callable[[], BaseException]) -> Any:
    """Run ``call`` on a daemon thread. If it has not returned in ``seconds``, raise what ``on_expiry`` builds."""

    outcome: dict[str, Any] = {}

    def run() -> None:
        try:
            outcome["value"] = call()
        except BaseException as exc:  # noqa: BLE001  # carried to the caller's thread
            outcome["error"] = exc

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(seconds)
    if worker.is_alive():
        raise on_expiry()
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]


def _nvidia_smi_query(timeout_s: float) -> str:
    """``nvidia-smi``'s memory reading as CSV text. A subprocess, so a hang is killed at the timeout."""

    done = subprocess.run(  # noqa: S603
        list(NVIDIA_SMI_ARGV), check=True, capture_output=True, text=True, timeout=timeout_s
    )
    return done.stdout


class GuardedSampler:
    """One run's VRAM sampler: NVML with a deadline, then ``nvidia-smi`` in a subprocess after the first timeout."""

    def __init__(self, primary: Callable[[], tuple[int, int]]) -> None:
        self.primary = primary
        self.primary_kind = str(getattr(primary, "sampler_kind", "nvml"))
        self.mode = self.primary_kind
        self.switch_reason: str | None = None

    def __call__(self) -> tuple[int, int]:
        if self.mode == "nvidia-smi-fallback":
            return self._fallback()
        seconds = float(_lc_attr("SAMPLER_TIMEOUT_S", SAMPLER_TIMEOUT_S))

        def expired() -> BaseException:
            self.mode = "nvidia-smi-fallback"
            self.switch_reason = f"the {self.primary_kind} sampler did not answer within {seconds:g} s"
            _phase(f"VRAM sampler: {self.switch_reason}; switching to nvidia-smi for the rest of the run")
            return LinuxShapeFailure(
                "unmeasured", f"VRAM sampler did not answer within {seconds:g} s (switching to nvidia-smi)"
            )

        return _with_deadline(self.primary, seconds, expired)

    def _fallback(self) -> tuple[int, int]:
        seconds = NVIDIA_SMI_TIMEOUT_S
        query = _lc_attr("_nvidia_smi_query", _nvidia_smi_query)
        try:
            text = query(seconds)
        except subprocess.TimeoutExpired:
            raise LinuxShapeFailure("unmeasured", f"nvidia-smi did not answer within {seconds:g} s") from None
        except (OSError, subprocess.CalledProcessError) as exc:
            raise LinuxShapeFailure("unmeasured", f"nvidia-smi failed: {exc}") from exc
        lines = [line for line in text.strip().splitlines() if line.strip()]
        answer = text.strip()[:80]
        if len(lines) != 1:  # one GPU, one line: several lines would be a reading of some other card
            raise LinuxShapeFailure("unmeasured", f"nvidia-smi answered {answer!r}, not one line 'used, total'")
        parts = [part.strip() for part in lines[0].split(",")]
        if len(parts) != 2:
            raise LinuxShapeFailure("unmeasured", f"nvidia-smi answered {answer!r}, not 'used, total'")
        try:
            used_f, total_f = float(parts[0]), float(parts[1])
        except ValueError:
            raise LinuxShapeFailure("unmeasured", f"nvidia-smi answered {answer!r}, not 'used, total'") from None
        if not (used_f >= 0 and total_f > 0 and used_f <= total_f and math.isfinite(total_f)):
            raise LinuxShapeFailure(
                "unmeasured",
                f"nvidia-smi answered {answer!r}: need 0 <= used <= total and total > 0 (and finite)",
            )
        return int(used_f), int(total_f)


def _sampler_evidence(sample_vram_mib: Any) -> dict[str, Any]:
    """Which sampler a cell used and why the run switched, for the row."""

    if isinstance(sample_vram_mib, GuardedSampler):
        return {"vram_sampler": sample_vram_mib.mode, "vram_sampler_reason": sample_vram_mib.switch_reason}
    return {}


def _sample_with_deadline(sample_vram_mib: Callable[[], tuple[int, int]]) -> tuple[int, int]:
    """A VRAM reading that cannot hang the run: no answer in ``SAMPLER_TIMEOUT_S`` makes the cell unmeasured."""

    if isinstance(sample_vram_mib, GuardedSampler):
        return sample_vram_mib()  # it applies the deadline, and the switch to nvidia-smi, itself
    seconds = float(_lc_attr("SAMPLER_TIMEOUT_S", SAMPLER_TIMEOUT_S))
    return _with_deadline(
        sample_vram_mib,
        seconds,
        lambda: LinuxShapeFailure("unmeasured", f"VRAM sampler did not answer within {seconds:g} s"),
    )


def _sample_during_cell(sample_vram_mib: Callable[[], tuple[int, int]]) -> tuple[int, int]:
    """A VRAM reading taken inside a cell. A sampler failure is a failed measurement, never a load refusal."""

    try:
        return _sample_with_deadline(sample_vram_mib)
    except LinuxShapeFailure:
        raise  # the sampler did not answer in time: the cell is unmeasured, not a sampler error
    except Exception as exc:
        raise LinuxShapeFailure("sampler_error", f"VRAM sampler failed: {exc}") from exc


def _bare_tag(name: object) -> str:
    """A model name as ``/api/ps`` and ``/api/generate`` may each spell it: ``foo`` and ``foo:latest`` match."""

    text = name if isinstance(name, str) else ""
    return text[: -len(":latest")] if text.endswith(":latest") else text


def _query_ps_entry(server: LinuxOllamaServer, model: str) -> tuple[int, int]:
    """Read ``(size, size_vram)`` for ``model`` from ``/api/ps``."""

    ps_doc = server.get("/api/ps")
    models = ps_doc.get("models") if isinstance(ps_doc, Mapping) else None
    if isinstance(models, list):
        wanted = _bare_tag(model)
        for entry in models:
            if isinstance(entry, Mapping) and (
                _bare_tag(entry.get("name")) == wanted or _bare_tag(entry.get("model")) == wanted or len(models) == 1
            ):
                size = int(entry.get("size") or 0)
                size_vram = int(entry.get("size_vram") or 0)
                if size > 0:
                    return size, size_vram
    raise LinuxShapeFailure("load_refused", f"model {model} not resident in /api/ps")


def _post(server: Any, path: str, payload: dict[str, Any], timeout: float) -> Any:
    """``server.post`` with a request timeout, for servers that take one (a fake or an older server may not)."""

    if "timeout" in inspect.signature(server.post).parameters:
        return server.post(path, payload, timeout=timeout)
    return server.post(path, payload)


def request_timeout_s(concurrency: int, verify_s: float) -> int:
    """The budget for one timed call: three times what ``concurrency`` verify-sized requests need, plus decode."""

    ceiling = int(_lc_attr("REQUEST_TIMEOUT_CEILING_S", REQUEST_TIMEOUT_CEILING_S))
    scaled = math.ceil(REQUEST_TIMEOUT_FACTOR * max(1, concurrency) * verify_s) + REQUEST_TIMEOUT_DECODE_ALLOWANCE_S
    return int(min(max(scaled, REQUEST_TIMEOUT_FLOOR_S), ceiling))


def _load_report(server: Any) -> dict[str, Any]:
    """The latest load's layers, host buffers and system memory from the server log; an old server has none."""

    reader = getattr(server, "load_report", None)
    report = reader() if callable(reader) else {}
    return report if isinstance(report, dict) else {}


def _ollama_model_tag(model_tag: str, quant: str, explicit_tag: Any = None) -> str:
    if isinstance(explicit_tag, str) and explicit_tag.strip():
        return explicit_tag.strip()
    base = model_tag
    if base.startswith("sha256:") and len(base) >= len("sha256:") + 12:
        base = f"c2-sha256-{base.removeprefix('sha256:')[:12]}"
    elif "/" in base:
        base = re.sub(r"[^a-zA-Z0-9._-]+", "-", base).strip("-").lower()
    if quant and quant != UNRECORDED:
        return f"{base}-{quant.lower()}"
    return base


def _relative_spec_posix(spec_path: Path, spec_rel: str | None) -> str:
    if spec_rel:
        return spec_rel
    parts = spec_path.parts
    if "experiments" in parts:
        idx = parts.index("experiments")
        return Path(*parts[idx:]).as_posix()
    return spec_path.name if spec_path.is_absolute() else spec_path.as_posix()


@contextmanager
def _unloaded_after(server: Any, tag: str) -> Iterator[None]:
    """Unload ``tag`` when its cells end, however they end, so the next quant's baseline is an empty card."""

    try:
        yield
    finally:
        try:
            server.unload(tag)
        except (OSError, RuntimeError, ValueError):
            pass


class _ProgressRows(list):
    """A list that reports itself to ``notify`` each time a row is added, so a lost run keeps its finished cells."""

    def __init__(self, notify: Callable[[list[dict[str, Any]]], None] | None) -> None:
        super().__init__()
        self._notify = notify

    def append(self, item: Any) -> None:
        super().append(item)
        if self._notify is not None:
            self._notify(self)

    def extend(self, items: Any) -> None:
        super().extend(items)
        if self._notify is not None:
            self._notify(self)


def _unload_step_models(step_state: Mapping[str, Any]) -> None:
    """Unload any model touched during a ``fill-card`` or ``generate-ladder`` step."""

    seen: set[tuple[int, str]] = set()
    for mgr, tag in step_state.get("loaded_pairs") or []:
        bare = _bare_tag(tag)
        key = (id(mgr), bare)
        if key in seen:
            continue
        seen.add(key)
        try:
            mgr.unload(tag)
        except (OSError, RuntimeError, ValueError, StaleCell):
            pass


def measure_linux_ollama_window(
    server: LinuxOllamaServer,
    sample_vram_mib: Callable[[], tuple[int, int]],
    *,
    model: str,
    num_ctx: int,
    quant: str = UNRECORDED,
    model_manager: OllamaModelManager | None = None,
    size_bytes: int | None = None,
    probe_timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Measure one ``num_ctx`` window against a running ``LinuxOllamaServer`` and VRAM sampler."""

    step_state = _ACTIVE_LADDER_STEP.get()
    manager = model_manager
    if manager is None and step_state is not None and step_state.get("manager") is not None:
        manager = step_state["manager"]
    if manager is None:
        manager = OllamaModelManager(server)
        if step_state is not None:
            step_state["manager"] = manager
    if step_state is not None:
        step_state.setdefault("loaded_pairs", []).append((manager, model))

    used_before, _ = _sample_with_deadline(sample_vram_mib)
    peak_mib = used_before
    load_rec: LoadRecord | None = None
    try:
        load_rec = manager.ensure_loaded(model, quant, num_ctx, size_bytes=size_bytes)
        if load_rec.size is not None and load_rec.size_vram is not None and load_rec.size_vram < load_rec.size:
            used_after, _ = _sample_during_cell(sample_vram_mib)
            peak_mib = max(peak_mib, used_after)
            size = int(load_rec.size)
            size_vram = int(load_rec.size_vram)
            offload_fraction = (
                load_rec.offload_fraction
                if load_rec.offload_fraction is not None
                else (round(size_vram / size, 6) if size > 0 else 0.0)
            )
            return {
                "size": size,
                "size_vram": size_vram,
                "offload_fraction": offload_fraction,
                "cold_load_s": load_rec.cold_load_s,
                "warm": load_rec.warm,
                "reloaded": load_rec.reloaded,
                "load_signal": load_rec.signal,
                "expires_at": load_rec.expires_at,
                "peak_mib": peak_mib,
                "prompt_tok_s": 0.0,
                "decode_tok_s": 0.0,
                "ttft_ms": 0.0,
            }
        resp = _post(
            server,
            "/api/generate",
            {
                "model": model,
                "prompt": "interlock window probe " * max(1, min(64, num_ctx // 64)),
                "stream": False,
                "options": {"num_ctx": num_ctx, "num_predict": 16, "temperature": 0.0},
            },
            probe_timeout_s,
        )
        if isinstance(resp, Mapping) and resp.get("error"):
            raise RuntimeError(str(resp["error"]))
        used_after, _ = _sample_during_cell(sample_vram_mib)
        peak_mib = max(peak_mib, used_after)
        size, size_vram = _query_ps_entry(server, model)
    except BaseException as exc:
        failure = classify_linux_error(exc, peak_mib=peak_mib)
        if load_rec is not None:
            failure.evidence = {**(failure.evidence or {}), "load_record": load_rec.to_dict()}
        raise failure from exc

    prompt_eval_count = max(1, int(resp.get("prompt_eval_count") or 16))
    prompt_eval_ns = max(1, int(resp.get("prompt_eval_duration") or 10_000_000))
    eval_count = max(1, int(resp.get("eval_count") or 16))
    eval_ns = max(1, int(resp.get("eval_duration") or 50_000_000))
    ttft_ms = round(prompt_eval_ns / 1_000_000.0, 3)
    prompt_tok_s = round(prompt_eval_count / (prompt_eval_ns / 1_000_000_000.0), 3)
    decode_tok_s = round(eval_count / (eval_ns / 1_000_000_000.0), 3)
    offload_fraction = round(size_vram / size, 6) if size > 0 else 0.0
    return {
        "size": size,
        "size_vram": size_vram,
        "offload_fraction": offload_fraction,
        "cold_load_s": load_rec.cold_load_s if load_rec is not None else 0.0,
        "warm": load_rec.warm if load_rec is not None else False,
        "reloaded": load_rec.reloaded if load_rec is not None else False,
        "load_signal": load_rec.signal if load_rec is not None else OLLAMA_READY_SIGNAL,
        "expires_at": load_rec.expires_at if load_rec is not None else None,
        "peak_mib": peak_mib,
        "prompt_tok_s": prompt_tok_s,
        "decode_tok_s": decode_tok_s,
        "ttft_ms": ttft_ms,
    }


def _build_fixed_token_item(
    token_length: int,
    item_index: int = 0,
    seed: str = THROUGHPUT_SEED,
    *,
    model: str | None = None,
) -> str:
    if isinstance(token_length, bool) or not isinstance(token_length, int) or token_length < 1:
        raise LinuxCudaError(f"token_length must be a positive integer, got {token_length!r}")
    if model is not None:
        get_spec = _lc_attr("get_throughput_input_spec", None)
        input_spec = get_spec(model, token_length) if callable(get_spec) else None
        if input_spec is not None:
            return str(input_spec["text"])
    words = [w for w in seed.split() if w] or ["token"]
    chosen = [words[(item_index + i) % len(words)] for i in range(token_length)]
    return " ".join(chosen)


def _batch_endpoint_and_payload(
    model: str,
    task: str,
    batch: int,
    *,
    token_length: int = 510,
) -> tuple[str, dict[str, Any]]:
    if task == "embed":
        items = [_build_fixed_token_item(token_length, idx, model=model) for idx in range(batch)]
        return "/api/embed", {"model": model, "input": items}
    if task in ("rerank", "nli"):
        raise LinuxCudaError(
            f"out of scope: stock Ollama does not serve {task!r} (/api/{task}); "
            "declare the entry as a pre-registered load_refused row"
        )
    raise LinuxCudaError(f"unsupported batch task: {task!r}")


def measure_linux_ollama_batch(
    server: LinuxOllamaServer,
    sample_vram_mib: Callable[[], tuple[int, int]],
    *,
    model: str,
    task: str,
    batch: int,
    token_length: int = 510,
    repeats: int = 3,
) -> dict[str, Any]:
    """Measure one ``(task, token_length, batch)`` cell on a running ``LinuxOllamaServer``."""

    endpoint, payload = _batch_endpoint_and_payload(model, task, batch, token_length=token_length)
    used_before, _ = _sample_with_deadline(sample_vram_mib)
    peak_mib = used_before
    passes = ("warmup", *("repeat" for _ in range(max(1, repeats))))
    slots: list[dict[str, Any]] = []
    try:
        for phase in passes:
            resp = server.post(endpoint, payload)
            if isinstance(resp, Mapping) and resp.get("error"):
                raise RuntimeError(str(resp["error"]))
            used_after, _ = _sample_during_cell(sample_vram_mib)
            peak_mib = max(peak_mib, used_after)
            total_ns = max(1, int(resp.get("total_duration") or 10_000_000))
            pass_lat_ms = round(total_ns / 1_000_000.0, 3)
            pass_tput = round(batch / (total_ns / 1_000_000_000.0), 3)
            slots.append({"phase": phase, "throughput": pass_tput, "latency_ms": pass_lat_ms})
        size, size_vram = _query_ps_entry(server, model)
    except BaseException as exc:
        raise classify_linux_error(exc, peak_mib=peak_mib) from exc

    repeat_slots = [s for s in slots if s["phase"] == "repeat"]
    latencies = sorted(float(s["latency_ms"]) for s in repeat_slots)
    tputs = sorted(float(s["throughput"]) for s in repeat_slots)
    mid = len(repeat_slots) // 2
    return {
        "throughput": tputs[mid],
        "warm_p50_ms": latencies[mid],
        "warm_p95_ms": latencies[-1],
        "peak_mib": peak_mib,
        "size": size,
        "size_vram": size_vram,
        "slots": slots,
    }
