"""Live fill-card run. The search in :mod:`interlock.harness.e5` decides.

One model at a time. The grant, the heartbeat and an empty card are checked
before that model's ``/api/show``. A failed show is a failed step. The load
uses ``num_predict`` 1. Confirmation counts a prefix of about 90 percent of
the candidate with the served model's ``prompt_eval_count``, then generates
it with shift and truncate false.

The sampler aborts at ``abort_mib``. It closes the in-flight request, then
unloads with ``keep_alive`` 0, then reads the card again until it falls
below ``abort_mib`` or about 10 seconds pass. A window whose card does not
fall is recorded with that note. Closing the request lets the unload take
effect and stops the decode. It does not take back memory the load has
already allocated.

Before each measured load or confirm, the pinned adapter's dedicated reading
must sit within ``settle_tolerance_mib`` of the expected pre-call level.
Between models, and when nothing is resident, that level is the idle baseline
taken before the model loads. A ``num_ctx`` change unloads first
(``keep_alive`` 0) and settles to that idle reading, and only then does the
call load at the new context. A confirm counts, then waits again for that
same idle reading immediately before the measured request, whoever unloads
the runner (``keep_alive`` 0 included). That reading is the pre-call reading
and it carries ``count_ran``. The reading taken before the count is the
pre-count reading. ``unloaded`` still means the harness unloaded. The
resident floor applies only where no count comes before the call. A card
that does not settle within ``settle_timeout_s`` makes the model inconclusive.
That window is not a margin ceiling, and the measurement is not kept.
``num_predict`` of 1 is not a decode rate: the row stores null and a reason.

Before a load, two resident loads predict the next card reading from their
measured peak-per-token slope. ``predicted_over`` applies when that prediction
reaches ``abort_mib``. With one resident load, the next context is bounded by
that window's share of the card above the idle baseline and the weight size
from ``/api/tags``. A share of 0 or less is not a bound, and a window that is
not fully resident (``size_vram`` equal to ``size``) is not a bound either.
A window predicted to reach ``abort_mib`` is ``predicted_over`` and is not loaded.
The first window still loads. If the weight size or the baseline cannot be
read, or the share is not positive, or that window is not fully resident,
the second window is not loaded and the row stops. An aborted window is
not a measurement. The next load waits until that abort's unload and card
re-read have finished. The unload call itself stops after about 60 seconds.
If it expires, the run stops with a note that the model may still be
resident. A token count stops after about twice a cold load of the largest
roster model, and that timeout refuses the model. The spec ceiling is not a probe.
Nothing here rests between models. A missing shared-memory reading or a
missing prompt rate is a spill, which the pure search already treats as a
step back. A confirmation prefix is counted again from a cold load, and a
disagreement refuses the model.

Tests pass fakes. The real nvidia-smi and counter readers run only when a
caller builds :func:`real_fill_seams` and then calls them.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from interlock.adapters.base import AdapterError, StepRequest
from interlock.adapters.ollama import (
    COUNT_TIMEOUT_NOTE,
    UNLOAD_TIMEOUT_NOTE,
    context_length,
    quantization_level,
    url_for,
)
from interlock.cli import announce_run
from interlock.families import stamp_family
from interlock.guards import GuardError, WatchdogOptOut, require_card_empty, require_grant, require_heartbeat
from interlock.harness.count_budget import roster_timeout
from interlock.harness.e5 import (
    Observation,
    SearchError,
    baseline_is_spilling,
    fit_prompt_words,
    floor_confirm_shared,
    search,
    shared_deltas,
)
from interlock.harness.receipts import write_receipt
from interlock.ollama_supervisor import (
    ServerFingerprint,
    SupervisorStop,
    failure_kind,
    log_byte_size,
    read_log_from,
    read_project_env,
    retry_budget,
    server_config_env,
)
from interlock.receipt import validate_row

UNRECORDED = "unrecorded"
INCONCLUSIVE = "the step is inconclusive"
ABORT_ERROR = "card memory reached abort_mib"
PREDICTED_OVER = "predicted_over"
UNSETTLED = "card did not settle before the call"
UNLOAD_SETTLE_S = 10.0
_SETTLE_STEP_S = 0.2
_PRE_CALL_POLL_S = 0.2
MEMORY_ARGV = ("nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits")
DRIVER_ARGV = ("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader,nounits")
NVIDIA_SMI_ARGV = ("nvidia-smi",)
ADAPTER_SHARED = r"\GPU Adapter Memory(*)\Shared Usage"
ADAPTER_DEDICATED = r"\GPU Adapter Memory(*)\Dedicated Usage"
LOG_ENV = "INTERLOCK_OLLAMA_LOG"
EXE_ENV = "INTERLOCK_OLLAMA_EXE"
_MIB = 1024 * 1024
_ENV_IN_LOG = re.compile(r"\b(OLLAMA_[A-Z0-9_]+)[=:]([^\s,\]]+)")
_BACKEND_LINE = re.compile(r"load_backend: loaded \S+ backend from (\S+)")
_CUDA_HEADER = re.compile(r"CUDA(?: UMD)? Version:\s*([0-9.]+)")
_FLASH_ARG = re.compile(r"--flash-attn(?:\s+|=)(\S+)")
_FLASH_STATE = re.compile(r"Flash Attention (enabled|disabled)")
_KV_TYPES = re.compile(r"llama_kv_cache:.*\bK \(([A-Za-z0-9_]+)\).*\bV \(([A-Za-z0-9_]+)\)")
_CUDA_HOST = re.compile(
    r"CUDA_Host\s+(model|compute|output)\s+buffer size\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*MiB"
)
_REDIRECT = re.compile(r">>\s*(?:\"([^\"]+)\"|'([^']+)'|(\S+))")
_HOST_11434 = "127.0.0.1:11434"
_LISTENER_PARENT_SCRIPT = """
$ErrorActionPreference = 'Stop'
$conn = @(Get-NetTCPConnection -LocalPort 11434 -ErrorAction SilentlyContinue | Where-Object { $_.RemotePort -eq 0 })[0]
if (-not $conn) { return }
$listener = Get-CimInstance Win32_Process -Filter "ProcessId=$($conn.OwningProcess)"
if (-not $listener) { return }
$parent = Get-CimInstance Win32_Process -Filter "ProcessId=$($listener.ParentProcessId)"
if (-not $parent) { return }
$parent.CommandLine
""".strip()


class _WindowOver(Exception):
    """The sampler reached abort_mib while this window was in flight."""


class _CountRefused(Exception):
    """The cold re-count of a confirmation prefix disagreed with the search."""


class _NoBound(Exception):
    """The next window has no share that can be trusted, so it is not loaded."""


class _UnloadTimeout(Exception):
    """The unload did not return. The model may still be resident."""


class _Repairable(Exception):
    """A transport, timeout, or 5xx. The supervisor hears about it between steps."""

    def __init__(self, kind: str, error: str) -> None:
        super().__init__(error)
        self.kind = kind
        self.error = error


class _Unsettled(Exception):
    """The card did not settle. The model is inconclusive, not a margin ceiling.

    This is not a supervisor restart. ``_Repairable`` would schedule one.
    """

    def __init__(self, error: str) -> None:
        super().__init__(error)
        self.error = error


class _LoadLinesMissing(Exception):
    """This model's first load did not write the lines the row gates on."""


class FillPreflightError(Exception):
    """A live sample failed before any load. ``record`` is what can still be written."""

    def __init__(self, message: str, record: dict | None = None) -> None:
        super().__init__(message)
        self.record = record


@dataclass
class FillSeams:
    """Readings the executor does not know how to take.

    A library run passes these. The command builds :func:`real_fill_seams`
    only when the caller did not pass adapters. A fake adapter therefore
    cannot reach nvidia-smi by forgetting the seams.
    """

    card_mib: Callable[[], int | None]
    shared_mib: Callable[[], int | None]
    dedicated_mib: Callable[[], int | None]
    ollama_version: Callable[[], str | None]
    driver: Callable[[], str | None]
    cuda_backend: Callable[[], str | None]
    sleep: Callable[[float], None]
    clock: Callable[[], float]
    threaded: bool = True
    adapter_reading: Callable[[], tuple[str, int, int] | None] | None = None
    server_log: Callable[[], str | None] | None = None
    server_log_path: Path | None = None
    ggml_dll: Callable[[], Path | str | None] | None = None
    runner_pid: Callable[[], int | None] | None = None
    bind_pin: Callable[[str], None] | None = None
    preflight: Callable[[dict, Path], dict] | None = None
    preflight_done: bool = False
    preflight_record: dict | None = None

    def __post_init__(self) -> None:
        self.sample: Callable[[], int | None] = lambda: None
        self.over: bool = False


def quiet_fill_seams() -> FillSeams:
    """Readings that stay absent. A missing shared reading is a spill, not a pass."""

    return FillSeams(
        card_mib=lambda: None,
        shared_mib=lambda: None,
        dedicated_mib=lambda: None,
        ollama_version=lambda: None,
        driver=lambda: None,
        cuda_backend=lambda: None,
        sleep=lambda _seconds: None,
        clock=time.monotonic,
        threaded=False,
    )


def live_run(args, **kwargs):
    """The live default. A bare ``subprocess.run`` returns no stdout.

    No extra flags takes :func:`interlock.harness.e4b.capture_run`, which is
    how E4b's pin and git reads capture. A lookup that passes only the argv
    still gets the child's text. Flags a caller already set, such as a
    timeout, are kept, and capture stays on.
    """

    from interlock.harness.e4b import capture_run

    if not kwargs:
        return capture_run(args)
    kwargs.setdefault("capture_output", True)
    kwargs.setdefault("text", True)
    kwargs.setdefault("check", False)
    return subprocess.run(args, **kwargs)


def real_fill_seams(adapter, *, run=None, read_counter=None) -> FillSeams:
    """The command's seams. ``run`` and ``read_counter`` are test fakes.

    The live ``run`` is :func:`live_run`. Shared and dedicated usage come
    from the pinned adapter instance. The runner pid is ``llama-server.exe``
    when one can be named. It is not a gate. The server log is the 11434
    listener's parent redirect, unless ``INTERLOCK_OLLAMA_LOG`` names one.
    The tray app log is not a source.
    """

    run = run or live_run
    read_counter = read_counter or (lambda counter: _powershell_counter(counter, run))
    pinned: dict[str, str | None] = {"instance": None}

    def _counter_mib(counter: str) -> int | None:
        instance = pinned["instance"]
        if not isinstance(instance, str):
            return None
        samples = parse_counter_text(read_counter(counter) or "")
        return _instance_mib(samples, instance)

    def read_adapter():
        instance = pinned["instance"]
        if not isinstance(instance, str):
            return None
        shared = _counter_mib(ADAPTER_SHARED)
        dedicated = _counter_mib(ADAPTER_DEDICATED)
        if shared is None or dedicated is None:
            return None
        return instance, shared, dedicated

    def shared_mib() -> int | None:
        return _counter_mib(ADAPTER_SHARED)

    def dedicated_mib() -> int | None:
        return _counter_mib(ADAPTER_DEDICATED)

    def driver() -> str | None:
        return first_line(_capture(run, DRIVER_ARGV))

    def cuda() -> str | None:
        return driver_cuda(_capture(run, NVIDIA_SMI_ARGV))

    seams = FillSeams(
        card_mib=lambda: parse_mib(_capture(run, MEMORY_ARGV)),
        shared_mib=shared_mib,
        dedicated_mib=dedicated_mib,
        ollama_version=lambda: _ollama_version(adapter),
        driver=driver,
        cuda_backend=cuda,
        sleep=time.sleep,
        clock=time.monotonic,
        threaded=True,
    )
    seams.adapter_reading = read_adapter
    seams.server_log = lambda: _read_configured_log()
    seams.ggml_dll = lambda: _configured_dll()
    seams.runner_pid = lambda: _runner_pid(run)

    def bind_pin(instance: str) -> None:
        pinned["instance"] = instance

    def preflight(spec: dict, repo: Path) -> dict:
        from interlock.harness.e4b import E4bError, capture_run, read_git
        from interlock.harness.e5 import ADAPTER_MATCH_TOLERANCE_MIB

        tolerance = spec.get("adapter_match_tolerance_mib")
        if tolerance != ADAPTER_MATCH_TOLERANCE_MIB:
            raise FillPreflightError(
                "adapter_match_tolerance_mib is 512, a matching allowance, not the spill threshold")
        paths = resolve_fill_paths(run)
        if not paths["log_path"]:
            raise FillPreflightError("server log did not resolve")
        nvidia = parse_mib(_capture(run, MEMORY_ARGV))
        dedicated = parse_counter_text(read_counter(ADAPTER_DEDICATED) or "")
        shared = parse_counter_text(read_counter(ADAPTER_SHARED) or "")
        log_text = _read_text(paths["log_path"])
        ggml_sha, ggml_reason = ggml_cuda_sha256(paths["dll"])
        cuda = driver_cuda(_capture(run, NVIDIA_SMI_ARGV))
        try:
            git = read_git(repo, capture_run)
        except E4bError as exc:
            raise FillPreflightError(str(exc)) from exc
        record = judge_preflight(
            nvidia_mib=nvidia,
            dedicated=dedicated,
            shared=shared,
            tolerance_mib=tolerance,
            log_text=log_text,
            ggml_sha=ggml_sha,
            ggml_reason=ggml_reason,
            git=git,
            driver_cuda_value=cuda,
            log_source=paths["log_source"],
            exe_source=paths["exe_source"],
        )
        pinned["instance"] = record["instance"]
        # The measurement row and the load-line gate read the log preflight
        # already accepted. The env-only helper would miss a listener redirect.
        log_path = paths["log_path"]
        dll_path = paths["dll"]
        seams.server_log_path = log_path
        seams.server_log = lambda path=log_path: _read_text(path)
        seams.ggml_dll = lambda path=dll_path: path
        return record

    seams.bind_pin = bind_pin
    seams.preflight = preflight
    return seams


class CardSampler:
    """Peak card MiB while a window is in flight.

    ``threaded`` false means the transport calls :meth:`sample` itself, so a
    test can abort on one deterministic reading. The production sampler waits
    ``sample_ms`` between readings. Reaching ``abort_mib`` runs ``on_abort``,
    which closes the request before the unload. ``on_abort`` sets an event
    when it finishes, and the probe waits for that event with no timeout
    before it returns. The reading is not compared with the spec ceiling.
    """

    def __init__(self, seams: FillSeams, abort_mib: int, sample_ms: int, on_abort) -> None:
        self.seams = seams
        self.abort_mib = abort_mib
        self.sample_ms = sample_ms
        self.on_abort = on_abort
        self.peak: int | None = None
        self.over = False
        self._stop = threading.Event()
        self._abort_done = threading.Event()
        self._abort_done.set()
        self._lock = threading.Lock()
        self._firing = False
        seams.sample = self.sample

    def reset(self) -> None:
        with self._lock:
            self.peak = None
            self.over = False
            self.seams.over = False

    def sample(self) -> int | None:
        try:
            value = self.seams.card_mib()
        except Exception:
            return self.peak
        if isinstance(value, bool) or not isinstance(value, int):
            return self.peak
        fire = False
        with self._lock:
            self.peak = value if self.peak is None else max(self.peak, value)
            if value >= self.abort_mib and not self.over and not self._firing:
                self.over = True
                self.seams.over = True
                self._firing = True
                fire = True
        if fire:
            self._abort_done.clear()
            try:
                self.on_abort()
            except Exception:  # noqa: S110  # pragma: no cover  # the abort flag still has to clear
                pass
            finally:
                self._firing = False
                self._abort_done.set()
        return value

    def wait_for_abort(self) -> None:
        """Block until an in-flight abort has finished unloading and re-reading.

        There is no timeout on this wait. The unload call stops after about
        60 seconds, and the settle bound is about 10 seconds on top of that.
        A shorter wait would return while the card is still settling.
        """

        self._abort_done.wait()

    def cover(self, call):
        if not self.seams.threaded:
            return call()
        self._stop.clear()
        thread = threading.Thread(target=self._loop, name="fill-card-vram", daemon=True)
        thread.start()
        try:
            return call()
        finally:
            self._stop.set()
            self._abort_done.wait()
            thread.join()

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.sample()
            if self.over or self._stop.is_set():
                return
            self.seams.sleep(self.sample_ms / 1000)


def parse_mib(text: str | None) -> int | None:
    """One nvidia-smi memory line, in MiB. Two lines is not a total."""

    if not isinstance(text, str):
        return None
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) != 1:
        return None
    token = lines[0].replace("MiB", "").replace(",", "").split()[0]
    try:
        value = float(token)
    except ValueError:
        return None
    if value < 0:
        return None
    return int(value)


def first_line(text: str | None) -> str | None:
    if not isinstance(text, str):
        return None
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) != 1:
        return None
    return lines[0]


def parse_counter_text(text: str) -> list[tuple[str, float]]:
    rows = []
    for line in text.splitlines():
        if "=" in line:
            name, raw = line.split("=", 1)
        elif ":" in line:
            name, raw = line.rsplit(":", 1)
        else:
            continue
        try:
            rows.append((name.strip(), float(raw.strip().replace(",", ""))))
        except ValueError:
            continue
    return rows


def _cooked_mib(cooked: object) -> int | None:
    if isinstance(cooked, bool) or not isinstance(cooked, (int, float)) or cooked < 0:
        return None
    return int(cooked / _MIB)


def _adapters_within(dedicated: list[tuple[str, float]], nvidia_mib: int, tolerance_mib: int) -> list[str] | None:
    """Instance names within ``tolerance_mib`` of ``nvidia_mib``. None when the inputs are unusable.

    Tolerance 0 is exact equality. The iGPU is an adapter too. Order is not a match.
    """

    if isinstance(nvidia_mib, bool) or not isinstance(nvidia_mib, int):
        return None
    if isinstance(tolerance_mib, bool) or not isinstance(tolerance_mib, int) or tolerance_mib < 0:
        return None
    matches = []
    for name, cooked in dedicated:
        if not isinstance(name, str):
            continue
        mib = _cooked_mib(cooked)
        if mib is None:
            continue
        if abs(mib - nvidia_mib) <= tolerance_mib:
            matches.append(name)
    return matches


def match_adapter_instance(
    dedicated: list[tuple[str, float]],
    nvidia_mib: int,
    tolerance_mib: int = 0,
) -> str | None:
    """The one adapter within ``tolerance_mib`` of ``nvidia_mib``.

    The default is exact equality, which is what the older per-window match used.
    The live pin passes the spec tolerance. Zero matches or more than one is missing.
    """

    matches = _adapters_within(dedicated, nvidia_mib, tolerance_mib)
    if matches is None or len(matches) != 1:
        return None
    return matches[0]


def pin_failure(dedicated: list[tuple[str, float]], nvidia_mib: int, tolerance_mib: int) -> str | None:
    """Why the idle-card pin cannot choose one instance. None when it can."""

    matches = _adapters_within(dedicated, nvidia_mib, tolerance_mib)
    if matches is None:
        return "nvidia-smi memory.used returned no number"
    if len(matches) == 0:
        return "zero instances within adapter_match_tolerance_mib"
    if len(matches) > 1:
        return "several instances within adapter_match_tolerance_mib"
    return None


def _instance_mib(samples: list[tuple[str, float]], instance: str) -> int | None:
    found = [_cooked_mib(cooked) for name, cooked in samples if name == instance and _cooked_mib(cooked) is not None]
    if len(found) != 1:
        return None
    return found[0]


def adapter_usage(
    dedicated: list[tuple[str, float]],
    shared: list[tuple[str, float]],
    nvidia_mib: int,
) -> tuple[str, int, int] | None:
    """``(instance, shared MiB, dedicated MiB)`` for the one matching adapter."""

    instance = match_adapter_instance(dedicated, nvidia_mib)
    if instance is None:
        return None
    shared_mib = _instance_mib(shared, instance)
    dedicated_mib = _instance_mib(dedicated, instance)
    if shared_mib is None or dedicated_mib is None:
        return None
    return instance, shared_mib, dedicated_mib


def window_delta(before, after) -> tuple[int | None, int | None, int | None]:
    """Shared after the window, the pre-window shared baseline, and the dedicated delta.

    A missing match, or two matches that name different instances, is a missing
    shared reading. The dedicated delta is recorded and is not a gate, so a
    missing dedicated value does not by itself blank the shared reading.
    """

    if before is None or after is None or before[0] != after[0]:
        return None, None, None
    dedicated_delta = None
    if before[2] is not None and after[2] is not None:
        dedicated_delta = after[2] - before[2]
    return after[1], before[1], dedicated_delta


def driver_cuda(text: str | None) -> str | None:
    """CUDA from the nvidia-smi header, labelled as the driver's.

    Older headers say ``CUDA Version:``. Driver 617.42 says ``CUDA UMD Version:``.
    ``nvidia-smi --query-gpu=cuda_version`` is not a field on this driver.
    """

    if not isinstance(text, str):
        return None
    match = _CUDA_HEADER.search(text)
    if match is None:
        return None
    return f"driver {match.group(1)}"


def runner_pid(lines: list[str]) -> int | None:
    """The one ``llama-server.exe`` child of the listener. Several, or none, is unrecorded.

    Each line is ``pid parent name``. On 0.35.1 the runner is llama-server, not
    an ``ollama.exe`` child. The caller already limited the lines to children
    of the process that listens on 11434. This value never gates.
    """

    found: list[int] = []
    for line in lines:
        if not isinstance(line, str):
            continue
        parts = line.split()
        if len(parts) < 3 or not parts[0].isdigit():
            continue
        if parts[2].lower() != "llama-server.exe":
            continue
        pid = int(parts[0])
        if pid not in found:
            found.append(pid)
    if len(found) != 1:
        return None
    return found[0]


def facts_from_log(text: str | None) -> dict[str, str | None]:
    """Flash attention, KV cache type, default context, and the backend library.

    The four values come from the latest server-config line and the latest
    ``load_backend`` line. A missing log, or a log with neither line, leaves
    them unrecorded and names the reason. ``/api/show`` is not a source.
    """

    blank: dict[str, str | None] = {
        "flash_attention": UNRECORDED,
        "kv_cache_type": UNRECORDED,
        "default_context": UNRECORDED,
        "backend_library": UNRECORDED,
        "reason": "server log is missing",
    }
    if not isinstance(text, str) or not text.strip():
        return blank
    config_lines = []
    libraries = []
    for line in text.splitlines():
        if "OLLAMA_" in line and ("server config" in line.lower() or "env=" in line.lower()):
            config_lines.append(line)
        match = _BACKEND_LINE.search(line)
        if match is not None:
            libraries.append(match.group(1))
    if not config_lines and not libraries:
        return {**blank, "reason": "server log has no config line"}
    env = {key: value for key, value in _ENV_IN_LOG.findall(config_lines[-1])} if config_lines else {}

    def take(key: str) -> str:
        value = env.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        return UNRECORDED

    facts: dict[str, str | None] = {
        "flash_attention": take("OLLAMA_FLASH_ATTENTION"),
        "kv_cache_type": take("OLLAMA_KV_CACHE_TYPE"),
        "default_context": take("OLLAMA_CONTEXT_LENGTH"),
        "backend_library": install_relative(libraries[-1]) if libraries else UNRECORDED,
    }
    missing = [name for name, value in facts.items() if value == UNRECORDED]
    facts["reason"] = None if not missing else "server log did not record " + ", ".join(missing)
    return facts


def _as_set(value) -> str:
    """A config-line value, as written. Empty is ``unset``, not a missing reading."""

    if isinstance(value, str) and value.strip():
        return value.strip()
    return "unset"


def _host_is_11434(value) -> bool:
    """True for ``127.0.0.1:11434`` with or without an ``http`` scheme.

    The recorded server-config line writes ``http://127.0.0.1:11434``. The
    host, not the scheme, is what says this log is the 11434 server.
    """

    if not isinstance(value, str):
        return False
    token = value.strip()
    lowered = token.lower()
    for prefix in ("http://", "https://"):
        if lowered.startswith(prefix):
            token = token[len(prefix):]
            break
    return token.rstrip("/") == _HOST_11434


def config_facts(text: str | None) -> dict:
    """The latest server-config line, recorded as it is.

    An empty ``OLLAMA_KV_CACHE_TYPE`` or ``OLLAMA_FLASH_ATTENTION`` is
    ``unset``. Those values are the env. They are not the load-line gate.
    ``reason`` is set when the log or the line is missing.
    """

    blank = {
        "flash_attention": "unset",
        "kv_cache_type": "unset",
        "host": None,
        "reason": "server log is missing",
    }
    if not isinstance(text, str) or not text.strip():
        return blank
    if 'msg="server config"' not in text:
        return {**blank, "reason": "server log has no server-config line"}
    env = server_config_env(text)
    return {
        "flash_attention": _as_set(env.get("OLLAMA_FLASH_ATTENTION")),
        "kv_cache_type": _as_set(env.get("OLLAMA_KV_CACHE_TYPE")),
        "host": env.get("OLLAMA_HOST"),
        "reason": None,
    }


def load_line_facts(text: str | None) -> dict:
    """Flash attention, the KV type, and the CUDA_Host buffers from one first-load segment.

    The segment is the log written by that load. A ``--flash-attn`` value, the
    enabled or disabled line, the ``llama_kv_cache`` K and V types, and the
    CUDA_Host model, compute, and output buffer sizes all have to be there.
    The first match of each buffer wins. ``reason`` names what is missing.
    """

    segment = text if isinstance(text, str) else ""
    arg = None
    state = None
    kv = None
    buffers: dict[str, float] = {}
    for line in segment.splitlines():
        if arg is None:
            match = _FLASH_ARG.search(line)
            if match is not None:
                arg = match.group(1).strip().strip("\"'")
        if state is None:
            match = _FLASH_STATE.search(line)
            if match is not None:
                state = match.group(1).lower()
        if kv is None:
            match = _KV_TYPES.search(line)
            if match is not None:
                key, value = match.group(1), match.group(2)
                kv = key if key == value else f"K {key}, V {value}"
        host = _CUDA_HOST.search(line)
        if host is not None:
            buffers.setdefault(host.group(1).lower(), round(float(host.group(2)), 2))
    missing = []
    if not arg:
        missing.append("flash-attn")
    if not state:
        missing.append("flash attention")
    if not kv:
        missing.append("kv cache")
    for kind, label in (
        ("model", "CUDA_Host model"),
        ("compute", "CUDA_Host compute"),
        ("output", "CUDA_Host output"),
    ):
        if kind not in buffers:
            missing.append(label)
    present = all(kind in buffers for kind in ("model", "compute", "output"))
    return {
        "flash_attn": arg,
        "flash_attention": state,
        "kv_cache_type": kv,
        "cuda_host_model_mib": buffers.get("model"),
        "cuda_host_compute_mib": buffers.get("compute"),
        "cuda_host_output_mib": buffers.get("output"),
        "cuda_host_sum_mib": round(sum(buffers[kind] for kind in ("model", "compute", "output")),
            2) if present else None,
        "reason": None if not missing else "the first load did not record " + ", ".join(missing),
    }


def install_relative(path: str) -> str:
    r"""The backend library as a path inside the Ollama install (``lib\ollama\...``).

    The load line names the full path, which sits under the user's home on a
    per-user install, and receipts refuse home paths. Live 2026-10-13: E5 measured
    gemma4 for 70 minutes, then the row was refused at write time.
    """

    text = path.replace("/", "\\")
    marker = text.lower().find("\\lib\\ollama\\")
    if marker >= 0:
        return text[marker + 1 :]
    return text.rsplit("\\", 1)[-1]


def log_redirect(command: str | None) -> str | None:
    """The ``>> path`` target on a listener parent command. No target is None."""

    if not isinstance(command, str):
        return None
    match = _REDIRECT.search(command)
    if match is None:
        return None
    path = next((group for group in match.groups() if group), None)
    if not isinstance(path, str) or not path.strip() or path.startswith("&"):
        return None
    return path.strip()


def listener_log(run) -> str | None:
    """The 11434 listener's parent redirect. The port is not opened.

    The call passes only the argv. The live default captures stdout. The
    tray app log is a different server and is not a fallback. A string
    stdout is a successful lookup, matching :func:`listener_exe`.
    """

    try:
        completed = run(["powershell", "-NoProfile", "-Command", _LISTENER_PARENT_SCRIPT])
    except (OSError, subprocess.TimeoutExpired):
        return None
    if getattr(completed, "returncode", 0) not in (0, None) and not isinstance(completed, str):
        return None
    return log_redirect(_command_stdout(completed))


def ggml_cuda_sha256(path: str | None) -> tuple[str, str | None]:
    """Sha256 of ``ggml-cuda.dll``. A missing file is unrecorded, with a reason."""

    if not isinstance(path, str) or not path.strip():
        return UNRECORDED, "ggml-cuda.dll path is not configured"
    file = Path(path)
    try:
        digest = hashlib.sha256()
        with file.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 16), b""):
                digest.update(chunk)
    except OSError:
        return UNRECORDED, "ggml-cuda.dll is missing"
    return digest.hexdigest(), None


def _capture(run, argv) -> str | None:
    try:
        completed = run(argv, capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if getattr(completed, "returncode", 1) != 0:
        return None
    stdout = getattr(completed, "stdout", None)
    return stdout if isinstance(stdout, str) else None


def _powershell_counter(counter: str, run) -> str | None:
    script = (
        f"(Get-Counter '{counter}').CounterSamples | "
        "ForEach-Object { $_.InstanceName + '=' + $_.CookedValue }"
    )
    return _capture(run, ["powershell", "-NoProfile", "-Command", script])


def _read_configured_log() -> str | None:
    path = read_project_env(LOG_ENV)
    if not isinstance(path, str) or not path.strip():
        return None
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _configured_dll() -> str | None:
    """``<exe>\\lib\\ollama\\cuda_v13\\ggml-cuda.dll``. The exe comes from config."""

    exe = read_project_env(EXE_ENV)
    if not isinstance(exe, str) or not exe.strip():
        return None
    return str(Path(exe).parent / "lib" / "ollama" / "cuda_v13" / "ggml-cuda.dll")


def _command_stdout(completed) -> str:
    if isinstance(completed, str):
        return completed
    stdout = getattr(completed, "stdout", "")
    if isinstance(stdout, bytes):
        return stdout.decode("utf-8", errors="replace")
    return stdout or ""


def listener_exe(run) -> str | None:
    """The executable listening on 11434, from E4b's lookup. The port is not opened.

    The call passes only the argv. The live default captures stdout, so the
    program path is read from the child's text.
    """

    from interlock.harness.ollama_serve import LISTENER_SCRIPT

    try:
        completed = run(["powershell", "-NoProfile", "-Command", LISTENER_SCRIPT])
    except (OSError, subprocess.TimeoutExpired):
        return None
    text = _command_stdout(completed)
    if getattr(completed, "returncode", 0) not in (0, None) and not isinstance(completed, str):
        return None
    try:
        report = json.loads(text)
    except json.JSONDecodeError:
        return None
    exe = report.get("exe") if isinstance(report, dict) else None
    if not isinstance(exe, str) or not exe.strip():
        return None
    return exe.strip()


def resolve_fill_paths(run) -> dict:
    """Log and exe paths. ``INTERLOCK_OLLAMA_*`` wins. The receipt stores the source, not the path.

    The log otherwise comes from the 11434 listener's parent command line.
    ``%LOCALAPPDATA%\\Ollama\\server.log`` is the tray app's log and is never
    a fallback. An unresolved log is ``log_path`` None.
    """

    from interlock.harness.ollama_serve import cuda_dll

    log_override = read_project_env(LOG_ENV)
    log_path: str | None
    log_source: str | None
    if isinstance(log_override, str) and log_override.strip():
        log_path, log_source = log_override.strip(), "INTERLOCK_OLLAMA_LOG"
    else:
        log_path = listener_log(run)
        log_source = "listener-parent" if log_path else None
    exe_override = read_project_env(EXE_ENV)
    exe: str | None
    if isinstance(exe_override, str) and exe_override.strip():
        exe, exe_source = exe_override.strip(), "INTERLOCK_OLLAMA_EXE"
    else:
        exe, exe_source = listener_exe(run), "listener"
    dll = None if not exe else str(cuda_dll(Path(exe)))
    return {
        "log_path": log_path,
        "log_source": log_source,
        "exe": exe,
        "exe_source": exe_source,
        "dll": dll,
    }


def _read_text(path: str | None) -> str | None:
    if not isinstance(path, str) or not path.strip():
        return None
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def judge_preflight(
    *,
    nvidia_mib: int | None,
    dedicated: list[tuple[str, float]],
    shared: list[tuple[str, float]],
    tolerance_mib: int,
    log_text: str | None,
    ggml_sha: str,
    ggml_reason: str | None,
    git: dict | None,
    driver_cuda_value: str | None,
    log_source: str,
    exe_source: str,
) -> dict:
    """One sample of each live source. The first failure refuses, before any load."""

    if nvidia_mib is None:
        raise FillPreflightError("nvidia-smi memory.used returned no number")
    failure = pin_failure(dedicated, nvidia_mib, tolerance_mib)
    if failure is not None:
        raise FillPreflightError(f"adapter pin refused: {failure}")
    instance = match_adapter_instance(dedicated, nvidia_mib, tolerance_mib)
    dedicated_mib = _instance_mib(dedicated, instance or "")
    shared_mib = _instance_mib(shared, instance or "")
    if dedicated_mib is None:
        raise FillPreflightError("Dedicated Usage returned no number for the pinned instance")
    if shared_mib is None:
        raise FillPreflightError("Shared Usage returned no number for the pinned instance")
    facts = config_facts(log_text)
    if facts["reason"]:
        raise FillPreflightError(str(facts["reason"]))
    if not _host_is_11434(facts["host"]):
        raise FillPreflightError(f"server log OLLAMA_HOST is not {_HOST_11434}")
    if not isinstance(ggml_sha, str) or ggml_sha == UNRECORDED or not re.fullmatch(r"[0-9a-f]{64}", ggml_sha):
        raise FillPreflightError(ggml_reason or "ggml-cuda.dll is missing")
    if not isinstance(driver_cuda_value, str) or not driver_cuda_value.strip():
        raise FillPreflightError("driver CUDA did not parse")
    sha = git.get("git_sha") if isinstance(git, dict) else None
    clean = git.get("clean_tree") if isinstance(git, dict) else None
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise FillPreflightError("git did not return a 40-hex sha")
    record = {
        "instance": instance,
        "dedicated_mib": dedicated_mib,
        "nvidia_mib": nvidia_mib,
        "shared_mib": shared_mib,
        "flash_attention": facts["flash_attention"],
        "kv_cache_type": facts["kv_cache_type"],
        "ggml_sha": ggml_sha,
        "driver_cuda": driver_cuda_value.strip(),
        "git_sha": sha,
        "clean_tree": clean is True,
        "log_source": log_source,
        "exe_source": exe_source,
    }
    if clean is not True:
        raise FillPreflightError("git porcelain is not empty", record)
    return record


def format_preflight(record: dict) -> str:
    """The sampled values. Paths stay off this line."""

    return (
        f"preflight nvidia_mib={record['nvidia_mib']} "
        f"dedicated_mib={record['dedicated_mib']} shared_mib={record['shared_mib']} "
        f"instance={record['instance']}\n"
        f"preflight config_flash_attention={record['flash_attention']} "
        f"config_kv_cache_type={record['kv_cache_type']} driver_cuda={record['driver_cuda']}\n"
        f"preflight ggml_cuda_sha={record['ggml_sha']}\n"
        f"preflight git_sha={record['git_sha']} clean_tree={str(record['clean_tree']).lower()}\n"
        f"preflight log_source={record['log_source']} exe_source={record['exe_source']}\n"
    )


def _runner_pid(run) -> int | None:
    """The llama-server.exe whose parent is the 11434 listener. A miss is unrecorded."""

    script = (
        "$listener = Get-NetTCPConnection -LocalPort 11434 -ErrorAction SilentlyContinue | "
        "Where-Object { $_.RemotePort -eq 0 } | "
        "Select-Object -First 1 -ExpandProperty OwningProcess; "
        "if (-not $listener) { return }; "
        "Get-CimInstance Win32_Process | "
        "Where-Object { $_.ParentProcessId -eq $listener -and $_.Name -eq 'llama-server.exe' } | "
        "ForEach-Object { $_.ProcessId.ToString() + ' ' + $_.ParentProcessId.ToString() + ' llama-server.exe' }"
    )
    text = _capture(run, ["powershell", "-NoProfile", "-Command", script])
    if text is None:
        return None
    return runner_pid(text.splitlines())


def _optional_reader(seams, name: str):
    reader = getattr(seams, name, None)
    if not callable(reader):
        return None
    try:
        return reader()
    except Exception:
        return None


def _window_readings(seams):
    reader = getattr(seams, "adapter_reading", None)
    if callable(reader):
        try:
            return reader()
        except Exception:
            return None
    shared = _optional_int(seams.shared_mib())
    dedicated = _optional_int(seams.dedicated_mib())
    if shared is None:
        return None
    return ("seam", shared, dedicated)


def _ollama_version(adapter) -> str | None:
    try:
        payload = adapter.transport("GET", f"{url_for('5090')}/api/version", None)
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    version = payload.get("version")
    if not isinstance(version, str) or not version.strip():
        return None
    return version.strip()


def _refuse_confirm_num_predict(value: object) -> int:
    """The run-time line. Spec validation already refused this before contact."""

    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"confirm_num_predict must be a whole number of at least 1, not {value!r}")
    return value


def _optional_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _text(value: object) -> str:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return UNRECORDED


def _count_leaves_loaded(keep_alive: object) -> bool:
    if keep_alive is None:
        return True
    if keep_alive == 0:
        return False
    return not (isinstance(keep_alive, str) and keep_alive.strip().lower() in {"0", "0s", "0m", "0h"})


def _prompt_method(fit: str) -> str:
    if fit == "exact":
        return "prompt_eval_count"
    return "prompt_eval_count (shortest prefix at or above)"


def _ollama(adapters: dict):
    try:
        adapter = adapters["ollama"]
    except (KeyError, TypeError) as exc:
        raise GuardError("REFUSED: fill-card needs an ollama adapter") from exc
    return adapter


def _blank_latency(throughput: float | None) -> dict:
    return {
        "cold_ms": None,
        "warm_p50_ms": None,
        "warm_p95_ms": None,
        "throughput": throughput,
        "throughput_unit": "tok/s" if throughput is not None else None,
        "compile_ms": None,
    }


def _residency(models: object, name: str) -> tuple[bool, int | None, int | None]:
    if not isinstance(models, list):
        return False, None, None
    for item in models:
        if not isinstance(item, dict):
            continue
        label = item.get("name") or item.get("model")
        if not isinstance(label, str) or (label != name and not label.startswith(name + ":")):
            continue
        size = item.get("size")
        vram = item.get("size_vram")
        if isinstance(size, bool) or isinstance(vram, bool):
            return False, None, None
        if not isinstance(size, int) or not isinstance(vram, int):
            return False, None, None
        return size == vram, size, vram
    return False, None, None


def _over(peak: int | None) -> Observation:
    return Observation(False, peak, error=ABORT_ERROR)


def _measured_points(measured: list[tuple[int, int]]) -> list[tuple[int, int]]:
    points: list[tuple[int, int]] = []
    for seen, mib in measured:
        if points and points[-1][0] == seen:
            points[-1] = (seen, mib)
        else:
            points.append((seen, mib))
    return points


def _one_window_mib(reading: int, ctx_1: int, baseline: int, weights_mib: int, ctx: int) -> int | None:
    """Bound ``ctx`` from one measured window.

    The share is the reading above the idle baseline and the weight file.
    A share of 0 or less is not a bound: the inputs disagree, and flooring
    it would predict no growth. A positive share includes compute buffers,
    so it overstates the cache. The bound is
    ``reading + ceil(share * (ctx - ctx_1) / ctx_1)``.
    """

    if ctx_1 <= 0:
        return None
    share = reading - baseline - weights_mib
    if share <= 0:
        return None
    extra = share * (ctx - ctx_1)
    return reading + (extra + ctx_1 - 1) // ctx_1


def _weights_mib(adapter, model: str) -> int | None:
    """``/api/tags`` size, rounded up to MiB. A missing tag is None."""

    reader = getattr(adapter, "tag_size", None)
    if not callable(reader):
        return None
    size = reader(model, "5090")
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        return None
    return (size + _MIB - 1) // _MIB


def _settled_card(seams: FillSeams, abort_mib: int) -> int | None:
    """Re-read until the card falls below ``abort_mib`` or about 10 s pass."""

    waited = 0.0
    reading: int | None = None
    while True:
        try:
            reading = _optional_int(seams.card_mib())
        except Exception:
            reading = None
        if reading is not None and reading < abort_mib:
            return reading
        if waited >= UNLOAD_SETTLE_S:
            return reading
        seams.sleep(_SETTLE_STEP_S)
        waited += _SETTLE_STEP_S


def _read_dedicated(read) -> int | None:
    try:
        return _optional_int(read())
    except Exception:
        return None


def wait_for_dedicated(read, sleep, clock, *, expected: int, tolerance_mib: int, timeout_s: float) -> tuple[int | None,
    str | None]:
    """The pinned dedicated reading, once it is within ``tolerance_mib`` of ``expected``.

    One reading is taken before any sleep. Past ``timeout_s`` the call is refused.
    A measurement taken on that unsettled card is not kept.
    """

    start = clock()
    last: int | None = None
    while True:
        reading = _read_dedicated(read)
        if reading is not None:
            last = reading
            if abs(reading - expected) <= tolerance_mib:
                return reading, None
        if clock() - start >= timeout_s:
            return last, UNSETTLED
        sleep(_PRE_CALL_POLL_S)


def wait_until_stable(read, sleep, clock, *, tolerance_mib: int, timeout_s: float,
    first: int | None) -> tuple[int | None, str | None]:
    """The resident floor: dedicated once a further reading is within tolerance of ``first``.

    ``first`` was already read. A card that is still freeing keeps this wait going.
    Two readings within tolerance settle without another sleep. Past ``timeout_s``
    the call is refused.
    """

    start = clock()
    previous = first
    last = first
    while True:
        reading = _read_dedicated(read)
        if reading is not None and previous is not None and abs(reading - previous) <= tolerance_mib:
            return reading, None
        if reading is not None:
            previous = reading
            last = reading
        if clock() - start >= timeout_s:
            return last, UNSETTLED
        sleep(_PRE_CALL_POLL_S)


def _attach_pre_calls(row: dict, pre_calls: list, *, key: str = "pre_call_dedicated_mib") -> None:
    """Record each measured call's settled dedicated reading beside ``search_calls``.

    ``predicted_over`` is not a measured call, so it has no pre-call reading.
    A later load of the same context is a different call and keeps its own.
    ``resident_ctx`` is the runner this wait found, or null when nothing was
    resident. ``unloaded`` is true when the harness unloaded before the wait.
    ``count_ran`` is true when this observe counted before the measured request.
    A confirm keeps the earlier reading under ``pre_count_dedicated_mib``.
    ``pre_call_dedicated_mib`` is the reading taken immediately before the
    measured request.
    """

    calls = row.get("settings", {}).get("search_calls")
    if not pre_calls or not calls:
        return
    queue = list(pre_calls)
    paired = []
    for call in calls:
        if len(call) >= 6 and call[5] == PREDICTED_OVER:
            continue
        if not queue:
            break
        item = queue[0]
        if item["kind"] != call[0] or item["ctx"] != call[1]:
            continue
        queue.pop(0)
        recorded = {
            "kind": item["kind"],
            "ctx": item["ctx"],
            "mib": item["mib"],
            "resident_ctx": item["resident_ctx"],
            "unloaded": item["unloaded"],
        }
        if "count_ran" in item:
            recorded["count_ran"] = bool(item["count_ran"])
        paired.append(recorded)
    if paired:
        row["settings"][key] = paired


def _predict_mib(measured: list[tuple[int, int]], ctx: int) -> int | None:
    """Card MiB for ``ctx`` from the last two measured windows of this model.

    One window is not a line. The caller uses :func:`_one_window_mib` until a
    second window has been measured. Two windows give MiB per context token.
    The next step rounds up when the slope climbs, so a fraction of a MiB
    still counts as reaching ``abort_mib``.
    """

    points = _measured_points(measured)
    if len(points) < 2:
        return None
    (left_ctx, left_mib), (right_ctx, right_mib) = points[-2], points[-1]
    span = right_ctx - left_ctx
    if span == 0:
        return None
    rise = right_mib - left_mib
    steps = ctx - right_ctx
    if steps == 0:
        return right_mib
    if rise > 0 and steps > 0:
        return right_mib + (rise * steps + span - 1) // span
    return right_mib + (rise * steps) // span


def _stuck_note(ctx: int | None, reading: int | None) -> str:
    window = "the window" if ctx is None else str(ctx)
    if reading is None:
        return f"{window} had no card reading after the unload"
    return f"{window} stayed at {reading} MiB after the unload"


def _sync_restarts(supervisor, marker) -> None:
    """Every committed restart lands on the run marker, including one that stops the run."""

    if supervisor is None or marker is None:
        return
    reason = getattr(supervisor, "restarts_disabled", None)
    if reason:
        marker.note_restart_disabled(reason)
    have = marker.restart_records()
    for record in supervisor.restarts:
        data = record.as_dict()
        if data not in have:
            marker.note_restart(data)
            have.append(data)


def _strip_measurement(row: dict) -> None:
    """A step that failed across a restart keeps no window, peak, or rate."""

    settings = row.setdefault("settings", {})
    for key in (
        "limit",
        "search_calls",
        "prompt_tokens",
        "prompt_token_method",
        "prompt_token_search",
        "prompt_token_cold",
        "dedicated_mib",
        "aborted_windows",
        "after_unload_mib",
        "predicted_over",
        "weights_mib",
        "one_window_bound",
        "slope_predictions",
        "window_gates",
        "pre_call_dedicated_mib",
        "pre_count_dedicated_mib",
        "decode_reason",
    ):
        settings.pop(key, None)
    for key in ("max_resident_ctx", "peak_mib", "ttft_ms", "decode_tok_s", "prompt_tok_s", "shared_mib"):
        settings[key] = None
    row.pop("gpu_resident", None)
    row["latency"] = _blank_latency(None)
    row["aborted"] = True


def _stamp_restarts(rows: list[dict], marker) -> None:
    records = marker.restart_records() if marker is not None else []
    if not records:
        return
    for row in rows:
        row.setdefault("settings", {})["ollama_restarts"] = records
        validate_row(row)


def _resume_fill(supervisor, marker, entry, repair, spec, retries, row) -> str | None:
    """Between models. None keeps the old abort path. A restart does not keep this row's window."""

    if supervisor is None or not repair:
        return None
    kind, error = repair[-1]
    model = entry["model"]
    try:
        decision = supervisor.after_failure(url_for("5090"), model=model, kind=kind)
    except SupervisorStop as exc:
        _sync_restarts(supervisor, marker)
        marker.note_failure(model, error)
        row["notes"] = _join(str(exc), row.get("notes") or "")
        _strip_measurement(row)
        return "stop"
    _sync_restarts(supervisor, marker)
    marker.note_failure(model, error)
    if decision.action != "restarted" or decision.record is None:
        row["notes"] = _join(decision.note or error, row.get("notes") or "")
        _strip_measurement(row)
        return "stop"
    used = retries.get(model, 0)
    if used < retry_budget(spec):
        retries[model] = used + 1
        return "retry"
    if INCONCLUSIVE not in (row.get("notes") or ""):
        row["notes"] = _join(INCONCLUSIVE, row.get("notes") or "")
    _strip_measurement(row)
    return "next"


def _preflight_row(spec, entry, *, grant, spec_rel, run_id, date, notes, record) -> dict:
    """An aborted row for a preflight refusal. Nothing was loaded."""

    return _row(
        spec,
        entry,
        grant=grant,
        spec_rel=spec_rel,
        run_id=run_id,
        date=date,
        notes=notes,
        aborted=True,
        version=UNRECORDED,
        driver=UNRECORDED,
        cuda=str(record.get("driver_cuda") or UNRECORDED),
        baseline=record.get("nvidia_mib") if isinstance(record.get("nvidia_mib"), int) else None,
        flash=str(record.get("flash_attention") or UNRECORDED),
        kv=str(record.get("kv_cache_type") or UNRECORDED),
        ggml=str(record.get("ggml_sha") or UNRECORDED),
        preflight=record,
    )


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
    """Measure each roster model. Unload at the end of the model and on any exit.

    ``tracer`` (interlock.calltrace) counts and, when tracing, logs every model call. Each roster model is one slot,
    its unload included, and its row carries the counts.

    ``models`` is a subset of the spec roster, in spec order. None measures
    every model. The subset is written on each row.
    """

    _refuse_confirm_num_predict(spec.get("confirm_num_predict", 1))
    rows: list[dict] = []
    stop_note = None
    retries: dict[str, int] = {}
    pending_retry: set[str] = set()
    index = 0
    if models is None:
        roster = list(spec["models"])
    else:
        wanted = set(models)
        roster = [entry for entry in spec["models"] if entry["model"] in wanted]
    record_checked = False
    try:
        while index < len(roster):
            entry = roster[index]
            if supervisor is not None and not record_checked:
                supervisor.check_start_record(url_for("5090"))
                reason = supervisor.restarts_disabled
                if reason:
                    marker.note_restart_disabled(reason)
                record_checked = True
            require_grant(grant, uses_5090=True)
            require_heartbeat(heartbeat, wall())
            adapter = _ollama(adapters)
            require_card_empty(adapter.loaded_models())
            if not getattr(seams, "preflight_done", False):
                seams.preflight_done = True
                reader = getattr(seams, "preflight", None)
                if callable(reader):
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
            marker.entered = True
            repair: list[tuple[str, str]] = []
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
            resumed = _resume_fill(supervisor, marker, entry, repair, spec, retries, row)
            if resumed == "stop":
                rows.append(row)
                stop_note = row.get("notes") or "fill-card step failed"
                break
            if resumed == "retry":
                pending_retry.add(entry["model"])
                continue
            if resumed == "next":
                rows.append(row)
                index += 1
                continue
            if resumed is None and not row.get("aborted"):
                if supervisor is not None:
                    try:
                        supervisor.confirm_backend()
                    except SupervisorStop as exc:
                        _sync_restarts(supervisor, marker)
                        marker.note_failure(entry["model"], str(exc))
                        row["notes"] = _join(str(exc), row.get("notes") or "")
                        _strip_measurement(row)
                        rows.append(row)
                        stop_note = str(exc)
                        break
                if entry["model"] in pending_retry:
                    row["settings"]["retried"] = True
                    pending_retry.discard(entry["model"])
                if supervisor is not None and supervisor.consume_cold_after_restart():
                    row["settings"]["cold_after_restart"] = True
            rows.append(row)
            if row.get("aborted"):
                stop_note = row.get("notes") or "fill-card step failed"
                break
            index += 1
    finally:
        try:
            if rows:
                _stamp_restarts(rows, marker)
                if tracer is not None:
                    from interlock.receipt import CAPABILITY_OUTCOMES

                    for row in rows:
                        # The slot is named by the roster tag, which a row keeps as model.repo_or_tag.
                        tag = (row.get("model") or {}).get("repo_or_tag")
                        if row.get("outcome") not in CAPABILITY_OUTCOMES and tag:
                            row.setdefault("artifacts", {}).update(tracer.artifacts(tag))
                write_receipt(root, run_id, rows)
        finally:
            if marker.entered:
                marker.close(_iso(wall()))
    if stop_note:
        from interlock.harness.runner import RunnerError

        raise RunnerError(stop_note)
    announce_run(rows, finished=True)
    return rows


def _unload(adapter, model: str, *, quiet: bool = True) -> str | None:
    """Unload one model.

    The end-of-model unload stays quiet, as it always has, so a missing
    server does not hide the row. A timeout is not quiet: the note says the
    model may still be resident, and the caller stops the run. Passing
    ``quiet`` false re-raises any other failure.
    """

    try:
        adapter.unload(model, "5090")
    except AdapterError as exc:
        if str(exc) == UNLOAD_TIMEOUT_NOTE:
            return UNLOAD_TIMEOUT_NOTE
        if quiet:
            return None
        raise
    except Exception:
        if quiet:
            return None
        raise
    return None


def _iso(epoch: float) -> str:
    import datetime

    return datetime.datetime.fromtimestamp(epoch, tz=datetime.UTC).isoformat(timespec="seconds")


def _demote_unchecked_baseline(found) -> None:
    """The row is not a confirmation. The search itself is left as it ran."""

    found.max_ctx = None
    found.reason = f"{INCONCLUSIVE}: the baseline may be spilling"
    found.peak_mib = None
    found.tok_s = None
    found.ttft_ms = None
    found.prompt_tok_s = None
    found.shared_mib = None
    found.dedicated_delta = None
    found.calls = [
        (call[0], call[1], call[2], call[3], call[4], "baseline spilling")
        if len(call) > 5 and call[5] == "confirmed"
        else call
        for call in found.calls
    ]


def _apply_spill_baseline(found, host: dict, idle) -> dict:
    """Receipt fields for the floor-confirm baseline, and a demotion when it may be spilling.

    The baseline is the floor confirm, checked against idle and the CUDA_Host
    sum. A missing idle reading or a missing floor confirm cannot confirm.
    """

    floor = floor_confirm_shared(found.calls)
    idle_mib = idle if isinstance(idle, int) and not isinstance(idle, bool) else None
    fields = {
        "idle_shared_mib": idle_mib,
        "baseline_ctx": None if floor is None else floor[0],
        "baseline_shared_mib": None if floor is None else floor[1],
        "baseline_prompt_tok_s": None if floor is None else floor[2],
        "cuda_host_model_mib": host.get("model"),
        "cuda_host_compute_mib": host.get("compute"),
        "cuda_host_output_mib": host.get("output"),
        "cuda_host_sum_mib": host.get("sum"),
        "shared_delta_mib": [] if floor is None else shared_deltas(found.calls, floor[1]),
    }
    if floor is None or idle_mib is None or host.get("sum") is None:
        fields["baseline_check"] = "spilling"
        _demote_unchecked_baseline(found)
        return fields
    spilling = baseline_is_spilling(idle_mib, floor[1], host["sum"])
    fields["baseline_check"] = "spilling" if spilling else "ok"
    if spilling:
        _demote_unchecked_baseline(found)
    return fields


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
    model = entry["model"]
    version = _text(seams.ollama_version())
    driver = _text(seams.driver())
    cuda = _text(seams.cuda_backend())
    facts = facts_from_log(_optional_reader(seams, "server_log"))
    ggml, ggml_reason = ggml_cuda_sha256(_optional_reader(seams, "ggml_dll"))
    # Every recorded fact must pass the receipt's guard before any model loads, not
    # when the first row is written an hour later (live 2026-10-13).
    from interlock.receipt import _reject_home_paths

    _reject_home_paths({key: value for key, value in facts.items() if key != "reason"}, "$.settings")
    pid_value = _optional_reader(seams, "runner_pid")
    runner = pid_value if isinstance(pid_value, int) and not isinstance(pid_value, bool) else None
    # Quiet tests keep the config-line reading. A live preflight replaces these
    # with the first-load lines before any measured window is kept.
    chosen: dict[str, Any] = {
        "flash": str(facts["flash_attention"]),
        "kv": str(facts["kv_cache_type"]),
        "flash_attn": None,
    }
    spill_fields: dict = {}
    load_state = {"done": False, "offset": 0}
    slope_predictions: list[dict] = []

    def row(**kwargs):
        kwargs["flash"] = chosen["flash"]
        kwargs["kv"] = chosen["kv"]
        kwargs["flash_attn"] = chosen["flash_attn"]
        kwargs.setdefault("ggml", ggml)
        kwargs.setdefault("default_context", str(facts["default_context"]))
        kwargs.setdefault("backend_library", str(facts["backend_library"]))
        kwargs.setdefault("server_reason", facts["reason"])
        kwargs.setdefault("ggml_reason", ggml_reason)
        kwargs.setdefault("runner_pid", runner)
        kwargs.setdefault("preflight", getattr(seams, "preflight_record", None))
        kwargs.setdefault("slope_predictions", slope_predictions)
        built = _row(spec, entry, **kwargs)
        if spill_fields:
            built["settings"].update(spill_fields)
        _attach_pre_calls(built, pre_calls)
        _attach_pre_calls(built, pre_count_calls, key="pre_count_dedicated_mib")
        return built

    baseline = _optional_int(seams.card_mib())
    pre_calls: list = []
    pre_count_calls: list = []

    def _kind(error: str) -> str | None:
        if supervisor is None:
            return None
        return failure_kind(error)

    def _remember(flash_value: str, kv_value: str) -> None:
        """The first good reading. A preset fingerprint is left alone."""

        if supervisor is None or supervisor.recorded is not None:
            return
        if not version or version == UNRECORDED:
            return
        flash = flash_value or UNRECORDED
        kv = kv_value or UNRECORDED
        sha = ""
        line = ""
        ensure = getattr(supervisor, "_ensure_start", None)
        start = ensure() if callable(ensure) else None
        if start is not None:
            if not flash or flash == UNRECORDED:
                flash = start.env.get("OLLAMA_FLASH_ATTENTION") or flash
            if not kv or kv == UNRECORDED:
                kv = start.env.get("OLLAMA_KV_CACHE_TYPE") or kv
        try:
            live = supervisor.seams.environment(url_for("5090"))
        except Exception:
            live = None
        if isinstance(live, ServerFingerprint):
            if live.ggml_cuda_sha256 and live.ggml_cuda_sha256 != UNRECORDED:
                sha = live.ggml_cuda_sha256
            if live.backend_line and live.backend_line != UNRECORDED:
                line = live.backend_line
        supervisor.remember(
            ServerFingerprint(
                version=version,
                flash_attention=flash,
                kv_cache_type=kv,
                ggml_cuda_sha256=sha,
                backend_line=line,
                baseline_mib=baseline,
                model=model,
            )
        )

    def _inconclusive(error: str, **extra) -> dict:
        return row(
            grant=grant,
            spec_rel=spec_rel,
            run_id=run_id,
            date=date,
            notes=_join(_join(INCONCLUSIVE, error), notes),
            aborted=True,
            version=version,
            driver=driver,
            cuda=cuda,
            baseline=baseline,
            **extra,
        )
    if baseline is not None and baseline >= spec["abort_mib"]:
        return row(
            grant=grant,
            spec_rel=spec_rel,
            run_id=run_id,
            date=date,
            notes=_join(f"idle baseline reached abort_mib ({baseline} MiB)", notes),
            aborted=True,
            version=version,
            driver=driver,
            cuda=cuda,
            baseline=baseline,
        )
    try:
        shown = adapter.show(model, "5090")
        default_ctx = context_length(shown)
        quant = quantization_level(shown)
        flash = str(facts["flash_attention"])
        kv = str(facts["kv_cache_type"])
    except AdapterError as exc:
        error = str(exc)
        kind = _kind(error)
        _remember(UNRECORDED, UNRECORDED)
        if kind and repair is not None:
            repair.append((kind, error))
            return _inconclusive(error)
        return row(
            grant=grant,
            spec_rel=spec_rel,
            run_id=run_id,
            date=date,
            notes=_join(error, notes),
            aborted=True,
            version=version,
            driver=driver,
            cuda=cuda,
            baseline=baseline,
        )
    _remember(flash, kv)

    num_predict = _refuse_confirm_num_predict(spec.get("confirm_num_predict", 1))
    fraction = float(spec["confirm_prompt_fraction"])
    sample_ms = spec.get("sample_ms", 200)
    if isinstance(sample_ms, bool) or not isinstance(sample_ms, int) or sample_ms < 1:
        sample_ms = 200
    seed = (spec.get("dataset") or {}).get("seed")
    if not isinstance(seed, str) or not seed.strip():
        return row(
            grant=grant,
            spec_rel=spec_rel,
            run_id=run_id,
            date=date,
            notes=_join("a prompt seed is required", notes),
            aborted=True,
            version=version,
            driver=driver,
            cuda=cuda,
            baseline=baseline,
            quant=quant,
            default_ctx=default_ctx,
            flash=flash,
            kv=kv,
            ggml=ggml,
        )

    try:
        weights_mib = _weights_mib(adapter, model)
    except (AdapterError, OSError, TypeError, ValueError, RuntimeError):
        weights_mib = None
    aborted: list[int] = []
    predicted_over: list[int] = []
    one_window_bound: list[tuple[int, int]] = []
    measured: list[tuple[int, int]] = []
    resident_at: dict[int, bool] = {}
    after_unload: list[tuple[int | None, int | None]] = []
    prompts: dict[int, tuple[int, str, int, int]] = {}
    sizes: dict[int, tuple[int, int, bool]] = {}
    dedicated_by_ctx: dict[int, int] = {}
    shift = spec.get("shift") is False
    truncate = spec.get("truncate") is False
    current: dict[str, int | None] = {"ctx": None}
    hung: dict[str, str | None] = {"note": None}

    def on_abort() -> None:
        try:
            cancel = getattr(adapter, "cancel", None)
            if callable(cancel):
                cancel()
        finally:
            try:
                note = _unload(adapter, model)
                if note:
                    hung["note"] = note
            finally:
                after_unload.append((current["ctx"], _settled_card(seams, spec["abort_mib"])))

    def stop_if_unload_timed_out() -> None:
        note = _unload(adapter, model, quiet=False)
        if note:
            hung["note"] = note
            raise _UnloadTimeout(note)

    # Idle is taken before the model's first load. A num_ctx change unloads
    # first and settles to it before the count. A confirm counts, then waits
    # for idle again immediately before the measured request, whoever unloads
    # the runner. The resident floor applies only where no count comes before
    # the call.
    idle_dedicated = _read_dedicated(seams.dedicated_mib)
    model_resident = False
    resident_floor: int | None = None
    resident_ctx: int | None = None
    tolerance = spec.get("settle_tolerance_mib", 512)
    timeout_s = float(spec.get("settle_timeout_s", 30))

    sampler = CardSampler(seams, spec["abort_mib"], sample_ms, on_abort)

    count_timeout = roster_timeout(adapter, spec)

    def count(text: str, ctx: int) -> int:
        settings = {"num_ctx": ctx, "temperature": 0}
        if shift:
            settings["shift"] = False
        if truncate:
            settings["truncate"] = False
        # An entry at keep_alive 0 has Ollama drop the runner when the count
        # returns. The harness does not send a second unload for that.
        if entry.get("keep_alive") is not None:
            settings["keep_alive"] = entry["keep_alive"]
        try:
            counted = adapter.count_tokens(
                model, text, settings=settings, device="5090", timeout=count_timeout
            )
        except AdapterError as exc:
            if str(exc) == COUNT_TIMEOUT_NOTE:
                raise _CountRefused(COUNT_TIMEOUT_NOTE) from exc
            if sampler.over:
                raise _WindowOver()  # noqa: B904  # pragma: no cover  # sampler over; from changes the chain
            kind = _kind(str(exc))
            if kind:
                raise _Repairable(kind, str(exc))  # noqa: B904  # pragma: no cover  # from changes the chain
            raise
        if sampler.over:
            raise _WindowOver()
        return counted

    def _gate_load_lines(kind: str) -> None:
        """After this model's first load, before that window is kept.

        Quiet tests have no preflight record, so they keep the config-line
        reading. A live run refuses when the new log bytes do not carry the
        load lines. A line already in the file from an earlier model is not
        this load.
        """

        if kind != "load" or load_state["done"]:
            return
        if not isinstance(getattr(seams, "preflight_record", None), dict):
            return
        load_state["done"] = True
        path = getattr(seams, "server_log_path", None)
        segment = ""
        if isinstance(path, str) and path.strip():
            segment = read_log_from(path, load_state["offset"] if isinstance(load_state["offset"], int) else 0)
        parsed = load_line_facts(segment)
        if parsed["reason"]:
            raise _LoadLinesMissing(parsed["reason"])
        chosen["flash"] = str(parsed["flash_attention"])
        chosen["kv"] = str(parsed["kv_cache_type"])
        chosen["flash_attn"] = parsed["flash_attn"]
        chosen["host"] = {
            "model": parsed["cuda_host_model_mib"],
            "compute": parsed["cuda_host_compute_mib"],
            "output": parsed["cuda_host_output_mib"],
            "sum": parsed["cuda_host_sum_mib"],
        }

    def _mark_count_ran(kind: str, ctx: int, ran: bool) -> None:
        if pre_calls and pre_calls[-1]["kind"] == kind and pre_calls[-1]["ctx"] == ctx:
            pre_calls[-1]["count_ran"] = ran

    def _note_measured_pre_call(kind: str, ctx: int, reading: int | None, *, harness_unloaded: bool) -> None:
        """Keep the probe reading as the pre-count reading.

        The reading passed here was taken after the count, immediately before
        the measured request. ``unloaded`` stays true only when the harness
        unloaded. ``count_ran`` is not copied onto the pre-count reading.
        """

        earlier = None
        if pre_calls and pre_calls[-1]["kind"] == kind and pre_calls[-1]["ctx"] == ctx:
            earlier = {
                "kind": pre_calls[-1]["kind"],
                "ctx": pre_calls[-1]["ctx"],
                "mib": pre_calls[-1]["mib"],
                "resident_ctx": pre_calls[-1]["resident_ctx"],
                "unloaded": pre_calls[-1]["unloaded"],
            }
            pre_calls[-1]["mib"] = reading
            pre_calls[-1]["resident_ctx"] = ctx
            if harness_unloaded:
                pre_calls[-1]["unloaded"] = True
            pre_calls[-1]["count_ran"] = True
        if earlier is not None:
            pre_count_calls.append(earlier)

    def observe(ctx: int, kind: str) -> Observation:
        current["ctx"] = ctx
        prompt = seed
        harness_unloaded_count = False
        _mark_count_ran(kind, ctx, kind == "confirm")
        if kind == "confirm":
            target = max(1, int(ctx * fraction))
            try:
                text, tokens, fit = fit_prompt_words(seed, target, lambda piece: count(piece, ctx))
            except _WindowOver:
                aborted.append(ctx)
                return _over(sampler.peak)
            except (SearchError, AdapterError) as exc:
                if sampler.over:
                    aborted.append(ctx)
                    return _over(sampler.peak)
                repair_kind = _kind(str(exc))
                if repair_kind:
                    raise _Repairable(repair_kind, str(exc))  # noqa: B904  # pragma: no cover  # from changes the chain
                return Observation(False, sampler.peak, error=str(exc))
            if _count_leaves_loaded(entry.get("keep_alive")):
                stop_if_unload_timed_out()
                harness_unloaded_count = True
            try:
                cold_tokens = count(text, ctx)
            except _WindowOver:
                aborted.append(ctx)
                return _over(sampler.peak)
            except AdapterError as exc:
                if sampler.over:
                    aborted.append(ctx)
                    return _over(sampler.peak)
                repair_kind = _kind(str(exc))
                if repair_kind:
                    raise _Repairable(repair_kind, str(exc))  # noqa: B904  # pragma: no cover  # from changes the chain
                return Observation(False, sampler.peak, error=str(exc))
            if cold_tokens != tokens:
                if _count_leaves_loaded(entry.get("keep_alive")):
                    stop_if_unload_timed_out()
                raise _CountRefused(
                    f"the search counted {tokens} and a cold load counted {cold_tokens}"
                )
            prompts[ctx] = (cold_tokens, _prompt_method(fit), tokens, cold_tokens)
            if _count_leaves_loaded(entry.get("keep_alive")):
                stop_if_unload_timed_out()
                harness_unloaded_count = True
            prompt = text
        settings = {
            "prompt": prompt,
            "num_predict": num_predict,
            "num_ctx": ctx,
            "temperature": 0,
        }
        if shift:
            settings["shift"] = False
        if truncate:
            settings["truncate"] = False
        if kind == "load" and not load_state["done"]:
            path = getattr(seams, "server_log_path", None)
            if isinstance(path, str) and path.strip():
                load_state["offset"] = log_byte_size(path)
        request = StepRequest(f"{kind}-{ctx}", "generate", model, "5090", "ollama", settings)
        if kind == "confirm" and idle_dedicated is not None:
            reading, reason = wait_for_dedicated(
                seams.dedicated_mib,
                seams.sleep,
                seams.clock,
                expected=idle_dedicated,
                tolerance_mib=tolerance,
                timeout_s=timeout_s,
            )
            if reason:
                raise _Unsettled(reason)
            _note_measured_pre_call(
                kind, ctx, reading, harness_unloaded=harness_unloaded_count
            )
        before = _window_readings(seams)
        try:
            result = adapter.run(request)
        except AdapterError as exc:
            if sampler.over:
                aborted.append(ctx)
                return _over(sampler.peak)
            repair_kind = _kind(str(exc))
            if repair_kind:
                raise _Repairable(repair_kind, str(exc))  # noqa: B904  # pragma: no cover  # from changes the chain
            return Observation(False, sampler.peak, error=str(exc))
        _gate_load_lines(kind)
        if sampler.over:
            aborted.append(ctx)
            return _over(sampler.peak)
        if not result.ok:
            error = result.error or "generate failed"
            repair_kind = _kind(error)
            if repair_kind:
                raise _Repairable(repair_kind, error)
            return Observation(False, sampler.peak, error=error)
        resident, size, vram = _residency(adapter.loaded_models(), model)
        if size is not None and vram is not None:
            sizes[ctx] = (size, vram, resident)
        after = _window_readings(seams)
        shared_mib, baseline, dedicated_delta = window_delta(before, after)
        if after is not None and after[2] is not None:
            dedicated_by_ctx[ctx] = after[2]
        duration = result.prompt_eval_duration_ns
        ttft = None
        if isinstance(duration, int) and not isinstance(duration, bool) and duration >= 0:
            ttft = duration / 1_000_000
        return Observation(
            resident,
            sampler.peak,
            tok_s=result.throughput,
            ttft_ms=ttft,
            shared_mib=shared_mib,
            prompt_tok_s=result.prompt_tok_s,
            shared_baseline=baseline,
            baseline_taken=True,
            dedicated_delta=dedicated_delta,
        )

    def _settle_before_call() -> tuple[int | None, str | None]:
        """Wait until dedicated is within tolerance of the expected pre-call level."""

        nonlocal resident_floor
        reading = _read_dedicated(seams.dedicated_mib)
        if not model_resident:
            if idle_dedicated is None:
                return reading, None
            if reading is not None and abs(reading - idle_dedicated) <= tolerance:
                return reading, None
            return wait_for_dedicated(
                seams.dedicated_mib,
                seams.sleep,
                seams.clock,
                expected=idle_dedicated,
                tolerance_mib=tolerance,
                timeout_s=timeout_s,
            )
        if resident_floor is not None and reading is not None and abs(reading - resident_floor) <= tolerance:
            return reading, None
        found, reason = wait_until_stable(
            seams.dedicated_mib,
            seams.sleep,
            seams.clock,
            tolerance_mib=tolerance,
            timeout_s=timeout_s,
            first=reading,
        )
        if reason is None:
            resident_floor = found
        return found, reason

    def _note_resident(obs: Observation, ctx: int) -> None:
        nonlocal model_resident, resident_floor, resident_ctx
        if obs.error or not obs.resident:
            model_resident = False
            resident_floor = None
            resident_ctx = None
            return
        model_resident = True
        resident_ctx = ctx

    def probe(ctx: int, kind: str) -> Observation:
        nonlocal model_resident, resident_floor, resident_ctx
        sampler.wait_for_abort()
        if hung["note"]:
            raise _UnloadTimeout(hung["note"])
        resident_points = [point for point in _measured_points(measured) if resident_at.get(point[0])]
        predicted = None
        if len(resident_points) >= 2:
            predicted = _predict_mib(resident_points, ctx)
            if kind == "load" and predicted is not None:
                (left_ctx, left_mib), (right_ctx, right_mib) = resident_points[-2], resident_points[-1]
                slope_predictions.append(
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
        # One resident load still bounds the next larger context from its share.
        # A smaller context is the downward search: the trained window did not fit.
        elif len(resident_points) == 1 and ctx > resident_points[0][0]:
            ctx_1, reading_1 = resident_points[0]
            if weights_mib is None or baseline is None or not resident_at.get(ctx_1, False):
                raise _NoBound("the second window had no bound")
            predicted = _one_window_mib(reading_1, ctx_1, baseline, weights_mib, ctx)
            if predicted is None:
                raise _NoBound("the second window had no bound")
            one_window_bound.append((ctx, predicted))
        already_resident = kind == "confirm" and resident_at.get(ctx, False)
        if not already_resident and predicted is not None and predicted >= spec["abort_mib"]:
            if ctx not in predicted_over:
                predicted_over.append(ctx)
            return Observation(False, predicted, error=PREDICTED_OVER)
        before = resident_ctx
        unloaded = before is not None and before != ctx
        if unloaded:
            note = _unload(adapter, model, quiet=False)
            if note:
                hung["note"] = note
                raise _UnloadTimeout(note)
            model_resident = False
            resident_floor = None
            resident_ctx = None
        if idle_dedicated is not None:
            reading, reason = _settle_before_call()
            pre_calls.append(
                {
                    "kind": kind,
                    "ctx": ctx,
                    "mib": reading,
                    "resident_ctx": before,
                    "unloaded": unloaded,
                }
            )
            if reason:
                raise _Unsettled(reason)
        sampler.reset()
        try:
            obs = sampler.cover(lambda: observe(ctx, kind))
        except _WindowOver:
            aborted.append(ctx)
            obs = _over(sampler.peak)
        sampler.wait_for_abort()
        if hung["note"]:
            raise _UnloadTimeout(hung["note"])
        # cover has joined the sampler, so over is final. observe can pass
        # its own check and still return the window as resident while the
        # card crosses abort_mib. on_abort already unloaded it.
        if sampler.over and obs.error != ABORT_ERROR:
            aborted.append(ctx)
            obs = _over(sampler.peak)
        _note_resident(obs, ctx)
        if kind == "load" and isinstance(obs.peak_mib, int) and obs.error != ABORT_ERROR:
            measured.append((ctx, obs.peak_mib))
            resident_at[ctx] = bool(obs.resident)
            if obs.resident and obs.error != PREDICTED_OVER:
                predicted_over[:] = [item for item in predicted_over if item != ctx]
        return obs

    spec_cap = spec.get("max_ctx", 1_048_576)
    if isinstance(spec_cap, bool) or not isinstance(spec_cap, int) or spec_cap < 1:
        spec_cap = default_ctx
    search_cap = min(spec_cap, default_ctx)
    try:
        found = search(
            default_ctx=search_cap,
            probe=probe,
            abort_mib=spec["abort_mib"],
            grain=spec["grain"],
            shared_growth_mib=spec["spill_shared_mib"],
            prompt_ratio=spec["spill_prompt_ratio"],
            shared_gate_from_mib=spec["shared_gate_from_mib"],
            max_ctx=search_cap,
        )
    except _Repairable as exc:
        if repair is not None:
            repair.append((exc.kind, exc.error))
        return _inconclusive(
            exc.error,
            quant=quant,
            default_ctx=default_ctx,
            flash=flash,
            kv=kv,
            ggml=ggml,
        )
    except _Unsettled as exc:
        return _inconclusive(
            exc.error,
            quant=quant,
            default_ctx=default_ctx,
            flash=flash,
            kv=kv,
            ggml=ggml,
        )
    except SearchError as exc:
        return row(
            grant=grant,
            spec_rel=spec_rel,
            run_id=run_id,
            date=date,
            notes=_join(str(exc), notes),
            aborted=True,
            version=version,
            driver=driver,
            cuda=cuda,
            baseline=baseline,
            quant=quant,
            default_ctx=default_ctx,
            flash=flash,
            kv=kv,
            ggml=ggml,
            after_unload=after_unload,
            predicted_over=predicted_over,
            weights_mib=weights_mib,
            one_window_bound=one_window_bound,
        )
    except (_NoBound, _UnloadTimeout) as exc:
        return row(
            grant=grant,
            spec_rel=spec_rel,
            run_id=run_id,
            date=date,
            notes=_join(str(exc), notes),
            aborted=True,
            version=version,
            driver=driver,
            cuda=cuda,
            baseline=baseline,
            quant=quant,
            default_ctx=default_ctx,
            flash=flash,
            kv=kv,
            ggml=ggml,
            after_unload=after_unload,
            predicted_over=predicted_over,
            aborted_windows=aborted,
            sample_ms=sample_ms,
            weights_mib=weights_mib,
            one_window_bound=one_window_bound,
        )
    except _LoadLinesMissing as exc:
        chosen["flash"] = UNRECORDED
        chosen["kv"] = UNRECORDED
        chosen["flash_attn"] = None
        return row(
            grant=grant,
            spec_rel=spec_rel,
            run_id=run_id,
            date=date,
            notes=_join(str(exc), notes),
            aborted=True,
            version=version,
            driver=driver,
            cuda=cuda,
            baseline=baseline,
            quant=quant,
            default_ctx=default_ctx,
            ggml=ggml,
        )
    except _CountRefused as exc:
        return row(
            grant=grant,
            spec_rel=spec_rel,
            run_id=run_id,
            date=date,
            notes=_join(str(exc), notes),
            aborted=True,
            version=version,
            driver=driver,
            cuda=cuda,
            baseline=baseline,
            quant=quant,
            default_ctx=default_ctx,
            flash=flash,
            kv=kv,
            ggml=ggml,
            after_unload=after_unload,
            predicted_over=predicted_over,
            aborted_windows=aborted,
            sample_ms=sample_ms,
            weights_mib=weights_mib,
            one_window_bound=one_window_bound,
        )

    host = chosen.get("host")
    if isinstance(host, dict):
        record = getattr(seams, "preflight_record", None)
        idle = record.get("shared_mib") if isinstance(record, dict) else None
        spill_fields.update(_apply_spill_baseline(found, host, idle))

    prompt_meta = prompts.get(found.max_ctx) if found.max_ctx is not None else None
    size_meta = sizes.get(found.max_ctx) if found.max_ctx is not None else None
    dedicated = dedicated_by_ctx.get(found.max_ctx) if found.max_ctx is not None else None
    stuck = [
        _stuck_note(ctx, reading)
        for ctx, reading in after_unload
        if reading is None or reading >= spec["abort_mib"]
    ]
    recorded = _join(found.reason, notes)
    if stuck:
        recorded = _join(recorded, "; ".join(stuck))
    return row(
        grant=grant,
        spec_rel=spec_rel,
        run_id=run_id,
        date=date,
        notes=recorded,
        aborted=False,
        version=version,
        driver=driver,
        cuda=cuda,
        baseline=baseline,
        quant=quant,
        default_ctx=default_ctx,
        flash=flash,
        kv=kv,
        ggml=ggml,
        found=found,
        prompt_meta=prompt_meta,
        size_meta=size_meta,
        dedicated=dedicated,
        aborted_windows=aborted,
        sample_ms=sample_ms,
        after_unload=after_unload,
        predicted_over=predicted_over,
        weights_mib=weights_mib,
        one_window_bound=one_window_bound,
    )


def _join(reason: str, extra: str) -> str:
    if extra:
        return f"{reason}. {extra}" if reason else extra
    return reason


def _row(
    spec: dict,
    entry: dict,
    *,
    grant: str | None,
    spec_rel: str,
    run_id: str,
    date: str,
    notes: str,
    aborted: bool,
    version: str,
    driver: str,
    cuda: str,
    baseline: int | None,
    quant: str | None = None,
    default_ctx: int | None = None,
    flash: str = UNRECORDED,
    kv: str = UNRECORDED,
    ggml: str = UNRECORDED,
    found=None,
    prompt_meta: tuple[int, str, int, int] | None = None,
    size_meta: tuple[int, int, bool] | None = None,
    dedicated: int | None = None,
    aborted_windows: list[int] | None = None,
    sample_ms: int | None = None,
    after_unload: list[tuple[int | None, int | None]] | None = None,
    predicted_over: list[int] | None = None,
    weights_mib: int | None = None,
    one_window_bound: list[tuple[int, int]] | None = None,
    slope_predictions: list[dict] | None = None,
    default_context: str = UNRECORDED,
    backend_library: str = UNRECORDED,
    server_reason: str | None = None,
    ggml_reason: str | None = None,
    runner_pid: int | None = None,
    preflight: dict | None = None,
    flash_attn: str | None = None,
) -> dict:
    num_predict = _refuse_confirm_num_predict(spec.get("confirm_num_predict", 1))
    decode = None if found is None else found.tok_s
    decode_reason = None
    if num_predict <= 1:
        decode = None
        decode_reason = f"decode not measured: num_predict {num_predict}"
    settings = {
        "thinking_level": None,
        "num_predict": num_predict,
        "num_ctx": default_ctx,
        "batch": None,
        "static_shape": None,
        "precision": None,
        "grant": grant,
        "max_resident_ctx": None if found is None else found.max_ctx,
        "peak_mib": None if found is None else found.peak_mib,
        "ttft_ms": None if found is None else found.ttft_ms,
        "decode_tok_s": decode,
        "prompt_tok_s": None if found is None else found.prompt_tok_s,
        "shared_mib": None if found is None else found.shared_mib,
        "idle_baseline_mib": baseline,
        "ollama_version": version,
        "cuda_backend": cuda,
        "digest": entry["revision_or_digest"],
        "quantization": quant or entry.get("quant") or UNRECORDED,
        "flash_attention": flash,
        "kv_cache_type": kv,
        "nvidia_driver": driver,
        "ggml_cuda_sha": ggml,
        "default_context": default_context,
        "backend_library": backend_library,
        "shift": spec.get("shift"),
        "truncate": spec.get("truncate"),
    }
    if decode_reason:
        settings["decode_reason"] = decode_reason
    if server_reason:
        settings["server_facts_reason"] = server_reason
    if ggml_reason:
        settings["ggml_cuda_reason"] = ggml_reason
    if isinstance(flash_attn, str) and flash_attn.strip():
        settings["flash_attn"] = flash_attn.strip()
    if runner_pid is not None:
        settings["runner_pid"] = runner_pid
    if sample_ms is not None:
        settings["sample_ms"] = sample_ms
    if found is not None:
        settings["limit"] = found.limit
        settings["search_calls"] = [list(call) for call in found.calls]
        if found.dedicated_delta is not None:
            settings["dedicated_delta_mib"] = found.dedicated_delta
        if found.gates:
            settings["window_gates"] = [dict(item) for item in found.gates]
    if aborted_windows:
        settings["aborted_windows"] = list(aborted_windows)
    if after_unload:
        settings["after_unload_mib"] = [{"ctx": ctx, "mib": mib} for ctx, mib in after_unload]
    if predicted_over:
        settings["predicted_over"] = list(predicted_over)
    if weights_mib is not None:
        settings["weights_mib"] = weights_mib
    if one_window_bound:
        settings["one_window_bound"] = [{"ctx": ctx, "mib": mib} for ctx, mib in one_window_bound]
    if slope_predictions:
        settings["slope_predictions"] = [dict(item) for item in slope_predictions]
    if prompt_meta is not None:
        settings["prompt_tokens"] = prompt_meta[0]
        settings["prompt_token_method"] = prompt_meta[1]
        settings["prompt_token_search"] = prompt_meta[2]
        settings["prompt_token_cold"] = prompt_meta[3]
    if dedicated is not None:
        settings["dedicated_mib"] = dedicated
    provenance: dict[str, Any] = {"experiment_spec": spec_rel, "run_id": run_id}
    if isinstance(preflight, dict):
        settings["adapter_instance"] = preflight["instance"]
        settings["adapter_match_dedicated_mib"] = preflight["dedicated_mib"]
        settings["adapter_match_nvidia_mib"] = preflight["nvidia_mib"]
        settings["preflight_shared_mib"] = preflight["shared_mib"]
        settings["preflight_driver_cuda"] = preflight["driver_cuda"]
        settings["log_source"] = preflight["log_source"]
        settings["exe_source"] = preflight["exe_source"]
        settings["config_flash_attention"] = preflight.get("flash_attention")
        settings["config_kv_cache_type"] = preflight.get("kv_cache_type")
        provenance["git_sha"] = preflight["git_sha"]
        provenance["clean_tree"] = preflight["clean_tree"] is True
    model = {
        "repo_or_tag": entry["model"],
        "revision_or_digest": entry["revision_or_digest"],
        "quant": quant or entry.get("quant") or UNRECORDED,
        "licence": entry.get("licence") or UNRECORDED,
    }
    if size_meta is not None:
        model["size"] = size_meta[0]
        model["size_vram"] = size_meta[1]
    latency = _blank_latency(decode)
    if decode_reason:
        latency["throughput_reason"] = decode_reason
    row = {
        "id": f"{spec['id']}/{entry['model']}/{run_id}",
        "task": "generate",
        "model": model,
        "engine": {"name": "ollama", "version": version},
        "device": "5090",
        "settings": settings,
        "quality": [],
        "latency": latency,
        "date": date,
        "repeats": 1,
        "provisional": True,
        "provenance": provenance,
        "notes": notes,
    }
    if size_meta is not None:
        row["gpu_resident"] = size_meta[2]
    if aborted:
        row["aborted"] = True
    stamp_family(row)
    validate_row(row)
    return row
