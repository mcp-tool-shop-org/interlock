"""Preflight checks, Windows GPU counter pinning, log parsing, and VRAM sampler for fill-card runs."""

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

from interlock.adapters.ollama import url_for
from interlock.ollama_supervisor import read_project_env, server_config_env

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


class FillPreflightError(Exception):
    """A live sample failed before any load. ``record`` is what can still be written."""

    def __init__(self, message: str, record: dict | None = None) -> None:
        super().__init__(message)
        self.record = record


@dataclass
class FillSeams:
    """Readings the executor does not know how to take."""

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
    """The live default. A bare ``subprocess.run`` returns no stdout."""

    from interlock.harness.e4b import capture_run

    if not kwargs:
        return capture_run(args)
    kwargs.setdefault("capture_output", True)
    kwargs.setdefault("text", True)
    kwargs.setdefault("check", False)
    return subprocess.run(args, **kwargs)


def _run_real_preflight(
    spec: dict, repo: Path, run, read_counter, pinned: dict[str, str | None], seams: FillSeams
) -> dict:
    from interlock.harness.e4b import E4bError, capture_run, read_git
    from interlock.harness.e5 import ADAPTER_MATCH_TOLERANCE_MIB

    tolerance = spec.get("adapter_match_tolerance_mib")
    if tolerance != ADAPTER_MATCH_TOLERANCE_MIB:
        raise FillPreflightError("adapter_match_tolerance_mib is 512, a matching allowance, not the spill threshold")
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
    log_path = paths["log_path"]
    dll_path = paths["dll"]
    seams.server_log_path = log_path
    seams.server_log = lambda path=log_path: _read_text(path)
    seams.ggml_dll = lambda path=dll_path: path
    return record


def real_fill_seams(adapter, *, run=None, read_counter=None) -> FillSeams:
    """The command's seams. ``run`` and ``read_counter`` are test fakes."""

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

    seams = FillSeams(
        card_mib=lambda: parse_mib(_capture(run, MEMORY_ARGV)),
        shared_mib=lambda: _counter_mib(ADAPTER_SHARED),
        dedicated_mib=lambda: _counter_mib(ADAPTER_DEDICATED),
        ollama_version=lambda: _ollama_version(adapter),
        driver=lambda: first_line(_capture(run, DRIVER_ARGV)),
        cuda_backend=lambda: driver_cuda(_capture(run, NVIDIA_SMI_ARGV)),
        sleep=time.sleep,
        clock=time.monotonic,
        threaded=True,
    )
    seams.adapter_reading = read_adapter
    seams.server_log = lambda: _read_configured_log()
    seams.ggml_dll = lambda: _configured_dll()
    seams.runner_pid = lambda: _runner_pid(run)
    seams.bind_pin = lambda instance: pinned.__setitem__("instance", instance)
    seams.preflight = lambda spec, repo: _run_real_preflight(spec, repo, run, read_counter, pinned, seams)
    return seams


class CardSampler:
    """Peak card MiB while a window is in flight."""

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
            except Exception:  # noqa: S110  # pragma: no cover
                pass
            finally:
                self._firing = False
                self._abort_done.set()
        return value

    def wait_for_abort(self) -> None:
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
    return None if value < 0 else int(value)


def first_line(text: str | None) -> str | None:
    if not isinstance(text, str):
        return None
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[0] if len(lines) == 1 else None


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
    if isinstance(nvidia_mib, bool) or not isinstance(nvidia_mib, int):
        return None
    if isinstance(tolerance_mib, bool) or not isinstance(tolerance_mib, int) or tolerance_mib < 0:
        return None
    matches = []
    for name, cooked in dedicated:
        if not isinstance(name, str):
            continue
        mib = _cooked_mib(cooked)
        if mib is not None and abs(mib - nvidia_mib) <= tolerance_mib:
            matches.append(name)
    return matches


def match_adapter_instance(dedicated: list[tuple[str, float]], nvidia_mib: int, tolerance_mib: int = 0) -> str | None:
    matches = _adapters_within(dedicated, nvidia_mib, tolerance_mib)
    return matches[0] if matches is not None and len(matches) == 1 else None


def pin_failure(dedicated: list[tuple[str, float]], nvidia_mib: int, tolerance_mib: int) -> str | None:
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
    return found[0] if len(found) == 1 else None


def adapter_usage(
    dedicated: list[tuple[str, float]], shared: list[tuple[str, float]], nvidia_mib: int
) -> tuple[str, int, int] | None:
    instance = match_adapter_instance(dedicated, nvidia_mib)
    if instance is None:
        return None
    shared_mib = _instance_mib(shared, instance)
    dedicated_mib = _instance_mib(dedicated, instance)
    if shared_mib is None or dedicated_mib is None:
        return None
    return instance, shared_mib, dedicated_mib


def window_delta(before, after) -> tuple[int | None, int | None, int | None]:
    if before is None or after is None or before[0] != after[0]:
        return None, None, None
    dedicated_delta = None
    if before[2] is not None and after[2] is not None:
        dedicated_delta = after[2] - before[2]
    return after[1], before[1], dedicated_delta


def driver_cuda(text: str | None) -> str | None:
    if not isinstance(text, str):
        return None
    match = _CUDA_HEADER.search(text)
    return f"driver {match.group(1)}" if match is not None else None


def runner_pid(lines: list[str]) -> int | None:
    found: list[int] = []
    for line in lines:
        if not isinstance(line, str):
            continue
        parts = line.split()
        if len(parts) < 3 or not parts[0].isdigit() or parts[2].lower() != "llama-server.exe":
            continue
        pid = int(parts[0])
        if pid not in found:
            found.append(pid)
    return found[0] if len(found) == 1 else None


def facts_from_log(text: str | None) -> dict[str, str | None]:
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
    env = dict(_ENV_IN_LOG.findall(config_lines[-1])) if config_lines else {}

    def take(key: str) -> str:
        value = env.get(key)
        return value.strip() if isinstance(value, str) and value.strip() else UNRECORDED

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
    return value.strip() if isinstance(value, str) and value.strip() else "unset"


def _host_is_11434(value) -> bool:
    if not isinstance(value, str):
        return False
    token = value.strip()
    lowered = token.lower()
    for prefix in ("http://", "https://"):
        if lowered.startswith(prefix):
            token = token[len(prefix) :]
            break
    return token.rstrip("/") == _HOST_11434


def config_facts(text: str | None) -> dict:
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
    for kind, label in (("model", "CUDA_Host model"), ("compute", "CUDA_Host compute"), ("output", "CUDA_Host output")):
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
        "cuda_host_sum_mib": (
            round(sum(buffers[kind] for kind in ("model", "compute", "output")), 2) if present else None
        ),
        "reason": None if not missing else "the first load did not record " + ", ".join(missing),
    }


def install_relative(path: str) -> str:
    text = path.replace("/", "\\")
    marker = text.lower().find("\\lib\\ollama\\")
    return text[marker + 1 :] if marker >= 0 else text.rsplit("\\", 1)[-1]


def log_redirect(command: str | None) -> str | None:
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
    try:
        completed = run(["powershell", "-NoProfile", "-Command", _LISTENER_PARENT_SCRIPT])
    except (OSError, subprocess.TimeoutExpired):
        return None
    if getattr(completed, "returncode", 0) not in (0, None) and not isinstance(completed, str):
        return None
    return log_redirect(_command_stdout(completed))


def ggml_cuda_sha256(path: str | None) -> tuple[str, str | None]:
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
    return exe.strip() if isinstance(exe, str) and exe.strip() else None


def resolve_fill_paths(run) -> dict:
    from interlock.harness.ollama_serve import cuda_dll

    log_override = read_project_env(LOG_ENV)
    if isinstance(log_override, str) and log_override.strip():
        log_path: str | None = log_override.strip()
        log_source: str | None = "INTERLOCK_OLLAMA_LOG"
    else:
        log_path = listener_log(run)
        log_source = "listener-parent" if log_path else None
    exe_override = read_project_env(EXE_ENV)
    if isinstance(exe_override, str) and exe_override.strip():
        exe: str | None = exe_override.strip()
        exe_source: str | None = "INTERLOCK_OLLAMA_EXE"
    else:
        exe = listener_exe(run)
        exe_source = "listener"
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
    return None if text is None else runner_pid(text.splitlines())


def _optional_reader(seams, name: str):
    reader = getattr(seams, name, None)
    if not callable(reader):
        return None
    try:
        return reader()
    except Exception:
        return None


def _optional_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _window_readings(seams):
    reader = getattr(seams, "adapter_reading", None)
    if callable(reader):
        try:
            return reader()
        except Exception:
            return None
    shared = _optional_int(seams.shared_mib())
    dedicated = _optional_int(seams.dedicated_mib())
    return None if shared is None else ("seam", shared, dedicated)


def _ollama_version(adapter) -> str | None:
    try:
        payload = adapter.transport("GET", f"{url_for('5090')}/api/version", None)
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    version = payload.get("version")
    return version.strip() if isinstance(version, str) and version.strip() else None
