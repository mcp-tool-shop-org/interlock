"""Data models, log/env parsers, and OS/HTTP probing helpers for the Ollama supervisor."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from interlock.guards import GuardError, validate_loopback_http_url

URL_5090 = "http://127.0.0.1:11434"
URL_CPU = "http://127.0.0.1:11490"
LOCAL_PORTS = (11434, 11490)
SIGNIN_NOTE = "interlock does not sign in. A person has to start Ollama."
UNRECORDED = "unrecorded"

_PID_IN_SS = re.compile(r"pid=(\d+)")
_STATUS_5XX = re.compile(r"\b(?:status|http)\s+5\d\d\b")
_BACKEND_LINE = re.compile(r"load_backend: loaded CUDA backend from \S+")
_ENV_IN_LOG = re.compile(r"\b(OLLAMA_[A-Z0-9_]+|LLAMA_ARG_[A-Z0-9_]+)[=:]([^\s,\]]+)")
_CUDA_HEADER = re.compile(r"CUDA\s+(?:UMD\s+)?Version\s*:\s*([0-9]+\.[0-9]+)")
# A home directory, not a particular account. Receipts refuse the prefix.
_HOME_PREFIX = re.compile(
    r"(?i)(?:[A-Za-z]:[\\/]+Users[\\/]+[^\\/]+|[\\/]Users[\\/]+[^\\/]+|[\\/]home[\\/]+[^\\/]+)"
)

SERVE_RECORD_ENV = "INTERLOCK_OLLAMA_SERVE"
_OLD_ENV_WARNED: set[str] = set()


def read_project_env(name: str) -> str | None:
    """Read an ``INTERLOCK_*`` variable. ``SWITCHYARD_*`` still works for one release."""

    value = os.environ.get(name)
    if isinstance(value, str) and value.strip():
        return value
    if not name.startswith("INTERLOCK_"):
        return None
    old = "SWITCHYARD_" + name[len("INTERLOCK_") :]
    value = os.environ.get(old)
    if not isinstance(value, str) or not value.strip():
        return None
    if old not in _OLD_ENV_WARNED:
        _OLD_ENV_WARNED.add(old)
        print(f"warning: {old} is deprecated; set {name}", file=sys.stderr)
    return value


class SupervisorStop(Exception):
    """The run stops. The note is for a person."""


class RestartRefused(Exception):
    """A restart was asked for during a measurement, so nothing was stopped."""


@dataclass(frozen=True)
class SupervisorConfig:
    """The bounds. A run may pass its own; the defaults are the brief's."""

    health_timeout_s: float = 5.0
    down_failures: int = 3
    down_gap_s: float = 2.0
    restart_deadline_s: float = 60.0
    max_restarts: int = 2
    stop_timeout_s: float = 10.0
    stop_poll_s: float = 0.25


@dataclass(frozen=True)
class Health:
    ok: bool
    version: str | None
    error: str | None


@dataclass(frozen=True)
class ServeStart:
    """The start line recorded at run start and replayed exactly.

    ``env`` keeps ``OLLAMA_*`` and ``LLAMA_ARG_*`` only. ``library_path`` is
    the loaded ``ggml-cuda`` library whose sha256 is compared after a restart.
    """

    argv: tuple[str, ...]
    env: dict[str, str]
    log_path: str
    library_path: str = ""
    ggml_cuda_sha256: str = ""
    backend_line: str = ""


@dataclass(frozen=True)
class ServerFingerprint:
    """What the run recorded, and what a restart must still match."""

    version: str
    flash_attention: str
    kv_cache_type: str
    ggml_cuda_sha256: str
    backend_line: str
    baseline_mib: int | None = None
    model: str | None = None

    def serve_env(self, port: int) -> dict[str, str]:
        """Flash attention and the KV cache type, when the run recorded them."""

        env = {"OLLAMA_HOST": f"127.0.0.1:{int(port)}"}
        if _recorded(self.flash_attention):
            env["OLLAMA_FLASH_ATTENTION"] = self.flash_attention
        if _recorded(self.kv_cache_type):
            env["OLLAMA_KV_CACHE_TYPE"] = self.kv_cache_type
        return env


@dataclass(frozen=True)
class RestartRecord:
    when: str
    port: int
    why: str
    old_pid: int | None
    new_pid: int | None
    seconds_to_healthy: float | None
    version: str | None
    note: str | None = None
    checked_path: str | None = None

    def as_dict(self) -> dict:
        return {
            "when": self.when,
            "port": self.port,
            "why": self.why,
            "old_pid": self.old_pid,
            "new_pid": self.new_pid,
            "seconds_to_healthy": self.seconds_to_healthy,
            "version": self.version,
            "note": self.note,
            "checked_path": _receipt_path(self.checked_path),
        }


@dataclass(frozen=True)
class Decision:
    """``restarted`` carries a record. ``leave`` does not stop or start anything."""

    action: str
    record: RestartRecord | None = None
    note: str = ""


@dataclass(frozen=True)
class Process:
    """One row of a process table. Only a listening owner of the port is stopped."""

    pid: int
    name: str
    port: int | None
    listening: bool = False


@dataclass
class SupervisorSeams:
    """Every effect. Tests fill these in. The command uses :func:`real_seams`."""

    health_get: Callable[..., Any]
    processes: Callable[..., Any]
    stop: Callable[..., Any]
    spawn: Callable[..., Any]
    card_mib: Callable[..., Any]
    ps: Callable[..., Any]
    environment: Callable[..., Any]
    argv: Callable[..., Any]
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    now: Callable[[], str] | None = None
    wall: Callable[[], float] = time.time
    load_start: Callable[..., Any] | None = None
    process_env: Callable[..., Any] | None = None
    log_size: Callable[..., Any] | None = None
    log_segment: Callable[..., Any] | None = None
    listening: Callable[..., Any] | None = None
    executable: Callable[..., Any] | None = None
    localappdata: str | Callable[..., Any] | None = None
    platform: str | Callable[..., Any] | None = None
    force_stop: Callable[[int], Any] | None = None
    cleanup_child: Callable[[int], Any] | None = None

    def __post_init__(self) -> None:
        if self.now is None:
            self.now = _now


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _recorded(value: str | None) -> bool:
    return isinstance(value, str) and bool(value) and value != UNRECORDED


def _receipt_path(path: str | None) -> str | None:
    """The path a receipt may store. A home prefix becomes ``~``."""

    if not isinstance(path, str):
        return None
    return _HOME_PREFIX.sub("~", path)


def retry_budget(spec: dict) -> int:
    """How many times a failed step may be tried again. Unset means none."""

    value = spec.get("retry") if isinstance(spec, dict) else None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return 0
    return value


def failure_kind(error: str | None, *, status: int | None = None) -> str | None:
    """``transport``, ``timeout``, or ``server`` (a 5xx). Anything else is not a restart."""

    if isinstance(status, int) and not isinstance(status, bool) and 500 <= status <= 599:
        return "server"
    if not isinstance(error, str) or not error:
        return None
    text = error.lower()
    if "timed out" in text or "timeout" in text:
        return "timeout"
    if _STATUS_5XX.search(text) or "server error" in text:
        return "server"
    if (
        "the request was closed" in text
        or "connection refused" in text
        or "connection reset" in text
        or "unreachable" in text
        or "failed to establish" in text
    ):
        return "transport"
    return None


def port_of(url: str) -> int:
    parts = urlsplit(url)
    if parts.port not in LOCAL_PORTS:
        raise SupervisorStop(f"Ollama restart refuses {url}")
    return int(parts.port)


def owners(processes: list[Process], port: int) -> list[Process]:
    """Listeners on ``port``. A matching name that is not listening is not an owner."""

    return [
        row
        for row in processes
        if row.listening and row.port == port and isinstance(row.pid, int) and row.pid > 0
    ]


def ollama_env(raw: dict | None) -> dict[str, str]:
    """``OLLAMA_*`` and ``LLAMA_ARG_*`` only. Other variables are not replayed."""

    if not isinstance(raw, dict):
        return {}
    kept: dict[str, str] = {}
    for key, value in raw.items():
        name = str(key)
        if name.startswith("OLLAMA_") or name.startswith("LLAMA_ARG_"):
            kept[name] = "" if value is None else str(value)
    return kept


def environment_mismatch(
    recorded: ServerFingerprint,
    current: ServerFingerprint,
    *,
    check_backend: bool = True,
) -> str | None:
    """The field that moved, or None when the restart is still the same server."""

    pairs = [
        ("version", recorded.version, current.version),
        ("flash_attention", recorded.flash_attention, current.flash_attention),
        ("kv_cache_type", recorded.kv_cache_type, current.kv_cache_type),
        ("CUDA library sha", recorded.ggml_cuda_sha256, current.ggml_cuda_sha256),
    ]
    if check_backend:
        pairs.append(("backend line", recorded.backend_line, current.backend_line))
    for name, before, after in pairs:
        if before != after:
            return (
                f"the Ollama {name} changed across the restart ({before} to {after}); "
                "the run stops. A restart that changes the backend is not measurement-neutral."
            )
    return None


def model_listed(payload: object, model: str) -> bool:
    """True when ``/api/ps`` lists ``model``. An unreadable payload is not a listing."""

    if not isinstance(payload, dict):
        return False
    models = payload.get("models")
    if not isinstance(models, list):
        return False
    for item in models:
        if not isinstance(item, dict):
            continue
        name = item.get("name") or item.get("model")
        if isinstance(name, str) and (name == model or name.startswith(model + ":")):
            return True
    return False


def foreign_models(payload: object, model: str | None) -> list[str]:
    """Models ``/api/ps`` lists that are not this run's. An unreadable payload lists none."""

    if not isinstance(payload, dict):
        return []
    models = payload.get("models")
    if not isinstance(models, list):
        return []
    foreign: list[str] = []
    for item in models:
        name = ""
        if isinstance(item, str):
            name = item
        elif isinstance(item, dict):
            raw = item.get("name") or item.get("model") or ""
            name = raw if isinstance(raw, str) else ""
        if not name:
            continue
        if model and model_listed({"models": [item if isinstance(item, dict) else {"name": name}]}, model):
            continue
        foreign.append(name)
    return foreign


def backend_line_from_log(text: str | None) -> str:
    """The last ``load_backend`` line, or empty when the log does not have one."""

    if not isinstance(text, str) or not text:
        return ""
    found = _BACKEND_LINE.findall(text)
    return found[-1] if found else ""


def env_from_log(text: str | None) -> dict[str, str]:
    """``OLLAMA_*`` and ``LLAMA_ARG_*`` values written in a server log."""

    if not isinstance(text, str) or not text:
        return {}
    return dict(_ENV_IN_LOG.findall(text))


def log_byte_size(path: str) -> int:
    """Bytes in the server log. A missing log is empty, and the offset is zero."""

    if not isinstance(path, str) or not path.strip():
        return 0
    try:
        return Path(path).stat().st_size
    except FileNotFoundError:
        return 0


def read_log_from(path: str, offset: int) -> str:
    """The log text written at and after ``offset``. The offset is a byte count."""

    if not isinstance(path, str) or not path.strip():
        return ""
    start = offset if isinstance(offset, int) and not isinstance(offset, bool) and offset > 0 else 0
    try:
        with open(path, "rb") as handle:
            handle.seek(start)
            data = handle.read()
    except OSError:
        return ""
    return data.decode("utf-8", errors="replace")


def _unescape_log_value(value: str) -> str:
    """Go's quoted server-config line writes a backslash as two."""

    return value.replace("\\\\", "\\").replace('\\"', '"')


def _scan_go_bracketed(body: str, start: int) -> tuple[str, int]:
    depth = 1
    index = start + 1
    length = len(body)
    while index < length and depth:
        if body[index] == "[":
            depth += 1
        elif body[index] == "]":
            depth -= 1
            if depth == 0:
                break
        index += 1
    value = _unescape_log_value(body[start + 1 : index])
    if index < length and body[index] == "]":
        index += 1
    return value, index


def _starts_go_key(body: str, pos: int) -> bool:
    length = len(body)
    nxt = pos + 1
    while nxt < length and body[nxt].isspace():
        nxt += 1
    end = nxt
    while end < length and (body[end].isalnum() or body[end] == "_"):
        end += 1
    return end > nxt and end < length and body[end] == ":"


def _scan_go_bare(body: str, start: int) -> tuple[str, int]:
    index = start
    length = len(body)
    while index < length:
        if body[index].isspace() and _starts_go_key(body, index):
            break
        index += 1
    return _unescape_log_value(body[start:index].rstrip()), index


def _parse_go_map(body: str) -> dict[str, str]:
    """One Go ``map[k:v]`` body. A bracketed value may contain spaces."""

    found: dict[str, str] = {}
    index = 0
    length = len(body)
    while index < length:
        while index < length and body[index].isspace():
            index += 1
        if index >= length:
            break
        colon = body.find(":", index)
        if colon < 0:
            break
        key = body[index:colon]
        if not key or any(char.isspace() for char in key):
            break
        index = colon + 1
        if index < length and body[index] == "[":
            value, index = _scan_go_bracketed(body, index)
        else:
            value, index = _scan_go_bare(body, index)
        found[key] = value
    return found


def server_config_env(text: str | None) -> dict[str, str]:
    """``OLLAMA_*`` and ``LLAMA_ARG_*`` from the last ``server config`` line."""

    if not isinstance(text, str) or not text:
        return {}
    body = ""
    for line in text.splitlines():
        if 'msg="server config"' not in line:
            continue
        mark = 'env="map['
        start = line.find(mark)
        if start < 0:
            continue
        start += len(mark)
        end = line.rfind(']"')
        if end < start:
            continue
        body = line[start:end]
    if not body:
        return {}
    return ollama_env(_parse_go_map(body))


def _env_token(key: str, value: str | None) -> str | None:
    """Host values match with or without the ``http://`` scheme."""

    if value is None:
        return None
    if key == "OLLAMA_HOST":
        for prefix in ("http://", "https://"):
            if value.startswith(prefix):
                return value[len(prefix) :]
    return value


def ollama_env_mismatch(expected: dict, actual: dict, *, allow_extra: bool, across_restart: bool) -> str | None:
    """The first ``OLLAMA_*`` or ``LLAMA_ARG_*`` key that differs, or None."""

    left = ollama_env(expected)
    right = ollama_env(actual)
    for key in sorted(set(left) | set(right)):
        if allow_extra and key not in left:
            continue
        if _env_token(key, left.get(key)) == _env_token(key, right.get(key)):
            continue
        before = left.get(key)
        after = right.get(key)
        if across_restart:
            return (
                f"the Ollama environment changed across the restart ({key}: {before!r} to {after!r}); "
                "the run stops. A restart that changes the environment is not measurement-neutral."
            )
        return (
            f"the Ollama start record does not match the live server ({key}: {before!r} to {after!r}). "
            "This run makes no restarts."
        )
    return None


def file_sha256(path: str | Path) -> str:
    """Sha256 of a file. The caller catches a missing library."""

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _log_text(path: str) -> str:
    """The server log, or empty when it cannot be read. The path is local."""

    if not isinstance(path, str) or not path.strip():
        return ""
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _overlay_start(found: ServerFingerprint, start: ServeStart | None) -> ServerFingerprint:
    """Fill empty before-side fields from the start line. Never a stand-in for a later read."""

    if start is None:
        return found
    flash = (
        found.flash_attention
        if _recorded(found.flash_attention)
        else (start.env.get("OLLAMA_FLASH_ATTENTION") or found.flash_attention)
    )
    kv = (
        found.kv_cache_type
        if _recorded(found.kv_cache_type)
        else (start.env.get("OLLAMA_KV_CACHE_TYPE") or found.kv_cache_type)
    )
    sha = (
        found.ggml_cuda_sha256
        if _recorded(found.ggml_cuda_sha256)
        else (start.ggml_cuda_sha256 or found.ggml_cuda_sha256)
    )
    line = found.backend_line if _recorded(found.backend_line) else (start.backend_line or found.backend_line)
    return replace(
        found,
        flash_attention=flash or "",
        kv_cache_type=kv or "",
        ggml_cuda_sha256=sha or "",
        backend_line=line or "",
    )


def load_serve_start(path: str | Path | None = None) -> ServeStart | None:
    """The Publisher's start-line record. Unset means no record, and no restart."""

    chosen = path if path is not None else read_project_env(SERVE_RECORD_ENV)
    if not chosen:
        return None
    file = Path(chosen)
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    argv = data.get("argv")
    if not isinstance(argv, list) or not argv:
        return None
    return ServeStart(
        argv=tuple(str(part) for part in argv),
        env=ollama_env(data.get("env") if isinstance(data.get("env"), dict) else {}),
        log_path=str(data.get("log_path") or ""),
        library_path=str(data.get("library_path") or ""),
        ggml_cuda_sha256=str(data.get("ggml_cuda_sha256") or ""),
        backend_line=str(data.get("backend_line") or ""),
    )


def health(url: str, *, timeout: float = 5.0, get=None) -> Health:
    """Healthy when ``GET /api/version`` answers with a version inside ``timeout``."""

    if get is not None:
        getter = get
    else:
        sup_mod = sys.modules.get("interlock.ollama_supervisor")
        getter = getattr(sup_mod, "http_get_version", http_get_version) if sup_mod is not None else http_get_version
    try:
        status, payload, error = getter(url, timeout)
    except Exception as exc:
        return Health(False, None, str(exc) or "the version request failed")
    if error:
        return Health(False, None, error)
    if status != 200 or not isinstance(payload, dict):
        return Health(False, None, f"status {status}")
    version = payload.get("version")
    if not isinstance(version, str) or not version.strip():
        return Health(False, None, "the version response had no version")
    return Health(True, version.strip(), None)


def health_report(get=None, *, timeout: float = 5.0) -> tuple[str, bool]:
    """One line per local port. The bool is true when both answered."""

    lines = []
    ok = True
    for url in (URL_5090, URL_CPU):
        found = health(url, timeout=timeout, get=get)
        if found.ok:
            lines.append(f"{url} healthy {found.version}")
        else:
            ok = False
            lines.append(f"{url} down {found.error}")
    return "\n".join(lines) + "\n", ok


def restart_policy_lines(config: SupervisorConfig | None = None) -> list[str]:
    """What a dry-run says about restarts. Nothing is contacted."""

    chosen = config or SupervisorConfig()
    return [
        "ollama restart: between steps only, never during a measurement",
        f"ollama restart: at most {chosen.max_restarts} per run",
        f"ollama restart: health is GET /api/version within {chosen.health_timeout_s:g} s",
        (
            f"ollama restart: down is {chosen.down_failures} failed health checks, "
            f"{chosen.down_gap_s:g} s apart"
        ),
        (
            "ollama restart: a request past its deadline restarts only when health then fails "
            "or /api/ps shows no progress"
        ),
        "ollama restart: a slow request whose version answers and whose model is listed is left alone",
        "ollama restart: only 127.0.0.1:11434 is restarted; 11490 is reported and never stopped",
        "ollama restart: the grant, the heartbeat, and /api/ps are re-checked before anything is stopped",
        "ollama restart: the recorded start line is replayed, and the log is appended",
        "ollama restart: the CUDA library sha, the backend line written after the spawn, and the full OLLAMA_* set "
        "must match",
        "ollama restart: the first measured step after a restart stays out of the warm percentiles",
        "ollama restart: the tray app is not stopped unless it owns the port",
        f"ollama restart: wait up to {chosen.restart_deadline_s:g} s to become healthy, then the card must be back at "
        f"baseline",
        "ollama restart: interlock does not sign in",
    ]


def pids_from_windows(text: str) -> list[int]:
    """OwningProcess lines from ``Get-NetTCPConnection ... | Select-Object -ExpandProperty``."""

    found: list[int] = []
    for line in text.splitlines():
        token = line.strip()
        if token.isdigit():
            pid = int(token)
            if pid > 0 and pid not in found:
                found.append(pid)
    return found


def pids_from_ss(text: str) -> list[int]:
    """``pid=`` fields from ``ss -ltnp``."""

    found: list[int] = []
    for match in _PID_IN_SS.finditer(text):
        pid = int(match.group(1))
        if pid > 0 and pid not in found:
            found.append(pid)
    return found


def pids_from_psutil(port: int, module) -> list[int]:
    """Listen PIDs from a psutil-shaped module. The real module is not required."""

    found: list[int] = []
    try:
        connections = module.net_connections(kind="tcp")
    except Exception:
        return []
    for conn in connections:
        status = getattr(conn, "status", None)
        address = getattr(conn, "laddr", None)
        pid = getattr(conn, "pid", None)
        if status != "LISTEN" or address is None or not isinstance(pid, int) or pid <= 0:
            continue
        if getattr(address, "port", None) != port:
            continue
        if pid not in found:
            found.append(pid)
    return found


def listening_pids(port: int, *, run=None, platform: str | None = None, psutil_module=None) -> list[int]:
    """PIDs in Listen on ``port``."""

    system = platform or sys.platform
    number = int(port)
    if system == "win32":
        script = (
            "Get-NetTCPConnection -LocalPort "
            + str(number)
            + " | Where-Object { $_.RemotePort -eq 0 } | Select-Object -ExpandProperty OwningProcess"
        )
        text = _capture(run, ["powershell", "-NoProfile", "-Command", script])
        return pids_from_windows(text or "")
    text = _capture(run, ["ss", "-ltnp", f"sport = :{number}"])
    found = pids_from_ss(text or "")
    if found:
        return found
    module = psutil_module if psutil_module is not None else _load_psutil()
    return pids_from_psutil(number, module)


def _stop_already_gone(text: str) -> bool:
    low = text.lower()
    return "no such process" in low or "not found" in low


def stop_pid(pid: int, *, run=None, platform: str | None = None, force: bool = False) -> None:
    """Stop this pid. There is no name-based kill. Checks kill exit errors."""

    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        raise SupervisorStop("refusing to stop a process that is not a listening pid")
    system = platform or sys.platform
    if system == "win32":
        argv = ["taskkill", "/PID", str(pid), "/F", "/T"] if force else ["taskkill", "/PID", str(pid), "/F"]
    else:
        argv = ["kill", "-9", str(pid)] if force else ["kill", str(pid)]
    completed = _run(run, argv)
    if completed is None:
        raise SupervisorStop(f"failed to stop pid {pid}: kill command timed out or could not run")
    code = getattr(completed, "returncode", 1)
    if code != 0:
        stderr = getattr(completed, "stderr", "") or ""
        stdout = getattr(completed, "stdout", "") or ""
        detail = (stderr.strip() or stdout.strip() or f"exit {code}")
        if _stop_already_gone(detail):
            return
        raise SupervisorStop(f"failed to stop pid {pid}: {detail}")


def serve_argv(platform: str | None = None, *, localappdata: str | None = None) -> list[str]:
    """``ollama serve``. On Windows that is the per-user install. Never ``signin``."""

    system = platform or sys.platform
    if system == "win32":
        root = localappdata if localappdata is not None else os.environ.get("LOCALAPPDATA", "")
        exe = str(Path(root) / "Programs" / "Ollama" / "ollama.exe")
    else:
        exe = "ollama"
    return [exe, "serve"]


def executables_match(found: str, expected: str, *, platform: str) -> bool:
    """Whether ``found`` is the executable ``expected`` names."""

    if platform != "win32" and expected == Path(expected).name:
        return Path(found).name == expected
    left = str(Path(found).resolve())
    right = str(Path(expected).resolve())
    if platform == "win32":
        return left.replace("\\", "/").casefold() == right.replace("\\", "/").casefold()
    return left == right


def pid_executable(pid: int, psutil_module=None) -> str | None:
    """The executable path of ``pid``. A path that cannot be read is None."""

    module = psutil_module if psutil_module is not None else _load_psutil()
    try:
        path = module.Process(pid).exe()
    except Exception:
        return None
    if not isinstance(path, str) or not path.strip():
        return None
    return path


def terminate_process_handle(proc: Any, *, timeout_s: float = 5.0) -> None:
    """Terminate, escalate to kill if needed, and reap a spawned child handle."""

    if proc is None:
        return
    poll = getattr(proc, "poll", None)
    if callable(poll) and poll() is not None:
        wait = getattr(proc, "wait", None)
        if callable(wait):
            try:
                wait(timeout=timeout_s)
            except (OSError, TypeError, subprocess.TimeoutExpired):
                pass
        return
    for action_name in ("terminate", "kill"):
        action = getattr(proc, action_name, None)
        if callable(action):
            try:
                action()
            except OSError:
                pass
        wait = getattr(proc, "wait", None)
        if callable(wait):
            try:
                wait(timeout=timeout_s)
                return
            except subprocess.TimeoutExpired:
                continue
            except (OSError, TypeError):
                return
        return


def spawn_detached(
    argv: list[str],
    env: dict,
    log_path: str,
    *,
    popen=None,
    platform: str | None = None,
    on_spawn: Callable[[int, Any], None] | None = None,
) -> int:
    """Start ``argv`` in its own session, appending stdout and stderr to ``log_path``."""

    if any("signin" in str(part).lower() for part in argv):
        raise SupervisorStop(SIGNIN_NOTE)
    if not isinstance(log_path, str) or not log_path.strip():
        raise SupervisorStop("the recorded Ollama start line has no log file. " + SIGNIN_NOTE)
    try:
        handle = open(log_path, "a", encoding="utf-8")
    except OSError as exc:
        raise SupervisorStop(f"the Ollama log could not be opened ({exc}). " + SIGNIN_NOTE) from exc
    system = platform or sys.platform
    flags: dict[str, Any] = {"stdout": handle, "stderr": handle, "env": env}
    if system == "win32":
        flags["creationflags"] = getattr(subprocess, "DETACHED_PROCESS", 0x00000008) | getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200
        )
    else:
        flags["start_new_session"] = True
    launcher = popen or subprocess.Popen
    with handle:
        proc = launcher(list(argv), **flags)
    pid = getattr(proc, "pid", None)
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        terminate_process_handle(proc)
        raise SupervisorStop("ollama serve did not return a pid. " + SIGNIN_NOTE)
    if callable(on_spawn):
        on_spawn(pid, proc)
    return pid


def card_mib_from_text(text: str | None) -> int | None:
    """One nvidia-smi memory figure, in MiB."""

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


def read_card_mib(*, run=None) -> int | None:
    completed = _run(run, ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
    if completed is None or getattr(completed, "returncode", 1) != 0:
        return None
    return card_mib_from_text(getattr(completed, "stdout", None))


def read_cuda(*, run=None) -> str | None:
    completed = _run(run, ["nvidia-smi"])
    if completed is None or getattr(completed, "returncode", 1) != 0:
        return None
    text = getattr(completed, "stdout", None)
    if not isinstance(text, str):
        return None
    match = _CUDA_HEADER.search(text)
    return match.group(1) if match is not None else None


def http_get(url: str, path: str, timeout: float, *, connection=None):
    """GET one local path. A test passes ``connection`` and opens nothing."""

    try:
        parts = validate_loopback_http_url(url)
    except GuardError:
        return None, None, "Ollama health only opens local http"
    if not path.startswith("/"):
        return None, None, "Ollama health only opens local http"
    factory = connection or http.client.HTTPConnection
    host = parts.hostname or "127.0.0.1"
    conn = factory(host, parts.port or 80, timeout=timeout)
    try:
        conn.request("GET", path)
        response = conn.getresponse()
        status = getattr(response, "status", None)
        raw = response.read()
    except Exception as exc:
        return None, None, str(exc) or "the version request failed"
    finally:
        closer = getattr(conn, "close", None)
        if callable(closer):
            try:
                closer()
            except Exception:  # noqa: S110
                pass
    if not isinstance(raw, (bytes, bytearray)):
        return status, None, "the version response was not json"
    try:
        payload = json.loads(bytes(raw).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return status, None, "the version response was not json"
    if not isinstance(payload, dict):
        return status, None, "the version response was not an object"
    return status, payload, None


def http_get_version(url: str, timeout: float, *, connection=None):
    """``GET /api/version``. Only loopback."""

    return http_get(url, "/api/version", timeout, connection=connection)


def _load_psutil():
    import psutil

    return psutil


def environ_of(pid: int, module) -> dict | None:
    """``OLLAMA_*`` and ``LLAMA_ARG_*`` from a process table. A refused read is None."""

    try:
        env = module.Process(pid).environ()
    except Exception:
        return None
    if not isinstance(env, dict):
        return None
    return ollama_env(env)


def _capture(run, argv: list[str]) -> str | None:
    completed = _run(run, argv)
    if completed is None or getattr(completed, "returncode", 1) != 0:
        return None
    stdout = getattr(completed, "stdout", None)
    return stdout if isinstance(stdout, str) else None


def _run(run, argv: list[str]):
    runner = run or subprocess.run
    try:
        return runner(argv, capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None


def real_processes(*, run=None, platform: str | None = None, psutil_module=None) -> list[Process]:
    """Listeners on the two local ports. No other process is included."""

    rows = []
    for port in LOCAL_PORTS:
        for pid in listening_pids(port, run=run, platform=platform, psutil_module=psutil_module):
            rows.append(Process(pid=pid, name="ollama", port=port, listening=True))
    return rows
