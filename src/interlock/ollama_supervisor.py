"""Restart a hung local Ollama between steps.

Health is ``GET /api/version`` on ``127.0.0.1:11434`` (the 5090) and
``127.0.0.1:11490`` (CPU only). A restart runs only after a step has
ended, and only when that step failed with a transport error, a timeout
that is a real hang, or a 5xx while the server is down.

Tests pass fakes. The command's seams are the only ones that can spawn
a process, and a test never calls them.
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlsplit

from interlock.guards import (
    NO_WATCHDOG,
    GuardError,
    WatchdogOptOut,
    require_grant,
    require_heartbeat,
)
from interlock.ollama_probe import (
    _BACKEND_LINE,
    _CUDA_HEADER,
    _ENV_IN_LOG,
    _HOME_PREFIX,
    _OLD_ENV_WARNED,
    _PID_IN_SS,
    _STATUS_5XX,
    LOCAL_PORTS,
    SERVE_RECORD_ENV,
    SIGNIN_NOTE,
    UNRECORDED,
    URL_5090,
    URL_CPU,
    Decision,
    Health,
    RestartRecord,
    RestartRefused,
    ServerFingerprint,
    ServeStart,
    SupervisorConfig,
    SupervisorSeams,
    SupervisorStop,
    _capture,
    _env_token,
    _load_psutil,
    _log_text,
    _now,
    _overlay_start,
    _parse_go_map,
    _receipt_path,
    _recorded,
    _run,
    _unescape_log_value,
    backend_line_from_log,
    card_mib_from_text,
    env_from_log,
    environ_of,
    environment_mismatch,
    executables_match,
    failure_kind,
    file_sha256,
    foreign_models,
    health,
    health_report,
    http_get,
    http_get_version,
    listening_pids,
    load_serve_start,
    log_byte_size,
    model_listed,
    ollama_env,
    ollama_env_mismatch,
    owners,
    pid_executable,
    pids_from_psutil,
    pids_from_ss,
    pids_from_windows,
    port_of,
    read_card_mib,
    read_cuda,
    read_log_from,
    read_project_env,
    real_processes,
    restart_policy_lines,
    retry_budget,
    serve_argv,
    server_config_env,
    spawn_detached,
    stop_pid,
    terminate_process_handle,
)
from interlock.ollama_probe import (
    Process as Process,
)

# Keep re-exported private helpers referenced for callers and static linters.
_PROBE_REEXPORTS = (
    _BACKEND_LINE,
    _CUDA_HEADER,
    _ENV_IN_LOG,
    _HOME_PREFIX,
    _OLD_ENV_WARNED,
    _PID_IN_SS,
    _STATUS_5XX,
    LOCAL_PORTS,
    SERVE_RECORD_ENV,
    UNRECORDED,
    URL_5090,
    URL_CPU,
    _capture,
    _env_token,
    _parse_go_map,
    _recorded,
    _run,
    _unescape_log_value,
    card_mib_from_text,
    failure_kind,
    health_report,
    pids_from_psutil,
    pids_from_ss,
    pids_from_windows,
    read_cuda,
    read_project_env,
    restart_policy_lines,
    retry_budget,
)


class OllamaSupervisor:
    """Hang detection and the restart. Effects go through :class:`SupervisorSeams`."""

    def __init__(
        self,
        seams: SupervisorSeams,
        fingerprint: ServerFingerprint | None = None,
        config: SupervisorConfig | None = None,
        *,
        grant: str | None = None,
        heartbeat: Path | str | WatchdogOptOut | None = None,
        start: ServeStart | None = None,
    ) -> None:
        self.seams = seams
        self.config = config or SupervisorConfig()
        self._recorded = fingerprint
        self.restarts: list[RestartRecord] = []
        self._open = False
        self._epoch = 0
        self._cold_after = False
        self.grant = grant
        self.heartbeat: Path | WatchdogOptOut | None
        if heartbeat is None or heartbeat is NO_WATCHDOG:
            self.heartbeat = heartbeat
        elif isinstance(heartbeat, (Path, str)):
            self.heartbeat = Path(heartbeat)
        else:
            self.heartbeat = heartbeat
        self.start = start
        self._env_checked = False
        self._restarts_disabled: str | None = None
        self._measured_env: dict | None = None
        self._measured_from_process = False
        self.log_offset: int | None = None
        self._backend_pending = False
        self._segment_env: dict | None = None
        self._checked_path: str | None = None

    @property
    def recorded(self) -> ServerFingerprint | None:
        return self._recorded

    def remember(self, fingerprint: ServerFingerprint, *, replace: bool = False) -> None:
        """Keep the first fingerprint, unless the caller has a fuller one."""

        if self._recorded is None or replace:
            self._recorded = fingerprint

    @property
    def restarts_disabled(self) -> str | None:
        """Why this run must not restart, or None when the record matches the live server."""

        return self._restarts_disabled

    @property
    def backend_pending(self) -> bool:
        """True when the new log segment has no ``load_backend`` line yet."""

        return self._backend_pending

    def prime(self, url: str) -> None:
        """Record the server once, before a step. A down server stays unrecorded."""

        self._ensure_start()
        self.check_start_record(url)
        if self._recorded is not None:
            return
        try:
            found = self.seams.environment(url)
        except Exception:
            return
        if not isinstance(found, ServerFingerprint) or not found.version:
            return
        self._recorded = _overlay_start(found, self.start)

    def consume_cold_after_restart(self) -> bool:
        """True once, for the next kept sample after a restart that came back."""

        if not self._cold_after:
            return False
        self._cold_after = False
        return True

    def _ensure_start(self) -> ServeStart | None:
        """Load the start line the first time a restart or a prime needs it."""

        if self.start is not None:
            return self.start
        loader = getattr(self.seams, "load_start", None)
        if not callable(loader):
            return None
        try:
            found = loader()
        except Exception:
            return None
        if isinstance(found, ServeStart):
            self.start = found
        return self.start

    def check_start_record(self, url: str) -> str | None:
        """Compare the start record with the live server. Once per run."""

        self._compare_record(url)
        return self._restarts_disabled

    def confirm_backend(self) -> None:
        """The ``load_backend`` line in the log segment written after the spawn."""

        if not self._backend_pending:
            return
        segment = self._segment_text()
        line = backend_line_from_log(segment or "")
        expected = "" if self._recorded is None else self._recorded.backend_line
        self._backend_pending = False
        if not line:
            raise SupervisorStop(
                "the new server log has no load_backend line after the first model load; "
                "the run stops. The line from before the restart is not a match."
            )
        if line != expected:
            raise SupervisorStop(
                f"the Ollama backend line changed across the restart ({expected} to {line}); "
                "the run stops. A restart that changes the backend is not measurement-neutral."
            )

    def _compare_record(self, url: str) -> None:
        if self._env_checked:
            return
        self._ensure_start()
        if self.start is None:
            return
        self._env_checked = True
        live, from_process = self._live_env(url)
        if live is None:
            self._restarts_disabled = (
                "the live Ollama environment could not be read, so this run makes no restarts. "
                + SIGNIN_NOTE
            )
            return
        self._measured_env = live
        self._measured_from_process = from_process
        mismatch = ollama_env_mismatch(
            self.start.env,
            live,
            allow_extra=False,
            across_restart=False,
        )
        if mismatch:
            self._restarts_disabled = mismatch

    def _live_env(self, url: str) -> tuple[dict | None, bool]:
        """The live ``OLLAMA_*`` set, and whether it came from the process."""

        reader = getattr(self.seams, "process_env", None)
        if callable(reader):
            try:
                found = reader(url)
            except Exception:
                found = None
            if isinstance(found, dict):
                return ollama_env(found), True
        text = self._whole_log()
        if text:
            logged = server_config_env(text)
            if logged:
                return logged, False
        return None, False

    def _whole_log(self) -> str | None:
        if self.start is None:
            return None
        return self._read_segment(0)

    def _segment_text(self) -> str | None:
        if self.log_offset is None:
            return None
        return self._read_segment(self.log_offset)

    def _read_segment(self, offset: int) -> str | None:
        """None when this seam has no log reader. An empty string is an empty segment."""

        if self.start is None or not isinstance(self.start.log_path, str) or not self.start.log_path.strip():
            return None
        reader = getattr(self.seams, "log_segment", None)
        if not callable(reader):
            return None
        try:
            text = reader(self.start.log_path, offset)
        except Exception:
            return None
        if not isinstance(text, str):
            return None
        return text

    def _note_offset(self) -> int | None:
        """Bytes in the log before the spawn. None when there is no log seam."""

        sizer = getattr(self.seams, "log_size", None)
        if not callable(sizer) or self.start is None:
            return None
        try:
            size = sizer(self.start.log_path)
        except Exception:
            return None
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            return None
        return size

    def _post_restart_fingerprint(self, url: str) -> ServerFingerprint | None:
        """The server after the restart. The log read is the new segment only."""

        try:
            current = self.seams.environment(url)
        except Exception:
            return None
        if not isinstance(current, ServerFingerprint):
            return None
        self._segment_env = None
        self._backend_pending = False
        if self.log_offset is None:
            if callable(getattr(self.seams, "log_size", None)):
                return None
            return current
        segment = self._segment_text()
        if segment is None:
            return current
        logged = server_config_env(segment)
        self._segment_env = logged
        line = backend_line_from_log(segment)
        flash = logged.get("OLLAMA_FLASH_ATTENTION", "")
        kv = logged.get("OLLAMA_KV_CACHE_TYPE", "")
        if not line:
            self._backend_pending = True
            line = ""
        return replace(
            current,
            flash_attention=flash,
            kv_cache_type=kv,
            backend_line=line,
        )

    def _admit(self, url: str, model: str | None, *, hung: bool) -> None:
        """Grant, heartbeat, and ``/api/ps``, the same checks as admission."""

        try:
            require_grant(self.grant, uses_5090=True)
        except GuardError as exc:
            raise SupervisorStop(str(exc)) from exc
        wall = self.seams.wall if callable(getattr(self.seams, "wall", None)) else time.time
        try:
            require_heartbeat(self.heartbeat, float(wall()))
        except GuardError as exc:
            raise SupervisorStop(str(exc)) from exc
        readable = True
        try:
            payload = self.seams.ps(url)
        except Exception:
            payload = None
            readable = False
        if payload is None:
            readable = False
        if hung and not readable:
            found = self._once(url)
            if found.ok:
                raise SupervisorStop(
                    "/api/ps is unreadable while the server still answers; "
                    "a restart during a hang is refused"
                )
        foreign = foreign_models(payload, model)
        if foreign:
            listed = ", ".join(foreign)
            raise SupervisorStop(
                f"/api/ps lists {listed}, which is not this run's model; "
                "a restart that would drop another session is refused"
            )

    def begin_measurement(self) -> int:
        if self._open:
            raise RestartRefused("a measurement is already open")
        self._open = True
        return self._epoch

    def end_measurement(self) -> None:
        self._open = False

    def sample_stands(self, epoch: int) -> bool:
        """A sample from ``epoch`` stands only when no restart has happened since."""

        return epoch == self._epoch

    def keep_sample(self, epoch: int, sample: dict) -> dict | None:
        """None when a restart has happened since ``epoch``. The caller has ended the step."""

        if not self.sample_stands(epoch):
            return None
        self.confirm_backend()
        return sample

    def server_is_down(self, url: str) -> bool:
        """True when health fails ``down_failures`` times in a row."""

        misses = 0
        while misses < self.config.down_failures:
            if self._once(url).ok:
                return False
            misses += 1
            if misses < self.config.down_failures:
                self.seams.sleep(self.config.down_gap_s)
        return True

    def request_is_hung(self, url: str, model: str) -> bool:
        """The generate already passed its deadline."""

        found = self._once(url)
        return not (found.ok and self._listed(url, model))

    def after_failure(self, url: str, *, model: str, kind: str) -> Decision:
        """Between steps. Raises :class:`RestartRefused` if a measurement is open."""

        if self._open:
            raise RestartRefused("a measurement is open; restart waits until the step has ended")
        if kind == "timeout":
            if not self.request_is_hung(url, model):
                return Decision(
                    "leave",
                    note="the request is slow and the server is healthy; it is not restarted",
                )
            why = "hung"
        elif kind in ("transport", "server"):
            if not self.server_is_down(url):
                return Decision("leave", note="the server answered /api/version; it is not restarted")
            why = "down"
        else:
            return Decision("leave", note="the failure is not a transport, a timeout, or a 5xx")
        record = self._restart(url, why, model)
        return Decision("restarted", record=record)

    def _once(self, url: str) -> Health:
        return health(url, timeout=self.config.health_timeout_s, get=self.seams.health_get)

    def _listed(self, url: str, model: str) -> bool:
        try:
            payload = self.seams.ps(url)
        except Exception:
            return False
        return model_listed(payload, model)

    def _listening_ids(self, port: int) -> list[int]:
        """Distinct listening pids on ``port``. A seam asks that port only."""

        ask = getattr(self.seams, "listening", None)
        if callable(ask):
            raw = ask(port)
        else:
            raw = [row.pid for row in owners(list(self.seams.processes()), port)]
        found: list[int] = []
        for pid in raw or []:
            if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0 or pid in found:
                continue
            found.append(pid)
        return found

    def _install_exe(self) -> str:
        platform = getattr(self.seams, "platform", None) or sys.platform
        local = getattr(self.seams, "localappdata", None)
        if platform == "win32":
            return serve_argv("win32", localappdata=local if isinstance(local, str) else None)[0]
        return serve_argv(str(platform))[0]

    def _one_listener(self, port: int) -> tuple[int, str]:
        """The one pid this restart may stop, and the path that was checked."""

        pids = self._listening_ids(port)
        if len(pids) != 1:
            listed = ", ".join(str(pid) for pid in pids) if pids else "none"
            raise SupervisorStop(
                f"refusing to stop: port {port} has {len(pids)} listening pids ({listed})"
            )
        pid = pids[0]
        read = getattr(self.seams, "executable", None)
        path = None
        if callable(read):
            try:
                path = read(pid)
            except Exception:
                path = None
        if not isinstance(path, str) or not path.strip():
            raise SupervisorStop(f"refusing to stop pid {pid}: its executable path could not be read")
        platform = getattr(self.seams, "platform", None) or sys.platform
        if not executables_match(path, self._install_exe(), platform=str(platform)):
            raise SupervisorStop(
                f"refusing to stop pid {pid}: {_receipt_path(path)} is not the Ollama install"
            )
        return pid, path

    def _preflight_restart(self, url: str, why: str, model: str | None) -> tuple[int, ServeStart, list[str]]:
        port = port_of(url)
        if port == 11490:
            raise SupervisorStop(
                "Ollama on port 11490 is not restarted. It is the CPU indexer, and no grant covers it."
            )
        if self._recorded is None:
            raise SupervisorStop(
                "the run has no recorded Ollama environment, so a restart would not be "
                "measurement-neutral. " + SIGNIN_NOTE
            )
        start = self._ensure_start()
        if start is None:
            raise SupervisorStop(
                "the run has no recorded Ollama start line, so a restart would not replay it. "
                + SIGNIN_NOTE
            )
        self._compare_record(url)
        if self._restarts_disabled:
            raise SupervisorStop(self._restarts_disabled)
        self._admit(url, model, hung=(why == "hung"))
        argv = list(start.argv)
        if any("signin" in str(part).lower() for part in argv):
            raise SupervisorStop(SIGNIN_NOTE)
        if not isinstance(start.log_path, str) or not start.log_path.strip():
            raise SupervisorStop("the recorded Ollama start line has no log file. " + SIGNIN_NOTE)
        if len(self.restarts) >= self.config.max_restarts:
            raise SupervisorStop(f"restart cap of {self.config.max_restarts} reached; the run stops")
        return port, start, argv

    def _spawn_new_server(
        self, url: str, why: str, old_pids: list[int], start: ServeStart, argv: list[str], started: float
    ) -> int:
        try:
            new_pid = self.seams.spawn(argv, dict(start.env), start.log_path)
        except SupervisorStop as exc:
            self._fail(url, why, old_pids, None, started, None, str(exc))
        if not isinstance(new_pid, int) or isinstance(new_pid, bool) or new_pid <= 0:
            self._fail(url, why, old_pids, None, started, None, "ollama serve did not return a pid. " + SIGNIN_NOTE)
        if new_pid in old_pids:
            self._fail(
                url,
                why,
                old_pids,
                new_pid,
                started,
                None,
                "the process that owned the port is still the one that came back; the run stops",
            )
        assert isinstance(new_pid, int)  # noqa: S101
        return new_pid

    def _verify_post_restart(
        self,
        url: str,
        port: int,
        why: str,
        old_pids: list[int],
        new_pid: int,
        started: float,
        healthy_at: float,
        version,
    ) -> RestartRecord:
        baseline_note = self._baseline_note()
        if baseline_note:
            self._cleanup_spawned(new_pid, old_pids)
            self._commit(port, why, old_pids, new_pid, started, healthy_at, version, baseline_note)
            raise SupervisorStop(baseline_note)
        current = self._post_restart_fingerprint(url)
        if not isinstance(current, ServerFingerprint):
            unread = callable(getattr(self.seams, "log_size", None)) and self.log_offset is None
            self._fail(
                url,
                why,
                old_pids,
                new_pid,
                started,
                version,
                (
                    "the Ollama log size could not be read, so the new segment is unknown; "
                    "the run stops. The log from before the restart is not a match."
                    if unread
                    else "the Ollama environment could not be read after the restart; the run stops"
                ),
            )
        assert self._recorded is not None and isinstance(current, ServerFingerprint)  # noqa: S101
        mismatch = environment_mismatch(self._recorded, current, check_backend=not self._backend_pending)
        if mismatch is None and self._segment_env is not None and self._measured_env is not None:
            mismatch = ollama_env_mismatch(
                self._measured_env,
                self._segment_env,
                allow_extra=self._measured_from_process,
                across_restart=True,
            )
        record = self._commit(port, why, old_pids, new_pid, started, healthy_at, version, mismatch)
        if mismatch:
            self._cleanup_spawned(new_pid, old_pids)
            raise SupervisorStop(mismatch)
        self._cold_after = True
        return record

    def _stop_listener(self, port: int, pid: int) -> None:
        self.seams.stop(pid)
        if not self._listening_ids(port):
            return
        started = float(self.seams.clock())
        timeout_s = max(0.0, float(self.config.stop_timeout_s))
        escalate_at = started + (timeout_s / 2.0)
        deadline = started + timeout_s
        escalated = False
        while True:
            remaining = self._listening_ids(port)
            if not remaining:
                return
            now = float(self.seams.clock())
            if not escalated and pid in remaining and now >= escalate_at:
                escalated = True
                escalator = getattr(self.seams, "force_stop", None)
                if callable(escalator):
                    escalator(pid)
                else:
                    self.seams.stop(pid)
                if not self._listening_ids(port):
                    return
            if now >= deadline:
                listed = ", ".join(str(item) for item in remaining)
                raise SupervisorStop(
                    f"port {port} did not clear within {timeout_s:g} s after stopping pid {pid} "
                    f"(still listening: {listed}); refusing to spawn a replacement"
                )
            step = min(max(0.0, float(self.config.stop_poll_s)), max(0.0, deadline - now))
            self.seams.sleep(step if step > 0 else max(0.01, float(self.config.stop_poll_s)))

    def _cleanup_spawned(self, new_pid: int | None, old_pids: list[int]) -> None:
        if new_pid is None or new_pid in old_pids:
            return
        cleaner = getattr(self.seams, "cleanup_child", None)
        if callable(cleaner):
            try:
                cleaner(new_pid)
            except (SupervisorStop, OSError):
                pass
            return
        escalator = getattr(self.seams, "force_stop", None)
        stopper = escalator if callable(escalator) else self.seams.stop
        try:
            stopper(new_pid)
        except (SupervisorStop, OSError):
            pass

    def _restart(self, url: str, why: str, model: str | None = None) -> RestartRecord:
        self._checked_path = None
        port, start, argv = self._preflight_restart(url, why, model)
        pid, checked = self._one_listener(port)
        self._checked_path = checked
        self._stop_listener(port, pid)
        old_pids = [pid]
        started = float(self.seams.clock())
        self.log_offset = self._note_offset()
        new_pid = self._spawn_new_server(url, why, old_pids, start, argv, started)
        version, healthy_at = self._wait_until_healthy(url, why, old_pids, new_pid, started)
        if new_pid not in self._listening_ids(port):
            self._fail(
                url,
                why,
                old_pids,
                new_pid,
                started,
                version,
                "the new server is not the process listening on the port; the run stops",
            )
        return self._verify_post_restart(url, port, why, old_pids, new_pid, started, healthy_at, version)

    def _wait_until_healthy(
        self, url: str, why: str, old_pids: list[int], new_pid: int, started: float
    ) -> tuple[str | None, float]:
        deadline = started + self.config.restart_deadline_s
        while True:
            found = self._once(url)
            if found.ok:
                return found.version, float(self.seams.clock())
            if float(self.seams.clock()) >= deadline:
                self._fail(
                    url,
                    why,
                    old_pids,
                    new_pid,
                    started,
                    None,
                    (
                        f"Ollama on port {port_of(url)} did not come back within "
                        f"{self.config.restart_deadline_s:g} s. {SIGNIN_NOTE}"
                    ),
                )
            self.seams.sleep(self.config.down_gap_s)

    def _baseline_note(self) -> str | None:
        baseline = None if self._recorded is None else self._recorded.baseline_mib
        try:
            reading = self.seams.card_mib()
        except Exception:
            reading = None
        if baseline is None or not isinstance(reading, int) or isinstance(reading, bool) or reading > baseline:
            return "the card did not return to its baseline; the run stops before the next load"
        return None

    def _commit(self, port, why, old_pids, new_pid, started, healthy_at, version, note) -> RestartRecord:
        seconds = None if healthy_at is None else healthy_at - started
        now_fn = self.seams.now or _now
        record = RestartRecord(
            when=now_fn(),
            port=port,
            why=why,
            old_pid=old_pids[0] if old_pids else None,
            new_pid=new_pid,
            seconds_to_healthy=seconds,
            version=version,
            note=note,
            checked_path=self._checked_path,
        )
        self.restarts.append(record)
        self._epoch += 1
        return record

    def _fail(self, url, why, old_pids, new_pid, started, version, note) -> None:
        self._cleanup_spawned(new_pid, old_pids)
        self._commit(port_of(url), why, old_pids, new_pid, started, None, version, note)
        raise SupervisorStop(note)


def _real_spawn_detached(
    argv: list[str], env: dict, log_path: str, *, popen, system: str, spawned_procs: dict[int, object] | None = None
) -> int:
    base = {
        key: value
        for key, value in os.environ.items()
        if not str(key).startswith("OLLAMA_") and not str(key).startswith("LLAMA_ARG_")
    }
    base.update(env)
    recorder = (lambda pid, proc: spawned_procs.__setitem__(pid, proc)) if spawned_procs is not None else None
    return spawn_detached(argv, base, log_path, popen=popen, platform=system, on_spawn=recorder)


def _real_cleanup_child(pid: int, *, spawned_procs: dict[int, object], run, system: str) -> None:
    proc = spawned_procs.pop(pid, None)
    if proc is not None:
        terminate_process_handle(proc)
        poll = getattr(proc, "poll", None)
        if callable(poll) and poll() is not None:
            return
    stop_pid(pid, run=run, platform=system, force=True)


def _real_environment(url: str, *, health_get, run) -> ServerFingerprint:
    found = health(url, get=health_get)
    try:
        start = load_serve_start()
    except Exception:
        start = None
    sha = ""
    flash = ""
    kv = ""
    line = ""
    if isinstance(start, ServeStart):
        if start.library_path:
            try:
                sha = file_sha256(start.library_path)
            except OSError:
                sha = ""
        text = _log_text(start.log_path)
        line = backend_line_from_log(text)
        logged = env_from_log(text)
        flash = logged.get("OLLAMA_FLASH_ATTENTION", "")
        kv = logged.get("OLLAMA_KV_CACHE_TYPE", "")
    return ServerFingerprint(
        version=found.version or "",
        flash_attention=flash,
        kv_cache_type=kv,
        ggml_cuda_sha256=sha,
        backend_line=line,
        baseline_mib=read_card_mib(run=run),
    )


def _real_ps(url: str, *, connection):
    status, payload, error = http_get(url, "/api/ps", 5.0, connection=connection)
    if error or status != 200:
        return None
    return payload


def _real_listening(port: int, *, run, system: str) -> list[int]:
    if int(port) == 11490:
        raise SupervisorStop(
            "Ollama on port 11490 is not restarted. It is the CPU indexer, and no grant covers it."
        )
    return listening_pids(int(port), run=run, platform=system)


def _real_process_env(url: str, *, run, system: str):
    if run is not None:
        return None
    parts = urlsplit(url)
    if parts.port is None:
        return None
    pids = listening_pids(parts.port, platform=system)
    if not pids:
        return None
    return environ_of(pids[0], _load_psutil())


def real_seams(*, run=None, platform: str | None = None, popen=None, connection=None) -> SupervisorSeams:
    """The command's seams. Building them does not spawn, kill, or open a socket."""

    system = platform or sys.platform
    spawned_procs: dict[int, object] = {}

    def health_get(url: str, timeout: float):
        return http_get_version(url, timeout, connection=connection)

    return SupervisorSeams(
        health_get=health_get,
        processes=lambda: real_processes(run=run, platform=system),
        stop=lambda pid: stop_pid(pid, run=run, platform=system),
        spawn=lambda argv, env, log_path: _real_spawn_detached(
            argv, env, log_path, popen=popen, system=system, spawned_procs=spawned_procs
        ),
        card_mib=lambda: read_card_mib(run=run),
        ps=lambda url: _real_ps(url, connection=connection),
        environment=lambda url: _real_environment(url, health_get=health_get, run=run),
        argv=lambda: serve_argv(system),
        load_start=load_serve_start,
        process_env=lambda url: _real_process_env(url, run=run, system=system),
        log_size=log_byte_size,
        log_segment=read_log_from,
        listening=lambda port: _real_listening(port, run=run, system=system),
        executable=pid_executable,
        localappdata=os.environ.get("LOCALAPPDATA"),
        platform=system,
        force_stop=lambda pid: stop_pid(pid, run=run, platform=system, force=True),
        cleanup_child=lambda pid: _real_cleanup_child(pid, spawned_procs=spawned_procs, run=run, system=system),
    )
