"""Record one Ollama exchange per case.

The Publisher runs this against the local server. Seat B does not. A call that
does not answer within the timeout is stored as ``no_reply`` and is not waited
out. ``-cloud`` models are refused. The card must be idle before the first
call and after every call that can load a model. Each request is written to
stderr as it is sent. The prompt is not.
"""

from __future__ import annotations

import http.client
import ipaddress
import json
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

from interlock.adapters.base import AdapterError
from interlock.adapters.ollama import refuse_cloud
from interlock.adapters.ollama_cases import CASES, Case, fixture_document, request_body
from interlock.guards import GuardError, require_card_empty, require_grant, require_heartbeat
from interlock.harness.fill import MEMORY_ARGV, parse_mib
from interlock.paths import require_within, validate_segment

RECORD_TIMEOUT_S = 15.0
IDLE_CEILING_MIB = 4096
# Same bound as the fill-card settle: the card does not fall the instant keep_alive is 0.
SETTLE_S = 10.0
SETTLE_STEP_S = 0.2

# Captured while num_predict_1 is still resident, before that unload.
_WHILE_LOADED = "ps_loaded"


def _leaves_resident(case: Case) -> bool:
    """A generate can load a model. The keep_alive 0 unload shape does not.

    A companion stop is a generate. It has no options and an empty prompt, and
    it is not the unload: on the rig it loaded the model.
    """

    if case.method != "POST" or case.path != "/api/generate":
        return False
    body = case.body if isinstance(case.body, dict) else {}
    return not (
        body.get("keep_alive") == 0
        and body.get("prompt") in ("", None)
        and "companion" not in body
        and "options" not in body
    )


def _request_line(method: str, url: str, body) -> str:
    """One stderr line for a request. The prompt is not included."""

    path = urlsplit(url).path or url
    parts: list[str] = []
    if isinstance(body, dict):
        if body.get("keep_alive") == 0:
            parts.append("keep_alive=0")
        if "companion" in body:
            parts.append(f"companion={body.get('companion')}")
        options = body.get("options")
        if isinstance(options, dict) and "num_predict" in options:
            parts.append(f"num_predict={options.get('num_predict')!r}")
        if body.get("raw") is True:
            parts.append("raw")
        if "think" in body:
            parts.append(f"think={body.get('think')!r}")
        if "shift" in body:
            parts.append(f"shift={body.get('shift')!r}")
        if body.get("truncate") is False:
            parts.append("truncate=false")
    suffix = (" " + " ".join(parts)) if parts else ""
    return f"{method} {path}{suffix}"


def _log_request(method: str, url: str, body) -> None:
    sys.stderr.write(_request_line(method, url, body) + "\n")
    sys.stderr.flush()


class RecordError(Exception):
    """The recorder will not write a fixture."""


def refuse_model(model: str) -> None:
    try:
        refuse_cloud(model)
    except AdapterError as exc:
        raise RecordError(str(exc)) from exc


def refuse_unless_baseline(models, card_mib: int | None, *, ceiling: int = IDLE_CEILING_MIB) -> None:
    """Refuse when a model is loaded or the card is above the idle ceiling."""

    if isinstance(models, list) and models:
        raise RecordError("the card is not at baseline: a model is loaded")
    if isinstance(card_mib, bool) or not isinstance(card_mib, int):
        raise RecordError("the card is not at baseline: memory could not be read")
    if card_mib > ceiling:
        raise RecordError(f"the card is not at baseline: {card_mib} MiB is above {ceiling} MiB")


def read_card_mib(run=None) -> int | None:
    """One nvidia-smi memory reading, in MiB. A failed read is None."""

    import subprocess

    launch = subprocess.run if run is None else run
    try:
        completed = launch(list(MEMORY_ARGV), capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return parse_mib(getattr(completed, "stdout", None))


def _is_loopback_host(hostname: str) -> bool:
    host = hostname.strip().lower()
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def http_exchange(method: str, url: str, body: dict | None, timeout: float):
    """One local HTTP call. None means the server did not answer within ``timeout``."""

    parts = urlsplit(url)
    if parts.scheme != "http" or not parts.hostname or not _is_loopback_host(parts.hostname):
        raise RecordError("the recorder only opens local http")
    path = parts.path or "/"
    data = None if body is None else json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    conn = http.client.HTTPConnection(parts.hostname, parts.port or 80, timeout=timeout)
    try:
        conn.request(method, path, body=data, headers=headers)
        response = conn.getresponse()
        payload = json.loads(response.read().decode("utf-8"))
    except TimeoutError:
        return None
    except (OSError, http.client.HTTPException, json.JSONDecodeError, UnicodeError) as exc:
        raise RecordError("the request failed") from exc
    finally:
        try:
            conn.close()
        except OSError:
            pass
    if not isinstance(payload, dict):
        raise RecordError("Ollama returned a non-object")
    return payload


def _observed(case: Case, payload) -> tuple[str, dict | None]:
    """What this call did.

    A timeout is ``no_reply`` with no body. A catalogued no-limit generate that
    answers inside the timeout stays ``no_reply``, so a fake still refuses it,
    and the reply is kept so ``eval_count`` is on the fixture.
    """

    if payload is None:
        return "no_reply", None
    if case.behaviour == "no_reply":
        return "no_reply", payload if isinstance(payload, dict) else None
    if isinstance(payload, dict) and payload.get("error"):
        return "error", payload
    return "reply", payload if isinstance(payload, dict) else None


def _unload_body(model: str) -> dict:
    return {"model": model, "prompt": "", "stream": False, "keep_alive": 0}


def _guards(grant: str | None, heartbeat: Path, now: float) -> None:
    """Grant and a fresh heartbeat. Neither call touches Ollama."""

    try:
        require_grant(grant, uses_5090=True)
        require_heartbeat(heartbeat, now)
    except GuardError as exc:
        raise RecordError(str(exc)) from exc


def _require_empty(models) -> None:
    loaded = models if isinstance(models, list) else ["unreadable"]
    try:
        require_card_empty(loaded)
    except GuardError as exc:
        raise RecordError(str(exc)) from exc


def _build_exchange_body(case: Case, model_name: str, num_ctx: int | None, prompt_repeats: int | None):
    body = request_body(case, model_name)
    if body is None or (num_ctx is None and prompt_repeats is None):
        return body
    if num_ctx is not None and (isinstance(num_ctx, bool) or not isinstance(num_ctx, int) or num_ctx < 1):
        raise RecordError("--num-ctx must be a positive integer")
    if prompt_repeats is not None and (
        isinstance(prompt_repeats, bool) or not isinstance(prompt_repeats, int) or prompt_repeats < 1
    ):
        raise RecordError("--prompt-repeats must be a positive integer")
    options = body.get("options") if isinstance(body, dict) else None
    if num_ctx is not None and isinstance(options, dict):
        options["num_ctx"] = num_ctx
    prompt = body.get("prompt") if isinstance(body, dict) else None
    if prompt_repeats is not None and isinstance(prompt, str) and prompt:
        body["prompt"] = "word " * prompt_repeats
    return body


def _resolve_version_folder(version_payload, out_dir: Path) -> tuple[str, Path]:
    version = version_payload.get("version") if isinstance(version_payload, dict) else None
    if not isinstance(version, str) or not version.strip():
        raise RecordError("Ollama did not report a version")
    version = version.strip()
    try:
        validate_segment(version, label="Ollama version")
        folder = out_dir / version
        if folder.is_symlink():
            raise ValueError("refusing symlink output directory")
        require_within(folder, out_dir, strict=True)
    except ValueError as exc:
        raise RecordError(f"unsafe Ollama version {version!r}: {exc}") from exc
    return version, folder


class _FixtureRecorder:
    def __init__(
        self,
        *,
        model: str,
        host: str,
        folder: Path,
        version: str,
        digest: str,
        today: str,
        timeout: float,
        ceiling: int,
        transport,
        card_mib,
        pause,
        num_ctx: int | None,
        prompt_repeats: int | None,
    ) -> None:
        self.model = model
        self.host = host
        self.folder = folder
        self.version = version
        self.digest = digest
        self.today = today
        self.timeout = timeout
        self.ceiling = ceiling
        self.transport = transport
        self.card_mib = card_mib
        self.pause = pause
        self.num_ctx = num_ctx
        self.prompt_repeats = prompt_repeats
        self.written: dict[str, Path] = {}
        self.resident = False

    def call(self, method: str, url: str, body):
        _log_request(method, url, body)
        return self.transport(method, url, body, self.timeout)

    def capture(self, case: Case) -> None:
        started = time.perf_counter()
        sent = _build_exchange_body(case, self.model, self.num_ctx, self.prompt_repeats)
        payload = self.call(case.method, f"{self.host}{case.path}", sent)
        elapsed = time.perf_counter() - started
        behaviour, response = _observed(case, payload)
        document = fixture_document(
            case,
            model=self.model,
            version=self.version,
            digest=self.digest,
            date=self.today,
            behaviour=behaviour,
            response=response,
            body=sent,
        )
        if case.name == "num_predict_1":
            document["cold_load_s"] = round(elapsed, 3)
        try:
            validate_segment(case.name, label="case name")
            path = self.folder / f"{case.name}.json"
            require_within(path, self.folder, strict=True)
        except ValueError as exc:
            raise RecordError(f"unsafe fixture path for {case.name!r}: {exc}") from exc
        path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8", newline="\n")
        self.written[case.name] = path

    def baseline_again(self) -> None:
        """Immediate check. Used only before the first load, when the card should already be idle."""

        refuse_unless_baseline([], self.card_mib(), ceiling=self.ceiling)
        again = self.call("GET", f"{self.host}/api/ps", None)
        loaded = again.get("models") if isinstance(again, dict) else ["unreadable"]
        _require_empty(loaded)

    def settle(self) -> None:
        """Poll after the unload. Refuse only once the settle bound has passed."""

        waited = 0.0
        while True:
            reading = self.card_mib()
            again = self.call("GET", f"{self.host}/api/ps", None)
            models = again.get("models") if isinstance(again, dict) else None
            card_ok = isinstance(reading, int) and not isinstance(reading, bool) and reading <= self.ceiling
            empty = isinstance(models, list) and len(models) == 0
            if card_ok and empty:
                return
            if waited >= SETTLE_S:
                refuse_unless_baseline([], reading, ceiling=self.ceiling)
                _require_empty(models)
                return
            self.pause(SETTLE_STEP_S)
            waited += SETTLE_STEP_S

    def unload(self) -> None:
        """Send the unload first, then wait for the card and an empty `/api/ps`."""

        payload = self.call("POST", f"{self.host}/api/generate", _unload_body(self.model))
        if payload is None:
            raise RecordError("the unload timed out; the model may still be resident")
        # The unload is on the wire. A later refusal must not depend on settle
        # finishing before release() will skip a second send.
        self.resident = False
        self.settle()

    def release(self) -> None:
        """Best-effort unload so a refusal does not leave the model resident."""

        if not self.resident:
            return
        self.resident = False
        try:
            self.call("POST", f"{self.host}/api/generate", _unload_body(self.model))
        except Exception:
            return

    def capture_loaded(self, case: Case) -> None:
        self.resident = True
        self.capture(case)

    def run_cases(self, selected: tuple[Case, ...], include_while_loaded: bool) -> list[Path]:
        names = {case.name for case in selected}
        quiet = [case for case in selected if not _leaves_resident(case) and case.name != _WHILE_LOADED]
        try:
            for case in quiet:
                self.capture(case)
            if include_while_loaded:
                self.baseline_again()
                self.capture_loaded(case_by_loaded())
                self.capture(case_named(_WHILE_LOADED))
                self.unload()
            elif "num_predict_1" in names:
                self.baseline_again()
                self.capture_loaded(case_by_loaded())
                self.unload()
            for case in selected:
                if case.name in self.written:
                    continue
                if _leaves_resident(case):
                    self.capture_loaded(case)
                    self.unload()
                else:
                    self.capture(case)
            missing = [case.name for case in selected if case.name not in self.written]
            if missing:
                raise RecordError(f"fixtures were not written: {', '.join(missing)}")
            return [self.written[case.name] for case in selected]
        except BaseException:
            self.release()
            raise


def record_fixtures(
    *,
    model: str,
    host: str,
    out_dir: Path,
    timeout: float,
    ceiling: int,
    today: str,
    transport,
    card_mib,
    grant: str | None,
    heartbeat: Path,
    now: float,
    sleep=None,
    cases: tuple | None = None,
    num_ctx: int | None = None,
    prompt_repeats: int | None = None,
) -> list[Path]:
    """Write one JSON file per case under ``out_dir/<ollama-version>/``.

    ``transport(method, url, body, timeout)`` returns a dict, or None when the
    call does not answer. ``card_mib()`` is the card reading in MiB. The grant
    and the heartbeat are checked before any request. The first request is the
    empty-card probe. A generate other than the unload shape, including a
    companion stop, is a load: the unload is sent and the card is polled before
    the next idle check. A refusal after that load still sends the unload.
    Every request is written to stderr.
    """

    if timeout <= 0:
        raise RecordError("timeout must be a positive number of seconds")
    _guards(grant, heartbeat, now)
    refuse_model(model)
    host = host.rstrip("/")
    refuse_unless_baseline([], card_mib(), ceiling=ceiling)

    def call(method, url, body):
        _log_request(method, url, body)
        return transport(method, url, body, timeout)

    ps = call("GET", f"{host}/api/ps", None)
    _require_empty(ps.get("models") if isinstance(ps, dict) else None)
    version, folder = _resolve_version_folder(call("GET", f"{host}/api/version", None), out_dir)
    digest = _digest(call("GET", f"{host}/api/tags", None), model)
    folder.mkdir(parents=True, exist_ok=True)

    selected = tuple(CASES if cases is None else cases)
    include_while_loaded = cases is None or {"num_predict_1", _WHILE_LOADED} <= {case.name for case in selected}
    recorder = _FixtureRecorder(
        model=model,
        host=host,
        folder=folder,
        version=version,
        digest=digest,
        today=today,
        timeout=timeout,
        ceiling=ceiling,
        transport=transport,
        card_mib=card_mib,
        pause=time.sleep if sleep is None else sleep,
        num_ctx=num_ctx,
        prompt_repeats=prompt_repeats,
    )
    return recorder.run_cases(selected, include_while_loaded=include_while_loaded)


def case_named(name: str) -> Case:
    for case in CASES:
        if case.name == name:
            return case
    raise RecordError(f"unknown case {name}")


def case_by_loaded() -> Case:
    return case_named("num_predict_1")


def _digest(payload, model: str) -> str:
    if not isinstance(payload, dict) or not isinstance(payload.get("models"), list):
        raise RecordError("Ollama tags did not list models")
    for item in payload["models"]:
        if not isinstance(item, dict):
            continue
        label = item.get("name") or item.get("model")
        if label != model:
            continue
        digest = item.get("digest")
        if isinstance(digest, str) and digest.strip():
            return digest.strip()
        raise RecordError(f"{model} has no digest in /api/tags")
    raise RecordError(f"{model} is not in /api/tags")


