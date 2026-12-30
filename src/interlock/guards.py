"""Guards that stop a step before it touches a device.

The heartbeat check uses the file's modified time and does not open it.
Opening the watchdog heartbeat collides with the watchdog's own writes.
"""

from __future__ import annotations

import ipaddress
import re
import socket
from pathlib import Path
from urllib.parse import SplitResult, urlsplit

from interlock.devices import CARD_5090, CPU, IGPU, NPU

HEARTBEAT_MAX_AGE_S = 60
HEARTBEAT_ENV = "WATCHDOG_HEARTBEAT"
_HF_COMMIT_SHA = re.compile(r"^[0-9a-fA-F]{40}$")


class WatchdogOptOut:
    """The explicit ``--no-watchdog`` choice: this run uses no VRAM watchdog, so there is no heartbeat to read.

    An unset heartbeat is ``None`` and refuses. Only this marker, which only the flag creates, skips the guard.
    """

    def __repr__(self) -> str:
        return "NO_WATCHDOG"


NO_WATCHDOG = WatchdogOptOut()
NO_WATCHDOG_NOTE = "no watchdog: run with --no-watchdog; the heartbeat guard was not applied"


class GuardError(Exception):
    """A step is refused. The caller does not start the next step."""


def require_grant(grant: str | None, *, uses_5090: bool) -> str | None:
    if not uses_5090:
        return grant.strip() if isinstance(grant, str) and grant.strip() else None
    if not isinstance(grant, str) or not grant.strip():
        raise GuardError("REFUSED: a 5090 step requires --grant")
    return grant.strip()


def require_npu_session(session: str | None, *, device: str) -> str | None:
    if device not in {NPU, IGPU}:
        return session.strip() if isinstance(session, str) and session.strip() else None
    if not isinstance(session, str) or not session.strip():
        raise GuardError(f"REFUSED: a {device} step requires --npu-session")
    return session.strip()


def require_cpu_window(window: str | None, *, required: bool) -> str | None:
    if not required:
        return window.strip() if isinstance(window, str) and window.strip() else None
    if not isinstance(window, str) or not window.strip():
        raise GuardError("REFUSED: a CPU-heavy step requires --cpu-window")
    return window.strip()


def heartbeat_age_s(path: Path | None, now: float) -> float:
    """Age of the heartbeat from its modified time. The file is not opened. No path reads as infinitely stale."""

    if path is None:
        return float("inf")
    try:
        modified = path.stat().st_mtime
    except OSError:
        return float("inf")
    return now - modified


def heartbeat_problem(age: float) -> str:
    """Why a heartbeat of this age is refused. An infinite age is nothing to read (unset, or no file), not a time."""

    if age == float("inf"):
        return (
            f"no watchdog heartbeat: set {HEARTBEAT_ENV} (or [paths] heartbeat) to the watchdog's heartbeat file, "
            "or pass --no-watchdog if you run no watchdog"
        )
    return f"watchdog heartbeat is {age:.0f}s old"


def require_heartbeat(
    path: Path | WatchdogOptOut | None, now: float, *, max_age_s: float = HEARTBEAT_MAX_AGE_S
) -> float:
    """Refuse a stale or missing heartbeat. With no heartbeat configured it refuses too, naming how to set one.

    Only the ``--no-watchdog`` marker skips the check; the run records that it did.
    """

    if path is NO_WATCHDOG:
        return 0.0
    if path is None or not isinstance(path, Path):
        raise GuardError(f"REFUSED: {heartbeat_problem(float('inf'))}")
    age = heartbeat_age_s(path, now)
    if age > max_age_s:
        raise GuardError(f"REFUSED: {heartbeat_problem(age)}")
    return age


def _localhost_resolves_only_to_loopback() -> bool:
    try:
        infos = socket.getaddrinfo("localhost", None)
    except OSError:
        return False
    if not infos:
        return False
    for info in infos:
        addr = info[4][0]
        if not isinstance(addr, str):
            return False
        try:
            if not ipaddress.ip_address(addr.split("%", 1)[0]).is_loopback:
                return False
        except ValueError:
            return False
    return True


def validate_loopback_http_url(url: str) -> SplitResult:
    """Validate that ``url`` is an HTTP URL targeting a local loopback host with no credentials."""

    if not isinstance(url, str) or not url.strip():
        raise GuardError("REFUSED: URL must be a non-empty local http URL")
    parts = urlsplit(url)
    if parts.scheme != "http":
        raise GuardError(f"REFUSED: URL scheme {parts.scheme!r} is not http")
    if parts.username is not None or parts.password is not None:
        raise GuardError("REFUSED: URL must not carry userinfo credentials")
    host = parts.hostname
    if not host:
        raise GuardError("REFUSED: URL has no hostname")
    host_lower = host.casefold()
    if host_lower in {"127.0.0.1", "::1"}:
        return parts
    if host_lower == "localhost":
        if not _localhost_resolves_only_to_loopback():
            raise GuardError("REFUSED: localhost did not resolve exclusively to loopback")
        return parts
    raise GuardError(f"REFUSED: non-loopback host {host!r} is not permitted")


def is_pinned_hf_revision(revision: str | None) -> bool:
    """True when ``revision`` is a 40-hex Hugging Face commit SHA."""

    return isinstance(revision, str) and _HF_COMMIT_SHA.fullmatch(revision.strip()) is not None


def resolve_pinned_model_ref(model: str, revision_or_digest: str | None) -> str:
    """Attach a 40-hex commit SHA to a Hub model ref when not already pinned or a local path."""

    if "@" in model or Path(model).exists():
        return model
    if revision_or_digest is not None and is_pinned_hf_revision(revision_or_digest):
        return f"{model}@{revision_or_digest.strip()}"
    return model


def require_card_empty(models: list) -> None:
    count = len(models)
    if count != 0:
        raise GuardError(f"REFUSED: {count} model(s) still on the card")


def assess_step(
    *,
    device: str,
    grant: str | None = None,
    npu_session: str | None = None,
    cpu_window: str | None = None,
    cpu_heavy: bool = False,
) -> dict[str, str | None]:
    """Apply the flag guards for one step. Heartbeat and card are separate."""

    if device == CARD_5090:
        return {
            "grant": require_grant(grant, uses_5090=True),
            "npu_session": None,
            "cpu_window": None,
        }
    if device in {NPU, IGPU}:
        return {
            "grant": None,
            "npu_session": require_npu_session(npu_session, device=device),
            "cpu_window": None,
        }
    if device == CPU:
        return {
            "grant": None,
            "npu_session": None,
            "cpu_window": require_cpu_window(cpu_window, required=cpu_heavy),
        }
    raise GuardError(f"REFUSED: unknown device {device!r}")
