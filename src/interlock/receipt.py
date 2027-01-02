"""Routing-row schema and the repository check.

``interlock check`` is green when the repository has no receipts yet.
Every receipt and every table row has to validate. None may carry a
home-directory path, including one an expanded profile variable would
produce, a UNC path, a hostname other than ``127.0.0.1``, ``localhost``
or ``::1``, an ``ssh://`` or ``sftp://`` host, a ``git@host:`` or
``user@host.domain`` form, or a token-shaped value.

A bare single-label host and port (``myrig:11434``) is a known limit.
``interlock check --host-port`` refuses it. A model tag such as
``gemma4:31b`` is not a host.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from interlock.devices import _ACCOUNT_PREFIX
from interlock.families import FamilyError, family_of
from interlock.receipt_fast import is_valid_routing_row

if TYPE_CHECKING:
    from jsonschema import Draft202012Validator
    from jsonschema.exceptions import ValidationError

RUN_MARKER_SUFFIX = ".run.json"
_HOME = re.compile(r"(?i)(?:[A-Za-z]:[\\/]+Users[\\/]|[\\/]Users[\\/]|[\\/]home[\\/])")
_UNC = re.compile(r"\\\\[A-Za-z0-9._$-]+\\[A-Za-z0-9._$-]+")
_LOOPBACK = frozenset({"localhost", "127.0.0.1", "::1"})
_HOST_SUFFIXES = frozenset(
    {
        "com",
        "net",
        "org",
        "io",
        "ai",
        "co",
        "dev",
        "app",
        "cloud",
        "sh",
        "local",
        "lan",
        "internal",
        "home",
        "arpa",
        "localdomain",
        "invalid",
        "test",
        "example",
        "edu",
        "gov",
    }
)
_IPV4 = re.compile(r"(?<!\d)(?:\d{1,3}\.){3}\d{1,3}(?!\d)")
_URL_HOST = re.compile(r"(?i)\b(?:https?|wss?|ssh|sftp)://(\[[^\]]+\]|[^/\s:]+)")
_FQDN = re.compile(r"(?<![A-Za-z0-9_\\/])(?:[A-Za-z0-9-]+\.)+([A-Za-z]{2,})(?![A-Za-z0-9_])")
_SCP_HOST = re.compile(r"(?<![A-Za-z0-9])[A-Za-z0-9._+-]+@([A-Za-z0-9.-]+):")
_USER_HOST = re.compile(
    r"(?<![A-Za-z0-9])[A-Za-z0-9._+-]+@((?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,})(?![A-Za-z0-9])"
)
_HOST_PORT = re.compile(r"(?<![A-Za-z0-9.])([A-Za-z][A-Za-z0-9-]{0,62}):(\d{2,5})(?![A-Za-z0-9])")
_TOKEN_PREFIX = re.compile(
    r"(?<![A-Za-z0-9])(?:(?:hf_|sk-|ghp_|github_pat_|gho_|ghs_|ghu_|xox[abpr]-)[A-Za-z0-9]|AKIA[0-9A-Z]{16})"
)
_BEARER = re.compile(r"(?<![A-Za-z0-9])Bearer [A-Za-z0-9\-._~+/=]{8,}")
_SECRET_FIELD = re.compile(r"(?i)(?:^|_)(?:key|token|secret|password|passwd)(?:$|_)")
_LONG_HEX = re.compile(r"(?<![A-Za-z0-9])[0-9a-fA-F]{32,}(?![A-Za-z0-9])")
_LONG_B64 = re.compile(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{32,}={0,2}(?![A-Za-z0-9+/])")
_HOST_SUFFIX_ALT = "|".join(sorted(_HOST_SUFFIXES))
_STRING_SUSPECT_BASE = (
    r"(?:users|home)[\\/]"
    r"|\\\\"
    r"|://"
    r"|@"
    r"|(?<!\d)(?:\d{1,3}\.){3}\d{1,3}(?!\d)"
    rf"|\.(?:{_HOST_SUFFIX_ALT})(?![A-Za-z0-9_])"
    r"|(?:hf_|sk-|ghp_|github_pat_|gho_|ghs_|ghu_|xox[abpr]-)[A-Za-z0-9]"
    r"|AKIA[0-9A-Z]{16}"
    r"|Bearer "
)
_STRING_SUSPECT = re.compile(_STRING_SUSPECT_BASE, re.IGNORECASE)
_STRING_SUSPECT_HOST_PORT = re.compile(
    _STRING_SUSPECT_BASE + r"|[A-Za-z][A-Za-z0-9-]{0,62}:\d{2,5}",
    re.IGNORECASE,
)
_LINE_SUSPECT_BASE = (
    r"\\u|\\/|\\\\"
    r"|(?:users|home)(?:[/\\])"
    r"|://(?!127\.0\.0\.1\b|localhost\b|\[::1\])"
    r"|@"
    r"|(?<!\d)(?!127\.0\.0\.1(?!\d))(?:\d{1,3}\.){3}\d{1,3}(?!\d)"
    rf"|\.(?:{_HOST_SUFFIX_ALT})(?![A-Za-z0-9_])"
    r"|(?:hf_|sk-|ghp_|github_pat_|gho_|ghs_|ghu_|xox[abpr]-)[A-Za-z0-9]"
    r"|AKIA[0-9A-Z]{16}"
    r"|Bearer "
    r'|"(?:account|account_id|user|user_id|owner|owner_id|ggufrepo|gguf_repo|gguf_source)"\s*:'
    r'|"(?:[^"\\]*_)?(?:key|token|secret|password|passwd)(?:_[^"\\]*)?"\s*:\s*["\[{]'
)
_LINE_SUSPECT = re.compile(_LINE_SUSPECT_BASE, re.IGNORECASE)
_LINE_SUSPECT_HOST_PORT = re.compile(
    _LINE_SUSPECT_BASE + r"|[A-Za-z][A-Za-z0-9-]{0,62}:\d{2,5}",
    re.IGNORECASE,
)
_VALIDATOR: Draft202012Validator | None = None


class ReceiptError(Exception):
    """A receipt, or a set of them, does not validate."""


def schema() -> dict:
    text = (
        Path(__file__).resolve().parent.joinpath("schema", "routing-row.schema.json").read_text(encoding="utf-8")
    )
    return json.loads(text)


def validator() -> Draft202012Validator:
    global _VALIDATOR
    if _VALIDATOR is None:
        from jsonschema import Draft202012Validator

        document = schema()
        Draft202012Validator.check_schema(document)
        _VALIDATOR = Draft202012Validator(document)
    return _VALIDATOR


def validate_row(row: dict, *, host_port: bool = False) -> None:
    remote_checked = False
    if isinstance(row, dict) and (
        "remote_device" in row or str(row.get("device", "")).startswith(("colab:", "rig:"))
    ):
        _check_remote_device(row, check_accounts=True)
        remote_checked = True
    if not is_valid_routing_row(row):
        errors = sorted(validator().iter_errors(row), key=lambda item: list(item.path))
        if errors:
            raise ReceiptError(_format_error(errors[0]))
    if not remote_checked:
        _check_remote_device(row, check_accounts=False)
        _scan_row_values(
            row,
            check_home_paths=True,
            host_port=host_port,
            row_id=row["id"],
            check_accounts=True,
            check_account_strings=False,
        )
    else:
        _scan_row_values(row, check_home_paths=True, host_port=host_port, check_accounts=False)
    for metric in row["quality"]:
        _check_interval(row, metric)
    for metric in row.get("per_type", {}).values():
        _check_interval(row, metric)
    _check_family(row)
    _check_residency(row)
    _check_device_lost(row)
    provenance = row["provenance"]
    if "source_receipt_path" in provenance and not provenance.get("commit_sha"):
        if not provenance.get("content_sha256"):
            raise ReceiptError(f"{row['id']}: a receipt with no commit sha needs content_sha256")


def check_tree_with_count(root: Path, *, host_port: bool = False) -> tuple[list[str], int]:
    """Return ``(problems, receipt_count)`` in a single pass over receipts and the routing table.

    A receipt that is not UTF-8, or is not JSON, is a problem. It is not a traceback.
    ``host_port`` also refuses a bare single-label host and port. That check
    is off by default: ``myrig:11434`` is a known limit.
    """

    problems: list[str] = []
    count = 0
    table_path = root / "table" / "routing.jsonl"
    for path in receipt_paths(root):
        try:
            if path.suffix == ".jsonl":
                rows = load_jsonl(path)
                count += len(rows)
            else:
                rows = _rows_in(json.loads(path.read_text(encoding="utf-8")), path)
                count += 1
        except (json.JSONDecodeError, UnicodeDecodeError, ReceiptError) as exc:
            problems.append(f"{path}: {exc}")
            continue
        is_table = path == table_path
        for index, row in enumerate(rows):
            try:
                validate_row(row, host_port=host_port)
                _check_tree_clean(row)
                if is_table:
                    _check_table_slot_outputs(row)
            except ReceiptError as exc:
                label = row.get("id") if isinstance(row, dict) else None
                where = f"{path}#{label or index}"
                problems.append(f"{where}: {exc}")
    problems.extend(_check_run_records(root, host_port=host_port))
    return problems, count


def check_tree(root: Path, *, host_port: bool = False) -> list[str]:
    """Return human-readable errors. An empty tree returns an empty list.

    A receipt that is not UTF-8, or is not JSON, is a problem. It is not a traceback.
    ``host_port`` also refuses a bare single-label host and port. That check
    is off by default: ``myrig:11434`` is a known limit.
    """

    problems, _count = check_tree_with_count(root, host_port=host_port)
    return problems


def _line_needs_privacy_scan(line: str, *, host_port: bool) -> bool:
    suspect = _LINE_SUSPECT_HOST_PORT if host_port else _LINE_SUSPECT
    if suspect.search(line) is not None:
        return True
    if '"remote_device"' in line or '"colab:' in line or '"rig:' in line:
        return _ACCOUNT_VALUE_TOKEN.search(line) is not None
    return False


def _scan_malformed_record_line(
    line: str, path: Path, current_index: int, *, host_port: bool, privacy_problems: list[str]
) -> None:
    is_remote = "remote_device" in line or "colab:" in line or "rig:" in line
    try:
        _scan_row_values(
            line,
            where="$",
            check_home_paths=True,
            host_port=host_port,
            check_accounts=True,
            check_account_strings=is_remote,
        )
    except ReceiptError as exc:
        privacy_problems.append(f"{path}#{current_index}: {exc}")


def _scan_parsed_record_row(
    row: Any,
    path: Path,
    current_index: int,
    *,
    needs_clean: bool,
    needs_privacy: bool,
    host_port: bool,
    clean_problems: list[str],
    privacy_problems: list[str],
) -> None:
    label = row.get("id") if isinstance(row, dict) else None
    if needs_clean:
        try:
            _check_tree_clean(row)
        except ReceiptError as exc:
            clean_problems.append(f"{path}#{label or current_index}: {exc}")
    if not needs_privacy:
        return
    row_id = str(label or "") if isinstance(row, dict) else ""
    is_remote = isinstance(row, dict) and (
        "remote_device" in row or str(row.get("device", "")).startswith(("colab:", "rig:"))
    )
    try:
        _scan_row_values(
            row,
            check_home_paths=True,
            host_port=host_port,
            row_id=row_id,
            check_accounts=True,
            check_account_strings=is_remote,
        )
    except ReceiptError as exc:
        privacy_problems.append(f"{path}#{label or current_index}: {exc}")


def _scan_run_record_line(
    line: str,
    path: Path,
    current_index: int,
    *,
    check_clean: bool,
    check_privacy: bool,
    host_port: bool,
    clean_problems: list[str],
    privacy_problems: list[str],
) -> None:
    needs_clean = check_clean and ("tree_clean" in line)
    needs_privacy = check_privacy and _line_needs_privacy_scan(line, host_port=host_port)
    if not needs_clean and not needs_privacy:
        return
    try:
        row = json.loads(line)
    except json.JSONDecodeError:
        if needs_privacy:
            _scan_malformed_record_line(
                line, path, current_index, host_port=host_port, privacy_problems=privacy_problems
            )
        return
    _scan_parsed_record_row(
        row,
        path,
        current_index,
        needs_clean=needs_clean,
        needs_privacy=needs_privacy,
        host_port=host_port,
        clean_problems=clean_problems,
        privacy_problems=privacy_problems,
    )


def _check_run_records(
    root: Path, *, check_clean: bool = True, check_privacy: bool = True, host_port: bool = False
) -> list[str]:
    """Single-pass scan of JSONL run receipts under ``receipts/`` for dirty trees and privacy leaks."""

    clean_problems: list[str] = []
    privacy_problems: list[str] = []
    receipts = root / "receipts"
    if not receipts.is_dir():
        return []
    for path in sorted(receipts.rglob("*.jsonl")):
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            problem = f"{path}: {exc}"
            if check_privacy:
                privacy_problems.append(problem)
            elif check_clean:
                clean_problems.append(problem)
            continue
        row_index = 0
        for line in text.splitlines():
            if not line.strip():
                continue
            current_index = row_index
            row_index += 1
            _scan_run_record_line(
                line,
                path,
                current_index,
                check_clean=check_clean,
                check_privacy=check_privacy,
                host_port=host_port,
                clean_problems=clean_problems,
                privacy_problems=privacy_problems,
            )
    return [*clean_problems, *privacy_problems]


def _check_run_records_clean(root: Path) -> list[str]:
    """Refuse a run receipt taken from a dirty tree (issue #73, sub-behavior e)."""

    return _check_run_records(root, check_clean=True, check_privacy=False)


def _check_run_records_privacy(root: Path, *, host_port: bool = False) -> list[str]:
    """Scan every JSONL run receipt under ``receipts/`` for privacy and secret leaks."""

    return _check_run_records(root, check_clean=False, check_privacy=True, host_port=host_port)


def _check_tree_clean(row: dict) -> None:
    """Refuse a receipt from a dirty tree (issue #73).

    A run started with ``--allow-dirty`` records ``settings.tree_clean: false``
    on every row. ``interlock check`` refuses it, so a measurement taken from an
    uncommitted tree never routes. A row with no such field (one written before
    the guard, or one whose tree was clean) is accepted.
    """

    if not isinstance(row, dict):
        return
    settings = row.get("settings")
    if isinstance(settings, dict) and settings.get("tree_clean") is False:
        row_id = row.get("id") if isinstance(row.get("id"), str) else None
        prefix = f"{row_id}: " if row_id else ""
        raise ReceiptError(
            f"{prefix}tree_clean is false; this receipt was taken from a dirty working tree "
            "(run with --allow-dirty). Re-run from a committed tree before it can route"
        )


def receipt_paths(root: Path) -> list[Path]:
    paths: list[Path] = []
    receipts = root / "receipts"
    if receipts.is_dir():
        # <run_id>.run.json is the run-start marker, not a receipt.
        paths.extend(sorted(path for path in receipts.rglob("*.json") if not path.name.endswith(RUN_MARKER_SUFFIX)))
    table = root / "table" / "routing.jsonl"
    if table.is_file():
        paths.append(table)
    return paths


def _rows_in(document: object, path: Path) -> list:
    if isinstance(document, dict):
        return [document]
    if isinstance(document, list):
        return document
    raise ReceiptError(f"{path}: a receipt file must be an object or a list")


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.is_file():
        return rows
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ReceiptError(f"{path}:{line_number}: {exc}") from exc
    return rows


_TIMING = (
    "cold_ms",
    "warm_p50_ms",
    "warm_p95_ms",
    "throughput",
    "compile_ms",
    "first_call_ms",
    "compile_warm_reload_ms",
)
_REMOTE_FAILURES = frozenset({"oom", "load_refused", "timeout", "ctx_exceeded"})
# A cell that was not measured: untimed like a capability row, and never read as one (it is not in _REMOTE_FAILURES).
_MEASUREMENT_FAILURES = frozenset({"sampler_error", "generation_aborted", "unmeasured", "load_failed"})
MEASUREMENT_OUTCOMES = _MEASUREMENT_FAILURES
_UNTIMED = frozenset(
    {"device_lost", "hang", "compile_rejected", "compile_timeout"} | _REMOTE_FAILURES | _MEASUREMENT_FAILURES
)
# The compile finished and the device refused the native binary at execute.
# Such a row keeps the compile time and nothing else.
_COMPILE_ONLY = frozenset({"native_binary_rejected"})
CAPABILITY_OUTCOMES = frozenset(_UNTIMED | _COMPILE_ONLY)


def is_speed_row(row: Mapping[str, Any]) -> bool:
    """A capability row, a failed parity guard or a descriptive row is recorded, and it is not a speed.

    A failed guard keeps its timing. It is not an untimed outcome. A descriptive
    row (a drift-block repeat) is evidence about the run and never routes.
    """

    return (
        row.get("outcome") not in CAPABILITY_OUTCOMES
        and row.get("parity_valid") is not False
        and row.get("descriptive") is not True
    )


def _check_device_lost(row: dict) -> None:
    """A capability row says the device cannot do the setting. It is not a speed.

    ``device_lost``, ``hang``, ``compile_rejected`` and ``compile_timeout`` carry no timing. ``native_binary_rejected``
    keeps the compile time only: the compile finished, the execute did not.
    """

    outcome = row.get("outcome")
    if outcome in _UNTIMED:
        allowed: frozenset[str] = frozenset()
    elif outcome in _COMPILE_ONLY:
        allowed = frozenset({"compile_ms"})
    else:
        return
    latency = row.get("latency") or {}
    if any(latency.get(key) is not None for key in _TIMING if key not in allowed) or latency.get(
        "throughput_unit"
    ):
        raise ReceiptError(f"{row['id']}: a {outcome} row has no timing")
    if row.get("artifacts"):
        raise ReceiptError(f"{row['id']}: a {outcome} row has no timing")


def _length_batch(row: Mapping[str, Any]) -> tuple[int, int] | None:
    settings = row.get("settings") or {}
    if not isinstance(settings, Mapping):
        return None
    shape = settings.get("static_shape")
    batch = settings.get("batch")
    if not isinstance(shape, str) or "x" not in shape.lower():
        return None
    left, right = shape.lower().split("x", 1)
    if not right.isdigit():
        return None
    if isinstance(batch, bool) or not isinstance(batch, int):
        if not left.isdigit():
            return None
        batch = int(left)
    length = int(right)
    if length < 1 or batch < 1:
        return None
    return batch, length


def _vector(value: object) -> list[float] | None:
    if not isinstance(value, list) or not value:
        return None
    if any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in value):
        return None
    return [float(item) for item in value]


def table_reference_slot_index(row: Mapping[str, Any]) -> int | None:
    """Index of the single parity-reference slot allowed to keep ``output`` in ``table/routing.jsonl``.

    Only CPU batch-1 speed rows keep an ``output`` in the routing table, and only on the first
    ``phase == "repeat"`` slot carrying a numeric vector.
    """

    if not is_speed_row(row) or row.get("device") != "CPU":
        return None
    parsed = _length_batch(row)
    if parsed is None or parsed[0] != 1:
        return None
    artifacts = row.get("artifacts")
    slots = artifacts.get("slots") if isinstance(artifacts, Mapping) else None
    if not isinstance(slots, list):
        return None
    for index, slot in enumerate(slots):
        if isinstance(slot, Mapping) and slot.get("phase") == "repeat" and _vector(slot.get("output")) is not None:
            return index
    return None


def _check_table_slot_outputs(row: dict) -> None:
    """Refuse ``artifacts.slots[].output`` on any non-reference slot in ``table/routing.jsonl``."""

    artifacts = row.get("artifacts")
    slots = artifacts.get("slots") if isinstance(artifacts, dict) else None
    if not isinstance(slots, list):
        return
    keep_index = table_reference_slot_index(row)
    for index, slot in enumerate(slots):
        if isinstance(slot, dict) and "output" in slot and index != keep_index:
            raise ReceiptError(
                f"{row['id']}: table row carries non-reference artifacts.slots[{index}].output; "
                "strip slot outputs with for_table before writing table/routing.jsonl"
            )


def _scan_string_value(
    value: str,
    loc: str,
    fld: str | None,
    *,
    check_home_paths: bool,
    host_port: bool,
    row_id: str,
    check_accounts: bool,
    check_account_strings: bool,
) -> None:
    if check_accounts and check_account_strings and _ACCOUNT_VALUE_TOKEN.search(value):
        raise ReceiptError(
            f"{row_id}: unhashed account id in {loc}; hash with sha256:<64-hex> or omit"
        )
    if not check_home_paths:
        return
    suspect = _STRING_SUSPECT_HOST_PORT if host_port else _STRING_SUSPECT
    if suspect.search(value) is not None:
        if _HOME.search(value):
            raise ReceiptError(f"home-directory path in {loc}")
        if _UNC.search(value):
            raise ReceiptError(f"UNC path in {loc}")
        host = _forbidden_host(value, host_port=host_port)
        if host is not None:
            raise ReceiptError(f"hostname {host} in {loc}")
        if _TOKEN_PREFIX.search(value) or _BEARER.search(value):
            raise ReceiptError(f"token-shaped value in {loc}")
    if len(value) >= 32 and fld is not None and _SECRET_FIELD.search(fld) is not None:
        if _LONG_HEX.search(value) is not None or _LONG_B64.search(value) is not None:
            raise ReceiptError(f"token-shaped value in {loc}")


def _check_account_dict_key(
    key: object,
    item: object,
    loc: str,
    *,
    row_id: str,
    check_accounts: bool,
    check_account_strings: bool,
) -> None:
    if not check_accounts:
        return
    key_text = str(key)
    if len(key_text) <= 12 and key_text.lower() in _ACCOUNT_KEY_NAMES:
        if not isinstance(item, str) or not _HASHED_ACCOUNT.fullmatch(item):
            raise ReceiptError(
                f"{row_id}: unhashed account id in {loc}.{key}; hash with sha256:<64-hex> or omit"
            )
    elif check_account_strings and _ACCOUNT_KEY_TOKEN.search(key_text):
        raise ReceiptError(
            f"{row_id}: unhashed account id in key {loc}.{key}; hash with sha256:<64-hex> or omit"
        )


def _scan_row_values(
    root_value: object,
    where: str = "$",
    field: str | None = None,
    *,
    check_home_paths: bool = True,
    host_port: bool = False,
    row_id: str = "",
    check_accounts: bool = False,
    check_account_strings: bool = False,
) -> None:
    """Single-pass iterative scan over strings, dicts, and lists, skipping primitive scalars."""

    stack: list[tuple[object, str, str | None]] = [(root_value, where, field)]
    while stack:
        value, loc, fld = stack.pop()
        if isinstance(value, str):
            _scan_string_value(
                value,
                loc,
                fld,
                check_home_paths=check_home_paths,
                host_port=host_port,
                row_id=row_id,
                check_accounts=check_accounts,
                check_account_strings=check_account_strings,
            )
        elif isinstance(value, dict):
            children: list[tuple[object, str, str | None]] = []
            for key, item in value.items():
                _check_account_dict_key(
                    key,
                    item,
                    loc,
                    row_id=row_id,
                    check_accounts=check_accounts,
                    check_account_strings=check_account_strings,
                )
                if isinstance(item, (str, dict, list)):
                    children.append((item, f"{loc}.{key}", str(key)))
            if children:
                children.reverse()
                stack.extend(children)
        elif isinstance(value, list):
            for index in range(len(value) - 1, -1, -1):
                item = value[index]
                if isinstance(item, (str, dict, list)):
                    stack.append((item, f"{loc}[{index}]", fld))


def _reject_home_paths(
    value: object, where: str = "$", field: str | None = None, *, host_port: bool = False
) -> None:
    """Refuse a home path, a UNC path, a non-loopback hostname, or a token-shaped value.

    A bare single-label host and port is refused only when ``host_port`` is set.
    """

    _scan_row_values(value, where, field, check_home_paths=True, host_port=host_port, check_accounts=False)


def _forbidden_ipv4(text: str) -> str | None:
    for match in _IPV4.finditer(text):
        ip = match.group(0)
        parts = ip.split(".")
        if any(not part.isdigit() or int(part) > 255 for part in parts):
            continue
        if ip not in _LOOPBACK:
            return ip
    return None


def _forbidden_url_or_remote_host(text: str) -> str | None:
    for match in _URL_HOST.finditer(text):
        raw = match.group(1)
        host = raw[1:-1] if raw.startswith("[") and raw.endswith("]") else raw
        if "@" in host:
            host = host.rsplit("@", 1)[1]
        if host.casefold() not in _LOOPBACK:
            return host
    for pattern in (_SCP_HOST, _USER_HOST):
        for match in pattern.finditer(text):
            host = match.group(1)
            if host.casefold() not in _LOOPBACK:
                return host
    return None


def _forbidden_fqdn_or_port(text: str, *, host_port: bool) -> str | None:
    for match in _FQDN.finditer(text):
        name = match.group(0)
        if match.group(1).lower() in _HOST_SUFFIXES and name.casefold() not in _LOOPBACK:
            return name
    if not host_port:
        return None
    for match in _HOST_PORT.finditer(text):
        name, port_text = match.group(1), match.group(2)
        port = int(port_text)
        if 1 <= port <= 65535 and name.casefold() not in _LOOPBACK:
            return f"{name}:{port_text}"
    return None


def _forbidden_host(text: str, *, host_port: bool = False) -> str | None:
    return (
        _forbidden_ipv4(text)
        or _forbidden_url_or_remote_host(text)
        or _forbidden_fqdn_or_port(text, host_port=host_port)
    )


def _check_interval(row: dict, metric: dict) -> None:
    interval = metric["interval"]
    if interval["low"] > interval["high"]:
        raise ReceiptError(f"{row['id']}: interval low is above high for {metric['name']}")


def _check_family(row: dict) -> None:
    tag = row["model"]["repo_or_tag"]
    try:
        expected = family_of(tag)
    except FamilyError as exc:
        raise ReceiptError(f"{row['id']}: {exc}") from exc
    actual = row["model_family"] if "model_family" in row else None
    if expected is None:
        if actual is not None:
            raise ReceiptError(f"{row['id']}: {tag} is not in the family table, so model_family must be absent")
        return
    if actual != expected:
        raise ReceiptError(f"{row['id']}: model_family for {tag} is {expected}, from the family table")


def _check_residency(row: dict) -> None:
    model = row["model"]
    size = model.get("size")
    vram = model.get("size_vram")
    stated = row["gpu_resident"] if "gpu_resident" in row else None
    measured = size is not None and vram is not None
    if not measured:
        if stated is not None:
            raise ReceiptError(f"{row['id']}: gpu_resident needs model.size and model.size_vram from the load")
        return
    if stated is None:
        raise ReceiptError(f"{row['id']}: gpu_resident must record whether size_vram equals size")
    if stated != (size == vram):
        raise ReceiptError(f"{row['id']}: gpu_resident is true only when size_vram equals size")


def read_row_load_info(row: Mapping[str, Any]) -> dict[str, Any]:
    """Read model-manager load fields from ``row`` with backward-compatible defaults for older rows.

    Older rows written before the model manager existed only carry ``model.size`` and ``model.size_vram`` (when a load
    was observed); for those rows ``cold_load_s``, ``warm``, and ``reloaded`` read as ``None`` and
    ``offload_fraction`` is derived from ``size_vram / size`` when ``size > 0`` (or ``None`` when absent).
    """

    raw_model = row.get("model")
    model: Mapping[str, Any] = raw_model if isinstance(raw_model, Mapping) else {}
    raw_settings = row.get("settings")
    settings: Mapping[str, Any] = raw_settings if isinstance(raw_settings, Mapping) else {}

    def _pick(key: str) -> Any:
        for source in (row, settings, model):
            if key in source and source[key] is not None:
                return source[key]
        return None

    size = _pick("size")
    size_vram = _pick("size_vram")
    offload_fraction = _pick("offload_fraction")
    if offload_fraction is None and isinstance(size, int) and isinstance(size_vram, int) and size > 0:
        offload_fraction = round(size_vram / size, 6)
    return {
        "cold_load_s": _pick("cold_load_s"),
        "warm": _pick("warm"),
        "size": size,
        "size_vram": size_vram,
        "offload_fraction": offload_fraction,
        "reloaded": _pick("reloaded"),
        "load_signal": _pick("load_signal"),
        "expires_at": _pick("expires_at"),
    }


def _format_error(error: ValidationError) -> str:
    location = "/".join(str(part) for part in error.path) or "$"
    return f"{location}: {error.message}"


_ACCOUNT_KEY_NAMES = frozenset(
    {"account", "account_id", "user", "user_id", "owner", "owner_id", "ggufrepo", "gguf_repo", "gguf_source"}
)
_ACCOUNT_KEY = re.compile(
    r"^(?:account|account_id|user|user_id|owner|owner_id|ggufrepo|gguf_repo|gguf_source)$",
    re.IGNORECASE,
)
_HASHED_ACCOUNT = re.compile(r"^sha256:[0-9a-f]{64}$")
_ACCOUNT_PREFIX_NAMES = _ACCOUNT_PREFIX.pattern.removeprefix("^").rsplit("[", 1)[0]
_ACCOUNT_VALUE_TOKEN = re.compile(
    rf"(?<![A-Za-z0-9_]){_ACCOUNT_PREFIX_NAMES}\s*[:=]\s*[A-Za-z0-9_][A-Za-z0-9_.-]*",
    re.IGNORECASE,
)
# Keys use the value rule's '[:=]' separators so ordinary snake_case/hyphenated key names pass
# (trade-off: no guessing at bare words, the same as for values).
_ACCOUNT_KEY_TOKEN = re.compile(
    rf"(?<![A-Za-z0-9_]){_ACCOUNT_PREFIX_NAMES}\s*[:=]\s*[A-Za-z0-9_][A-Za-z0-9_.-]*",
    re.IGNORECASE,
)


def _check_remote_device(row: dict, *, check_accounts: bool = True) -> None:
    from interlock.devices import (
        DeviceRefused,
        RemoteDeviceIdentity,
        is_colab_device,
        is_rig_device,
    )

    device = row.get("device")
    remote_raw = row.get("remote_device")
    is_rig_check = isinstance(device, str) and device.startswith("rig:")
    is_remote = is_colab_device(device) or is_rig_check or remote_raw is not None
    row_id = str(row.get("id", "$"))
    if check_accounts:
        _reject_unhashed_account_fields(row, row_id, check_strings=is_remote)
    if is_rig_check:
        if not isinstance(remote_raw, dict):
            raise ReceiptError(f"{row_id}: rig check {device} requires remote_device identity")
        if row.get("not_for_import") is not True:
            raise ReceiptError(f"{row_id}: a rig check row must carry not_for_import: true")
        try:
            identity = RemoteDeviceIdentity.from_dict(remote_raw)
        except DeviceRefused as exc:
            raise ReceiptError(f"{row_id}: {exc}") from exc
        if identity.provider != "rig" or identity.logical_device != device:
            raise ReceiptError(
                f"{row_id}: remote_device {identity.logical_device!r} does not match device {device!r}"
            )
        return
    if is_rig_device(device):
        if remote_raw is not None:
            raise ReceiptError(
                f"{row_id}: remote rows are never pooled with rig rows ({device} cannot carry remote_device)"
            )
        return
    if is_colab_device(device):
        if not isinstance(remote_raw, dict):
            raise ReceiptError(f"{row_id}: colab device {device} requires remote_device identity")
        try:
            identity = RemoteDeviceIdentity.from_dict(remote_raw)
        except DeviceRefused as exc:
            raise ReceiptError(f"{row_id}: {exc}") from exc
        if identity.logical_device != device:
            raise ReceiptError(
                f"{row_id}: remote_device {identity.logical_device!r} does not match device {device!r}"
            )


def _reject_unhashed_account_fields(
    value: object, row_id: str, where: str = "$", *, check_strings: bool = True
) -> None:
    _scan_row_values(
        value,
        where,
        check_home_paths=False,
        row_id=row_id,
        check_accounts=True,
        check_account_strings=check_strings,
    )

