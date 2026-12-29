"""Where the few filesystem locations interlock uses are configured.

No path of the studio's rig is written in code. Each location is read from an environment variable, then from the
``[paths]`` table of ``interlock.toml`` in the working directory, and otherwise falls back to a portable default (a
temporary or user-cache location) or is off. A value is returned as it was given, never expanded to a home path.
"""

from __future__ import annotations

import os
import shutil
import stat
import tomllib
from pathlib import Path

CONFIG_NAME = "interlock.toml"
PATH_KEYS = frozenset({"scratch_root", "weights_hot", "heartbeat"})


class PathsConfigError(Exception):
    """``interlock.toml`` could not be read as a ``[paths]`` table."""


def validate_segment(value: object, *, label: str = "identifier") -> str:
    """Validate that ``value`` is a single safe filesystem path segment.

    Rejects non-strings, empty or whitespace-only strings, ``.`` and ``..``,
    path separators (``/``, ``\\``), colons or drive prefixes, and ASCII
    control characters (``ord(c) < 32`` or ``127``).
    """

    if not isinstance(value, str) or not value or not value.strip():
        raise ValueError(f"{label} must be a non-empty single path segment")
    if value in {".", ".."}:
        raise ValueError(f"{label} must not be '.' or '..'")
    if any(ch in value for ch in ("/", "\\", ":")) or os.path.splitdrive(value)[0]:
        raise ValueError(f"{label} must be a single path segment without separators or drive prefixes")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError(f"{label} must not contain control characters")
    return value


def require_within(path: Path, root: Path, *, strict: bool = False) -> Path:
    """Resolve ``path`` and ``root`` and verify ``path`` is contained within ``root``."""

    resolved_root = root.resolve()
    resolved_path = path.resolve()
    if not resolved_path.is_relative_to(resolved_root):
        raise ValueError(f"path escapes {resolved_root.name}")
    if strict and resolved_path == resolved_root:
        raise ValueError(f"path must be strictly inside {resolved_root.name}")
    return resolved_path


def _is_link_or_junction(path: Path) -> bool:
    if path.is_symlink():
        return True
    is_junction = getattr(path, "is_junction", None)
    return bool(callable(is_junction) and is_junction())


def guard_delete_target(target: Path, *, root: Path) -> Path:
    """Verify ``target`` is strictly inside ``root`` and no link/junction sits on or between them."""

    root_abs = Path(os.path.abspath(root))
    target_abs = Path(os.path.abspath(target))
    try:
        rel = target_abs.relative_to(root_abs)
    except ValueError as exc:
        raise ValueError(f"delete target escapes {root.name}") from exc
    if not rel.parts:
        raise ValueError(f"delete target must be strictly inside {root.name}")
    if _is_link_or_junction(root_abs):
        raise ValueError(f"refusing symlink root {root.name}")
    cursor = root_abs
    for part in rel.parts:
        cursor = cursor / part
        if _is_link_or_junction(cursor):
            raise ValueError(f"refusing symlink path {cursor.name}")
    return require_within(target_abs, root_abs, strict=True)


def _clear_readonly(func, target: str, _exc: BaseException) -> None:
    os.chmod(target, stat.S_IWRITE)
    func(target)


def safe_rmtree(target: Path, *, root: Path, onexc=None, rmtree=None) -> None:
    """Delete ``target`` recursively only after verifying containment inside ``root`` and no symlinks.

    When ``onexc`` is omitted, read-only attributes are cleared before retrying (needed on Windows for
    OpenVINO cache blobs).
    """

    guard_delete_target(target, root=root)
    handler = _clear_readonly if onexc is None else onexc
    remover = shutil.rmtree if rmtree is None else rmtree
    remover(target, onexc=handler)


def configured(env_name: str, key: str) -> str | None:
    """The setting from the environment, else ``[paths] <key>`` in ``./interlock.toml``, else None."""

    value = os.environ.get(env_name)
    if value is not None and value.strip():
        return value.strip()
    path = Path.cwd() / CONFIG_NAME
    if not path.is_file():
        return None
    try:
        document = tomllib.loads(path.read_text(encoding="utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise PathsConfigError(f"{CONFIG_NAME}: {exc}") from exc
    table = document.get("paths", {})
    if not isinstance(table, dict):
        raise PathsConfigError(f"{CONFIG_NAME}: [paths] must be a table")
    for name in table:
        if name not in PATH_KEYS:
            raise PathsConfigError(
                f"{CONFIG_NAME}: unknown path {name!r}; the paths are {', '.join(sorted(PATH_KEYS))}"
            )
    found = table.get(key)
    if found is None:
        return None
    if not isinstance(found, str) or not found.strip():
        raise PathsConfigError(f"{CONFIG_NAME}: [paths] {key} must be a path string")
    return found.strip()
