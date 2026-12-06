"""The dirty-checkout guard for ``interlock run`` (issue #73).

A real (not ``--dry-run``) run must not start from an uncommitted change to the
code or the inputs it measures. The guard checks only the tracked paths that
decide what a receipt means:

- ``src/`` (the harness and adapters),
- ``experiments/`` (the specs),
- ``pyproject.toml`` and ``uv.lock`` (the pinned environment).

It ignores untracked files and any change outside those paths, so a scratch
file or an edited README never blocks a run. A modification to a tracked file
in scope (worktree or staged, including a deletion) is dirty, and the refusal
names the files.

``--allow-dirty`` is the escape hatch: the run proceeds, and the run record
says it was used and that the tree was not clean. ``interlock check`` then
refuses that receipt, so a dirty run never routes.

The guard also reads ``HEAD`` and, when an ``origin/main`` ref is present,
warns (it never refuses) if ``origin/main`` is ahead of ``HEAD``.

All git reads go through ``git`` as a subprocess, the same seam the spec lock
uses, so the tests drive it with real temporary repositories.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

# The tracked paths whose modification changes what a receipt means. A path is
# passed to ``git status`` as a pathspec, so a directory covers everything under it.
TRACKED_PATHS: tuple[str, ...] = ("src", "experiments", "pyproject.toml", "uv.lock")

_SHA40 = re.compile(r"^[0-9a-f]{40}$")


class TreeGuardError(Exception):
    """The working tree is dirty in a tracked path and ``--allow-dirty`` was not passed."""


def read_tree_state(repo: Path) -> dict:
    """``HEAD``, whether the tracked paths are clean, and the dirty paths.

    Returns ``{"head_commit": <40-hex>, "tree_clean": bool, "dirty_files": [..]}``.
    ``dirty_files`` is empty when the tree is clean. Only the tracked paths in
    :data:`TRACKED_PATHS` are inspected; untracked files are not reported
    (``--untracked-files=no``), and nothing outside those paths is.
    """

    head = _git(repo, "rev-parse", "HEAD")
    if not _SHA40.match(head):
        raise TreeGuardError(f"git rev-parse HEAD did not return a 40-hex sha ({head!r})")
    # The porcelain is read raw (never stripped): a worktree-only change begins
    # with a space (" M path"), which a whole-output strip would eat.
    porcelain = _git_raw(
        repo,
        "status",
        "--porcelain=v1",
        "--untracked-files=no",
        "--",
        *TRACKED_PATHS,
    )
    dirty = _dirty_paths(porcelain)
    return {"head_commit": head, "tree_clean": not dirty, "dirty_files": dirty}


def guard_run_tree(repo: Path, *, allow_dirty: bool) -> dict:
    """Refuse a dirty tracked tree unless ``allow_dirty``; return the run-record fields.

    The returned dict is ``{"head_commit": ..., "tree_clean": bool,
    "allow_dirty": bool}``, meant to be recorded on the run. When the tree is
    dirty and ``allow_dirty`` is false, it raises :class:`TreeGuardError` with
    the dirty files named. When ``allow_dirty`` is true, a dirty tree is
    allowed and ``tree_clean`` is recorded false.
    """

    state = read_tree_state(repo)
    if not state["tree_clean"] and not allow_dirty:
        raise TreeGuardError(
            "REFUSED: the working tree has uncommitted changes in tracked paths: "
            + _name_files(state["dirty_files"])
            + ". Commit them, or pass --allow-dirty to run anyway (the run is then marked tree_clean: false "
            "and interlock check refuses it)"
        )
    return {
        "head_commit": state["head_commit"],
        "tree_clean": bool(state["tree_clean"]),
        "allow_dirty": bool(allow_dirty),
    }


def origin_main_ahead(repo: Path) -> int | None:
    """How many commits ``origin/main`` is ahead of ``HEAD``.

    ``None`` when there is no local ``origin/main`` ref (nothing to compare), so
    the caller stays silent. ``0`` means ``origin/main`` is not ahead. A positive
    count is the number of commits on ``origin/main`` not in ``HEAD``; the caller
    warns but never refuses.
    """

    if _git_quiet(repo, "rev-parse", "--verify", "--quiet", "refs/remotes/origin/main") is None:
        return None
    count = _git(repo, "rev-list", "--count", "HEAD..refs/remotes/origin/main").strip()
    try:
        return int(count)
    except ValueError:  # pragma: no cover - git always prints a count on success
        return None


def origin_main_ahead_warning(repo: Path) -> str | None:
    """The one-line warning when ``origin/main`` is ahead of ``HEAD``, else ``None``."""

    ahead = origin_main_ahead(repo)
    if not ahead:
        return None
    commits = "commit" if ahead == 1 else "commits"
    return (
        f"WARNING: origin/main is {ahead} {commits} ahead of HEAD; "
        "this run measures an older tree. Consider rebasing on origin/main"
    )


def tree_clean_of(record: object) -> bool | None:
    """Read ``tree_clean`` from a run record or routing row.

    The field is stored under ``settings.tree_clean`` on a routing row and at
    the top level of a run marker. Returns the boolean when present, else
    ``None`` (an older receipt that predates the guard records nothing, and is
    not treated as dirty).
    """

    if not isinstance(record, dict):
        return None
    settings = record.get("settings")
    if isinstance(settings, dict) and isinstance(settings.get("tree_clean"), bool):
        return settings["tree_clean"]
    value = record.get("tree_clean")
    return value if isinstance(value, bool) else None


_PORCELAIN_LINE = re.compile(r"^(..) (.+)$")


def _dirty_paths(porcelain: str) -> list[str]:
    """The paths in a scoped, no-untracked porcelain v1 listing, sorted and unique.

    Each line is ``XY <path>`` (two status columns, a space, the path), or
    ``XY <old> -> <new>`` for a rename. ``--untracked-files=no`` already excludes
    ``??`` lines; a defensive skip keeps one out even if a caller passes an
    unscoped listing. Parsing matches the two status columns so it is robust to a
    leading space (a worktree-only change is `` M path``).
    """

    paths: list[str] = []
    for line in porcelain.splitlines():
        match = _PORCELAIN_LINE.match(line)
        if match is None:
            continue
        status, name = match.group(1), match.group(2).strip()
        if status == "??":  # untracked; --untracked-files=no already excludes these
            continue
        if " -> " in name:  # a rename lists "old -> new"; the new path is the dirty one
            name = name.split(" -> ", 1)[1]
        name = name.strip().strip('"')
        if name:
            paths.append(name)
    return sorted(dict.fromkeys(paths))


def _name_files(files: list[str], limit: int = 5) -> str:
    shown = list(files[:limit])
    if len(files) > limit:
        shown.append(f"and {len(files) - limit} more")
    return ", ".join(shown)


def _git(repo: Path, *args: str) -> str:
    """A git read whose single-value stdout is stripped (a sha, a count)."""

    return _git_raw(repo, *args).strip()


def _git_raw(repo: Path, *args: str) -> str:
    """A git read whose stdout is returned verbatim (porcelain: leading spaces matter)."""

    try:
        result = subprocess.run(
            ["git", "-C", repo.as_posix(), *args],
            check=True,
            capture_output=True,
        )
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.decode("utf-8", errors="replace").strip()
        raise TreeGuardError(f"git {args[0]} failed ({detail})") from exc
    except FileNotFoundError as exc:  # pragma: no cover - git is always on PATH in CI
        raise TreeGuardError("git is not available") from exc
    return result.stdout.decode("utf-8", errors="replace")


def _git_quiet(repo: Path, *args: str) -> str | None:
    """A git read whose non-zero exit is an answer, not an error (``--verify --quiet``)."""

    try:
        result = subprocess.run(
            ["git", "-C", repo.as_posix(), *args],
            check=False,
            capture_output=True,
        )
    except FileNotFoundError:  # pragma: no cover
        return None
    if result.returncode != 0:
        return None
    return result.stdout.decode("utf-8", errors="replace").strip()
