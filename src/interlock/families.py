"""Lineage of a model tag, from one committed table.

The lookup is the exact tag. A prefix, a substring, or a differently spelled
tag is a miss, and a miss has no family. Adding a family means adding a row
to ``table/model-families.json``.
"""

from __future__ import annotations

import json
from importlib import resources
from importlib.resources.abc import Traversable
from pathlib import Path


class FamilyError(Exception):
    """The committed family table cannot be read."""


# The wheel carries the table as package data (pyproject force-include); a source checkout or an
# editable install has only the committed copy under table/.
FAMILIES_RESOURCE = "data/model-families.json"
_FAMILIES_SOURCE_PATH = Path(__file__).resolve().parents[2] / "table" / "model-families.json"
_FAMILIES_CACHE: tuple[tuple[Path, int, int], dict[str, str]] | None = None


def families_path() -> Path | Traversable:
    packaged = resources.files("interlock").joinpath(FAMILIES_RESOURCE)
    if packaged.is_file():
        return packaged
    if _FAMILIES_SOURCE_PATH.is_file():
        return _FAMILIES_SOURCE_PATH
    raise FamilyError(f"model family table not found: tried the packaged copy {packaged} and {_FAMILIES_SOURCE_PATH}")


def _load_families_cached() -> dict[str, str]:
    global _FAMILIES_CACHE
    path = families_path()
    cache_key: tuple[Path, int, int] | None = None
    if isinstance(path, Path):
        try:
            resolved = path.resolve()
            st = resolved.stat()
        except OSError as exc:
            raise FamilyError(f"model family table: {exc}") from exc
        cache_key = (resolved, st.st_mtime_ns, st.st_size)
        if _FAMILIES_CACHE is not None and _FAMILIES_CACHE[0] == cache_key:
            return _FAMILIES_CACHE[1]
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FamilyError(f"model family table: {exc}") from exc
    if not isinstance(document, dict) or not document:
        raise FamilyError("model family table must map exact tags to a lineage")
    table: dict[str, str] = {}
    for tag, family in document.items():
        if not isinstance(tag, str) or not tag or not isinstance(family, str) or not family:
            raise FamilyError("model family table keys and values must be non-empty strings")
        table[tag] = family
    if cache_key is not None:
        _FAMILIES_CACHE = (cache_key, table)
    return table


def load_families() -> dict[str, str]:
    return dict(_load_families_cached())


def family_of(tag: str) -> str | None:
    """The lineage for this exact tag, or None when the table does not list it."""

    if not isinstance(tag, str):
        raise FamilyError("a model tag must be a string")
    return _load_families_cached().get(tag)


def stamp_family(row: dict) -> None:
    """Write the table's family. An unlisted tag does not get a family field."""

    family = family_of(row["model"]["repo_or_tag"])
    if family is None:
        row.pop("model_family", None)
    else:
        row["model_family"] = family
