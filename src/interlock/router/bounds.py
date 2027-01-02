"""Conservative bounds, ladder version filtering, and row-attribute helpers for the router."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from datetime import date, timedelta
from typing import TYPE_CHECKING

from interlock.devices import is_colab_device

if TYPE_CHECKING:
    from interlock.router.policy import Request

LADDER_MEASURED_FROM = 3  # the first ladder whose ttft and concurrency throughput were measured (T4 r2 diagnosis)

_KNOWN_PREFIX = frozenset({"on", "off", "default"})
_DECODE_FLOORS = frozenset({"tok_s", "decode_tok_s"})
_LENGTH = re.compile(r"(?:^|[-_/])l(\d+)(?:[-_/]|$)")
_STALE_AFTER = timedelta(days=30)


def _as_int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise TypeError(f"expected integer limit, got {type(value).__name__}")
    return int(value)


def _as_float(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise TypeError(f"expected numeric limit, got {type(value).__name__}")
    return float(value)


def _from_measuring_ladder(row: Mapping) -> bool:
    value = (row.get("settings") or {}).get("ladder_version")
    return isinstance(value, int) and not isinstance(value, bool) and value >= LADDER_MEASURED_FROM


def _slot_ttft(row: Mapping) -> bool:
    return any(slot.get("ttft_ms") is not None for slot in _repeat_slots(row))


def ttft_measured(row: Mapping) -> bool:
    """False for a ttft that cannot be read: every pre-v3 prompt was resent identically, so llama-server answered it
    from its prompt cache (Ollama cannot switch that off), and the figure is a cache hit, not a prefill.

    A row with no ttft is not "unmeasured" in this sense. A row from a rig harness (fill, runner, e4b) that records a
    ttft is held to the same rule: those harnesses resend the same prompt across timed calls too, and no rig row can be
    told apart from a cached one, so none is read until it comes from a ladder that busts the cache.
    """

    has_ttft = _slot_ttft(row) or (row.get("settings") or {}).get("ttft_ms") is not None
    return not has_ttft or _from_measuring_ladder(row)


def throughput_measured(row: Mapping) -> bool:
    """False for the throughput of a concurrency above 1 before v3: it ran through one slot and the aggregate was
    ``sum(eval_count) / max(eval_duration)``, which reads about the concurrency times too high."""

    concurrency = (row.get("settings") or {}).get("concurrency")
    if not isinstance(concurrency, int) or isinstance(concurrency, bool) or concurrency <= 1:
        return True
    return _from_measuring_ladder(row)


def _unmeasured_notes(rows: Sequence[Mapping], request: Request) -> list[str]:
    notes = []
    queued = sum(1 for row in rows if not throughput_measured(row))
    if queued:
        notes.append(f"{queued} pre-v3 row(s) with concurrency > 1 not used: their throughput was not measured")
    if request.max_ttft_ms is not None:
        cached = sum(1 for row in rows if not ttft_measured(row))
        if cached:
            notes.append(f"ttft of {cached} pre-v3 row(s) not used: it was a prompt-cache hit, not a prefill")
    return notes


def ladder_version(row: Mapping) -> int | None:
    """The generate ladder that measured a row. A Colab ladder cell with no field is version 1.

    Other rows (a fill-card row, the rig's own harnesses) did not come from the ladder and have no version.
    """

    value = (row.get("settings") or {}).get("ladder_version")
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    settings = row.get("settings") or {}
    # Ladder cells carry a concurrency; a fill-card row (max_resident_ctx) is not a ladder row.
    if row.get("task") == "generate" and is_colab_device(row.get("device")) and "concurrency" in settings:
        return 1
    return None


def _newest_ladder_per_device_model(pool: list[Mapping]) -> tuple[list[Mapping], list[str]]:
    """Within one device and model, only the newest ladder version is a candidate."""

    newest: dict[tuple[str, str], int] = {}
    for row in pool:
        version = ladder_version(row)
        if version is not None:
            key = (str(row.get("device")), _model_label(row))
            newest[key] = max(newest.get(key, version), version)
    kept = [
        row
        for row in pool
        if (version := ladder_version(row)) is None or version == newest[(str(row.get("device")), _model_label(row))]
    ]
    dropped = len(pool) - len(kept)
    notes = [f"{dropped} older-ladder row(s) not compared"] if dropped else []
    return kept, notes


def _newest_ladder_version(ranked: list[Mapping]) -> tuple[list[Mapping], list[str]]:
    """Speeds from different ladder versions are never ranked against each other."""

    versions = {v for row in ranked if (v := ladder_version(row)) is not None}
    if len(versions) < 2:
        return ranked, []
    newest = max(versions)
    kept = [row for row in ranked if ladder_version(row) in (None, newest)]
    older = sorted(versions - {newest})
    return kept, [f"ranked on ladder version {newest} only; version(s) {', '.join(map(str, older))} not compared"]


def is_fill_card(row: Mapping) -> bool:
    """A fill-card row is a load probe (``max_resident_ctx``), not a generate shape."""

    settings = row.get("settings") or {}
    spec = str((row.get("provenance") or {}).get("experiment_spec", ""))
    row_id = str(row.get("id", "")).lower()
    return "max_resident_ctx" in settings or "fill-card" in spec.lower() or "fill-card" in row_id


def row_concurrency(row: Mapping) -> int:
    """The concurrency a generate row was measured at. A row with none is a single stream."""

    value = (row.get("settings") or {}).get("concurrency")
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 1 else 1


def candidate_of(row: Mapping) -> tuple[str, str, str]:
    """What a margin compares: a device, a model with its revision, and its quant. A shape of one is not another."""

    return (str(row.get("device")), _model_label(row), str((row.get("model") or {}).get("quant") or ""))


def _within_budget(row: Mapping, budget: float) -> bool:
    worst = _worst_case(row)
    if worst is None:
        return False
    return worst <= budget


def _meets_min(row: Mapping, name: str, floor: float) -> bool:
    bound = _floor_bound(row, name)
    return bound is not None and bound >= floor


def _meets_max_latency(row: Mapping, cap: float) -> bool:
    bound = latency_bound_ms(row)
    return bound is not None and bound <= cap


def _meets_ttft(row: Mapping, cap: float) -> bool:
    bound = ttft_bound_ms(row)
    return bound is not None and bound <= cap


def _floor_bound(row: Mapping, name: str) -> float | None:
    if _norm(name) in _DECODE_FLOORS:
        return decode_bound(row)
    return quality_bound(row, name)


def _rank_bound(row: Mapping, request: Request) -> float | None:
    if request.task == "generate":
        return decode_bound(row)
    return latency_bound_ms(row)


def _rank_key(row: Mapping, request: Request) -> tuple:
    bound = _rank_bound(row, request)
    assert bound is not None  # noqa: S101  # rank only sees a row that has a bound
    better = -bound if request.task == "generate" else bound
    leaves_card_free = 0 if row.get("device") != "5090" else 1
    return (better, leaves_card_free, str(row.get("id")))


def decode_bound(row: Mapping) -> float | None:
    """Minimum repeat-slot decode throughput. Cold and warmup do not count. None when it was not measured."""

    if not throughput_measured(row):
        return None
    samples = [
        float(slot["throughput"])
        for slot in _repeat_slots(row)
        if isinstance(slot.get("throughput"), (int, float))
    ]
    if not samples:
        return None
    return min(samples)


def latency_bound_ms(row: Mapping) -> float | None:
    """Maximum repeat-slot latency. A claim-wall spread's max is the fallback."""

    samples = [
        float(slot["latency_ms"])
        for slot in _repeat_slots(row)
        if isinstance(slot.get("latency_ms"), (int, float))
    ]
    if samples:
        return max(samples)
    spread = (row.get("latency") or {}).get("claim_wall_s")
    if isinstance(spread, dict) and isinstance(spread.get("max"), (int, float)):
        return float(spread["max"]) * 1000.0
    return None


def ttft_bound_ms(row: Mapping) -> float | None:
    """Maximum repeat-slot TTFT. A median on the row is not a bound. None when the ttft was not measured."""

    if not ttft_measured(row):
        return None
    samples = [
        float(slot["ttft_ms"])
        for slot in _repeat_slots(row)
        if isinstance(slot.get("ttft_ms"), (int, float))
    ]
    if not samples:
        return None
    return max(samples)


def quality_bound(row: Mapping, name: str) -> float | None:
    """Low end of the named quality interval."""

    want = _norm(name)
    for metric in row.get("quality") or []:
        if not isinstance(metric, dict) or _norm(str(metric.get("name", ""))) != want:
            continue
        low = (metric.get("interval") or {}).get("low")
        if isinstance(low, (int, float)):
            return float(low)
    return None


def prefix_mode(row: Mapping) -> str | None:
    """``on``, ``off``, or ``default``. Anything else, including unset, is unknown."""

    value = (row.get("settings") or {}).get("prefix_caching")
    if not isinstance(value, str):
        return None
    mode = value.casefold()
    if mode not in _KNOWN_PREFIX:
        return None
    return mode


def experiment_of(row: Mapping | None) -> str:
    """Spec id from ``experiments/<id>/``, or ``unregistered`` when the row has none."""

    if row is None:
        return "unregistered"
    spec = (row.get("provenance") or {}).get("experiment_spec")
    if not isinstance(spec, str) or not spec:
        return "unregistered"
    parts = spec.replace("\\", "/").split("/")
    if "experiments" not in parts:
        return "unregistered"
    index = parts.index("experiments")
    if index + 1 >= len(parts):
        return "unregistered"
    name = parts[index + 1]
    if not name:
        return "unregistered"
    return name.upper()


def _flags(row: Mapping, request: Request) -> list[str]:
    flags: list[str] = []
    if _is_stale(row, request.as_of):
        flags.append("stale")
    if _is_provisional(row):
        flags.append("provisional")
    return flags


def _is_stale(row: Mapping, as_of: date) -> bool:
    text = row.get("date")
    try:
        measured = date.fromisoformat(str(text))
    except (TypeError, ValueError):
        return True
    return (as_of - measured) > _STALE_AFTER


def _is_provisional(row: Mapping) -> bool:
    if row.get("provisional") is True:
        return True
    repeats = row.get("repeats")
    return not isinstance(repeats, int) or repeats < 2


def _repeat_slots(row: Mapping) -> list[Mapping]:
    slots = (row.get("artifacts") or {}).get("slots") or []
    if not isinstance(slots, list):
        return []
    return [slot for slot in slots if isinstance(slot, dict) and slot.get("phase") == "repeat"]


def _task_model(row: Mapping, request: Request) -> bool:
    return row.get("task") == request.task and _model_matches(row, request.model)


def _model_matches(row: Mapping, query: str | None) -> bool:
    if query is None or query == "":
        return True
    repo = str((row.get("model") or {}).get("repo_or_tag", ""))
    if query.casefold() in repo.casefold():
        return True
    want = _alnum(query)
    return bool(want) and want in _alnum(repo)


def _alnum(text: str) -> str:
    return "".join(ch for ch in text.casefold() if ch.isalnum())


def _norm(name: str) -> str:
    return name.casefold().replace("-", "_").replace("/", "_")


def _thinking(row: Mapping) -> str | None:
    value = (row.get("settings") or {}).get("thinking_level")
    return str(value) if isinstance(value, str) else None


def _thinking_matches(recorded: str | None, requested: str) -> bool:
    """``off`` matches only ``off``. ``on`` matches any recorded thinking level.

    ``low``, ``medium`` and ``high`` match exactly when the request names one.
    A missing level matches nothing. The decision keeps the row's exact level.
    """

    if recorded is None:
        return False
    want, have = requested.casefold(), recorded.casefold()
    if want == "on":
        return have != "off"
    return have == want


def _quote_rule(row: Mapping) -> int | None:
    value = (row.get("settings") or {}).get("quote_rule")
    return value if isinstance(value, int) else None


def _num_predict(row: Mapping) -> int | None:
    value = (row.get("settings") or {}).get("num_predict")
    return value if isinstance(value, int) else None


def _length_tag(row: Mapping) -> int | None:
    match = _LENGTH.search(str(row.get("id", "")))
    if match is None:
        return None
    return int(match.group(1))


def _meets_ctx(row: Mapping, needed: int) -> bool:
    tagged = _length_tag(row)
    if tagged is not None:
        return tagged == needed
    window = (row.get("settings") or {}).get("num_ctx")
    if isinstance(window, int):
        return window >= needed
    return False


def _is_runpod(row: Mapping) -> bool:
    return str(row.get("device", "")).startswith("runpod:")


def _is_remote(row: Mapping) -> bool:
    return _is_runpod(row) or is_colab_device(row.get("device"))


def _remote_eligible(row: Mapping, request: Request) -> bool:
    if not is_colab_device(row.get("device")):
        return True
    if request.allow_remote:
        return True
    return request.device is not None and request.device.startswith("colab:")


def _measured_failure_reason(row: Mapping) -> str | None:
    settings = row.get("settings")
    if isinstance(settings, Mapping):
        reason = settings.get("failure_reason")
        if isinstance(reason, str) and reason.strip():
            return reason.strip()
    notes = row.get("notes")
    if isinstance(notes, str) and notes.strip():
        return notes.strip()
    return None


def _worst_case(row: Mapping) -> float | None:
    value = (row.get("settings") or {}).get("worst_case_usd")
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _plan_args(row: Mapping) -> dict | None:
    raw = (row.get("settings") or {}).get("offrig_plan")
    if not isinstance(raw, dict):
        return None
    profile = raw.get("profile")
    hours = raw.get("max_hours")
    if not isinstance(profile, str) or not profile or not isinstance(hours, (int, float)):
        return None
    plan: dict = {"profile": profile, "max_hours": float(hours)}
    for key in ("note", "max_price_hr", "no_fallback", "wait_minutes", "container_disk_gb"):
        if key in raw and raw[key] is not None:
            plan[key] = raw[key]
    return plan


def _model_label(row: Mapping) -> str:
    repo = str(row["model"]["repo_or_tag"])
    revision = str(row["model"].get("revision_or_digest") or "")
    if "@" in repo or not revision or revision in repo:
        return repo
    return f"{repo}@{revision}"
