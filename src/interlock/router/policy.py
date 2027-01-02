"""Choose a row from the routing table. No I/O, no clock, no device probe.

The request carries ``as_of``. The command line defaults that to today's date.
Nothing here reads the Publisher's ledger, the watchdog, ``/api/ps``, or offrig.

Ranking, one metric per task. The bound is never a median.

| Task | Rank by | Conservative bound |
|---|---|---|
| ``generate`` | highest decode tok/s | minimum ``phase=repeat`` slot throughput |
| every other task | lowest warm latency | maximum ``phase=repeat`` slot ``latency_ms`` |

Or ``claim_wall_s.max`` in milliseconds when the row has no repeat slots.

A higher-is-better floor (``--min-<metric>``) uses that same minimum for
``tok-s``, and the quality interval's low end for any other metric name.
``--max-latency-ms`` uses the latency maximum. A row with no such spread is
not a candidate. There is no outlier trimming: one slow repeat sets the bound.

``--ctx N`` is an exact measured-length cell when the row id carries ``lN``
(decode rate is not portable across prompt lengths). A row with ``num_ctx``
and no ``lN`` tag meets the request when its window is at least N.

Ties break toward a device other than the 5090, then toward the lower row id.

``--concurrency N`` (default 1) ranks and floors generate rows at that concurrency only: a generate row's
``settings.concurrency`` must equal N, and a row with none (the rig's single-stream harnesses) counts as 1. A generate
row is the pass aggregate across its N requests (``decode_tok_s``), so a c8 row and a c1 row are different questions.
When no row matches, the refusal names the concurrencies that exist. The margin is between distinct candidates
(device, model with revision, quant): each candidate's best row, the winner against the best other candidate, never
between two shapes of one model; with one candidate there is no margin ("no other candidate"). A fill-card row is a
load probe, never a generate shape: it is listed as excluded (``fill_card``) and does not rank.

A row dated more than 30 days before ``as_of`` is stale. A row with
``provisional`` set, or ``repeats`` below 2, is provisional. Both are flags.
They stay eligible.

Capability rows (``native_binary_rejected``, ``compile_rejected``,
``compile_timeout``, ``hang``, ``device_lost``, ``oom``, ``load_refused``,
``timeout``, ``ctx_exceeded``) and unmeasured cells (``sampler_error``,
``generation_aborted``, ``unmeasured``) are excluded, with those codes, and never ranked. A row
with ``parity_valid`` false is excluded the same way, code ``parity_invalid``.
When a row is both, the capability code is the one shown.
Missing ``parity_valid`` stays eligible.

``thinking`` matches a family. ``off`` matches only ``off``. ``on`` matches
any recorded thinking level. ``low``, ``medium`` and ``high`` match exactly
when the request names one. The decision's settings keep the row's exact
level.

TTFT (``--max-ttft-ms``) is refused unless every row that would be compared
records the same known ``settings.prefix_caching`` (``on``, ``off``, or
``default``). Unset means unknown, not "all the same".

A remote row is a ``runpod:`` or ``colab:`` device. Remote ``colab:`` rows stay
out of the pool unless the request opts in (``--allow-remote`` or
``--device colab:<card>``). A ``runpod:`` row's ``settings.offrig_plan`` must
include ``profile`` and ``max_hours``. ``--budget-left-usd`` drops a remote
row whose ``settings.worst_case_usd`` is missing or greater than the flag,
and that row is a runner-up with the reason. With no flag the suggestion is
kept and marked budget unchecked. This function does not read a balance.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date

from interlock.devices import matches_device_filter
from interlock.router.bounds import (
    _DECODE_FLOORS,
    _KNOWN_PREFIX,
    _LENGTH,
    _STALE_AFTER,
    LADDER_MEASURED_FROM,
    _alnum,
    _as_float,
    _as_int,
    _flags,
    _floor_bound,
    _from_measuring_ladder,
    _is_provisional,
    _is_remote,
    _is_runpod,
    _is_stale,
    _length_tag,
    _measured_failure_reason,
    _meets_ctx,
    _meets_max_latency,
    _meets_min,
    _meets_ttft,
    _model_label,
    _model_matches,
    _newest_ladder_per_device_model,
    _newest_ladder_version,
    _norm,
    _num_predict,
    _plan_args,
    _quote_rule,
    _rank_bound,
    _rank_key,
    _remote_eligible,
    _repeat_slots,
    _slot_ttft,
    _task_model,
    _thinking,
    _thinking_matches,
    _unmeasured_notes,
    _within_budget,
    _worst_case,
    candidate_of,
    decode_bound,
    experiment_of,
    is_fill_card,
    ladder_version,
    latency_bound_ms,
    prefix_mode,
    quality_bound,
    row_concurrency,
    throughput_measured,
    ttft_bound_ms,
    ttft_measured,
)

__all__ = [
    "EXCLUDED_OUTCOMES",
    "LADDER_MEASURED_FROM",
    "Decision",
    "Refusal",
    "Request",
    "candidate_of",
    "decide",
    "decode_bound",
    "experiment_of",
    "is_fill_card",
    "ladder_version",
    "latency_bound_ms",
    "prefix_mode",
    "quality_bound",
    "row_concurrency",
    "throughput_measured",
    "ttft_bound_ms",
    "ttft_measured",
]

EXCLUDED_OUTCOMES = (
    "native_binary_rejected",
    "compile_rejected",
    "compile_timeout",
    "hang",
    "device_lost",
    "oom",
    "load_refused",
    "timeout",
    "ctx_exceeded",
    "sampler_error",
    "generation_aborted",
    "unmeasured",
    "load_failed",
)

_UNMEASURED_OUTCOMES = frozenset({"sampler_error", "generation_aborted", "unmeasured", "load_failed"})

# Keep re-exported private helpers referenced so static linters treat them as intentional re-exports.
_BOUNDS_REEXPORTS = (
    _DECODE_FLOORS,
    _KNOWN_PREFIX,
    _LENGTH,
    _STALE_AFTER,
    _alnum,
    _from_measuring_ladder,
    _is_provisional,
    _is_stale,
    _repeat_slots,
    _slot_ttft,
)


@dataclass(frozen=True)
class Request:
    """One routing question. ``as_of`` is supplied by the caller."""

    task: str
    as_of: date
    model: str | None = None
    min_metrics: Mapping[str, float] = field(default_factory=dict)
    max_latency_ms: float | None = None
    max_ttft_ms: float | None = None
    ctx: int | None = None
    thinking: str | None = None
    busy: frozenset[str] = frozenset()
    quote_rule: int | None = None
    num_predict: int | None = None
    budget_left_usd: float | None = None
    allow_remote: bool = False
    device: str | None = None
    concurrency: int = 1


@dataclass(frozen=True)
class Decision:
    """A choice. ``document`` is the route-decision.v1 object."""

    document: dict


@dataclass(frozen=True)
class Refusal:
    """No row met the constraints, or TTFT could not be compared."""

    document: dict


def _classify_row_exclusion(row: Mapping, request: Request) -> tuple[str | None, str | None]:
    """Return ``(exclusion_code, failure_reason)`` when a row cannot enter the pool, else ``(None, None)``."""

    if row.get("not_for_import") is True or str(row.get("device", "")).startswith("rig:"):
        return "rig_check", None
    outcome = row.get("outcome")
    if outcome in EXCLUDED_OUTCOMES:
        measured = None if outcome in _UNMEASURED_OUTCOMES else _measured_failure_reason(row)
        reason = f"{row.get('device')}: {measured}" if measured is not None else None
        return str(outcome), reason
    if request.task == "generate" and is_fill_card(row):
        return "fill_card", None
    if row.get("parity_valid") is False:
        return "parity_invalid", None
    return None, None


def _partition_eligible_rows(
    rows: Sequence[Mapping], request: Request
) -> tuple[list[Mapping], list[dict], list[str]]:
    excluded: list[dict] = []
    failure_reasons: list[str] = []
    pool: list[Mapping] = []
    for row in rows:
        if not _remote_eligible(row, request):
            continue
        code, reason = _classify_row_exclusion(row, request)
        if code is None:
            pool.append(row)
            continue
        if _task_model(row, request):
            excluded.append({"id": str(row["id"]), "code": code})
            if reason is not None:
                failure_reasons.append(reason)
    excluded.sort(key=lambda item: item["id"])
    return pool, excluded, failure_reasons


def _build_filter_steps(request: Request) -> tuple[list[tuple[str, object]], list[tuple[str, object]]]:
    steps: list[tuple[str, object]] = [("task", None), ("model", None)]
    optional_early: list[tuple[str, object | None]] = [
        ("device", request.device),
        ("concurrency", request.concurrency if request.task == "generate" else None),
        ("thinking", request.thinking),
        ("ctx", request.ctx),
        ("quote_rule", request.quote_rule),
        ("num_predict", request.num_predict),
        ("busy", True if request.busy else None),
    ]
    for name, value in optional_early:
        if value is not None:
            steps.append((name, None if name == "busy" else value))

    later: list[tuple[str, object]] = [("remote_plan", None)]
    if request.budget_left_usd is not None:
        later.append(("budget", request.budget_left_usd))
    for name in sorted(request.min_metrics):
        later.append((f"min:{name}", request.min_metrics[name]))
    if request.max_latency_ms is not None:
        later.append(("max_latency_ms", request.max_latency_ms))
    if request.max_ttft_ms is not None:
        later.append(("max_ttft_ms", request.max_ttft_ms))
    return steps, later


def _apply_ladder_cutoff(
    current: list[Mapping], pool: list[Mapping], request: Request
) -> tuple[list[Mapping], list[Mapping], list[str]]:
    if request.task == "generate":
        pool = [
            row
            for row in pool
            if not _task_model(row, request) or row_concurrency(row) == request.concurrency
        ]
    before = current
    current, version_notes = _newest_ladder_per_device_model(before)
    current, across = _newest_ladder_version(current)
    version_notes = [*version_notes, *across]
    dropped_ids = {id(row) for row in before} - {id(row) for row in current}
    pool = [row for row in pool if id(row) not in dropped_ids]
    version_notes = [*version_notes, *_unmeasured_notes(current, request)]
    return current, pool, version_notes


def _apply_ttft_gate(
    current: list[Mapping],
    request: Request,
    excluded: list[dict],
    version_notes: list[str],
) -> tuple[list[Mapping], list[str], Refusal | None]:
    if request.max_ttft_ms is None or not current:
        return current, version_notes, None
    measured_rows = [row for row in current if ttft_bound_ms(row) is not None]
    if measured_rows and len(measured_rows) < len(current):
        version_notes = [
            *version_notes,
            f"{len(current) - len(measured_rows)} row(s) without a measured ttft not considered for --max-ttft-ms",
        ]
        current = measured_rows
    return current, version_notes, _ttft_refusal(current, request, excluded)


def _run_step_filters(
    current: list[Mapping],
    steps: Sequence[tuple[str, object]],
    request: Request,
    excluded: list[dict],
    failure_reasons: list[str],
) -> tuple[list[Mapping], Refusal | None]:
    for constraint, limit in steps:
        kept, dropped = _split(current, request, constraint, limit)
        if not kept:
            return [], _empty(constraint, limit, dropped, excluded, request, failure_reasons=failure_reasons)
        current = kept
    return current, None


def decide(rows: Sequence[Mapping], request: Request) -> Decision | Refusal:
    """Return the choice, or a refusal that names the constraint and the gap."""

    pool, excluded, failure_reasons = _partition_eligible_rows(rows, request)
    steps, later = _build_filter_steps(request)
    identity = [name for name, _ in steps if name in {"task", "model", "device", "concurrency"}][-1]
    identity_index = next(i for i, (name, _) in enumerate(steps) if name == identity)

    current, refusal = _run_step_filters(pool, steps[: identity_index + 1], request, excluded, failure_reasons)
    if refusal is not None:
        return refusal
    current, pool, version_notes = _apply_ladder_cutoff(current, pool, request)

    current, refusal = _run_step_filters(current, steps[identity_index + 1 :], request, excluded, failure_reasons)
    if refusal is not None:
        return refusal

    current, version_notes, refusal = _apply_ttft_gate(current, request, excluded, version_notes)
    if refusal is not None:
        return refusal

    current, refusal = _run_step_filters(current, later, request, excluded, failure_reasons)
    if refusal is not None:
        return refusal

    direction = "higher" if request.task == "generate" else "lower"
    metric = "decode_tok_s" if request.task == "generate" else "warm_latency_ms"
    ranked = [row for row in current if _rank_bound(row, request) is not None]
    if not ranked:
        return _empty(metric, None, current, excluded, request, failure_reasons=failure_reasons)

    ranked.sort(key=lambda row: _rank_key(row, request))
    winner = ranked[0]
    rival = next((row for row in ranked[1:] if candidate_of(row) != candidate_of(winner)), None)
    runners = _runners(pool, winner, ranked, request)
    return Decision(
        _document(winner, rival, ranked, runners, excluded, request, direction, metric, pool, version_notes)
    )


def _document(
    winner: Mapping,
    rival: Mapping | None,
    ranked: list[Mapping],
    runners: list[dict],
    excluded: list[dict],
    request: Request,
    direction: str,
    metric: str,
    pool: Sequence[Mapping],
    version_notes: Sequence[str] = (),
) -> dict:
    bound = _rank_bound(winner, request)
    assert bound is not None  # noqa: S101  # rank only sees a row that has a bound
    notes: list[str] = list(version_notes)
    if rival is not None:
        next_bound = _rank_bound(rival, request)
        assert next_bound is not None  # noqa: S101  # rank only sees a row that has a bound
        delta = (bound - next_bound) if direction == "higher" else (next_bound - bound)
        next_id: str | None = str(rival["id"])
    else:
        next_bound = None
        delta = None
        next_id = None
        notes.append("no other candidate")  # the margin is between distinct candidates, never between two shapes
    if "5090" not in request.busy and not _any_5090(pool, request):
        notes.append("no 5090 row")
    remote = _is_remote(winner)
    plan = _plan_args(winner) if _is_runpod(winner) else None
    if remote and request.budget_left_usd is None:
        notes.append("budget unchecked")
    budget = "not_applicable"
    if remote and request.budget_left_usd is None:
        budget = "unchecked"
    elif remote:
        budget = "within"
    document = {
        "version": 1,
        "task": request.task,
        "model": _model_label(winner),
        "engine": {
            "name": winner["engine"]["name"],
            "version": winner["engine"]["version"],
        },
        "device": winner["device"],
        "settings": dict(winner.get("settings") or {}),
        "receipts": [str(winner["id"])],
        "margin": {
            "metric": metric,
            "direction": direction,
            "bound": bound,
            "next_bound": next_bound,
            "delta": delta,
            "next_id": next_id,
        },
        "runners_up": runners,
        "excluded": excluded,
        "flags": _flags(winner, request),
        "notes": notes,
        "budget": budget,
    }
    if request.task == "generate":
        document["concurrency"] = request.concurrency
        document["ranked_field"] = "decode_tok_s"
        notes.append(
            f"ranked at concurrency {request.concurrency} on decode_tok_s, the pass aggregate across "
            f"{request.concurrency} concurrent request(s)"
        )
    if remote:
        document["remote"] = True
        remote_ident = winner.get("remote_device")
        if isinstance(remote_ident, Mapping):
            document["remote_device"] = dict(remote_ident)
    if plan is not None:
        document["offrig_plan"] = plan
        worst = _worst_case(winner)
        if worst is not None:
            document["worst_case_usd"] = worst
    return document


def _any_5090(pool: Sequence[Mapping], request: Request) -> bool:
    """True when a 5090 row matches task, model, thinking, context and the pins.

    Busy and metric floors are not part of this. A 5090 row that lost on the
    bound is still a row. The "no 5090 row" note is only for a request that
    never had one.
    """

    for row in pool:
        if row.get("device") != "5090":
            continue
        if not _task_model(row, request):
            continue
        if request.thinking is not None and not _thinking_matches(_thinking(row), request.thinking):
            continue
        if request.ctx is not None and not _meets_ctx(row, request.ctx):
            continue
        if request.quote_rule is not None and _quote_rule(row) != request.quote_rule:
            continue
        if request.num_predict is not None and _num_predict(row) != request.num_predict:
            continue
        return True
    return False


def _runners(pool: Sequence[Mapping], winner: Mapping, ranked: list[Mapping], request: Request) -> list[dict]:
    ranked_ids = {str(row["id"]) for row in ranked}
    winner_id = str(winner["id"])
    ordered: list[Mapping] = [row for row in ranked if str(row["id"]) != winner_id]
    rest = [
        row
        for row in pool
        if _task_model(row, request) and str(row["id"]) not in ranked_ids and str(row["id"]) != winner_id
    ]
    rest.sort(key=lambda row: str(row["id"]))
    found: list[dict] = []
    for row in ordered + rest:
        if request.task == "generate" and candidate_of(row) == candidate_of(winner):
            continue  # another shape of the winner's own candidate is not an alternative to it
        constraint, reason = _why(row, winner, request)
        found.append({"id": str(row["id"]), "constraint": constraint, "reason": reason})
    return found


def _why_identity_or_ops(row: Mapping, request: Request) -> tuple[str, str] | None:
    if request.device is not None and not matches_device_filter(row.get("device"), request.device):
        return "device", f"device {row.get('device')} does not match {request.device}"
    if request.thinking is not None and not _thinking_matches(_thinking(row), request.thinking):
        return "thinking", f"thinking {_thinking(row)} does not match {request.thinking}"
    if request.ctx is not None and not _meets_ctx(row, request.ctx):
        recorded = _length_tag(row)
        window = (row.get("settings") or {}).get("num_ctx")
        if recorded is None and isinstance(window, int):
            return "ctx", f"num_ctx {window} does not cover {request.ctx}"
        return "ctx", f"measured length {'none' if recorded is None else recorded}, requested {request.ctx}"
    if request.quote_rule is not None and _quote_rule(row) != request.quote_rule:
        return "quote_rule", f"quote_rule {_quote_rule(row)} does not match {request.quote_rule}"
    if request.num_predict is not None and _num_predict(row) != request.num_predict:
        return "num_predict", f"num_predict {_num_predict(row)} does not match {request.num_predict}"
    if row.get("device") in request.busy:
        return "busy", f"{row.get('device')} is busy"
    if _is_runpod(row) and _plan_args(row) is None:
        return "remote_plan", "remote row has no offrig_plan profile and max_hours"
    if request.budget_left_usd is not None and _is_remote(row) and not _within_budget(row, request.budget_left_usd):
        return "budget", _budget_reason(row, request.budget_left_usd)
    return None


def _why_floor_or_latency(row: Mapping, request: Request) -> tuple[str, str] | None:
    for name in sorted(request.min_metrics):
        if not _meets_min(row, name, request.min_metrics[name]):
            bound = _floor_bound(row, name)
            return _public_constraint(f"min:{name}"), _short_reason(name, bound, request.min_metrics[name])
    if request.max_latency_ms is not None and not _meets_max_latency(row, request.max_latency_ms):
        return "max_latency_ms", _latency_reason(latency_bound_ms(row), request.max_latency_ms)
    if request.max_ttft_ms is not None and not _meets_ttft(row, request.max_ttft_ms):
        return "max_ttft_ms", _latency_reason(ttft_bound_ms(row), request.max_ttft_ms).replace("latency", "ttft")
    return None


def _why(row: Mapping, winner: Mapping, request: Request) -> tuple[str, str]:
    early = _why_identity_or_ops(row, request) or _why_floor_or_latency(row, request)
    if early is not None:
        return early
    mine = _rank_bound(row, request)
    theirs = _rank_bound(winner, request)
    metric = "decode_tok_s" if request.task == "generate" else "warm_latency_ms"
    if mine is None:
        return metric, f"no conservative {metric} bound (no repeat spread)"
    if theirs is not None and mine == theirs and row.get("device") == "5090" and winner.get("device") != "5090":
        return "tie_break", "tie on the conservative bound; the choice leaves the 5090 free"
    if theirs is not None and mine == theirs:
        return "tie_break", "tie on the conservative bound; the lower row id won"
    return metric, f"conservative bound {mine:g} lost to {theirs:g}"


def _empty(
    constraint: str,
    limit: object,
    dropped: Sequence[Mapping],
    excluded: list[dict],
    request: Request,
    *,
    failure_reasons: Sequence[str] = (),
) -> Refusal:
    closest_row, closest = _closest(constraint, limit, dropped)
    experiment = experiment_of(closest_row) if closest_row is not None else "unregistered"
    gap = ""
    if closest and closest.get("gap") is not None:
        gap = f" Closest miss {closest['id']} is short by {closest['gap']:g}."
    elif closest:
        gap = f" Closest miss is {closest['id']}."
    else:
        gap = " Nothing was close."
    hint = (
        f"The constraint that emptied the set is {constraint}.{gap} Experiment {experiment} is the cell that would "
        f"fill it."
    )
    if constraint.startswith("min:") or constraint in {
        "decode_tok_s",
        "warm_latency_ms",
        "max_latency_ms",
        "max_ttft_ms",
    }:
        hint += " The bound is the conservative end of the measured spread, not the median."
    if constraint == "concurrency":
        available = sorted({row_concurrency(row) for row in dropped})
        hint += f" Rows exist at concurrency {', '.join(map(str, available))}; none at {limit}."
    if failure_reasons:
        hint += " Measured failure reasons: " + "; ".join(_counted(failure_reasons)) + "."
    return Refusal(
        {
            "code": "no_candidate",
            "message": "no row meets the constraints",
            "hint": hint,
            "constraint": _public_constraint(constraint),
            "closest": closest,
            "experiment": experiment,
            "excluded": excluded,
        }
    )


def _counted(reasons: Sequence[str]) -> list[str]:
    """Each distinct reason once, with how many rows gave it (a refusal used to repeat one reason about 20 times)."""

    counts: dict[str, int] = {}
    for reason in reasons:
        counts[reason] = counts.get(reason, 0) + 1
    return [reason if n == 1 else f"{reason} (x{n})" for reason, n in counts.items()]


def _ttft_refusal(rows: Sequence[Mapping], request: Request, excluded: list[dict]) -> Refusal | None:
    modes = [prefix_mode(row) for row in rows]
    known = [mode for mode in modes if mode is not None]
    missing = len(known) != len(modes)
    mixed = len(set(known)) > 1
    if not missing and not mixed:
        return None
    if missing:
        code = "prefix_caching_unknown"
        hint = (
            "settings.prefix_caching is unset, so TTFT cannot be routed. "
            "Unset means unknown, not a shared cache mode."
        )
    else:
        code = "prefix_caching_mixed"
        listed = ", ".join(sorted(set(known)))
        hint = f"settings.prefix_caching differs across the compared rows ({listed}), so TTFT cannot be routed."
    sample = rows[0]
    return Refusal(
        {
            "code": code,
            "message": "TTFT is not comparable on these rows",
            "hint": hint,
            "constraint": "max_ttft_ms",
            "closest": {
                "id": str(sample["id"]),
                "metric": "ttft_ms",
                "bound": None,
                "limit": request.max_ttft_ms,
                "gap": None,
            },
            "experiment": experiment_of(sample),
            "excluded": excluded,
        }
    )


def _closest(constraint: str, limit: object, dropped: Sequence[Mapping]) -> tuple[Mapping | None, dict | None]:
    if not dropped:
        return None, None
    if constraint.startswith("min:") and isinstance(limit, (int, float)):
        name = constraint.split(":", 1)[1]
        return _closest_short(dropped, name, float(limit), higher=True, metric=constraint)
    if constraint == "max_latency_ms" and isinstance(limit, (int, float)):
        return _closest_latency(dropped, float(limit), latency_bound_ms, "warm_latency_ms", constraint)
    if constraint == "max_ttft_ms" and isinstance(limit, (int, float)):
        return _closest_latency(dropped, float(limit), ttft_bound_ms, "ttft_ms", constraint)
    if constraint in {"decode_tok_s", "warm_latency_ms"}:
        return _closest_missing_bound(dropped, constraint)
    row = min(dropped, key=lambda item: str(item["id"]))
    bound = _identity_bound(row, constraint)
    return row, {
        "id": str(row["id"]),
        "metric": _public_constraint(constraint),
        "bound": bound,
        "limit": limit if isinstance(limit, (int, float)) else None,
        "gap": None,
    }


def _closest_short(
    dropped: Sequence[Mapping], name: str, limit: float, *, higher: bool, metric: str
) -> tuple[Mapping | None, dict | None]:
    scored: list[tuple[float, str, Mapping, float]] = []
    for row in dropped:
        bound = _floor_bound(row, name)
        if bound is None:
            continue
        gap = (limit - bound) if higher else (bound - limit)
        scored.append((gap, str(row["id"]), row, bound))
    if not scored:
        row = min(dropped, key=lambda item: str(item["id"]))
        return row, {"id": str(row["id"]), "metric": metric, "bound": None, "limit": limit, "gap": None}
    gap, _, row, bound = min(scored)
    return row, {"id": str(row["id"]), "metric": metric, "bound": bound, "limit": limit, "gap": gap}


def _closest_latency(dropped, limit, bound_of, metric, constraint):
    scored = []
    for row in dropped:
        bound = bound_of(row)
        if bound is None:
            continue
        scored.append((bound - limit, str(row["id"]), row, bound))
    if not scored:
        row = min(dropped, key=lambda item: str(item["id"]))
        return row, {"id": str(row["id"]), "metric": metric, "bound": None, "limit": limit, "gap": None}
    gap, _, row, bound = min(scored)
    return row, {"id": str(row["id"]), "metric": constraint, "bound": bound, "limit": limit, "gap": gap}


def _closest_missing_bound(dropped: Sequence[Mapping], metric: str) -> tuple[Mapping | None, dict | None]:
    row = min(dropped, key=lambda item: str(item["id"]))
    return row, {"id": str(row["id"]), "metric": metric, "bound": None, "limit": None, "gap": None}


def _identity_bound(row: Mapping, constraint: str) -> float | None:
    if constraint == "quote_rule":
        value = _quote_rule(row)
        return float(value) if isinstance(value, int) else None
    if constraint == "num_predict":
        value = _num_predict(row)
        return float(value) if isinstance(value, int) else None
    if constraint == "ctx":
        length = _length_tag(row)
        return float(length) if length is not None else None
    return None


def _split(
    rows: Sequence[Mapping], request: Request, constraint: str, limit: object
) -> tuple[list[Mapping], list[Mapping]]:
    kept: list[Mapping] = []
    dropped: list[Mapping] = []
    for row in rows:
        if _keeps(row, request, constraint, limit):
            kept.append(row)
        else:
            dropped.append(row)
    return kept, dropped


_KEEP_HANDLERS: dict[str, Callable[[Mapping, Request, object], bool]] = {
    "task": lambda row, req, _lim: row.get("task") == req.task,
    "model": lambda row, req, _lim: _model_matches(row, req.model),
    "device": lambda row, _req, lim: matches_device_filter(row.get("device"), str(lim)),
    "thinking": lambda row, _req, lim: _thinking_matches(_thinking(row), str(lim)),
    "concurrency": lambda row, _req, lim: row_concurrency(row) == lim,
    "ctx": lambda row, _req, lim: _meets_ctx(row, _as_int(lim)),
    "quote_rule": lambda row, _req, lim: _quote_rule(row) == lim,
    "num_predict": lambda row, _req, lim: _num_predict(row) == lim,
    "busy": lambda row, req, _lim: row.get("device") not in req.busy,
    "remote_plan": lambda row, _req, _lim: not _is_runpod(row) or _plan_args(row) is not None,
    "budget": lambda row, _req, lim: (not _is_remote(row)) or _within_budget(row, _as_float(lim)),
    "max_latency_ms": lambda row, _req, lim: _meets_max_latency(row, _as_float(lim)),
    "max_ttft_ms": lambda row, _req, lim: _meets_ttft(row, _as_float(lim)),
}


def _keeps(row: Mapping, request: Request, constraint: str, limit: object) -> bool:
    handler = _KEEP_HANDLERS.get(constraint)
    if handler is not None:
        return handler(row, request, limit)
    if constraint.startswith("min:"):
        return _meets_min(row, constraint.split(":", 1)[1], _as_float(limit))
    return True


def _public_constraint(constraint: str) -> str:
    if constraint.startswith("min:"):
        return "min_" + _norm(constraint.split(":", 1)[1])
    return constraint


def _short_reason(name: str, bound: float | None, limit: float) -> str:
    if bound is None:
        return f"no conservative bound for {name}"
    return f"conservative bound {bound:g} is under the floor {limit:g}"


def _latency_reason(bound: float | None, limit: float) -> str:
    if bound is None:
        return "no conservative latency bound"
    return f"conservative bound {bound:g} ms exceeds {limit:g} ms"


def _budget_reason(row: Mapping, budget: float) -> str:
    worst = _worst_case(row)
    if worst is None:
        return "no worst_case_usd on the row, so the budget flag cannot be checked"
    return f"worst case {worst:g} USD exceeds budget left {budget:g} USD"
