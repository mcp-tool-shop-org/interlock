"""Fill-the-card search.

The floor window is one grain. It is loaded and confirmed before any candidate.
That confirm is the CUDA_Host baseline, and it is the shared reading the shared
gate compares against. The candidate search then starts at the cap: the trained
context length, or the spec cap when that is lower. Nothing above that cap is
loaded. When the cap fits, the search may still climb toward the cap and bisect
on the grain. When it does not fit, the search halves until a window does, then
bisects upward. A window refused only by ``predicted_over`` is tried again once
a later resident load can correct that prediction.

Confirmation walks up from the floor to the highest load that fit. The floor
confirm is not probed again. A window that exceeds ``abort_mib`` or fails
residency stops the walk. So does a spill.

The shared gate applies when the confirm's peak dedicated is at or above
``shared_gate_from_mib``. Below that, shared growth is recorded and is not a
spill. The prompt-rate gate is a cliff against the next lower confirmed window,
not against the floor. A missing shared reading or a missing prompt rate is a
spill. Decode tokens per second and raw time-to-first-token are recorded and
are not gates.

``limit`` is ``predicted`` when ``predicted_over`` stopped the search,
``margin`` when residency or ``abort_mib`` stopped it, and ``max_ctx`` when
the cap stopped it. A measured abort on the confirm walk is ``margin``,
including when the search had already stopped on ``predicted_over``. A spill
keeps the label the search had set. The cap keeps ``max_ctx``.

The watchdog is not this search. ``abort_mib`` is the sampler's own stop.
"""

from __future__ import annotations

from dataclasses import dataclass, field


class SearchError(Exception):
    """The search was given a context it cannot start from."""


SHARED_GROWTH_MIB = 256
PROMPT_RATIO = 0.5
# abort_mib minus one grain. The shared gate stays quiet below this.
SHARED_GATE_FROM_MIB = 28452
# A matching allowance for the idle-card pin. Not the spill threshold.
ADAPTER_MATCH_TOLERANCE_MIB = 512
PREDICTED_OVER = "predicted_over"


@dataclass(frozen=True)
class Observation:
    resident: bool
    peak_mib: int | None
    tok_s: float | None = None
    ttft_ms: float | None = None
    error: str | None = None
    shared_mib: int | None = None
    prompt_tok_s: float | None = None
    shared_baseline: int | None = None
    baseline_taken: bool = False
    dedicated_delta: int | None = None


@dataclass
class SearchResult:
    max_ctx: int | None
    reason: str
    calls: list[tuple] = field(default_factory=list)
    peak_mib: int | None = None
    tok_s: float | None = None
    ttft_ms: float | None = None
    limit: str | None = None
    prompt_tok_s: float | None = None
    shared_mib: int | None = None
    dedicated_delta: int | None = None
    gates: list[dict] = field(default_factory=list)


def over_margin(obs: Observation, abort_mib: int) -> bool:
    if obs.error or not obs.resident or obs.peak_mib is None:
        return True
    return obs.peak_mib > abort_mib


def shared_gate_applies(peak: object, shared_gate_from_mib: int = SHARED_GATE_FROM_MIB) -> bool:
    """The shared gate counts only at or above the pre-registered dedicated peak."""

    if isinstance(peak, bool) or not isinstance(peak, int):
        return False
    return peak >= shared_gate_from_mib


def is_spill(
    obs: Observation,
    reference: Observation,
    *,
    shared_growth_mib: int,
    prompt_ratio: float,
    shared_gate_from_mib: int = SHARED_GATE_FROM_MIB,
    prompt_reference: Observation | None = None,
) -> bool:
    """True when shared memory grew past the threshold, or the prompt rate fell.

    ``reference`` is the floor confirm, and it is the shared comparison.
    Shared growth spills only when this window's peak dedicated is at or above
    ``shared_gate_from_mib``. Below that the growth is not a spill. The prompt
    comparison uses ``prompt_reference`` when it is passed, otherwise
    ``reference``. That reference is the next lower confirmed window. A
    pre-window reading stored on the observation is the idle sample and is not
    this comparison. Missing shared usage or ``prompt_tok_s`` on either side
    is a spill. Decode ``tok_s`` and ``ttft_ms`` are ignored here.
    """

    prompt_ref = reference if prompt_reference is None else prompt_reference
    baseline = reference.shared_mib
    if baseline is None or obs.shared_mib is None:
        return True
    if shared_gate_applies(obs.peak_mib, shared_gate_from_mib):
        if obs.shared_mib - baseline > shared_growth_mib:
            return True
    if prompt_ref.prompt_tok_s is None or obs.prompt_tok_s is None:
        return True
    if obs.prompt_tok_s < prompt_ref.prompt_tok_s * prompt_ratio:
        return True
    return False


def fit_prompt(seed: str, target_tokens: int, count_tokens) -> str:
    """Repeat ``seed`` up to ``target_tokens``, then keep the shortest prefix."""

    if not isinstance(seed, str) or not seed:
        raise SearchError("a prompt seed is required")
    if target_tokens < 1:
        raise SearchError("a prompt needs at least one token")
    block = seed
    while count_tokens(block) < target_tokens:
        block += seed
        if len(block) > 1_000_000:
            raise SearchError("the seed never reaches the token target")
    low = 1
    high = len(block)
    while low < high:
        mid = (low + high) // 2
        if count_tokens(block[:mid]) >= target_tokens:
            high = mid
        else:
            low = mid + 1
    return block[:low]


def _word_cuts(text: str) -> list[int]:
    """Ends of each word, and of the whitespace that follows it.

    A cut is an index into ``text``. The prefix ``text[:cut]`` ends on a word
    boundary, so the trim never splits a word.
    """

    cuts: list[int] = []
    index = 0
    length = len(text)
    while index < length:
        while index < length and text[index].isspace():
            index += 1
        if index >= length:
            break
        while index < length and not text[index].isspace():
            index += 1
        cuts.append(index)
        space = index
        while space < length and text[space].isspace():
            space += 1
        if space != index:
            cuts.append(space)
        index = space
    return cuts


def _as_count(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise SearchError("the token count must be a non-negative integer")
    return value


def fit_prompt_words(seed: str, target_tokens: int, count_tokens) -> tuple[str, int, str]:
    """Repeat the whole seed, then trim on word boundaries.

    The prefix counts as exactly ``target_tokens`` when a word boundary lands
    on that count. Otherwise it is the shortest word-prefix whose count is
    still at least the target. The result is ``(prefix, count, fit)`` where
    ``fit`` is ``exact`` or ``shortest_at_or_above``.

    The number of repeats is estimated from the seed's own count, so a long
    target takes a few counts, not one count per repeat. Adding one seed at a
    time cost thousands of counts at a 118k-token target, each re-reading the
    whole prompt (E5's first live run, 2026-10-12). The trim then searches only
    the words past the longest prefix already known to be short.

    A longer prefix is assumed to count as at least as many tokens, the same
    assumption :func:`fit_prompt` makes for characters. This trim is the Ollama
    dataset rule. Engines with a local tokenizer keep :func:`fit_prompt`.
    """

    if not isinstance(seed, str) or not seed.strip():
        raise SearchError("a prompt seed is required")
    if isinstance(target_tokens, bool) or not isinstance(target_tokens, int) or target_tokens < 1:
        raise SearchError("a prompt needs at least one token")
    per_seed = _as_count(count_tokens(seed))
    repeats = max(1, -(-target_tokens // per_seed)) if per_seed > 0 else 1
    if len(seed) * repeats > 1_000_000:
        raise SearchError("the seed never reaches the token target")
    short_len = 0  # the longest prefix length known to count below the target
    if repeats > 1:
        below = seed * (repeats - 1)
        if _as_count(count_tokens(below)) < target_tokens:
            short_len = len(below)
        else:
            repeats = repeats - 1
    block = seed * repeats
    counted = _as_count(count_tokens(block))
    while counted < target_tokens:
        short_len = len(block)
        per = max(1, counted // repeats)
        more = max(1, -(-(target_tokens - counted) // per))
        block += seed * more
        repeats += more
        if len(block) > 1_000_000:
            raise SearchError("the seed never reaches the token target")
        counted = _as_count(count_tokens(block))
    cuts = _word_cuts(block)
    low = 0
    while low < len(cuts) - 1 and cuts[low] <= short_len:
        low += 1
    high = len(cuts) - 1
    best_text, best_count = block, counted
    while low < high:
        mid = (low + high) // 2
        text = block[: cuts[mid]]
        number = _as_count(count_tokens(text))
        if number >= target_tokens:
            high = mid
            best_text, best_count = text, number
        else:
            low = mid + 1
    fit = "exact" if best_count == target_tokens else "shortest_at_or_above"
    return best_text, best_count, fit


def _reading(kind: str, ctx: int, obs: Observation, reason: str) -> tuple:
    """One search call, in the order the receipt stores it."""

    return (kind, ctx, obs.peak_mib, obs.shared_mib, obs.prompt_tok_s, reason)


def _load_reason(obs: Observation, abort_mib: int) -> str:
    if obs.error:
        return obs.error
    if not obs.resident:
        return "not resident"
    if obs.peak_mib is None or obs.peak_mib > abort_mib:
        return "over abort_mib"
    return "resident"


def _halve(ctx: int, grain: int) -> int | None:
    """The next smaller grain multiple, or None at the floor."""

    if ctx <= grain:
        return None
    nxt = (ctx // 2 // grain) * grain
    if nxt < grain:
        nxt = grain
    if nxt >= ctx:
        return None
    return nxt


def _bisect(low: int, high: int, grain: int, measure, abort_mib: int) -> int:
    """The largest grain point in ``(low, high)`` that fits. ``low`` already fits."""

    while high - low > grain:
        mid = low + (high - low) // 2
        snapped = low + ((mid - low) // grain) * grain
        if snapped <= low:
            snapped = low + grain
        if snapped >= high:
            break
        obs = measure(snapped, "load")
        if over_margin(obs, abort_mib):
            high = snapped
        else:
            low = snapped
    return low


def baseline_is_spilling(idle_mib: int, baseline_mib: int, host_sum_mib: float, *,
    allowance_mib: int = SHARED_GROWTH_MIB) -> bool:
    """The floor confirm, minus idle, is more than the CUDA_Host sum plus the allowance.

    Equality at the allowance is not spilling. The caller has the three readings.
    """

    return (baseline_mib - idle_mib) - host_sum_mib > allowance_mib


def floor_confirm_shared(calls: list[tuple]) -> tuple[int, int, float | None] | None:
    """``(ctx, shared_mib, prompt_tok_s)`` of the floor confirm.

    The floor is confirmed before any candidate, so the reference is the
    lowest confirm that has a shared reading. The first one at that window
    wins. A load is not the reference: the gates compare confirm with confirm.
    """

    chosen: tuple[int, int, float | None] | None = None
    for call in calls:
        if len(call) < 6 or call[0] != "confirm":
            continue
        ctx, shared, prompt = call[1], call[3], call[4]
        if isinstance(ctx, bool) or isinstance(shared, bool):
            continue
        if not isinstance(ctx, int) or not isinstance(shared, int):
            continue
        if chosen is not None and ctx >= chosen[0]:
            continue
        rate = prompt if isinstance(prompt, (int, float)) and not isinstance(prompt, bool) else None
        chosen = (ctx, shared, None if rate is None else float(rate))
    return chosen


def shared_deltas(calls: list[tuple], baseline_mib: int) -> list[dict]:
    """Each window's shared reading minus the baseline. A missing reading stays None."""

    rows = []
    for call in calls:
        shared = call[3] if len(call) > 3 else None
        delta = None
        if isinstance(shared, int) and not isinstance(shared, bool):
            delta = shared - baseline_mib
        rows.append({"kind": call[0], "ctx": call[1], "delta_mib": delta})
    return rows


def _floor_gate(ctx: int, obs: Observation, shared_gate_from_mib: int) -> dict:
    return {
        "ctx": ctx,
        "shared_gate_applied": shared_gate_applies(obs.peak_mib, shared_gate_from_mib),
        "prompt_neighbour_ctx": None,
        "prompt_neighbour_tok_s": None,
    }


def _validate_search_args(
    default_ctx: int,
    abort_mib: int,
    grain: int,
    shared_growth_mib: int,
    prompt_ratio: float,
    shared_gate_from_mib: int,
    max_ctx: int,
) -> None:
    if default_ctx < 1 or grain < 1:
        raise SearchError("default context and grain must be positive")
    if abort_mib < 1:
        raise SearchError("abort_mib must be positive")
    if shared_growth_mib < 0:
        raise SearchError("shared_growth_mib cannot be negative")
    if isinstance(shared_gate_from_mib, bool) or not isinstance(shared_gate_from_mib, int) or shared_gate_from_mib < 0:
        raise SearchError("shared_gate_from_mib cannot be negative")
    if not 0 < prompt_ratio <= 1:
        raise SearchError("prompt_ratio must be in (0, 1]")
    if grain > max_ctx:
        raise SearchError("the floor window is above the search cap")


class _SearchState:
    def __init__(
        self,
        *,
        probe,
        abort_mib: int,
        grain: int,
        shared_growth_mib: int,
        prompt_ratio: float,
        shared_gate_from_mib: int,
        max_ctx: int,
    ) -> None:
        self.probe = probe
        self.abort_mib = abort_mib
        self.grain = grain
        self.shared_growth_mib = shared_growth_mib
        self.prompt_ratio = prompt_ratio
        self.shared_gate_from_mib = shared_gate_from_mib
        self.max_ctx = max_ctx
        self.calls: list[tuple] = []
        self.loaded: dict[int, Observation] = {}
        self.limit: str | None = None
        self.gates: list[dict] = []
        self.predicted_blocked: list[int] = []
        self.real_fail_ctxs: list[int] = []

    def measure(self, ctx: int, kind: str) -> Observation:
        if ctx > self.max_ctx:
            raise SearchError(f"context {ctx} is above the search cap")
        obs = self.probe(ctx, kind)
        reason = _load_reason(obs, self.abort_mib) if kind == "load" else "confirm"
        self.calls.append(_reading(kind, ctx, obs, reason))
        if kind == "load":
            self.loaded[ctx] = obs
        return obs

    def note_failure(self, obs: Observation, ctx: int) -> str:
        if obs.error == PREDICTED_OVER:
            self.predicted_blocked.append(ctx)
            return "predicted"
        self.real_fail_ctxs.append(ctx)
        return "margin"

    def promote(self, low: int) -> tuple[int, str | None]:
        """Try prediction-only refusals above ``low`` again, smallest first.

        A real residency or abort failure stays a ceiling. The first window
        that still does not fit ends the climb, and the gap below it is bisected.
        """

        firm = min(self.real_fail_ctxs) if self.real_fail_ctxs else None
        pending = sorted(ctx for ctx in self.predicted_blocked if ctx > low and (firm is None or ctx < firm))
        cursor = low
        for ctx in pending:
            obs = self.measure(ctx, "load")
            if over_margin(obs, self.abort_mib):
                kind = self.note_failure(obs, ctx) if obs.error != PREDICTED_OVER else "predicted"
                if obs.error != PREDICTED_OVER and ctx not in self.real_fail_ctxs:
                    self.real_fail_ctxs.append(ctx)
                return _bisect(cursor, ctx, self.grain, self.measure, self.abort_mib), kind
            cursor = ctx
        return cursor, None

    def climb(self, start: int) -> int:
        """The largest load that fits at or above ``start``. ``start`` already fits."""

        ctx = start
        passed = start
        first_fail: int | None = None
        seen = {start}
        while True:
            doubled = ctx * 2
            if doubled <= ctx or doubled > self.max_ctx:
                self.limit = "max_ctx"
                break
            ctx = doubled
            if ctx in seen:
                break
            seen.add(ctx)
            obs = self.measure(ctx, "load")
            if over_margin(obs, self.abort_mib):
                first_fail = ctx
                self.limit = self.note_failure(obs, ctx)
                break
            passed = ctx
        if first_fail is not None:
            passed = _bisect(passed, first_fail, self.grain, self.measure, self.abort_mib)
        return passed

    def halve_from(self, default_ctx: int, first: Observation) -> int | None:
        self.note_failure(first, default_ctx)
        high = default_ctx
        low: int | None = None
        ctx = default_ctx
        while True:
            nxt = _halve(ctx, self.grain)
            if nxt is None:
                break
            ctx = nxt
            if ctx == self.grain:
                low = ctx
                break
            obs = self.measure(ctx, "load")
            if not over_margin(obs, self.abort_mib):
                low = ctx
                break
            self.note_failure(obs, ctx)
            high = ctx
        if low is None:
            return None
        self.limit = "margin"
        return _bisect(low, high, self.grain, self.measure, self.abort_mib)

    def find_last_pass(self, default_ctx: int) -> int | None:
        if default_ctx <= self.grain:
            last_pass: int | None = self.climb(self.grain)
        else:
            first = self.measure(default_ctx, "load")
            if over_margin(first, self.abort_mib):
                last_pass = self.halve_from(default_ctx, first)
            else:
                last_pass = self.climb(default_ctx)
        if last_pass is None or not self.predicted_blocked:
            return last_pass
        last_pass, stop = self.promote(last_pass)
        if self.real_fail_ctxs or stop == "margin":
            self.limit = "margin"
        elif stop == "predicted":
            self.limit = "predicted"
        elif last_pass in {default_ctx, self.max_ctx}:
            self.limit = "max_ctx"
        else:
            self.limit = "predicted"
        return last_pass

    def confirm_walk(self, floor_obs: Observation, last_pass: int) -> tuple[int, Observation]:
        best_ctx = self.grain
        best_obs = floor_obs
        pending = list(range(self.grain * 2, last_pass + 1, self.grain))
        if last_pass != self.grain and last_pass not in pending:
            pending.append(last_pass)
        for ctx in pending:
            obs = self.measure(ctx, "confirm")
            spilled = is_spill(
                obs,
                floor_obs,
                shared_growth_mib=self.shared_growth_mib,
                prompt_ratio=self.prompt_ratio,
                shared_gate_from_mib=self.shared_gate_from_mib,
                prompt_reference=best_obs,
            )
            self.gates.append(
                {
                    "ctx": ctx,
                    "shared_gate_applied": shared_gate_applies(obs.peak_mib, self.shared_gate_from_mib),
                    "prompt_neighbour_ctx": best_ctx,
                    "prompt_neighbour_tok_s": best_obs.prompt_tok_s,
                }
            )
            if over_margin(obs, self.abort_mib) or spilled:
                over = over_margin(obs, self.abort_mib)
                reason = "spill" if spilled and not over else _load_reason(obs, self.abort_mib)
                self.calls[-1] = _reading("confirm", ctx, obs, reason)
                if over_margin(obs, self.abort_mib):
                    self.limit = "margin"
                break
            self.calls[-1] = _reading("confirm", ctx, obs, "confirmed")
            best_ctx = ctx
            best_obs = obs
        return best_ctx, best_obs


def search(
    *,
    default_ctx: int,
    probe,
    abort_mib: int,
    grain: int = 2048,
    shared_growth_mib: int = SHARED_GROWTH_MIB,
    prompt_ratio: float = PROMPT_RATIO,
    shared_gate_from_mib: int = SHARED_GATE_FROM_MIB,
    max_ctx: int = 1_048_576,
) -> SearchResult:
    _validate_search_args(
        default_ctx, abort_mib, grain, shared_growth_mib, prompt_ratio, shared_gate_from_mib, max_ctx
    )
    state = _SearchState(
        probe=probe,
        abort_mib=abort_mib,
        grain=grain,
        shared_growth_mib=shared_growth_mib,
        prompt_ratio=prompt_ratio,
        shared_gate_from_mib=shared_gate_from_mib,
        max_ctx=max_ctx,
    )
    floor_load = state.measure(grain, "load")
    if over_margin(floor_load, abort_mib):
        return SearchResult(None, "no resident window", state.calls, limit="margin", gates=state.gates)
    floor_obs = state.measure(grain, "confirm")
    state.gates.append(_floor_gate(grain, floor_obs, shared_gate_from_mib))
    if over_margin(floor_obs, abort_mib) or is_spill(
        floor_obs,
        floor_obs,
        shared_growth_mib=shared_growth_mib,
        prompt_ratio=prompt_ratio,
        shared_gate_from_mib=shared_gate_from_mib,
    ):
        reason = "spill" if not over_margin(floor_obs, abort_mib) else _load_reason(floor_obs, abort_mib)
        state.calls[-1] = _reading("confirm", grain, floor_obs, reason)
        return SearchResult(None, "no confirmed window", state.calls, limit="margin", gates=state.gates)
    state.calls[-1] = _reading("confirm", grain, floor_obs, "confirmed")

    last_pass = state.find_last_pass(default_ctx)
    if last_pass is None:
        return SearchResult(None, "no resident window", state.calls, limit="margin", gates=state.gates)
    best_ctx, best_obs = state.confirm_walk(floor_obs, last_pass)
    return SearchResult(
        best_ctx,
        "confirmed",
        state.calls,
        peak_mib=best_obs.peak_mib,
        tok_s=best_obs.tok_s,
        ttft_ms=best_obs.ttft_ms,
        limit=state.limit,
        prompt_tok_s=best_obs.prompt_tok_s,
        shared_mib=best_obs.shared_mib,
        dedicated_delta=best_obs.dedicated_delta,
        gates=state.gates,
    )
