"""Explainable order-flow checklist rules for discretionary MNQ day trading."""

from __future__ import annotations

import threading

from dataclasses import dataclass
from decimal import ROUND_FLOOR, Decimal
from enum import StrEnum
from typing import Sequence

from app.market.features import calculate_short_term_volatility
from app.market.state import DepthLevel, MarketState
from app.strategy.setups import SetupConditionResult, SetupEvaluationResult

ORDER_FLOW_PLAN_NAME = "ORDER FLOW PLAN"
NANOSECONDS_PER_SECOND = Decimal("1000000000")
NANOSECONDS_PER_MINUTE = 60_000_000_000


class TradeDirection(StrEnum):
    """Supported trade directions for the order-flow checklist."""

    LONG = "long"
    SHORT = "short"


class BookSide(StrEnum):
    """Visible order-book side."""

    BID = "bid"
    ASK = "ask"


class ControlSide(StrEnum):
    """Current dominant side inferred from price and CVD."""

    BUYERS = "buyers"
    SELLERS = "sellers"
    BALANCED = "balanced"


@dataclass(frozen=True, slots=True)
class StrategyLevels:
    """Known higher-timeframe levels used to find direction of liquidity."""

    prior_day_high: Decimal | None = None
    prior_day_low: Decimal | None = None
    overnight_high: Decimal | None = None
    overnight_low: Decimal | None = None
    manual_levels: tuple[Decimal, ...] = ()
    psychological_interval: Decimal | None = Decimal("100")
    # High/low of the first RTH hour (09:30-10:30 New York). Known only once that hour
    # has finished, so both are None before 10:30. They are candidate targets only when
    # OrderFlowThresholds.use_initial_balance_levels is switched on.
    ib_high: Decimal | None = None
    ib_low: Decimal | None = None


@dataclass(frozen=True, slots=True)
class OrderFlowPlanContext:
    """Inputs that cannot be inferred safely from the current market-state window."""

    direction: TradeDirection
    levels: StrategyLevels
    defended_level_price: Decimal | None = None
    target_price: Decimal | None = None
    stop_price: Decimal | None = None
    session_open_timestamp_ns: int | None = None
    news_lockout_active: bool = False


@dataclass(frozen=True, slots=True)
class OrderFlowThresholds:
    """Tunable thresholds for the handwritten order-flow checklist."""

    tick_size: Decimal = Decimal("0.25")
    large_block_minimum: Decimal = Decimal("90")
    durable_block_min_snapshots: int = 3
    min_reload_count: int = 1
    absorption_volume_minimum: Decimal = Decimal("400")
    follow_through_volume_minimum: Decimal = Decimal("50")
    loading_liquidity_minimum: Decimal = Decimal("50")
    cvd_support_minimum: Decimal = Decimal("25")
    absorption_max_progress_ticks: Decimal = Decimal("3")
    min_reaction_ticks: Decimal = Decimal("1")
    min_continuation_ticks: Decimal = Decimal("2")
    minimum_target_ticks: Decimal = Decimal("4")
    minimum_stop_ticks: Decimal = Decimal("2")
    max_spread_ticks: Decimal = Decimal("4")
    max_volatility_ticks: Decimal = Decimal("12")
    max_price_velocity_ticks_per_second: Decimal = Decimal("8")
    # The speed check guards against chasing a market that is fast RIGHT NOW,
    # so volatility/velocity are measured over this trailing slice of market
    # time - never over the full analysis window. The 12-tick volatility cap
    # is calibrated for this short horizon; three minutes of any live MNQ
    # tape exceeds it almost always (measured 74-82% of real 180s windows).
    speed_tail_seconds: Decimal = Decimal("10")
    first_observation_minutes: int = 10
    # When False, the RTH opening-observation gate is skipped entirely so the
    # plan may evaluate outside 09:30-16:00 New York. The canonical profile
    # keeps this True (RTH only); the explicit "relaxed" research profile turns
    # it off. This is a visible profile choice, never a silent default change.
    enforce_opening_observation: bool = True
    min_reaction_snapshots: int = 3
    max_dol_distance_ticks: Decimal = Decimal("120")
    block_move_tolerance_ticks: Decimal = Decimal("2")
    # When > 0, block stability is judged over only this trailing slice of
    # market time instead of the whole window. A block defends a level in the
    # RECENT tape; over a full 180s window on a drifting book its dominant
    # price naturally spans many ticks (structurally unstable). Canonical
    # leaves this 0 (whole window); the relaxed research profile sets it.
    block_stability_tail_seconds: Decimal = Decimal("0")
    # When True, the first-RTH-hour high/low (once that hour is complete) join the
    # prior-day and overnight levels as candidate draw-on-liquidity targets. Off by
    # default so the canonical and relaxed profiles behave exactly as before; turning
    # it on is a visible profile choice that needs its own out-of-sample check.
    use_initial_balance_levels: bool = False


@dataclass(frozen=True, slots=True)
class LiquidityBlock:
    """A visible large block detected at one side and price."""

    side: BookSide
    price: Decimal
    peak_size: Decimal
    latest_size: Decimal
    observations: int
    first_seen_timestamp_ns: int
    last_seen_timestamp_ns: int
    reload_count: int
    vanished_by_end: bool

    def is_durable(self, thresholds: OrderFlowThresholds) -> bool:
        """Return whether the block persisted long enough to be trusted."""
        return self.observations >= thresholds.durable_block_min_snapshots


@dataclass(frozen=True, slots=True)
class DirectionOfLiquidity:
    """Nearest visible or known liquidity target in the intended direction."""

    direction: TradeDirection
    target_price: Decimal
    source: str
    distance_ticks: Decimal


def detect_liquidity_blocks(
    snapshots: Sequence[MarketState],
    thresholds: OrderFlowThresholds = OrderFlowThresholds(),
) -> tuple[LiquidityBlock, ...]:
    """Detect large visible bid/ask blocks and their durability/reload behavior."""
    global _last_detection
    _validate_thresholds(thresholds)
    if not snapshots:
        return ()
    # One decision asks for the same window's blocks several times (once per direction, again
    # inside the checklist), and so does every policy replaying the session with the same block
    # size. Of the thresholds only ``large_block_minimum`` enters the detection, so the same
    # immutable window and the same minimum give the same blocks.
    minimum = thresholds.large_block_minimum
    remembered_window, remembered_blocks = _last_detection
    if remembered_window is snapshots:
        known = remembered_blocks.get(minimum)
        if known is not None:
            return known

    detected = _detect_with_arrays(snapshots, minimum)
    if detected is None:
        detected = _detect_by_scanning(snapshots, minimum, thresholds)
    if (type(snapshots) is tuple and type(minimum) is Decimal
            and type(snapshots[0]) is MarketState and type(snapshots[-1]) is MarketState):
        if remembered_window is snapshots:
            remembered_blocks[minimum] = detected
        else:
            _last_detection = (snapshots, {minimum: detected})
    return detected


def _detect_by_scanning(
    snapshots: Sequence[MarketState],
    minimum: Decimal,
    thresholds: OrderFlowThresholds,
) -> tuple[LiquidityBlock, ...]:
    """Block detection written out level by level: the definition ``_detect_with_arrays`` follows."""
    candidates: set[tuple[BookSide, Decimal]] = set()
    # Each snapshot's price -> size per side: a block's history is then a lookup per snapshot
    # instead of a scan of the book per snapshot per candidate (same sizes). A snapshot whose
    # largest level is below the minimum has no candidate level, so its levels are not walked.
    bid_books: list[dict[Decimal, Decimal]] = []
    ask_books: list[dict[Decimal, Decimal]] = []
    for snapshot in snapshots:
        bid_levels, bid_sizes, bid_peak, ask_levels, ask_sizes, ask_peak = _book_summary(snapshot)
        if bid_peak is not None and bid_peak >= minimum:
            for level in bid_levels:
                if level.size >= minimum:
                    candidates.add((BookSide.BID, level.price))
        bid_books.append(bid_sizes)
        if ask_peak is not None and ask_peak >= minimum:
            for level in ask_levels:
                if level.size >= minimum:
                    candidates.add((BookSide.ASK, level.price))
        ask_books.append(ask_sizes)

    zero = Decimal("0")
    blocks = tuple(
        _build_liquidity_block(
            snapshots, side, price, thresholds,
            sizes=[book.get(price, zero) for book in (bid_books if side == BookSide.BID else ask_books)])
        for side, price in sorted(candidates, key=lambda item: (item[0].value, item[1]))
    )
    return tuple(block for block in blocks if block.peak_size >= minimum)


# --- Speed only: block detection as array arithmetic over the window ------------------------------
# An evaluation looks at every candidate price in every snapshot of a three-minute window (about 720
# snapshots, dozens of candidates): on a busy day that scan was most of the replay's time. The same
# statistics are computed here a column at a time with NumPy. Every value equals the scan's - peak
# and latest sizes and prices are the very Decimal objects the scan would pick - and any window the
# arithmetic cannot represent exactly (a price listed twice on one side, a size or threshold a float
# cannot hold exactly, something that is not a MarketState) is left to ``_detect_by_scanning``.

_PRICE_IDS: dict[Decimal, int] = {}      # one small integer per distinct price value (never reused)
_PRICE_BY_ID: list[Decimal] = []         # the first price object given each id
_PRICE_ID_LOCK = threading.Lock()
# (price ids, sizes, levels, prices strictly falling, prices strictly rising)
_SideArrays = tuple["np.ndarray", "np.ndarray", tuple[DepthLevel, ...], bool, bool]
_recent_arrays: dict[int, tuple[MarketState, tuple[_SideArrays, _SideArrays] | None]] = {}
_older_arrays: dict[int, tuple[MarketState, tuple[_SideArrays, _SideArrays] | None]] = {}
_last_window: tuple[object, object] = (None, None)


def _price_id(price: Decimal) -> int:
    known = _PRICE_IDS.get(price)
    if known is None:
        with _PRICE_ID_LOCK:            # the two tables must agree even if two threads add prices
            known = _PRICE_IDS.get(price)
            if known is None:
                _PRICE_BY_ID.append(price)
                known = _PRICE_IDS[price] = len(_PRICE_BY_ID) - 1
    return known


def _side_arrays(levels: tuple[DepthLevel, ...]) -> _SideArrays | None:
    import numpy as np

    prices = [level.price for level in levels]
    if len(set(prices)) != len(prices):
        return None                      # a price twice on one side: the scan keeps the first
    sizes: list[float] = []
    for level in levels:
        size = level.size
        if type(size) is not Decimal:
            return None
        as_float = float(size)
        if Decimal(as_float) != size:
            return None                  # not exactly representable: compare as Decimals instead
        sizes.append(as_float)
    return (np.fromiter((_price_id(price) for price in prices), dtype=np.int64, count=len(prices)),
            np.array(sizes, dtype=np.float64), levels,
            _strictly(prices, falling=True), _strictly(prices, falling=False))


def _strictly(prices: Sequence[Decimal], *, falling: bool) -> bool:
    return all((earlier > later) if falling else (earlier < later) for earlier, later in zip(prices, prices[1:]))


def _snapshot_arrays(snapshot: MarketState) -> tuple[_SideArrays, _SideArrays] | None:
    """Both sides of one snapshot as arrays, remembered by identity (a MarketState never changes)."""
    global _recent_arrays, _older_arrays
    key = id(snapshot)
    entry = _recent_arrays.get(key)
    if entry is not None and entry[0] is snapshot:
        return entry[1]
    entry = _older_arrays.get(key)
    if entry is None or entry[0] is not snapshot:
        bids = _side_arrays(_depth_for_side(snapshot, BookSide.BID))
        asks = _side_arrays(_depth_for_side(snapshot, BookSide.ASK))
        entry = (snapshot, None if bids is None or asks is None else (bids, asks))
    if len(_recent_arrays) >= _SUMMARY_LIMIT:
        _older_arrays = _recent_arrays
        _recent_arrays = {}
    _recent_arrays[key] = entry       # holding the snapshot keeps its id from being reused
    return entry[1]


def _window_arrays(snapshots: Sequence[MarketState]):  # noqa: ANN202 - internal NumPy layout
    """Every snapshot's levels, one side after the other, as flat arrays (None: not representable)."""
    global _last_window
    import numpy as np

    if _last_window[0] is snapshots:
        return _last_window[1]
    rows_of_arrays = []
    for snapshot in snapshots:
        if type(snapshot) is not MarketState:
            return None
        arrays = _snapshot_arrays(snapshot)
        if arrays is None:
            return None
        rows_of_arrays.append(arrays)
    window = []
    for side_index in (0, 1):
        sides = [arrays[side_index] for arrays in rows_of_arrays]
        lengths = np.fromiter((len(side[2]) for side in sides), dtype=np.int64, count=len(sides))
        starts = np.concatenate(([0], np.cumsum(lengths)[:-1])) if len(sides) else np.zeros(0, np.int64)
        ids = np.concatenate([side[0] for side in sides]) if len(sides) else np.zeros(0, np.int64)
        sizes = np.concatenate([side[1] for side in sides]) if len(sides) else np.zeros(0, np.float64)
        rows = np.repeat(np.arange(len(sides), dtype=np.int64), lengths)
        falling = np.fromiter((side[3] for side in sides), dtype=bool, count=len(sides))
        rising = np.fromiter((side[4] for side in sides), dtype=bool, count=len(sides))
        window.append((ids, sizes, rows, starts, [side[2] for side in sides], falling, rising))
    result = tuple(window)
    if type(snapshots) is tuple:
        _last_window = (snapshots, result)
    return result


def _detect_with_arrays(snapshots: Sequence[MarketState], minimum: Decimal) -> tuple[LiquidityBlock, ...] | None:
    if type(minimum) is not Decimal or not minimum.is_finite():
        return None
    threshold = float(minimum)
    if Decimal(threshold) != minimum:
        return None
    window = _window_arrays(snapshots)
    if window is None:
        return None
    bids, asks = window
    # The scan sorts blocks by (side, price): "ask" < "bid".
    return (*_side_blocks(snapshots, asks, BookSide.ASK, minimum, threshold),
            *_side_blocks(snapshots, bids, BookSide.BID, minimum, threshold))


def _side_blocks(snapshots, side_arrays, side: BookSide, minimum: Decimal, threshold: float):  # noqa: ANN001, ANN202
    import numpy as np

    ids, sizes, rows, starts, levels, _falling, _rising = side_arrays
    if not len(sizes):
        return ()
    at_or_above = sizes >= threshold
    if not at_or_above.any():
        return ()
    count = len(snapshots)
    candidates = np.unique(ids[at_or_above])                 # sorted price ids
    column_of = np.searchsorted(candidates, ids)
    column_of[column_of >= len(candidates)] = 0
    present = candidates[column_of] == ids                   # entries at a candidate price
    entries = np.flatnonzero(present)
    columns = column_of[entries]
    matrix = np.zeros((count, len(candidates)), dtype=np.float64)
    matrix[rows[entries], columns] = sizes[entries]
    entry_at = np.full((count, len(candidates)), -1, dtype=np.int64)
    entry_at[rows[entries], columns] = entries

    seen = matrix >= threshold
    observations = seen.sum(axis=0)
    first_row = seen.argmax(axis=0)
    last_row = count - 1 - seen[::-1].argmax(axis=0)
    peak_row = matrix.argmax(axis=0)                         # first snapshot holding the largest size
    if count >= 2:
        rising = seen[1:] & ~seen[:-1]
        falling = ~seen[1:] & seen[:-1]
        first_fall = np.where(falling.any(axis=0), falling.argmax(axis=0), count)
        # A reload is a return to the minimum after the block has once dropped below it.
        reloads = (rising & (np.arange(count - 1)[:, None] > first_fall[None, :])).sum(axis=0)
    else:
        reloads = np.zeros(len(candidates), dtype=np.int64)
    # The price object: the first level at that price, in snapshot order, at or above the minimum.
    qualifying = np.flatnonzero(at_or_above)
    _, first_index = np.unique(column_of[qualifying], return_index=True)
    first_entry = qualifying[first_index]

    def level_of(entry: int) -> DepthLevel:
        row = int(rows[entry])
        return levels[row][int(entry - starts[row])]

    zero = Decimal("0")
    blocks = []
    first_timestamp = snapshots[0].timestamp_ns
    for column in range(len(candidates)):
        latest_entry = int(entry_at[count - 1, column])
        latest_size = level_of(latest_entry).size if latest_entry >= 0 else zero
        blocks.append(LiquidityBlock(
            side=side,
            price=level_of(int(first_entry[column])).price,
            peak_size=level_of(int(entry_at[peak_row[column], column])).size,
            latest_size=latest_size,
            observations=int(observations[column]),
            first_seen_timestamp_ns=snapshots[int(first_row[column])].timestamp_ns or first_timestamp,
            last_seen_timestamp_ns=snapshots[int(last_row[column])].timestamp_ns or first_timestamp,
            reload_count=int(reloads[column]),
            vanished_by_end=latest_size < minimum,
        ))
    blocks.sort(key=lambda block: block.price)
    return tuple(blocks)


# --- Speed only: what one snapshot contributes to block detection ---------------------------------
# A sampled snapshot stays in the strategy window for minutes and is read by every evaluation in
# that time, so its per-side price -> size map and largest size are worked out once and remembered
# by identity. A MarketState never changes, so the remembered values are exactly what a fresh scan
# of its levels gives; anything that is not a MarketState is scanned every time, as before.
_BookSummary = tuple[
    tuple[DepthLevel, ...], dict[Decimal, Decimal], Decimal | None,
    tuple[DepthLevel, ...], dict[Decimal, Decimal], Decimal | None,
]
_SUMMARY_LIMIT = 4096
_recent_summaries: dict[int, tuple[MarketState, _BookSummary]] = {}
_older_summaries: dict[int, tuple[MarketState, _BookSummary]] = {}
_last_detection: tuple[object, dict[Decimal, tuple[LiquidityBlock, ...]]] = (None, {})


def _side_summary(levels: tuple[DepthLevel, ...]) -> tuple[tuple[DepthLevel, ...], dict[Decimal, Decimal], Decimal | None]:
    sizes: dict[Decimal, Decimal] = {}
    peak: Decimal | None = None
    for level in levels:
        sizes.setdefault(level.price, level.size)   # the first level at a price
        if peak is None or level.size > peak:
            peak = level.size
    return levels, sizes, peak


def _book_summary(snapshot: MarketState) -> _BookSummary:
    """Top-of-book levels, price -> size and largest size for each side of one snapshot."""
    global _recent_summaries, _older_summaries
    key = id(snapshot)
    entry = _recent_summaries.get(key)
    if entry is not None and entry[0] is snapshot:
        return entry[1]
    entry = _older_summaries.get(key)
    if entry is None or entry[0] is not snapshot:
        summary: _BookSummary = (*_side_summary(_depth_for_side(snapshot, BookSide.BID)),
                                 *_side_summary(_depth_for_side(snapshot, BookSide.ASK)))
        if type(snapshot) is not MarketState:
            return summary
        entry = (snapshot, summary)     # holding the snapshot keeps its id from being reused
    if len(_recent_summaries) >= _SUMMARY_LIMIT:
        _older_summaries = _recent_summaries
        _recent_summaries = {}
    _recent_summaries[key] = entry
    return entry[1]


def calculate_cvd_delta(snapshots: Sequence[MarketState]) -> Decimal:
    """Return cumulative-volume-delta change across the supplied snapshots."""
    if len(snapshots) < 2:
        return Decimal("0")
    first = snapshots[0]
    last = snapshots[-1]
    first_cvd = first.executed_buy_volume - first.executed_sell_volume
    last_cvd = last.executed_buy_volume - last.executed_sell_volume
    return last_cvd - first_cvd


def identify_controlling_side(
    snapshots: Sequence[MarketState],
    thresholds: OrderFlowThresholds = OrderFlowThresholds(),
) -> ControlSide:
    """Infer whether buyers, sellers, or neither side currently controls the tape."""
    _validate_thresholds(thresholds)
    tail = _tail_snapshots(snapshots)
    if len(tail) < 2:
        return ControlSide.BALANCED

    first_price = _reference_price(tail[0])
    last_price = _reference_price(tail[-1])
    if first_price is None or last_price is None:
        return ControlSide.BALANCED

    price_delta = last_price - first_price
    cvd_delta = calculate_cvd_delta(tail)
    if cvd_delta >= thresholds.cvd_support_minimum and price_delta >= Decimal("0"):
        return ControlSide.BUYERS
    if cvd_delta <= -thresholds.cvd_support_minimum and price_delta <= Decimal("0"):
        return ControlSide.SELLERS
    return ControlSide.BALANCED


def find_direction_of_liquidity(
    snapshots: Sequence[MarketState],
    context: OrderFlowPlanContext,
    thresholds: OrderFlowThresholds = OrderFlowThresholds(),
) -> DirectionOfLiquidity | None:
    """Find the nearest plausible draw-on-liquidity target in the trade direction."""
    _validate_thresholds(thresholds)
    if not snapshots:
        return None

    current_price = _reference_price(snapshots[-1])
    if current_price is None:
        return None

    candidates: list[tuple[Decimal, str]] = []
    if context.target_price is not None:
        candidates.append((context.target_price, "explicit target"))
    candidates.extend(
        _level_candidates(
            current_price,
            context.direction,
            context.levels,
            include_initial_balance=thresholds.use_initial_balance_levels,
        ),
    )
    candidates.extend(_block_target_candidates(snapshots[-1], context.direction, thresholds))

    if context.levels.psychological_interval is not None and context.levels.psychological_interval > Decimal("0"):
        psych = _psychological_level(
            current_price,
            context.direction,
            context.levels.psychological_interval,
        )
        candidates.append((psych, "psychological number"))

    directed = tuple(
        (price, source, _directed_distance_ticks(current_price, price, context.direction, thresholds.tick_size))
        for price, source in candidates
    )
    valid = tuple(
        (price, source, distance_ticks)
        for price, source, distance_ticks in directed
        if distance_ticks is not None
        and distance_ticks > Decimal("0")
        and distance_ticks <= thresholds.max_dol_distance_ticks
    )
    if not valid:
        return None

    target_price, source, distance_ticks = min(valid, key=lambda item: item[2])
    return DirectionOfLiquidity(
        direction=context.direction,
        target_price=target_price,
        source=source,
        distance_ticks=distance_ticks,
    )


def evaluate_day_trading_plan(
    snapshots: Sequence[MarketState],
    context: OrderFlowPlanContext,
    thresholds: OrderFlowThresholds = OrderFlowThresholds(),
) -> SetupEvaluationResult:
    """Evaluate the full day-trading order-flow checklist as explicit conditions."""
    _validate_thresholds(thresholds)
    if not snapshots:
        raise ValueError("snapshots must contain at least one MarketState")

    snapshot_tuple = tuple(snapshots)
    defending_block = (
        _select_defending_block(snapshot_tuple, context, thresholds)
        if context.defended_level_price is not None else None
    )
    dol = find_direction_of_liquidity(snapshot_tuple, context, thresholds)
    controlling_side = identify_controlling_side(snapshot_tuple, thresholds)
    reaction_ticks = _reaction_ticks(snapshot_tuple[-1], defending_block, context.direction, thresholds)
    loading_liquidity = _loading_liquidity(snapshot_tuple, context.direction)
    directional_volume = _aggressive_volume_delta(snapshot_tuple, context.direction)

    conditions = (
        _check_opening_observation(snapshot_tuple, context, thresholds),
        _check_clear_dol(dol),
        _check_clear_target(snapshot_tuple[-1], context, dol, thresholds),
        _check_stop_location(context, defending_block, thresholds),
        _check_controlling_side(controlling_side),
        _check_cvd_support(snapshot_tuple, context.direction, thresholds),
        _check_directional_bubbles(directional_volume, context.direction, thresholds),
        _check_durable_block(defending_block, context.direction, thresholds),
        _check_block_holds(defending_block, context.direction, thresholds),
        _check_reload(defending_block, context.direction, thresholds),
        _check_block_stability(snapshot_tuple, context, thresholds),
        _check_absorption(snapshot_tuple, context.direction, defending_block, thresholds),
        _check_aggressive_side_failed(snapshot_tuple, context.direction, defending_block, thresholds),
        _check_loading(loading_liquidity, context.direction, thresholds),
        _check_continuation(
            controlling_side=controlling_side,
            directional_volume=directional_volume,
            reaction_ticks=reaction_ticks,
            loading_liquidity=loading_liquidity,
            direction=context.direction,
            thresholds=thresholds,
        ),
        _check_market_speed(snapshot_tuple, thresholds),
        _check_entry_after_reaction(snapshot_tuple, reaction_ticks, thresholds),
        _check_news_lockout(context),
    )
    return SetupEvaluationResult(setup_name=ORDER_FLOW_PLAN_NAME, conditions=conditions)


def _build_liquidity_block(
    snapshots: Sequence[MarketState],
    side: BookSide,
    price: Decimal,
    thresholds: OrderFlowThresholds,
    sizes: Sequence[Decimal] | None = None,
) -> LiquidityBlock:
    """``sizes``, when given, is the size at ``price`` in each snapshot (precomputed)."""
    if sizes is None:
        sizes = [_size_at_price(snapshot, side, price) for snapshot in snapshots]
    peak_size = Decimal("0")
    observations = 0
    first_seen_timestamp_ns: int | None = None
    last_seen_timestamp_ns: int | None = None
    reload_count = 0
    was_at_or_above = sizes[0] >= thresholds.large_block_minimum
    waiting_for_reload = False

    for snapshot, size in zip(snapshots, sizes):
        peak_size = max(peak_size, size)
        is_at_or_above = size >= thresholds.large_block_minimum
        if is_at_or_above:
            observations += 1
            first_seen_timestamp_ns = (
                snapshot.timestamp_ns if first_seen_timestamp_ns is None else first_seen_timestamp_ns
            )
            last_seen_timestamp_ns = snapshot.timestamp_ns
        if was_at_or_above and not is_at_or_above:
            waiting_for_reload = True
            was_at_or_above = False
        elif waiting_for_reload and is_at_or_above:
            reload_count += 1
            waiting_for_reload = False
            was_at_or_above = True
        elif is_at_or_above:
            was_at_or_above = True

    latest_size = sizes[-1]
    return LiquidityBlock(
        side=side,
        price=price,
        peak_size=peak_size,
        latest_size=latest_size,
        observations=observations,
        first_seen_timestamp_ns=first_seen_timestamp_ns or snapshots[0].timestamp_ns,
        last_seen_timestamp_ns=last_seen_timestamp_ns or snapshots[0].timestamp_ns,
        reload_count=reload_count,
        vanished_by_end=latest_size < thresholds.large_block_minimum,
    )


def _select_defending_block(
    snapshots: Sequence[MarketState],
    context: OrderFlowPlanContext,
    thresholds: OrderFlowThresholds,
) -> LiquidityBlock | None:
    blocks = detect_liquidity_blocks(snapshots, thresholds)
    side = _defending_side(context.direction)
    candidates = tuple(block for block in blocks if block.side == side)
    if not candidates:
        return None

    if context.defended_level_price is not None:
        max_distance = thresholds.block_move_tolerance_ticks * thresholds.tick_size
        near_defended = tuple(
            block for block in candidates if abs(block.price - context.defended_level_price) <= max_distance
        )
        if near_defended:
            return max(near_defended, key=lambda block: (block.observations, block.peak_size))

    current_price = _reference_price(snapshots[-1])
    if current_price is not None:
        directional = tuple(
            block
            for block in candidates
            if (
                context.direction == TradeDirection.LONG
                and block.price <= current_price
                or context.direction == TradeDirection.SHORT
                and block.price >= current_price
            )
        )
        if directional:
            return max(directional, key=lambda block: (block.latest_size, block.observations, block.peak_size))

    return max(candidates, key=lambda block: (block.latest_size, block.observations, block.peak_size))


def _check_opening_observation(
    snapshots: Sequence[MarketState],
    context: OrderFlowPlanContext,
    thresholds: OrderFlowThresholds,
) -> SetupConditionResult:
    if not thresholds.enforce_opening_observation:
        return _pass("opening_observation_complete",
                     "Opening-observation/RTH gate disabled by profile")
    if context.session_open_timestamp_ns is None:
        return _pass("opening_observation_complete", "Opening observation guard not configured")

    required_ns = context.session_open_timestamp_ns + thresholds.first_observation_minutes * NANOSECONDS_PER_MINUTE
    if snapshots[-1].timestamp_ns < required_ns:
        if snapshots[-1].timestamp_ns < context.session_open_timestamp_ns:
            # Hours before the bell is not "inside the first minutes" - say so.
            return _fail(
                "opening_observation_complete",
                "Outside regular trading hours (before the 09:30 New York open); "
                "this day-trading plan trades RTH only",
            )
        return _fail(
            "opening_observation_complete",
            f"Still inside first {thresholds.first_observation_minutes} minutes; observe bias first",
        )
    return _pass("opening_observation_complete", "Opening observation period is complete")


def _check_clear_dol(dol: DirectionOfLiquidity | None) -> SetupConditionResult:
    if dol is None:
        return _fail("clear_dol", "No clear direction of liquidity")
    return _pass(
        "clear_dol",
        f"DOL points {dol.direction.value} toward {dol.source} at {dol.target_price}",
    )


def _check_clear_target(
    latest: MarketState,
    context: OrderFlowPlanContext,
    dol: DirectionOfLiquidity | None,
    thresholds: OrderFlowThresholds,
) -> SetupConditionResult:
    current_price = _reference_price(latest)
    target_price = context.target_price or (dol.target_price if dol is not None else None)
    if current_price is None or target_price is None:
        return _fail("clear_take_profit", "No clear TP target")

    distance_ticks = _directed_distance_ticks(current_price, target_price, context.direction, thresholds.tick_size)
    if distance_ticks is None or distance_ticks < thresholds.minimum_target_ticks:
        return _fail(
            "clear_take_profit",
            f"TP room {distance_ticks if distance_ticks is not None else 'n/a'} ticks, "
            f"requires >= {thresholds.minimum_target_ticks}",
        )
    return _pass("clear_take_profit", f"TP has {distance_ticks} ticks of room")


def _check_stop_location(
    context: OrderFlowPlanContext,
    defending_block: LiquidityBlock | None,
    thresholds: OrderFlowThresholds,
) -> SetupConditionResult:
    if context.stop_price is None or defending_block is None:
        return _fail("valid_stop_location", "No good stop location")

    if context.direction == TradeDirection.LONG:
        distance_ticks = (defending_block.price - context.stop_price) / thresholds.tick_size
    else:
        distance_ticks = (context.stop_price - defending_block.price) / thresholds.tick_size

    if distance_ticks < thresholds.minimum_stop_ticks:
        return _fail(
            "valid_stop_location",
            f"stop {distance_ticks} ticks beyond the block, requires >= {thresholds.minimum_stop_ticks}",
        )
    return _pass("valid_stop_location", f"Stop sits {distance_ticks} ticks beyond the defended block")


def _check_controlling_side(controlling_side: ControlSide) -> SetupConditionResult:
    if controlling_side == ControlSide.BALANCED:
        return _fail("controlling_side_known", "No clear controlling side")
    return _pass("controlling_side_known", f"{controlling_side.value.title()} control the latest flow")


def _check_cvd_support(
    snapshots: Sequence[MarketState],
    direction: TradeDirection,
    thresholds: OrderFlowThresholds,
) -> SetupConditionResult:
    cvd_delta = calculate_cvd_delta(_tail_snapshots(snapshots))
    if direction == TradeDirection.LONG and cvd_delta >= thresholds.cvd_support_minimum:
        return _pass("cvd_supports_direction", f"CVD supports buyers by {cvd_delta}")
    if direction == TradeDirection.SHORT and cvd_delta <= -thresholds.cvd_support_minimum:
        return _pass("cvd_supports_direction", f"CVD supports sellers by {cvd_delta}")
    return _fail(
        "cvd_supports_direction",
        f"CVD delta {cvd_delta}, requires "
        f"{'>=' if direction == TradeDirection.LONG else '<='} "
        f"{thresholds.cvd_support_minimum if direction == TradeDirection.LONG else -thresholds.cvd_support_minimum}",
    )


def _check_directional_bubbles(
    directional_volume: Decimal,
    direction: TradeDirection,
    thresholds: OrderFlowThresholds,
) -> SetupConditionResult:
    if directional_volume < thresholds.follow_through_volume_minimum:
        return _fail(
            "market_bubbles_support_direction",
            f"{directional_volume} aggressive contracts in the {direction.value} direction, "
            f"requires >= {thresholds.follow_through_volume_minimum}",
        )
    return _pass(
        "market_bubbles_support_direction",
        f"{directional_volume} aggressive contracts printed in the {direction.value} direction",
    )


def _check_durable_block(
    block: LiquidityBlock | None,
    direction: TradeDirection,
    thresholds: OrderFlowThresholds,
) -> SetupConditionResult:
    if block is None:
        return _fail("durable_defending_block", f"No strong {'bid' if direction == TradeDirection.LONG else 'ask'} block")
    if not block.is_durable(thresholds):
        return _fail(
            "durable_defending_block",
            f"block at {block.price} seen {block.observations} snapshot(s), "
            f"requires >= {thresholds.durable_block_min_snapshots}",
        )
    return _pass("durable_defending_block", f"Defending block held at {block.price} across {block.observations} snapshots")


def _check_block_holds(
    block: LiquidityBlock | None,
    direction: TradeDirection,
    thresholds: OrderFlowThresholds,
) -> SetupConditionResult:
    if block is None:
        return _fail("defending_block_holds", "No defending block is present")
    if block.vanished_by_end:
        return _fail("defending_block_holds", "The block appeared and vanished too fast")
    if block.latest_size < thresholds.large_block_minimum:
        return _fail(
            "defending_block_holds",
            f"block size {block.latest_size}, requires >= {thresholds.large_block_minimum}",
        )
    side_text = "buying" if direction == TradeDirection.LONG else "selling"
    return _pass("defending_block_holds", f"{side_text.title()} block is still defending {block.price}")


def _check_reload(
    block: LiquidityBlock | None,
    direction: TradeDirection,
    thresholds: OrderFlowThresholds,
) -> SetupConditionResult:
    if block is None:
        return _fail("reload_confirmed", "No block available to evaluate reload")
    if block.reload_count < thresholds.min_reload_count:
        return _fail(
            "reload_confirmed",
            f"block reloaded {block.reload_count} time(s), requires >= {thresholds.min_reload_count}",
        )
    side_text = "bid" if direction == TradeDirection.LONG else "ask"
    return _pass("reload_confirmed", f"Defending {side_text} reloaded {block.reload_count} times")


def _check_block_stability(
    snapshots: Sequence[MarketState],
    context: OrderFlowPlanContext,
    thresholds: OrderFlowThresholds,
) -> SetupConditionResult:
    side = _defending_side(context.direction)
    scoped = snapshots
    if thresholds.block_stability_tail_seconds > Decimal("0") and snapshots:
        cutoff_ns = snapshots[-1].timestamp_ns - int(
            thresholds.block_stability_tail_seconds * NANOSECONDS_PER_SECOND
        )
        scoped = [s for s in snapshots if s.timestamp_ns >= cutoff_ns] or list(snapshots)
    summary = _dominant_summary_with_arrays(snapshots, scoped, side, thresholds.large_block_minimum)
    if summary is None:
        dominant_prices = _dominant_block_prices(scoped, side, thresholds)
        summary = (len(dominant_prices), max(dominant_prices, default=None), min(dominant_prices, default=None))
    count, highest, lowest = summary
    if count < thresholds.durable_block_min_snapshots:
        return _fail("defending_block_stable", "No stable defending block sequence")

    movement_ticks = (highest - lowest) / thresholds.tick_size  # type: ignore[operator]
    if movement_ticks > thresholds.block_move_tolerance_ticks:
        return _fail("defending_block_stable", "The block is moving instead of holding")
    return _pass("defending_block_stable", "Defending block is stable, not chasing price")


def _check_absorption(
    snapshots: Sequence[MarketState],
    direction: TradeDirection,
    block: LiquidityBlock | None,
    thresholds: OrderFlowThresholds,
) -> SetupConditionResult:
    if block is None:
        return _fail("absorption_confirmed", "No block available to absorb flow")

    opposite_volume = _opposite_aggressive_volume_delta(snapshots, direction)
    progress_ticks = _progress_through_block_ticks(snapshots, block, direction, thresholds)
    if opposite_volume < thresholds.absorption_volume_minimum:
        return _fail(
            "absorption_confirmed",
            f"opposite aggressive volume {opposite_volume}, "
            f"requires >= {thresholds.absorption_volume_minimum}",
        )
    if progress_ticks > thresholds.absorption_max_progress_ticks:
        return _fail(
            "absorption_confirmed",
            f"price progressed {progress_ticks} tick(s) through the block, "
            f"allows <= {thresholds.absorption_max_progress_ticks}",
        )
    return _pass("absorption_confirmed", f"Absorption confirmed: {opposite_volume} contracts hit the block")


def _check_aggressive_side_failed(
    snapshots: Sequence[MarketState],
    direction: TradeDirection,
    block: LiquidityBlock | None,
    thresholds: OrderFlowThresholds,
) -> SetupConditionResult:
    if block is None:
        return _fail("aggressive_side_failed", "No defended block to judge aggressive failure")

    progress_ticks = _progress_through_block_ticks(snapshots, block, direction, thresholds)
    if progress_ticks > thresholds.absorption_max_progress_ticks:
        return _fail("aggressive_side_failed", "The aggressive side broke the defended block")
    failed_side = "sellers" if direction == TradeDirection.LONG else "buyers"
    return _pass("aggressive_side_failed", f"Aggressive {failed_side} failed to break the block")


def _check_loading(
    loading_liquidity: Decimal,
    direction: TradeDirection,
    thresholds: OrderFlowThresholds,
) -> SetupConditionResult:
    if loading_liquidity < thresholds.loading_liquidity_minimum:
        return _fail(
            "loading_confirmed",
            f"loading liquidity {loading_liquidity}, requires >= {thresholds.loading_liquidity_minimum}",
        )
    return _pass("loading_confirmed", f"{loading_liquidity} contracts loaded behind the {direction.value} idea")


def _check_continuation(
    *,
    controlling_side: ControlSide,
    directional_volume: Decimal,
    reaction_ticks: Decimal,
    loading_liquidity: Decimal,
    direction: TradeDirection,
    thresholds: OrderFlowThresholds,
) -> SetupConditionResult:
    expected_control = ControlSide.BUYERS if direction == TradeDirection.LONG else ControlSide.SELLERS
    if controlling_side != expected_control:
        return _fail("continuation_confirmed", "Continuation is missing because control is unclear")
    if directional_volume < thresholds.follow_through_volume_minimum:
        return _fail(
            "continuation_confirmed",
            f"directional volume {directional_volume}, "
            f"requires >= {thresholds.follow_through_volume_minimum}",
        )
    if loading_liquidity < thresholds.loading_liquidity_minimum:
        return _fail(
            "continuation_confirmed",
            f"loading liquidity {loading_liquidity}, requires >= {thresholds.loading_liquidity_minimum}",
        )
    if reaction_ticks < thresholds.min_continuation_ticks:
        return _fail(
            "continuation_confirmed",
            f"reaction {reaction_ticks} tick(s), requires >= {thresholds.min_continuation_ticks}",
        )
    return _pass("continuation_confirmed", "Continuation confirmed after absorption")


def _check_market_speed(
    snapshots: Sequence[MarketState],
    thresholds: OrderFlowThresholds,
) -> SetupConditionResult:
    latest_spread_ticks = (
        (snapshots[-1].spread or Decimal("0")) / thresholds.tick_size
        if snapshots[-1].spread is not None
        else Decimal("0")
    )
    tail = _speed_tail_snapshots(snapshots, thresholds)
    volatility_ticks = calculate_short_term_volatility(tail) / thresholds.tick_size
    velocity_ticks = _price_velocity_ticks_per_second(tail, thresholds)
    if latest_spread_ticks > thresholds.max_spread_ticks:
        return _fail(
            "market_not_too_fast",
            f"Spread is too wide ({latest_spread_ticks} ticks, "
            f"max {thresholds.max_spread_ticks})",
        )
    if volatility_ticks > thresholds.max_volatility_ticks:
        return _fail(
            "market_not_too_fast",
            f"Market is too volatile; do not chase "
            f"({thresholds.speed_tail_seconds}s volatility {volatility_ticks:.1f} ticks, "
            f"max {thresholds.max_volatility_ticks})",
        )
    if velocity_ticks > thresholds.max_price_velocity_ticks_per_second:
        return _fail(
            "market_not_too_fast",
            f"Market is moving too fast; do not chase "
            f"({thresholds.speed_tail_seconds}s velocity {velocity_ticks:.1f} ticks/s, "
            f"max {thresholds.max_price_velocity_ticks_per_second})",
        )
    return _pass("market_not_too_fast", "Market speed is controlled enough to evaluate")


def _check_entry_after_reaction(
    snapshots: Sequence[MarketState],
    reaction_ticks: Decimal,
    thresholds: OrderFlowThresholds,
) -> SetupConditionResult:
    if len(snapshots) < thresholds.min_reaction_snapshots:
        return _fail("entry_after_reaction", "Entry is too early; wait for reaction")
    if reaction_ticks < thresholds.min_reaction_ticks:
        return _fail("entry_after_reaction", "Entry is on the first touch without enough reaction")
    return _pass("entry_after_reaction", f"Reaction is visible by {reaction_ticks} ticks")


def _check_news_lockout(context: OrderFlowPlanContext) -> SetupConditionResult:
    if context.news_lockout_active:
        return _fail("news_lockout", "News lockout is active")
    return _pass("news_lockout", "Not in a news lockout window")


def _level_candidates(
    current_price: Decimal,
    direction: TradeDirection,
    levels: StrategyLevels,
    *,
    include_initial_balance: bool = False,
) -> tuple[tuple[Decimal, str], ...]:
    named_levels = (
        (levels.prior_day_high, "prior day high"),
        (levels.prior_day_low, "prior day low"),
        (levels.overnight_high, "overnight high"),
        (levels.overnight_low, "overnight low"),
        *tuple((level, "manual level") for level in levels.manual_levels),
        *(
            (
                (levels.ib_high, "initial balance high"),
                (levels.ib_low, "initial balance low"),
            )
            if include_initial_balance
            else ()
        ),
    )
    if direction == TradeDirection.LONG:
        return tuple((price, source) for price, source in named_levels if price is not None and price > current_price)
    return tuple((price, source) for price, source in named_levels if price is not None and price < current_price)


def _block_target_candidates(
    latest: MarketState,
    direction: TradeDirection,
    thresholds: OrderFlowThresholds,
) -> tuple[tuple[Decimal, str], ...]:
    target_side = BookSide.ASK if direction == TradeDirection.LONG else BookSide.BID
    return tuple(
        (level.price, f"{target_side.value} liquidity block")
        for level in _depth_for_side(latest, target_side)
        if level.size >= thresholds.large_block_minimum
    )


def _psychological_level(
    current_price: Decimal,
    direction: TradeDirection,
    interval: Decimal,
) -> Decimal:
    rounded = (current_price / interval).to_integral_value(rounding=ROUND_FLOOR) * interval
    if direction == TradeDirection.LONG:
        return rounded + interval if rounded <= current_price else rounded
    return rounded if rounded < current_price else rounded - interval


def _directed_distance_ticks(
    current_price: Decimal,
    target_price: Decimal,
    direction: TradeDirection,
    tick_size: Decimal,
) -> Decimal | None:
    raw_distance = target_price - current_price if direction == TradeDirection.LONG else current_price - target_price
    if raw_distance <= Decimal("0"):
        return None
    return raw_distance / tick_size


def _reaction_ticks(
    latest: MarketState,
    block: LiquidityBlock | None,
    direction: TradeDirection,
    thresholds: OrderFlowThresholds,
) -> Decimal:
    current_price = _reference_price(latest)
    if current_price is None or block is None:
        return Decimal("0")
    if direction == TradeDirection.LONG:
        return max((current_price - block.price) / thresholds.tick_size, Decimal("0"))
    return max((block.price - current_price) / thresholds.tick_size, Decimal("0"))


def _progress_through_block_ticks(
    snapshots: Sequence[MarketState],
    block: LiquidityBlock,
    direction: TradeDirection,
    thresholds: OrderFlowThresholds,
) -> Decimal:
    prices = tuple(price for price in (_reference_price(snapshot) for snapshot in snapshots) if price is not None)
    if not prices:
        return Decimal("0")
    if direction == TradeDirection.LONG:
        lowest = min(prices)
        return max((block.price - lowest) / thresholds.tick_size, Decimal("0"))
    highest = max(prices)
    return max((highest - block.price) / thresholds.tick_size, Decimal("0"))


def _aggressive_volume_delta(snapshots: Sequence[MarketState], direction: TradeDirection) -> Decimal:
    tail = _tail_snapshots(snapshots)
    if len(tail) < 2:
        return Decimal("0")
    if direction == TradeDirection.LONG:
        return max(tail[-1].executed_buy_volume - tail[0].executed_buy_volume, Decimal("0"))
    return max(tail[-1].executed_sell_volume - tail[0].executed_sell_volume, Decimal("0"))


def _opposite_aggressive_volume_delta(snapshots: Sequence[MarketState], direction: TradeDirection) -> Decimal:
    if len(snapshots) < 2:
        return Decimal("0")
    if direction == TradeDirection.LONG:
        return max(snapshots[-1].executed_sell_volume - snapshots[0].executed_sell_volume, Decimal("0"))
    return max(snapshots[-1].executed_buy_volume - snapshots[0].executed_buy_volume, Decimal("0"))


def _loading_liquidity(snapshots: Sequence[MarketState], direction: TradeDirection) -> Decimal:
    tail = _tail_snapshots(snapshots)
    if len(tail) < 2:
        return Decimal("0")
    side = BookSide.BID if direction == TradeDirection.LONG else BookSide.ASK
    previous = {level.price: level.size for level in _depth_for_side(tail[0], side)}
    current = {level.price: level.size for level in _depth_for_side(tail[-1], side)}
    added = Decimal("0")
    for price in previous.keys() | current.keys():
        delta = current.get(price, Decimal("0")) - previous.get(price, Decimal("0"))
        if delta > Decimal("0"):
            added += delta
    return added


def _dominant_summary_with_arrays(
    snapshots: Sequence[MarketState],
    scoped: Sequence[MarketState],
    side: BookSide,
    minimum: Decimal,
) -> tuple[int, Decimal | None, Decimal | None] | None:
    """``_dominant_block_prices`` reduced to (count, highest, lowest), from the window's arrays.

    The scoped snapshots must be the window's last ones (a time cut of a time-ordered window). On a
    side in book order the level nearest the market among the large ones is simply the first large
    level. None: not representable this way, so the caller walks the snapshots as before.
    """
    import numpy as np

    if type(minimum) is not Decimal or not minimum.is_finite() or not scoped:
        return None
    threshold = float(minimum)
    if Decimal(threshold) != minimum:
        return None
    start = len(snapshots) - len(scoped)
    if start < 0 or scoped[0] is not snapshots[start] or scoped[-1] is not snapshots[-1]:
        return None
    window = _window_arrays(snapshots)
    if window is None:
        return None
    falling = side == BookSide.BID
    ids, sizes, rows, _starts, _levels, rows_falling, rows_rising = window[0 if falling else 1]
    if not (rows_falling if falling else rows_rising)[start:].all():
        return None                     # a side out of book order: the nearest level is not the first
    large = (sizes >= threshold) & (rows >= start)
    if not large.any():
        return 0, None, None
    large_entries = np.flatnonzero(large)
    _, first = np.unique(rows[large_entries], return_index=True)       # the first large level per snapshot
    dominant = ids[large_entries[first]]
    prices = [_PRICE_BY_ID[int(price_id)] for price_id in np.unique(dominant)]
    return len(dominant), max(prices), min(prices)


def _dominant_block_prices(
    snapshots: Sequence[MarketState],
    side: BookSide,
    thresholds: OrderFlowThresholds,
) -> tuple[Decimal, ...]:
    prices: list[Decimal] = []
    for snapshot in snapshots:
        large_levels = tuple(
            level for level in _depth_for_side(snapshot, side) if level.size >= thresholds.large_block_minimum
        )
        if not large_levels:
            continue
        if side == BookSide.BID:
            prices.append(max(large_levels, key=lambda level: level.price).price)
        else:
            prices.append(min(large_levels, key=lambda level: level.price).price)
    return tuple(prices)


def _price_velocity_ticks_per_second(
    snapshots: Sequence[MarketState],
    thresholds: OrderFlowThresholds,
) -> Decimal:
    if len(snapshots) < 2:
        return Decimal("0")
    first_price = _reference_price(snapshots[0])
    last_price = _reference_price(snapshots[-1])
    if first_price is None or last_price is None:
        return Decimal("0")
    elapsed_ns = Decimal(snapshots[-1].timestamp_ns - snapshots[0].timestamp_ns)
    if elapsed_ns <= Decimal("0"):
        return Decimal("0")
    elapsed_seconds = elapsed_ns / NANOSECONDS_PER_SECOND
    return abs(last_price - first_price) / thresholds.tick_size / elapsed_seconds


def _tail_snapshots(snapshots: Sequence[MarketState]) -> tuple[MarketState, ...]:
    if len(snapshots) <= 2:
        return tuple(snapshots)
    return tuple(snapshots[len(snapshots) // 2 :])


def _speed_tail_snapshots(
    snapshots: Sequence[MarketState],
    thresholds: OrderFlowThresholds,
) -> tuple[MarketState, ...]:
    """Snapshots from the trailing ``speed_tail_seconds`` of market time."""
    if not snapshots:
        return ()
    cutoff_ns = snapshots[-1].timestamp_ns - int(
        thresholds.speed_tail_seconds * NANOSECONDS_PER_SECOND
    )
    index = len(snapshots) - 1
    while index > 0 and snapshots[index - 1].timestamp_ns >= cutoff_ns:
        index -= 1
    return tuple(snapshots[index:])


def _defending_side(direction: TradeDirection) -> BookSide:
    return BookSide.BID if direction == TradeDirection.LONG else BookSide.ASK


def _depth_for_side(snapshot: MarketState, side: BookSide) -> tuple[DepthLevel, ...]:
    """The side's top ``BOOK_FEATURE_LEVELS`` levels: the same ten live and in Databento history."""
    return snapshot.top_bid_depth if side == BookSide.BID else snapshot.top_ask_depth


def _size_at_price(snapshot: MarketState, side: BookSide, price: Decimal) -> Decimal:
    for level in _depth_for_side(snapshot, side):
        if level.price == price:
            return level.size
    return Decimal("0")


def _reference_price(market_state: MarketState) -> Decimal | None:
    if market_state.mid_price is not None:
        return market_state.mid_price
    if market_state.best_bid is not None:
        return market_state.best_bid
    if market_state.best_ask is not None:
        return market_state.best_ask
    return None


def _validate_thresholds(thresholds: OrderFlowThresholds) -> None:
    if thresholds.tick_size <= Decimal("0"):
        raise ValueError("tick_size must be greater than zero")
    if thresholds.large_block_minimum <= Decimal("0"):
        raise ValueError("large_block_minimum must be greater than zero")
    if thresholds.durable_block_min_snapshots < 1:
        raise ValueError("durable_block_min_snapshots must be at least one")
    if thresholds.speed_tail_seconds <= Decimal("0"):
        raise ValueError("speed_tail_seconds must be greater than zero")


def _pass(key: str, message: str) -> SetupConditionResult:
    return SetupConditionResult(key=key, passed=True, message=message)


def _fail(key: str, message: str) -> SetupConditionResult:
    return SetupConditionResult(key=key, passed=False, message=message)
