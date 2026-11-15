"""Immutable market-state snapshots built from depth and trade events."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Mapping, TypeAlias

MAX_DEPTH_LEVELS = 20
# Every book feature (imbalance, liquidity added/cancelled, blocks, sizes at a price, the largest
# level) reads only the best BOOK_FEATURE_LEVELS non-empty levels of each side. Historical
# Databento MBP-10 data carries exactly ten; live Bookmap recordings keep up to MAX_DEPTH_LEVELS.
# Reading the same ten everywhere keeps a feature learned or tested on history the same feature
# live (2026-11-09, user decision).
BOOK_FEATURE_LEVELS = 10
RawEvent: TypeAlias = Mapping[str, object]
_ZERO = Decimal("0")
_TWO = Decimal("2")


@dataclass(frozen=True, slots=True)
class DepthLevel:
    """One price level in the visible order book."""

    price: Decimal
    size: Decimal


@dataclass(frozen=True, slots=True)
class MarketState:
    """Immutable market state derived from depth and trade events."""

    best_bid: Decimal | None = None
    best_ask: Decimal | None = None
    spread: Decimal | None = None
    mid_price: Decimal | None = None
    bid_depth: tuple[DepthLevel, ...] = ()
    ask_depth: tuple[DepthLevel, ...] = ()
    executed_buy_volume: Decimal = Decimal("0")
    executed_sell_volume: Decimal = Decimal("0")
    timestamp_ns: int = 0

    @property
    def cumulative_volume_delta(self) -> Decimal:
        """CVD: cumulative aggressive buy volume minus aggressive sell volume.

        The mentor's confirmation signal (setup lesson, 08:25-09:02): a CVD
        that was deeply negative (e.g. -800/-1000) snapping back toward zero
        during the absorption proves aggressive buyers are flipping the tape.
        """
        return self.executed_buy_volume - self.executed_sell_volume

    @property
    def depth(self) -> dict[str, tuple[DepthLevel, ...]]:
        """Return visible bid and ask depth keyed by book side."""
        return {
            "bid": self.bid_depth,
            "ask": self.ask_depth,
        }

    @property
    def top_bid_depth(self) -> tuple[DepthLevel, ...]:
        """The best ``BOOK_FEATURE_LEVELS`` bid levels (best first): what book features read."""
        return self.bid_depth[:BOOK_FEATURE_LEVELS]

    @property
    def top_ask_depth(self) -> tuple[DepthLevel, ...]:
        """The best ``BOOK_FEATURE_LEVELS`` ask levels (best first): what book features read."""
        return self.ask_depth[:BOOK_FEATURE_LEVELS]

    def bid_size_at_level(self, level: int) -> Decimal:
        """Return bid size at a 1-based depth level, or zero if absent."""
        _validate_depth_level(level)
        index = level - 1
        if index >= len(self.bid_depth):
            return Decimal("0")
        return self.bid_depth[index].size

    def ask_size_at_level(self, level: int) -> Decimal:
        """Return ask size at a 1-based depth level, or zero if absent."""
        _validate_depth_level(level)
        index = level - 1
        if index >= len(self.ask_depth):
            return Decimal("0")
        return self.ask_depth[index].size

    def update(self, raw_event: RawEvent) -> "MarketState":
        """Return a new market state with one raw depth or trade event applied."""
        declared = raw_event.get("type")
        event_type = "" if declared is None else str(declared).lower()
        if event_type == "depth_update" or _looks_like_depth_update(raw_event):
            return self._apply_depth_update(raw_event)
        if event_type == "trade" or _looks_like_trade(raw_event):
            return self._apply_trade(raw_event)

        raise ValueError("Unsupported market event: expected depth_update or trade schema")

    def _apply_depth_update(self, raw_event: RawEvent) -> "MarketState":
        side = _normalize_depth_side(raw_event.get("side"))
        price = _coerce_decimal(raw_event.get("price"), "price")
        new_size = _coerce_decimal(raw_event.get("new_size"), "new_size")
        timestamp_ns = _coerce_timestamp(raw_event.get("timestamp"), "timestamp")

        if price <= _ZERO:
            raise ValueError("price must be greater than 0")
        if new_size < _ZERO:
            raise ValueError("new_size must be non-negative")

        if side == "bid":
            bid_depth = _update_depth_side(self.bid_depth, price, new_size, reverse=True)
            ask_depth = self.ask_depth
            # A live bid at this price proves no ask can rest strictly below
            # it. Lossy feeds (dropped removal events) leave ghost levels that
            # would otherwise produce an impossible negative-spread book;
            # purge strictly-crossed levels while tolerating a briefly locked
            # (bid == ask) market, which is real.
            if new_size > _ZERO:
                ask_depth = _purge_crossed(ask_depth, price, descending=False)
        else:
            bid_depth = self.bid_depth
            ask_depth = _update_depth_side(self.ask_depth, price, new_size, reverse=False)
            if new_size > _ZERO:
                bid_depth = _purge_crossed(bid_depth, price, descending=True)

        return _book_state(bid_depth, ask_depth, self.executed_buy_volume, self.executed_sell_volume, timestamp_ns)

    def _apply_trade(self, raw_event: RawEvent) -> "MarketState":
        aggressor_side = _normalize_aggressor_side(raw_event.get("aggressor_side"))
        size = _coerce_decimal(raw_event.get("size"), "size")
        timestamp_ns = _coerce_timestamp(raw_event.get("timestamp_ns"), "timestamp_ns")

        if size <= _ZERO:
            raise ValueError("size must be greater than 0")

        buy, sell = self.executed_buy_volume, self.executed_sell_volume
        if aggressor_side == "buy":
            buy = buy + size
        else:
            sell = sell + size
        return _new_state(
            self.best_bid, self.best_ask, self.spread, self.mid_price,
            self.bid_depth, self.ask_depth, buy, sell, timestamp_ns,
        )


# --- Speed only: this module runs once per market event -------------------------------------------
# A replayed day is 40-90 million events, so each event's fixed costs are trimmed below. None of it
# changes a value: every state, level and number is exactly what the plain code would build.

_new_object = object.__new__
# The frozen dataclasses' generated __init__ assigns every field through object.__setattr__; writing
# the slots directly builds the identical object in about half the time.
_set_level_price = DepthLevel.__dict__["price"].__set__
_set_level_size = DepthLevel.__dict__["size"].__set__
_STATE_SETTERS = tuple(
    MarketState.__dict__[name].__set__
    for name in ("best_bid", "best_ask", "spread", "mid_price", "bid_depth", "ask_depth",
                 "executed_buy_volume", "executed_sell_volume", "timestamp_ns")
)
(_set_best_bid, _set_best_ask, _set_spread, _set_mid_price, _set_bid_depth, _set_ask_depth,
 _set_buy_volume, _set_sell_volume, _set_timestamp) = _STATE_SETTERS


def _new_level(price: Decimal, size: Decimal) -> DepthLevel:
    level = _new_object(DepthLevel)
    _set_level_price(level, price)
    _set_level_size(level, size)
    return level


def _new_state(
    best_bid: Decimal | None,
    best_ask: Decimal | None,
    spread: Decimal | None,
    mid_price: Decimal | None,
    bid_depth: tuple[DepthLevel, ...],
    ask_depth: tuple[DepthLevel, ...],
    executed_buy_volume: Decimal,
    executed_sell_volume: Decimal,
    timestamp_ns: int,
) -> MarketState:
    state = _new_object(MarketState)
    _set_best_bid(state, best_bid)
    _set_best_ask(state, best_ask)
    _set_spread(state, spread)
    _set_mid_price(state, mid_price)
    _set_bid_depth(state, bid_depth)
    _set_ask_depth(state, ask_depth)
    _set_buy_volume(state, executed_buy_volume)
    _set_sell_volume(state, executed_sell_volume)
    _set_timestamp(state, timestamp_ns)
    return state


class _OrderedSides:
    """Book sides this module built itself, remembered by identity.

    Every side built here is strictly best-first with unique prices, and a tuple never changes,
    so the next event need not walk all its levels to check that again. A side that is not
    remembered (one a caller constructed by hand, or one forgotten) is simply checked as before.
    """

    __slots__ = ("_recent", "_older")
    _LIMIT = 256

    def __init__(self) -> None:
        self._recent: dict[int, tuple[DepthLevel, ...]] = {}
        self._older: dict[int, tuple[DepthLevel, ...]] = {}

    def knows(self, depth: tuple[DepthLevel, ...]) -> bool:
        key = id(depth)
        if self._recent.get(key) is depth:
            return True
        if self._older.get(key) is depth:
            self.remember(depth)
            return True
        return False

    def remember(self, depth: tuple[DepthLevel, ...]) -> tuple[DepthLevel, ...]:
        recent = self._recent
        if len(recent) >= self._LIMIT:
            self._older = recent
            self._recent = recent = {}
        recent[id(depth)] = depth      # holding the tuple keeps its id from being reused
        return depth


_ORDERED_BIDS = _OrderedSides()   # falling prices
_ORDERED_ASKS = _OrderedSides()   # rising prices


def _is_book_ordered(depth: tuple[DepthLevel, ...], *, descending: bool) -> bool:
    """``_in_book_order`` without re-walking a side this module already built."""
    if len(depth) < 2:
        return True
    ordered = _ORDERED_BIDS if descending else _ORDERED_ASKS
    if ordered.knows(depth):
        return True
    if _in_book_order(depth, descending=descending):
        ordered.remember(depth)
        return True
    return False


def _looks_like_depth_update(raw_event: RawEvent) -> bool:
    return ("side" in raw_event and "price" in raw_event
            and "previous_size" in raw_event and "new_size" in raw_event)


def _looks_like_trade(raw_event: RawEvent) -> bool:
    return ("timestamp_ns" in raw_event and "price" in raw_event and "size" in raw_event
            and "aggressor_side" in raw_event and "instrument" in raw_event and "sequence_id" in raw_event)


def trade_print_price(raw_event: RawEvent) -> Decimal | None:
    """Return the executed trade price when ``raw_event`` is a trade, else None.

    A depth-update event also carries a ``price`` - a resting order-book level,
    not an execution - so only a genuine trade event yields a price here. This
    is the single shared price source a triple barrier is resolved against:
    offline label construction (``app.machine_learning.session_training``) and
    online shadow-outcome resolution (``app.machine_learning.outcome_journal``)
    both resolve on the trade print and fall back to the book mid only when an
    event is not a trade, so the two can never silently resolve against
    different prices.
    """
    event_type = str(raw_event.get("type", "")).lower()
    if event_type != "trade" and not _looks_like_trade(raw_event):
        return None
    try:
        return _coerce_decimal(raw_event.get("price"), "price")
    except ValueError:
        return None


def _in_book_order(depth: tuple[DepthLevel, ...], *, descending: bool) -> bool:
    """Whether ``depth`` is strictly best-first (bids falling, asks rising) with unique prices.

    Every book this module builds is; a state constructed by hand may not be, and then the
    general (sorting) path below is taken so the result is exactly what it always was.
    """
    previous: Decimal | None = None
    for level in depth:
        if previous is not None and not (previous > level.price if descending else previous < level.price):
            return False
        previous = level.price
    return True


def _update_depth_side(
    current_depth: tuple[DepthLevel, ...],
    price: Decimal,
    new_size: Decimal,
    *,
    reverse: bool,
) -> tuple[DepthLevel, ...]:
    count = len(current_depth)
    ordered = _ORDERED_BIDS if reverse else _ORDERED_ASKS
    if count > MAX_DEPTH_LEVELS or not _is_book_ordered(current_depth, descending=reverse):
        return ordered.remember(_update_depth_side_sorting(current_depth, price, new_size, reverse=reverse))
    # Binary search for the first level that is not strictly better than ``price``.
    low, high = 0, count
    while low < high:
        middle = (low + high) // 2
        level_price = current_depth[middle].price
        if (level_price > price) if reverse else (level_price < price):
            low = middle + 1
        else:
            high = middle
    exists = low < count and current_depth[low].price == price
    if new_size == _ZERO:
        return ordered.remember(current_depth[:low] + current_depth[low + 1:]) if exists else current_depth
    if exists:
        # Keep the level's own price object (a dict keeps its first key), new size.
        replaced = _new_level(current_depth[low].price, new_size)
        return ordered.remember(current_depth[:low] + (replaced,) + current_depth[low + 1:])
    if low >= MAX_DEPTH_LEVELS:
        return current_depth   # worse than every kept level of a full side: trimmed away
    inserted = current_depth[:low] + (_new_level(price, new_size),) + current_depth[low:]
    return ordered.remember(inserted[:MAX_DEPTH_LEVELS])


def _purge_crossed(depth: tuple[DepthLevel, ...], price: Decimal, *, descending: bool) -> tuple[DepthLevel, ...]:
    """Drop opposite-side levels strictly through ``price`` (bids above it, or asks below it)."""
    if not _is_book_ordered(depth, descending=descending):
        if descending:
            return tuple(level for level in depth if level.price <= price)
        return tuple(level for level in depth if level.price >= price)
    index = 0
    if descending:
        while index < len(depth) and depth[index].price > price:
            index += 1
    else:
        while index < len(depth) and depth[index].price < price:
            index += 1
    if not index:
        return depth
    return (_ORDERED_BIDS if descending else _ORDERED_ASKS).remember(depth[index:])


# The last best bid/ask pair seen with the spread and mid computed from exactly those two price
# objects. Most depth events leave the top of the book alone, so the two Decimal results are
# reused instead of recomputed; a different pair is simply computed as before.
_top_of_book: tuple[Decimal | None, Decimal | None, Decimal | None, Decimal | None] = (None, None, None, None)


def _book_state(
    bid_depth: tuple[DepthLevel, ...],
    ask_depth: tuple[DepthLevel, ...],
    executed_buy_volume: Decimal,
    executed_sell_volume: Decimal,
    timestamp_ns: int,
) -> MarketState:
    """A state with the best prices, spread and mid recalculated from the book (one construction)."""
    global _top_of_book
    best_bid = bid_depth[0].price if bid_depth else None
    best_ask = ask_depth[0].price if ask_depth else None
    if best_bid is None or best_ask is None:
        spread = mid_price = None
    else:
        seen_bid, seen_ask, spread, mid_price = _top_of_book
        if seen_bid is not best_bid or seen_ask is not best_ask:
            spread = best_ask - best_bid
            mid_price = (best_bid + best_ask) / _TWO
            _top_of_book = (best_bid, best_ask, spread, mid_price)
    return _new_state(
        best_bid, best_ask, spread, mid_price, bid_depth, ask_depth,
        executed_buy_volume, executed_sell_volume, timestamp_ns,
    )


def _update_depth_side_sorting(
    current_depth: tuple[DepthLevel, ...],
    price: Decimal,
    new_size: Decimal,
    *,
    reverse: bool,
) -> tuple[DepthLevel, ...]:
    levels_by_price = {level.price: level.size for level in current_depth}
    if new_size == _ZERO:
        levels_by_price.pop(price, None)
    else:
        levels_by_price[price] = new_size

    sorted_prices = sorted(levels_by_price, reverse=reverse)
    return tuple(
        DepthLevel(price=level_price, size=levels_by_price[level_price])
        for level_price in sorted_prices[:MAX_DEPTH_LEVELS]
    )


_DEPTH_SIDES = {"bid": "bid", "b": "bid", "ask": "ask", "offer": "ask", "a": "ask"}
_AGGRESSOR_SIDES = {"buy": "buy", "buyer": "buy", "b": "buy", "sell": "sell", "seller": "sell", "s": "sell"}


def _normalize_depth_side(value: object) -> str:
    if type(value) is str:                 # the recorded spelling, e.g. "bid": no lower-casing needed
        known = _DEPTH_SIDES.get(value)
        if known is not None:
            return known
    side = _DEPTH_SIDES.get(str(value).lower())
    if side is None:
        raise ValueError("side must be bid or ask")
    return side


def _normalize_aggressor_side(value: object) -> str:
    if type(value) is str:
        known = _AGGRESSOR_SIDES.get(value)
        if known is not None:
            return known
    side = _AGGRESSOR_SIDES.get(str(value).lower())
    if side is None:
        raise ValueError("aggressor_side must be buy or sell")
    return side


# Recorded prices and sizes are text, and a session repeats the same few thousand texts millions
# of times. Each distinct text is parsed and checked once; the Decimal is immutable, so sharing it
# is safe, and it is exactly the object ``Decimal(text)`` would have produced.
_DECIMAL_BY_TEXT: dict[str, Decimal] = {}
_DECIMAL_TEXT_LIMIT = 200_000


def _coerce_decimal(value: object, field_name: str) -> Decimal:
    if type(value) is str:
        known = _DECIMAL_BY_TEXT.get(value)
        if known is not None:
            return known
    if value is None:
        raise ValueError(f"{field_name} is required")

    try:
        decimal_value = Decimal(str(value))
    except (InvalidOperation, ValueError) as error:
        raise ValueError(f"{field_name} must be a decimal-compatible value") from error

    if not decimal_value.is_finite():
        raise ValueError(f"{field_name} must be finite")

    if type(value) is str:
        if len(_DECIMAL_BY_TEXT) >= _DECIMAL_TEXT_LIMIT:
            _DECIMAL_BY_TEXT.clear()
        _DECIMAL_BY_TEXT[value] = decimal_value
    return decimal_value


def _coerce_timestamp(value: object, field_name: str) -> int:
    if value is None:
        raise ValueError(f"{field_name} is required")

    timestamp_ns = int(value)
    if timestamp_ns < 0:
        raise ValueError(f"{field_name} must be non-negative")

    return timestamp_ns


def _validate_depth_level(level: int) -> None:
    if level < 1 or level > MAX_DEPTH_LEVELS:
        raise ValueError(f"depth level must be between 1 and {MAX_DEPTH_LEVELS}")
