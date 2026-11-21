"""The six pre-registered rules, exactly as ``docs/SLOW_RULES_PREREGISTRATION.md`` words them.

Each rule looks at one :class:`~.bars.Session` plus what came before it (a
:class:`DayContext`) and returns the day's trades. Every price a rule uses is known by
the time it trades: a signal at ``t`` reads bars that START before ``t``, and the trade
fills at the open of the first bar starting at or after ``t``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from app.research.slow_rules import prereg
from app.research.slow_rules.bars import AMBIGUOUS_CONTRACT, RTH_MINUTES, Session

# Minute indexes (0 = the bar starting 09:30).
T_0935, T_0945, T_1000, T_1145, T_1530, T_1600 = 5, 15, 30, 135, 360, 390
M2_CHECKS = tuple(range(T_1000, T_1530 + 1, 30))      # 10:00, 10:30, ..., 15:30


@dataclass(frozen=True, slots=True)
class Price:
    value: float
    index: int
    instrument: int


@dataclass(frozen=True, slots=True)
class Trade:
    """One round trip. ``flipped_exit``: where the same trade, pointed the other way, ends."""

    direction: int
    entry: float
    exit: float
    flipped_exit: float
    entry_index: int
    exit_index: int

    @property
    def gross(self) -> float:
        return self.direction * (self.exit - self.entry) / self.entry

    @property
    def flipped_gross(self) -> float:
        return -self.direction * (self.flipped_exit - self.entry) / self.entry

    @property
    def points(self) -> float:
        return self.direction * (self.exit - self.entry)


@dataclass(slots=True)
class DayContext:
    """What is known before the day starts."""

    prev_close: Price | None
    r1t_history: list[float]          # |s| / prev_close of earlier days (most recent last)
    m1_history: list[float]           # |opening move| / open of earlier days
    m2_history: list[np.ndarray]      # per-minute |close / open - 1| of earlier days


def before(session: Session, index: int) -> Price | None:
    """Close of the latest bar starting in [t - 5 min, t - 1 min]."""
    for k in range(min(index, RTH_MINUTES) - 1, max(0, index - 5) - 1, -1):
        if session.instrument[k] >= 0:
            return Price(float(session.close[k]), k, int(session.instrument[k]))
    return None


def at(session: Session, index: int) -> Price | None:
    """Open of the earliest bar starting in [t, t + 4 min]."""
    for k in range(index, min(index + 5, RTH_MINUTES)):
        if session.instrument[k] >= 0:
            return Price(float(session.open[k]), k, int(session.instrument[k]))
    return None


def day_close(session: Session) -> Price | None:
    return before(session, T_1600)


def day_open(session: Session) -> Price | None:
    return at(session, 0)


def _one_contract(*prices: Price | None) -> bool:
    return all(price is not None for price in prices) and len({price.instrument for price in prices}) == 1  # type: ignore[union-attr]


def _sign(value: float) -> int:
    return 1 if value > 0 else -1 if value < 0 else 0


def _time_exit(direction: int, entry: Price, exit_: Price) -> Trade:
    return Trade(direction, entry.value, exit_.value, exit_.value, entry.index, exit_.index)


# --- R1, R1b, R1t ------------------------------------------------------------------------------


def momentum_signal(session: Session, context: DayContext, signal_index: int) -> float | None:
    """``before(t) - prev_close`` when both come from one contract, else None."""
    signal = before(session, signal_index)
    if not _one_contract(signal, context.prev_close):
        return None
    return signal.value - context.prev_close.value  # type: ignore[union-attr]


def _last_half_hour(session: Session, context: DayContext, signal: float | None) -> list[Trade]:
    if signal is None or _sign(signal) == 0:
        return []
    entry, exit_ = at(session, T_1530), day_close(session)
    if not _one_contract(entry, exit_, context.prev_close):
        return []
    return [_time_exit(_sign(signal), entry, exit_)]  # type: ignore[arg-type]


def rule_r1(session: Session, context: DayContext) -> list[Trade]:
    return _last_half_hour(session, context, momentum_signal(session, context, T_1530))


def rule_r1b(session: Session, context: DayContext) -> list[Trade]:
    return _last_half_hour(session, context, momentum_signal(session, context, T_1000))


def r1t_strength(session: Session, context: DayContext) -> float | None:
    signal = momentum_signal(session, context, T_1530)
    if signal is None or context.prev_close is None:
        return None
    return abs(signal) / context.prev_close.value


def rule_r1t(session: Session, context: DayContext) -> list[Trade]:
    strength = r1t_strength(session, context)
    history = context.r1t_history[-prereg.R1T_HISTORY:]
    if strength is None or len(history) < prereg.R1T_HISTORY:
        return []
    if strength < float(np.percentile(history, prereg.R1T_PERCENTILE)):
        return []
    return rule_r1(session, context)


# --- R2: 5-minute opening-range breakout --------------------------------------------------------


def _scan(session: Session, start: int, direction: int, stop: float, target: float) -> tuple[float, int] | None:
    """Walk the bars from the entry bar on: stop first (or a gap through it), then the target."""
    for k in range(start, RTH_MINUTES):
        instrument = session.instrument[k]
        if instrument == AMBIGUOUS_CONTRACT or (instrument >= 0 and instrument != session.instrument[start]):
            return None
        if session.instrument[k] < 0:
            continue
        open_, high, low = float(session.open[k]), float(session.high[k]), float(session.low[k])
        if direction > 0:
            if low <= stop:
                return min(open_, stop), k
            if high >= target:
                return target, k
        else:
            if high >= stop:
                return max(open_, stop), k
            if low <= target:
                return target, k
    close = day_close(session)
    return (close.value, close.index) if close is not None and close.instrument == session.instrument[start] else None


def rule_r2(session: Session, context: DayContext) -> list[Trade]:
    first = day_open(session)
    last = before(session, T_0935)
    window = slice(0, T_0935)
    present = session.instrument[window] >= 0
    if first is None or last is None or not present.any() or np.any(session.instrument[window] == AMBIGUOUS_CONTRACT):
        return []
    if len(set(session.instrument[window][present].tolist())) != 1:
        return []
    direction = _sign(last.value - first.value)
    if direction == 0:
        return []
    high = float(np.nanmax(session.high[window]))
    low = float(np.nanmin(session.low[window]))
    entry = at(session, T_0935)
    if entry is None or entry.instrument != first.instrument or day_close(session) is None:
        return []
    stop = low if direction > 0 else high
    risk = abs(entry.value - stop)
    if risk <= 0:
        return []
    target = entry.value + direction * prereg.R2_TARGET_R * risk
    exit_ = _scan(session, entry.index, direction, stop, target)
    flipped_stop = entry.value + direction * risk
    flipped_target = entry.value - direction * prereg.R2_TARGET_R * risk
    flipped = _scan(session, entry.index, -direction, flipped_stop, flipped_target)
    if exit_ is None or flipped is None:
        return []
    exit_value, exit_index = exit_
    flipped_exit, _ = flipped
    return [Trade(direction, entry.value, exit_value, flipped_exit, entry.index, exit_index)]


# --- M1: reversal of a large opening move -------------------------------------------------------


def m1_size(session: Session) -> float | None:
    first, mark = day_open(session), before(session, T_0945)
    if not _one_contract(first, mark) or first.value <= 0:  # type: ignore[union-attr]
        return None
    return abs(mark.value - first.value) / first.value  # type: ignore[union-attr]


def rule_m1(session: Session, context: DayContext) -> list[Trade]:
    size = m1_size(session)
    history = context.m1_history[-prereg.M1_HISTORY:]
    if size is None or len(history) < prereg.M1_HISTORY:
        return []
    if size < prereg.M1_MULTIPLE * float(np.mean(history)):
        return []
    first, mark = day_open(session), before(session, T_0945)
    direction = -_sign(mark.value - first.value)  # type: ignore[union-attr]
    entry, exit_ = at(session, T_0945), before(session, T_1145)
    if direction == 0 or not _one_contract(first, entry, exit_):
        return []
    return [_time_exit(direction, entry, exit_)]  # type: ignore[arg-type]


# --- M2: noise-area breakout --------------------------------------------------------------------


def m2_moves(session: Session) -> np.ndarray | None:
    """Per-minute ``|last close at or before k / open - 1|`` (NaN before the first bar)."""
    first = day_open(session)
    if first is None or first.value <= 0:
        return None
    present = session.instrument >= 0
    if np.any(session.instrument == AMBIGUOUS_CONTRACT) or np.any(session.instrument[present] != first.instrument):
        return None
    index = np.where(present, np.arange(RTH_MINUTES), -1)
    np.maximum.accumulate(index, out=index)
    filled = np.where(index >= 0, session.close[np.maximum(index, 0)], np.nan)
    return np.abs(filled / first.value - 1.0)


def _vwap(session: Session) -> np.ndarray:
    typical = (session.high + session.low + session.close) / 3.0
    volume = np.where(session.instrument >= 0, np.nan_to_num(session.volume), 0.0)
    weighted = np.cumsum(np.where(volume > 0, typical, 0.0) * volume)
    total = np.cumsum(volume)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, weighted / total, np.nan)


def rule_m2(session: Session, context: DayContext) -> list[Trade]:
    return noise_band_trades(session, context, prereg.M2_HISTORY)


def noise_band_trades(session: Session, context: DayContext, lookback: int) -> list[Trade]:
    """Evaluate the noise bands at a specified prior-session lookback."""
    history = context.m2_history[-lookback:]
    first, close = day_open(session), day_close(session)
    if len(history) < lookback or not _one_contract(first, close, context.prev_close):
        return []
    present = session.instrument[session.instrument >= 0]
    if np.any(session.instrument == AMBIGUOUS_CONTRACT) or len(set(present.tolist())) != 1:
        return []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)    # a minute no earlier day reached
        sigma = np.nanmean(np.vstack(history), axis=0)
    anchor_high = max(first.value, context.prev_close.value)  # type: ignore[union-attr]
    anchor_low = min(first.value, context.prev_close.value)   # type: ignore[union-attr]
    upper = anchor_high * (1.0 + sigma)
    lower = anchor_low * (1.0 - sigma)
    vwap = _vwap(session)
    trades: list[Trade] = []
    position: tuple[int, Price] | None = None
    for check in M2_CHECKS:
        price, fill = before(session, check), at(session, check)
        band = check - 1
        if price is None or fill is None or np.isnan(upper[band]) or np.isnan(lower[band]):
            continue
        exited = False
        if position is not None:
            direction, entry = position
            guard = np.nanmax([upper[band], vwap[band]]) if direction > 0 else np.nanmin([lower[band], vwap[band]])
            if (direction > 0 and price.value < guard) or (direction < 0 and price.value > guard):
                trades.append(_time_exit(direction, entry, fill))
                position, exited = None, True
        if position is None and not exited:
            if price.value > upper[band]:
                position = (1, fill)
            elif price.value < lower[band]:
                position = (-1, fill)
    if position is not None:
        trades.append(_time_exit(position[0], position[1], close))  # type: ignore[arg-type]
    return trades


RULE_FUNCTIONS = {
    "R1": rule_r1, "R1b": rule_r1b, "R1t": rule_r1t, "R2": rule_r2, "M1": rule_m1, "M2": rule_m2,
}
assert tuple(RULE_FUNCTIONS) == prereg.RULES
