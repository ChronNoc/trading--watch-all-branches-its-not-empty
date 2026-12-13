"""Typed configuration for the momentum pullback strategy, loaded from YAML.

Every rule threshold, risk value and experiment grid lives in
``config/momentum_pullback.yaml``. Money values are ``Decimal``; distances are whole ticks.
The configuration has no broker settings and cannot enable LIVE mode.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace
from datetime import date, time
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path("config/momentum_pullback.yaml")
ORDER_FLOW_FLAGS: tuple[str, ...] = (
    "of_pullback_delta",
    "of_trigger_delta",
    "of_entry_absorption",
    "of_sweep_confirm",
    "of_liquidity_real",
    "of_early_tighten",
)


def _clock(value: str) -> time:
    """Parse ``HH:MM`` into a ``time``."""
    hours, minutes = value.split(":")
    return time(int(hours), int(minutes))


@dataclass(frozen=True, slots=True)
class DataConfig:
    """Where the market data comes from and where it is cached."""

    dataset: str = "GLBX.MDP3"
    signal_symbol: str = "NQ.v.0"
    execution_symbol: str = "MNQ.v.0"
    signal_schema: str = "mbp-10"
    execution_schema: str = "trades"
    use_mbo: bool = False
    signal_fallback: bool = True     # no NQ data owned for a day: take the order flow from MNQ itself
    start: date = date(2026, 5, 1)
    end: date = date(2026, 12, 11)
    cache_dir: Path = Path("data/databento_cache/momentum_pullback")
    feature_dir: Path = Path("data/databento_cache/momentum_pullback/features")
    raw_sessions_dir: Path = Path("data/raw")


@dataclass(frozen=True, slots=True)
class SessionConfig:
    """The trading session and its reporting sub-sessions (New York time)."""

    timezone: str = "America/New_York"
    start: time = time(9, 30)
    end: time = time(16, 0)
    no_entry_after: time = time(15, 45)
    sub_sessions: tuple[tuple[str, time, time], ...] = (
        ("ny_open", time(9, 30), time(10, 30)),
        ("midday", time(10, 30), time(13, 30)),
        ("afternoon", time(13, 30), time(16, 0)),
    )

    @property
    def length_sec(self) -> int:
        """Session length in seconds."""
        return _seconds(self.end) - _seconds(self.start)

    def offset(self, clock: time) -> int:
        """Seconds from the session start to ``clock``."""
        return _seconds(clock) - _seconds(self.start)

    def sub_session_at(self, offset_sec: int) -> str:
        """Name of the sub-session containing ``offset_sec`` seconds after the open."""
        for name, begin, finish in self.sub_sessions:
            if self.offset(begin) <= offset_sec < self.offset(finish):
                return name
        return "other"


def _seconds(clock: time) -> int:
    return clock.hour * 3600 + clock.minute * 60 + clock.second


@dataclass(frozen=True, slots=True)
class AccountConfig:
    """Account size, risk budget and MNQ contract economics."""

    starting_equity: Decimal = Decimal("50000")
    risk_per_trade_pct: Decimal = Decimal("0.333")
    point_value: Decimal = Decimal("2")
    tick_size: Decimal = Decimal("0.25")
    commission_per_side: Decimal = Decimal("0.62")
    slippage_ticks: int = 1

    @property
    def tick_value(self) -> Decimal:
        """Dollars per tick per contract."""
        return self.point_value * self.tick_size


@dataclass(frozen=True, slots=True)
class MomentumConfig:
    """Direction filter (section 3.1)."""

    lookback_candles: int = 5
    min_net_ticks: int = 8
    min_direction_candles: int = 3
    require_structure: bool = True
    use_cvd_slope: bool = True


@dataclass(frozen=True, slots=True)
class SetupConfig:
    """Reference candle + pullback (section 3.2)."""

    max_ref_lookback: int = 4
    min_ref_range_ticks: int = 8
    min_pullback_candles: int = 1
    max_pullback_candles: int = 3
    require_pullback_hold: bool = True
    pullback_fill_min: Decimal = Decimal("0.30")
    pullback_fill_max: Decimal = Decimal("0.70")
    premium_zone_min: Decimal = Decimal("0.50")
    pullback_max_opposite_delta_ratio: Decimal = Decimal("0.20")


@dataclass(frozen=True, slots=True)
class TriggerConfig:
    """Entry trigger inside a new candle (section 3.3)."""

    min_wait_sec: int = 10
    max_wait_sec: int = 45
    min_move_ticks: int = 4
    against_cancel_ticks: int = 8
    min_trigger_delta: int = 0
    sweep_lookback_sec: int = 60
    sweep_min_levels: int = 3


@dataclass(frozen=True, slots=True)
class StopConfig:
    """Initial stop and trade management (sections 3.4, 3.5)."""

    stop_buffer_ticks: int = 2
    trail_activation_r: Decimal = Decimal("1.0")
    trail_interval_sec: int = 5  # 0 = at candle close
    trail_buffer_ticks: int = 2
    exit_mode: str = "trail"  # trail | candle_renew


@dataclass(frozen=True, slots=True)
class OrderFlowConfig:
    """Order-flow filter switches and their thresholds (section 4)."""

    of_pullback_delta: bool = False
    of_trigger_delta: bool = False
    of_entry_absorption: bool = False
    of_sweep_confirm: bool = False
    of_liquidity_real: bool = False
    of_early_tighten: bool = False
    book_levels: int = 5
    absorption_window_sec: int = 10
    absorption_min_volume: int = 60
    absorption_refill_ratio: Decimal = Decimal("0.5")
    absorption_lookback_sec: int = 30
    flip_window_sec: int = 5
    flip_min_delta: int = 40
    liquidity_band_ticks: int = 4
    liquidity_min_size: int = 40
    large_order_min_size: int = 50
    spoof_touch_ticks: int = 2
    spoof_lookback_sec: int = 300

    def enabled_flags(self) -> tuple[str, ...]:
        """Names of the order-flow filters that are switched on."""
        return tuple(flag for flag in ORDER_FLOW_FLAGS if getattr(self, flag))


@dataclass(frozen=True, slots=True)
class DailyConfig:
    """Daily trade-count and loss rules (section 3.6)."""

    max_trades: int = 3
    daily_loss_limit_pct: Decimal = Decimal("1.0")
    cap_third_after_two_wins: bool = True
    stop_after_third: bool = True


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """Splits, walk-forward windows and the parameter grids (section 6)."""

    split: tuple[Decimal, Decimal, Decimal] = (Decimal("0.6"), Decimal("0.2"), Decimal("0.2"))
    walk_forward_train_days: int = 40
    walk_forward_test_days: int = 10
    overfit_ratio: Decimal = Decimal("0.5")
    workers: int = 4
    sweep_entry: dict[str, list[Any]] = field(default_factory=dict)
    sweep_exit: dict[str, list[Any]] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ReportConfig:
    """Report options."""

    sample_trades: int = 10
    plot_padding_candles: int = 8


@dataclass(frozen=True, slots=True)
class StrategyConfig:
    """The complete, immutable configuration for one backtest run."""

    data: DataConfig = DataConfig()
    session: SessionConfig = SessionConfig()
    timeframes: tuple[int, ...] = (60, 180)
    account: AccountConfig = AccountConfig()
    momentum: MomentumConfig = MomentumConfig()
    setup: SetupConfig = SetupConfig()
    trigger: TriggerConfig = TriggerConfig()
    stops: StopConfig = StopConfig()
    order_flow: OrderFlowConfig = OrderFlowConfig()
    daily: DailyConfig = DailyConfig()
    experiments: ExperimentConfig = ExperimentConfig()
    report: ReportConfig = ReportConfig()

    def validate(self) -> None:
        """Reject impossible values before any backtest starts."""
        if self.trigger.min_wait_sec < 0 or self.trigger.max_wait_sec <= self.trigger.min_wait_sec:
            raise ValueError("trigger.max_wait_sec must be greater than min_wait_sec")
        if not Decimal("0") <= self.setup.pullback_fill_min < self.setup.pullback_fill_max <= Decimal("1"):
            raise ValueError("setup.pullback_fill_min/max must satisfy 0 <= min < max <= 1")
        if self.stops.exit_mode not in ("trail", "candle_renew"):
            raise ValueError("stops.exit_mode must be 'trail' or 'candle_renew'")
        if self.account.risk_per_trade_pct <= 0 or self.account.starting_equity <= 0:
            raise ValueError("risk and equity must be positive")
        if any(tf <= 0 or self.session.length_sec % tf for tf in self.timeframes):
            raise ValueError("every timeframe must divide the session length")
        if self.daily.max_trades < 1:
            raise ValueError("daily.max_trades must be at least 1")
        if self.trigger.max_wait_sec >= min(self.timeframes):
            raise ValueError("trigger.max_wait_sec must be shorter than the candle")

    def with_values(self, **overrides: Any) -> StrategyConfig:
        """Return a copy with dotted-path overrides, e.g. ``{"trigger.min_wait_sec": 8}``."""
        sections: dict[str, dict[str, Any]] = {}
        top: dict[str, Any] = {}
        for key, value in overrides.items():
            if "." in key:
                section, name = key.split(".", 1)
                sections.setdefault(section, {})[name] = value
            else:
                top[key] = value
        updated = {name: replace(getattr(self, name), **values) for name, values in sections.items()}
        result = replace(self, **updated, **top)
        result.validate()
        return result

    def describe(self) -> dict[str, Any]:
        """A JSON-safe dict of the whole configuration (for reports and run manifests)."""
        return _jsonable(asdict(self))


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (Decimal, Path, date, time)):
        return str(value)
    return value


def _coerce(cls: type, raw: dict[str, Any] | None) -> Any:
    """Build dataclass ``cls`` from a YAML mapping, converting by the default's type."""
    raw = dict(raw or {})
    defaults = cls()
    known = {item.name for item in fields(cls)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"unknown {cls.__name__} keys: {sorted(unknown)}")
    values: dict[str, Any] = {}
    for name, value in raw.items():
        current = getattr(defaults, name)
        if isinstance(current, bool):
            values[name] = bool(value)
        elif isinstance(current, Decimal):
            values[name] = Decimal(str(value))
        elif isinstance(current, int):
            values[name] = int(value)
        elif isinstance(current, Path):
            values[name] = Path(value)
        elif isinstance(current, date):
            values[name] = date.fromisoformat(str(value))
        elif isinstance(current, time):
            values[name] = _clock(str(value))
        else:
            values[name] = value
    return cls(**values)


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> StrategyConfig:
    """Load and validate the strategy configuration from YAML."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    session_raw = dict(raw.get("session") or {})
    subs = session_raw.pop("sub_sessions", None)
    session = _coerce(SessionConfig, session_raw)
    if subs:
        session = replace(
            session,
            sub_sessions=tuple((name, _clock(span[0]), _clock(span[1])) for name, span in subs.items()),
        )
    experiments_raw = dict(raw.get("experiments") or {})
    split = experiments_raw.pop("split", None)
    experiments = _coerce(ExperimentConfig, experiments_raw)
    if split:
        experiments = replace(experiments, split=tuple(Decimal(str(part)) for part in split))
    config = StrategyConfig(
        data=_coerce(DataConfig, raw.get("data")),
        session=session,
        timeframes=tuple(int(tf) for tf in raw.get("timeframes", (60, 180))),
        account=_coerce(AccountConfig, raw.get("account")),
        momentum=_coerce(MomentumConfig, raw.get("momentum")),
        setup=_coerce(SetupConfig, raw.get("setup")),
        trigger=_coerce(TriggerConfig, raw.get("trigger")),
        stops=_coerce(StopConfig, raw.get("stops")),
        order_flow=_coerce(OrderFlowConfig, raw.get("order_flow")),
        daily=_coerce(DailyConfig, raw.get("daily")),
        experiments=experiments,
        report=_coerce(ReportConfig, raw.get("report")),
    )
    config.validate()
    return config
