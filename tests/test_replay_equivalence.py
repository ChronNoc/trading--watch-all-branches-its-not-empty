"""The fast replay path gives exactly what the plain one gives.

A replayed day is tens of millions of events, so the decoder, the market-state update, the
canonical event line, block detection and the labeling pass were all made cheaper per event.
Each test here holds one of them against a deliberately plain reference written out in full
below (row-by-row decoding, sort-the-whole-side book updates, the general JSON encoder, a
replay per configuration): same events, same states down to Decimal exponents, same bytes,
same rows.
"""

from __future__ import annotations

import json
import random
from decimal import Decimal
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from app.market.state import MAX_DEPTH_LEVELS, DepthLevel, MarketState
from app.research.replay_loader import (
    ReplayEvent,
    _has_receive_order,
    _stream_paths,
    canonical_event_bytes,
    stream_session_events,
    stream_session_events_with_stats,
)
from app.strategy.order_flow import BookSide, OrderFlowThresholds, detect_liquidity_blocks

# --- the decoder ------------------------------------------------------------------------------------


def _plain_events(session_dir: Path, batch_rows: int) -> list[ReplayEvent]:
    """Row-by-row decoding and an event-by-event merge: the definition the loader reproduces."""

    def rows(paths, timestamp_key: str, kind: str):  # noqa: ANN001, ANN202
        for path in paths:
            for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_rows):
                for row in batch.to_pylist():
                    sequence = row.get("receive_sequence")
                    yield ReplayEvent(int(row[timestamp_key]), kind, row,
                                      int(sequence) if sequence is not None else None)

    depth_paths, trade_paths = _stream_paths(session_dir, "depth"), _stream_paths(session_dir, "trades")
    by_sequence = _has_receive_order(depth_paths) and _has_receive_order(trade_paths)

    def key(event: ReplayEvent) -> tuple[int, int]:
        first = event.receive_sequence if by_sequence and event.receive_sequence is not None else event.timestamp_ns
        return first, 0 if event.kind == "depth" else 1

    depth, trades = rows(depth_paths, "timestamp", "depth"), rows(trade_paths, "timestamp_ns", "trade")
    merged: list[ReplayEvent] = []
    depth_next, trade_next = next(depth, None), next(trades, None)
    while depth_next is not None or trade_next is not None:
        if trade_next is None or (depth_next is not None and key(depth_next) <= key(trade_next)):
            merged.append(depth_next)  # type: ignore[arg-type]
            depth_next = next(depth, None)
        else:
            merged.append(trade_next)
            trade_next = next(trades, None)
    return merged


def _plain_stats(events: list[ReplayEvent], by_sequence: bool) -> dict[str, int]:
    """The replay counters, counted the obvious way."""
    counts = dict.fromkeys((
        "depth_events", "trade_events", "same_timestamp_collisions", "timestamp_regressions",
        "trade_sequence_gaps", "missed_trade_events", "nonmonotonic_trade_sequences",
        "receive_sequence_gaps", "missed_receive_events", "nonmonotonic_receive_sequences"), 0)
    last_timestamp = last_trade = last_receive = None
    run_timestamp, run_kinds = None, set()
    for event in events:
        if run_timestamp is not None and event.timestamp_ns != run_timestamp:
            counts["same_timestamp_collisions"] += run_kinds == {"depth", "trade"}
            run_kinds = set()
        run_timestamp = event.timestamp_ns
        run_kinds.add(event.kind)
        if last_timestamp is not None and event.timestamp_ns < last_timestamp:
            counts["timestamp_regressions"] += 1
        last_timestamp = event.timestamp_ns
        if event.kind == "depth":
            counts["depth_events"] += 1
        else:
            counts["trade_events"] += 1
            if event.payload.get("sequence_id") is not None:
                sequence = int(event.payload["sequence_id"])  # type: ignore[call-overload]
                if last_trade is not None and sequence > last_trade + 1:
                    counts["trade_sequence_gaps"] += 1
                    counts["missed_trade_events"] += sequence - last_trade - 1
                elif last_trade is not None and sequence <= last_trade:
                    counts["nonmonotonic_trade_sequences"] += 1
                last_trade = sequence
        if by_sequence and event.receive_sequence is not None:
            if last_receive is not None and event.receive_sequence > last_receive + 1:
                counts["receive_sequence_gaps"] += 1
                counts["missed_receive_events"] += event.receive_sequence - last_receive - 1
            elif last_receive is not None and event.receive_sequence <= last_receive:
                counts["nonmonotonic_receive_sequences"] += 1
            last_receive = event.receive_sequence
    counts["same_timestamp_collisions"] += run_kinds == {"depth", "trade"}
    return counts


def _typed(event: ReplayEvent) -> tuple[object, ...]:
    return (event.kind, event.timestamp_ns, type(event.timestamp_ns), event.receive_sequence,
            type(event.receive_sequence), [(key, type(value), value) for key, value in event.payload.items()])


def _write_session(folder: Path, depth: pa.Table, trades: pa.Table) -> Path:
    folder.mkdir(parents=True)
    pq.write_table(depth, folder / "depth.parquet", row_group_size=5)
    pq.write_table(trades, folder / "trades.parquet", row_group_size=3)
    return folder


def _recorded_tables(*, sequences: bool = True, shuffled: bool = False) -> tuple[pa.Table, pa.Table]:
    """Two streams in the recorded schema: text prices and sizes, whole-number clocks."""
    rng = random.Random(7)
    depth_rows, trade_rows = [], []
    sequence = 0
    for index in range(40):
        timestamp = 1_000 + index // 3            # several events share a timestamp
        sequence += rng.choice((1, 1, 1, 2))      # an occasional gap
        row = {"timestamp": timestamp, "symbol": "MNQ", "side": rng.choice(("bid", "ask")),
               "price": f"{29500 + rng.randrange(8) * Decimal('0.25')}", "previous_size": str(rng.randrange(5)),
               "new_size": str(rng.randrange(120)), "receive_sequence": sequence}
        if index % 4 == 1:
            sequence += 1
            trade_rows.append({"timestamp_ns": timestamp, "price": row["price"], "size": str(rng.randrange(1, 9)),
                               "aggressor_side": rng.choice(("buy", "sell")), "instrument": "MNQ",
                               "sequence_id": len(trade_rows) * 2 + 1, "receive_sequence": sequence})
        depth_rows.append(row)
    if shuffled:                                   # a file that is NOT in key order
        depth_rows[5], depth_rows[11] = depth_rows[11], depth_rows[5]
        depth_rows[20], depth_rows[21] = depth_rows[21], depth_rows[20]
    if not sequences:
        for row in trade_rows:
            del row["receive_sequence"]
    return pa.Table.from_pylist(depth_rows), pa.Table.from_pylist(trade_rows)


def _cases(tmp_path: Path) -> dict[str, Path]:
    depth, trades = _recorded_tables()
    plain = _write_session(tmp_path / "recorded", depth, trades)
    depth, trades = _recorded_tables(sequences=False)
    by_time = _write_session(tmp_path / "timestamp_order", depth, trades)
    depth, trades = _recorded_tables(shuffled=True)
    unordered = _write_session(tmp_path / "unordered", depth, trades)
    # Nulls, and columns that are neither text nor whole numbers.
    depth = pa.table({
        "timestamp": pa.array([10, 11, 12, 13], pa.int64()),
        "symbol": pa.array(["MNQ", None, "MNQ", "MNQ"]),
        "side": pa.array(["bid", "ask", "bid", "ask"]),
        "price": pa.array([29500.25, 29500.5, 29500.0, 29501.0], pa.float64()),
        "previous_size": pa.array(["0", "1", "2", "3"]),
        "new_size": pa.array(["4", "5", "6", "7"]),
        "resting": pa.array([True, False, True, False]),
        "receive_sequence": pa.array([1, None, 4, 6], pa.int64()),
    })
    trades = pa.table({
        "timestamp_ns": pa.array([10, 12], pa.int64()),
        "price": pa.array(["29500.25", "29500.50"]),
        "size": pa.array(["1", "2"]),
        "aggressor_side": pa.array(["buy", "sell"]),
        "instrument": pa.array(["MNQ", "MNQ"]),
        "sequence_id": pa.array([1, 2], pa.int64()),
        "receive_sequence": pa.array([2, 5], pa.int64()),
    })
    mixed = _write_session(tmp_path / "mixed_types", depth, trades)
    return {"recorded": plain, "timestamp_order": by_time, "unordered": unordered, "mixed_types": mixed}


@pytest.mark.parametrize("batch_rows", [1, 4, 8192])
def test_the_decoder_yields_the_plain_loaders_events_in_the_same_order(tmp_path: Path, batch_rows: int) -> None:
    for name, session in _cases(tmp_path).items():
        expected = _plain_events(session, batch_rows)
        actual = list(stream_session_events(session, batch_rows=batch_rows))
        assert [_typed(event) for event in actual] == [_typed(event) for event in expected], name
        assert actual == expected, name


def test_the_replay_counters_match_a_plain_count(tmp_path: Path) -> None:
    for name, session in _cases(tmp_path).items():
        events, stats = stream_session_events_with_stats(session, batch_rows=4)
        consumed = list(events)
        by_sequence = stats.receive_order_available
        expected = _plain_stats(_plain_events(session, 4), by_sequence)
        assert {key: getattr(stats, key) for key in expected} == expected, name
        assert len(consumed) == expected["depth_events"] + expected["trade_events"]
    assert expected["depth_events"] == 4          # the last case really was read


# --- the canonical line -----------------------------------------------------------------------------

_ENCODER = json.JSONEncoder(sort_keys=True, separators=(",", ":"), default=str)


def _plain_line(event: ReplayEvent) -> bytes:
    document = {"kind": event.kind, "timestamp_ns": event.timestamp_ns,
                "receive_sequence": event.receive_sequence, "payload": event.payload}
    return (_ENCODER.encode(document) + "\n").encode("utf-8")


def test_decoded_events_carry_the_general_encoders_line(tmp_path: Path) -> None:
    cases = _cases(tmp_path)
    for name, session in cases.items():
        for event in stream_session_events(session, batch_rows=4):
            assert canonical_event_bytes(event) == _plain_line(event), name
    recorded = list(stream_session_events(cases["recorded"]))
    assert all(event.canonical is not None for event in recorded)         # built with the batch
    mixed = list(stream_session_events(cases["mixed_types"]))
    assert all(event.canonical is None for event in mixed if event.kind == "depth")   # floats: general encoder


@pytest.mark.parametrize("payload", [
    {"price": "29500.25", "size": "3", "timestamp_ns": 5, "sequence_id": 9},
    {"note": 'say "hi"', "path": "back\\slash", "name": "ünï-çødé", "share": "100%", "line": "a\nb", "empty": ""},
    {"100%": "key with a percent", "b": None, "a": 7},
    {"nested": {"b": 1, "a": 2}, "price": "1"},
    {"price": 1.5, "flag": True, "amount": Decimal("2.50")},
    {},
])
def test_any_event_gets_the_general_encoders_line(payload: dict[str, object]) -> None:
    for kind, sequence in (("trade", 3), ("depth", None), ('odd"kind%', 4)):
        event = ReplayEvent(timestamp_ns=1_700_000_000_000_000_001, kind=kind, payload=dict(payload),
                            receive_sequence=sequence)
        assert canonical_event_bytes(event) == _plain_line(event)


# --- the market state -------------------------------------------------------------------------------

_ZERO = Decimal("0")


def _plain_side(levels: tuple[DepthLevel, ...], price: Decimal, size: Decimal, *, bids: bool) -> tuple[DepthLevel, ...]:
    by_price = {level.price: level.size for level in levels}
    if size == _ZERO:
        by_price.pop(price, None)
    else:
        by_price[price] = size
    ordered = sorted(by_price, reverse=bids)[:MAX_DEPTH_LEVELS]
    return tuple(DepthLevel(price=level_price, size=by_price[level_price]) for level_price in ordered)


def _plain_update(state: MarketState, event: dict[str, object]) -> MarketState:
    """Apply one event the long way: rebuild and sort the whole side, recompute every number."""
    if "new_size" not in event:
        size = Decimal(str(event["size"]))
        buy = state.executed_buy_volume + (size if event["aggressor_side"] == "buy" else _ZERO)
        sell = state.executed_sell_volume + (size if event["aggressor_side"] == "sell" else _ZERO)
        return MarketState(
            best_bid=state.best_bid, best_ask=state.best_ask, spread=state.spread, mid_price=state.mid_price,
            bid_depth=state.bid_depth, ask_depth=state.ask_depth, executed_buy_volume=buy,
            executed_sell_volume=sell, timestamp_ns=int(event["timestamp_ns"]))  # type: ignore[call-overload]
    price, size = Decimal(str(event["price"])), Decimal(str(event["new_size"]))
    bids, asks = state.bid_depth, state.ask_depth
    if event["side"] == "bid":
        bids = _plain_side(bids, price, size, bids=True)
        if size > _ZERO:
            asks = tuple(level for level in asks if level.price >= price)
    else:
        asks = _plain_side(asks, price, size, bids=False)
        if size > _ZERO:
            bids = tuple(level for level in bids if level.price <= price)
    best_bid = bids[0].price if bids else None
    best_ask = asks[0].price if asks else None
    two_sided = best_bid is not None and best_ask is not None
    return MarketState(
        best_bid=best_bid, best_ask=best_ask,
        spread=best_ask - best_bid if two_sided else None,                  # type: ignore[operator]
        mid_price=(best_bid + best_ask) / Decimal("2") if two_sided else None,  # type: ignore[operator]
        bid_depth=bids, ask_depth=asks, executed_buy_volume=state.executed_buy_volume,
        executed_sell_volume=state.executed_sell_volume,
        timestamp_ns=int(event["timestamp"]))  # type: ignore[call-overload]


def _exact(state: MarketState) -> tuple[object, ...]:
    """Every field, with Decimals as (sign, digits, exponent) so "1.5" and "1.50" differ."""
    def number(value: Decimal | None) -> object:
        return None if value is None else value.as_tuple()

    return (number(state.best_bid), number(state.best_ask), number(state.spread), number(state.mid_price),
            tuple((number(level.price), number(level.size)) for level in state.bid_depth),
            tuple((number(level.price), number(level.size)) for level in state.ask_depth),
            number(state.executed_buy_volume), number(state.executed_sell_volume), state.timestamp_ns)


def _random_events(seed: int, count: int) -> list[dict[str, object]]:
    rng = random.Random(seed)
    events: list[dict[str, object]] = []
    for index in range(count):
        if rng.random() < 0.08:
            events.append({"timestamp_ns": index, "price": "100", "size": str(rng.randrange(1, 9)),
                           "aggressor_side": rng.choice(("buy", "sell")), "instrument": "MNQ", "sequence_id": index})
            continue
        side = rng.choice(("bid", "ask"))
        # Mostly an orderly book around 100, sometimes a level on the wrong side (a crossed book),
        # and the same price written two ways ("100.5" and "100.50").
        offset = rng.randrange(0, 60) if rng.random() > 0.1 else -rng.randrange(1, 12)
        ticks = (400 - offset) if side == "bid" else (401 + offset)
        price = Decimal(ticks) / Decimal(4)
        text = format(price, "f") if rng.random() < 0.7 else format(price.quantize(Decimal("0.0001")), "f")
        size = "0" if rng.random() < 0.3 else str(rng.randrange(1, 150))
        events.append({"timestamp": index, "symbol": "MNQ", "side": side, "price": text,
                       "previous_size": "0", "new_size": size, "receive_sequence": index})
    return events


@pytest.mark.parametrize("seed", range(6))
def test_every_state_equals_the_plainly_rebuilt_one(seed: int) -> None:
    fast, plain = MarketState(), MarketState()
    for event in _random_events(seed, 2_500):
        fast, plain = fast.update(event), _plain_update(plain, event)
        assert _exact(fast) == _exact(plain)
    assert len(fast.bid_depth) > 5 and len(fast.ask_depth) > 5        # the book really filled up


def test_a_hand_built_unordered_book_is_still_put_in_order() -> None:
    def level(price: str, size: str) -> DepthLevel:
        return DepthLevel(Decimal(price), Decimal(size))

    start = MarketState(bid_depth=(level("99", "1"), level("100", "2"), level("98", "3")),
                        ask_depth=(level("103", "1"), level("101", "2"), level("102", "3")))
    fast = plain = start
    for event in ({"timestamp": 1, "side": "bid", "price": "99.5", "previous_size": "0", "new_size": "4"},
                  {"timestamp": 2, "side": "ask", "price": "101.5", "previous_size": "0", "new_size": "5"},
                  {"timestamp": 3, "side": "bid", "price": "101.75", "previous_size": "0", "new_size": "6"}):
        fast, plain = fast.update(event), _plain_update(plain, event)
        assert _exact(fast) == _exact(plain)


# --- block detection --------------------------------------------------------------------------------


def _plain_blocks(snapshots, thresholds: OrderFlowThresholds):  # noqa: ANN001, ANN202
    """Scan every level of every snapshot: the detection the memoised one must equal."""
    from app.strategy.order_flow import _build_liquidity_block, _depth_for_side

    candidates: set[tuple[BookSide, Decimal]] = set()
    books = {BookSide.BID: [], BookSide.ASK: []}
    for snapshot in snapshots:
        for side in (BookSide.BID, BookSide.ASK):
            sizes: dict[Decimal, Decimal] = {}
            for level in _depth_for_side(snapshot, side):
                sizes.setdefault(level.price, level.size)
                if level.size >= thresholds.large_block_minimum:
                    candidates.add((side, level.price))
            books[side].append(sizes)
    blocks = tuple(
        _build_liquidity_block(snapshots, side, price, thresholds,
                               sizes=[book.get(price, _ZERO) for book in books[side]])
        for side, price in sorted(candidates, key=lambda item: (item[0].value, item[1])))
    return tuple(block for block in blocks if block.peak_size >= thresholds.large_block_minimum)


def test_block_detection_matches_a_full_scan_and_repeats_itself() -> None:
    state = MarketState()
    window: list[MarketState] = []
    for event in _random_events(11, 1_500):
        state = state.update(event)
        if "new_size" in event:
            window.append(state)
    for minimum in ("40", "90", "140"):
        thresholds = OrderFlowThresholds(large_block_minimum=Decimal(minimum))
        for start in (0, 300, 900):
            snapshots = tuple(window[start:start + 400])
            expected = _plain_blocks(snapshots, thresholds)
            assert detect_liquidity_blocks(snapshots, thresholds) == expected
            assert detect_liquidity_blocks(snapshots, thresholds) == expected       # the remembered answer
            assert detect_liquidity_blocks(list(snapshots), thresholds) == expected  # a list is never remembered
    assert expected                                                                 # blocks were really found


# --- labeling several sizes in one replay -----------------------------------------------------------


def test_every_label_size_from_one_replay_equals_its_own_replay(tmp_path: Path) -> None:
    from app.machine_learning.session_training import (
        SessionTrainingConfig,
        build_session_training_rows,
        build_session_training_rows_many,
    )
    from tests.test_challenger_pipeline import _session

    session = _session(tmp_path / "raw", 15)
    shared = dict(horizon_seconds=20.0, sample_interval_seconds=5.0, window_span_seconds=20.0, warmup_seconds=10.0)
    configs = [
        SessionTrainingConfig(target_ticks=Decimal("6.0"), stop_ticks=Decimal("6.0"), **shared),
        SessionTrainingConfig(target_ticks=Decimal("12.0"), stop_ticks=Decimal("8.0"), **shared),
        SessionTrainingConfig(target_ticks=Decimal("4"), stop_ticks=Decimal("2"), **shared),
        # Its own window, cadence and horizon: it cannot share the others' feature pipeline.
        SessionTrainingConfig(target_ticks=Decimal("6"), stop_ticks=Decimal("6"), horizon_seconds=30.0,
                              sample_interval_seconds=7.0, window_span_seconds=30.0, warmup_seconds=12.0,
                              directions=("long",)),
    ]
    separate = [build_session_training_rows(session, config=config) for config in configs]
    together = build_session_training_rows_many(session, configs)

    assert together == separate
    assert all(rows for rows, _summary in separate)                       # every size really produced rows
    assert len({json.dumps(rows, sort_keys=True) for rows, _summary in separate}) == len(configs)


# --- research that keeps only what it reads ---------------------------------------------------------


def test_dropping_rejected_audits_changes_nothing_else(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import dataclasses

    from app.research.episode_builder import EpisodeConfig, build_episodes, build_episodes_many
    from tests.test_episode_builder import _force_direction, _simple_session

    _force_direction(monkeypatch, "long")
    session = _simple_session(tmp_path, direction="long", outcome="target")
    configs = (
        EpisodeConfig(warmup_events=1, decision_stride=1, warmup_span_seconds=0,
                      evaluation_interval_ms=0, depth_sample_interval_ms=0),
        # Samples the window differently, so it replays on its own shared market view.
        EpisodeConfig(warmup_events=1, decision_stride=2, warmup_span_seconds=0,
                      evaluation_interval_ms=0, depth_sample_interval_ms=1),
    )
    full = build_episodes_many(session, session_id=session.name, provenance="REAL_DELAYED", configs=configs)
    lean = build_episodes_many(session, session_id=session.name, provenance="REAL_DELAYED", configs=configs,
                               keep_rejected_decisions=False)
    separate = tuple(build_episodes(session, session_id=session.name, provenance="REAL_DELAYED", config=config)
                     for config in configs)

    assert full == separate
    assert any(not decision.accepted for result in full for decision in result.decisions)
    for kept, everything in zip(lean, full):
        assert kept.decisions == tuple(decision for decision in everything.decisions if decision.accepted)
        assert dataclasses.replace(kept, decisions=()) == dataclasses.replace(everything, decisions=())
    assert lean[0].episodes


def _random_window(seed: int, length: int) -> tuple[MarketState, ...]:
    """Hand-built books whose sizes hover around block thresholds, written in several ways."""
    rng = random.Random(seed)
    spellings = {120: ("120", "120.0", "120.00"), 90: ("90", "90.0"), 25: ("25", "25.0")}
    mid = 4000
    window = []
    for index in range(length):
        mid += rng.choice((-1, 0, 0, 1))

        def size() -> Decimal:
            value = rng.choice((0, 5, 19, 20, 21, 22, 23, 25, 60, 89, 90, 91, 120, 150))
            return Decimal(rng.choice(spellings.get(value, (str(value),))))

        def price(tick: int) -> Decimal:
            text = format(Decimal(tick) / Decimal(4), "f")
            return Decimal(text if rng.random() < 0.8 else text + "0")   # "1000.25" or "1000.250"

        bids = tuple(DepthLevel(price(mid - offset), size()) for offset in range(10))
        asks = tuple(DepthLevel(price(mid + 1 + offset), size()) for offset in range(10))
        window.append(MarketState(bid_depth=bids, ask_depth=asks, timestamp_ns=1_000 + index * 250))
    return tuple(window)


@pytest.mark.parametrize("seed", range(8))
def test_the_array_detection_picks_the_same_blocks_and_the_same_objects_as_the_scan(
    seed: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.strategy.order_flow as order_flow

    for length in (1, 2, 7, 120, 721):
        window = _random_window(seed * 1000 + length, length)
        for minimum in ("20", "22.5", "25", "90", "120"):
            thresholds = OrderFlowThresholds(large_block_minimum=Decimal(minimum))
            expected = _plain_blocks(window, thresholds)
            actual = order_flow._detect_with_arrays(window, thresholds.large_block_minimum)
            assert actual is not None                        # a plain window takes the array path
            assert actual == expected
            assert repr(actual) == repr(expected)            # "120" vs "120.0": the same objects
    assert any(block.reload_count for block in expected)    # reloads really happened


def test_a_window_the_arrays_cannot_hold_exactly_is_left_to_the_scan() -> None:
    import app.strategy.order_flow as order_flow

    plain = _random_window(5, 30)
    minimum = Decimal("20")

    def with_level(levels: tuple[DepthLevel, ...], level: DepthLevel) -> tuple[DepthLevel, ...]:
        return (level, *levels[1:])

    odd_size = list(plain)
    odd_size[3] = MarketState(bid_depth=with_level(plain[3].bid_depth, DepthLevel(plain[3].bid_depth[0].price,
                              Decimal("20.1"))), ask_depth=plain[3].ask_depth, timestamp_ns=plain[3].timestamp_ns)
    repeated_price = list(plain)
    repeated_price[4] = MarketState(bid_depth=(plain[4].bid_depth[0], plain[4].bid_depth[0], *plain[4].bid_depth[2:]),
                                    ask_depth=plain[4].ask_depth, timestamp_ns=plain[4].timestamp_ns)
    for window in (tuple(odd_size), tuple(repeated_price)):
        assert order_flow._detect_with_arrays(window, minimum) is None
        thresholds = OrderFlowThresholds(large_block_minimum=minimum)
        assert detect_liquidity_blocks(window, thresholds) == _plain_blocks(window, thresholds)
    assert order_flow._detect_with_arrays(plain, Decimal("0.1")) is None           # no exact float threshold


@pytest.mark.parametrize("seed", range(6))
def test_the_stability_check_reads_the_same_from_the_arrays_as_from_the_snapshots(seed: int) -> None:
    import app.strategy.order_flow as order_flow
    from app.strategy.order_flow import TradeDirection, _dominant_block_prices

    state = MarketState()
    window: list[MarketState] = []
    for event in _random_events(100 + seed, 2_000):
        state = state.update(event)
        if "new_size" in event:
            window.append(state)
    snapshots = tuple(window[-700:])
    for minimum in ("20", "40", "90", "140"):
        thresholds = OrderFlowThresholds(large_block_minimum=Decimal(minimum))
        for side, direction in ((BookSide.BID, TradeDirection.LONG), (BookSide.ASK, TradeDirection.SHORT)):
            for start in (0, 350, 699):
                scoped = list(snapshots[start:])
                fast = order_flow._dominant_summary_with_arrays(snapshots, scoped, side, thresholds.large_block_minimum)
                prices = _dominant_block_prices(scoped, side, thresholds)
                assert fast == (len(prices), max(prices, default=None), min(prices, default=None))
    assert any(_dominant_block_prices(snapshots, BookSide.BID, OrderFlowThresholds(large_block_minimum=Decimal("90"))))
    assert order_flow._dominant_summary_with_arrays(snapshots, list(snapshots[5:20]), BookSide.BID,
                                                    Decimal("20")) is None     # not the window's tail
