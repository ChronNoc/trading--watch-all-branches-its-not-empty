"""Streaming, bounded-memory replay of recorded Bookmap sessions.

New recordings contain a receiver-local ``receive_sequence`` on both depth
and trade rows.  That sequence is the causal replay key.  Historical files
without it are merged by exchange timestamp, depth before trade on a tie;
every cross-stream timestamp collision is reported as ambiguous provenance.

The loader reads only PyArrow batches.  It accepts finalized compatibility
files or atomically closed part directories and never materializes a whole
session in memory.

A day of Databento history is 40-90 million rows and every replay reads all of
them, so decoding works a column and a batch at a time.  What it yields is
exactly what a row-by-row ``batch.to_pylist()`` loop yields: the same events,
in the same order, with the same payload keys, values and value types.
"""

from __future__ import annotations

import json
from bisect import bisect_right
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

DEFAULT_BATCH_ROWS = 8192


@dataclass(frozen=True, slots=True)
class ReplayEvent:
    """One replayed market event with its causal metadata."""

    timestamp_ns: int
    kind: str
    payload: dict[str, object]
    receive_sequence: int | None = None
    # The event's canonical JSON line (see ``canonical_event_bytes``), filled in by the decoder for
    # recorded rows so a replay does not rebuild it for every event. Never part of equality.
    canonical: bytes | None = field(default=None, repr=False, compare=False)


@dataclass(slots=True)
class ReplayStats:
    """Data-quality and ordering counters populated as replay is consumed."""

    depth_events: int = 0
    trade_events: int = 0
    same_timestamp_collisions: int = 0
    timestamp_regressions: int = 0
    trade_sequence_gaps: int = 0
    missed_trade_events: int = 0
    nonmonotonic_trade_sequences: int = 0
    receive_sequence_gaps: int = 0
    missed_receive_events: int = 0
    nonmonotonic_receive_sequences: int = 0
    ordering_mode: str = "timestamp_fallback"
    receive_order_available: bool = False

    @property
    def ordering_ambiguous(self) -> bool:
        """Return whether old timestamp-only data has cross-stream ties."""
        return not self.receive_order_available and self.same_timestamp_collisions > 0

    @property
    def continuity_ok(self) -> bool:
        """Return whether replay detected no missing or regressing event IDs."""
        return (
            self.timestamp_regressions == 0
            and self.trade_sequence_gaps == 0
            and self.nonmonotonic_trade_sequences == 0
            and self.receive_sequence_gaps == 0
            and self.nonmonotonic_receive_sequences == 0
        )


def _stream_paths(session_dir: Path, stem: str) -> tuple[Path, ...]:
    finalized = session_dir / f"{stem}.parquet"
    if finalized.is_file():
        return (finalized,)
    parts_name = "trade_parts" if stem == "trades" else "depth_parts"
    parts_dir = session_dir / parts_name
    if not parts_dir.is_dir():
        return ()
    return tuple(sorted(parts_dir.glob("part-*.parquet")))


def _has_receive_order(paths: Sequence[Path]) -> bool:
    return bool(paths) and all(
        "receive_sequence" in pq.ParquetFile(path).schema_arrow.names
        for path in paths
    )


# --- The canonical line of an event ---------------------------------------------------------------
# A replay's stream hash is the SHA-256 of these lines in order; every decision records the hash of
# the events it had seen. The line is the event as sorted-key compact JSON, as the general encoder
# below writes it. Recorded rows are flat (text and whole numbers under the same keys every time),
# so for them the same bytes are assembled from a per-shape template and each text's JSON literal.

_CANONICAL_ENCODER = json.JSONEncoder(sort_keys=True, separators=(",", ":"), default=str)
_TEXT_CACHE_LIMIT = 200_000
_JSON_TEXT: dict[str, str] = {}
_LINE_TEMPLATES: dict[tuple[tuple[object, ...], object], tuple[tuple[str, ...], str] | None] = {}
_MAX_LINE_TEMPLATES = 64


def canonical_event_bytes(event: ReplayEvent) -> bytes:
    """The event as one sorted-key compact JSON line: the unit of a replay's stream hash."""
    line = event.canonical
    if line is not None:
        return line
    line = _flat_event_line(event)
    if line is not None:
        return line
    return _encoded_event_line(event)


def _encoded_event_line(event: ReplayEvent) -> bytes:
    """The definition of the canonical line (any payload the JSON encoder accepts)."""
    document = {
        "kind": event.kind,
        "timestamp_ns": event.timestamp_ns,
        "receive_sequence": event.receive_sequence,
        "payload": event.payload,
    }
    return (_CANONICAL_ENCODER.encode(document) + "\n").encode("utf-8")


def _json_text(value: str) -> str:
    literal = _JSON_TEXT.get(value)
    if literal is None:
        if len(_JSON_TEXT) >= _TEXT_CACHE_LIMIT:
            _JSON_TEXT.clear()
        literal = _JSON_TEXT[value] = json.dumps(value)
    return literal


def _line_template(keys: tuple[object, ...], kind: object) -> tuple[tuple[str, ...], str] | None:
    """Sorted payload keys and the ``%``-template of the whole line, or None for an unusual shape."""
    shape = (keys, kind)
    try:
        return _LINE_TEMPLATES[shape]
    except KeyError:
        pass
    template: tuple[tuple[str, ...], str] | None = None
    if (keys and type(kind) is str and all(type(key) is str for key in keys)
            and len(set(keys)) == len(keys)):
        ordered = tuple(sorted(keys))                                   # type: ignore[type-var]
        fields = ",".join(json.dumps(key).replace("%", "%%") + ":%s" for key in ordered)
        template = ordered, (
            '{"kind":' + json.dumps(kind).replace("%", "%%") + ',"payload":{' + fields
            + '},"receive_sequence":%s,"timestamp_ns":%s}\n'
        )
    if len(_LINE_TEMPLATES) < _MAX_LINE_TEMPLATES:
        _LINE_TEMPLATES[shape] = template
    return template


def _json_literals(values: Sequence[object]) -> list[str] | None:
    """Each value's JSON text, or None when a value is not text, a whole number or null."""
    literals: list[str] = []
    for value in values:
        value_type = type(value)
        if value_type is str:
            literals.append(_json_text(value))                          # type: ignore[arg-type]
        elif value_type is int:
            literals.append(str(value))
        elif value is None:
            literals.append("null")
        else:
            return None
    return literals


def _flat_event_line(event: ReplayEvent) -> bytes | None:
    """The canonical line of one flat event built without the general encoder, else None."""
    payload = event.payload
    timestamp_ns, sequence = event.timestamp_ns, event.receive_sequence
    if (type(payload) is not dict or type(timestamp_ns) is not int
            or not (sequence is None or type(sequence) is int)):
        return None
    template = _line_template(tuple(payload), event.kind)
    if template is None:
        return None
    ordered, line = template
    literals = _json_literals([payload[key] for key in ordered])
    if literals is None:
        return None
    literals.append("null" if sequence is None else str(sequence))
    literals.append(str(timestamp_ns))
    return (line % tuple(literals)).encode("ascii")


# --- Decoding -------------------------------------------------------------------------------------

_new_object = object.__new__
# ReplayEvent stays frozen; writing its slots directly builds the identical object without the
# generated __init__'s object.__setattr__ calls (this runs once per replayed event).
_set_timestamp = ReplayEvent.__dict__["timestamp_ns"].__set__
_set_kind = ReplayEvent.__dict__["kind"].__set__
_set_payload = ReplayEvent.__dict__["payload"].__set__
_set_receive_sequence = ReplayEvent.__dict__["receive_sequence"].__set__
_set_canonical = ReplayEvent.__dict__["canonical"].__set__

_Batch = tuple[list[ReplayEvent], list[int], list["int | None"]]


def _decode_column(column: "pa.Array") -> tuple[list[object], list[str] | None, bool]:
    """One Arrow column as ``(values, JSON text of each value or None, every value is an int)``.

    ``values`` equals ``column.to_pylist()``. Whole-number columns go through NumPy in one step.
    Text columns (prices, sizes, sides, the symbol) repeat a few hundred distinct values per batch,
    so each distinct text becomes one Python string shared by its rows instead of a new string per
    row, and is JSON-escaped once.
    """
    if column.null_count == 0:
        kind = column.type
        if pa.types.is_integer(kind):
            values = column.to_numpy(zero_copy_only=False).tolist()
            return values, list(map(str, values)), True
        if pa.types.is_string(kind) or pa.types.is_large_string(kind):
            encoded = column.dictionary_encode()
            texts = encoded.dictionary.to_pylist()
            indices = encoded.indices.to_numpy(zero_copy_only=False).tolist()
            literals = list(map(json.dumps, texts))
            return (list(map(texts.__getitem__, indices)),
                    list(map(literals.__getitem__, indices)), False)
    values = column.to_pylist()
    return values, _json_literals(values), False


def _batch_events(batch: "pa.RecordBatch", timestamp_key: str, kind: str) -> _Batch:
    """One batch as events (rows as fresh dicts in column order) with their timestamps and sequences."""
    names = tuple(batch.schema.names)
    if len(set(names)) != len(names):
        return _batch_events_row_by_row(batch, timestamp_key, kind)
    decoded = [_decode_column(batch.column(index)) for index in range(batch.num_columns)]
    columns = [values for values, _literals, _ints in decoded]
    timestamp_index = names.index(timestamp_key) if timestamp_key in names else None
    if timestamp_index is None:
        raise KeyError(timestamp_key)
    timestamps: list[int] = (
        columns[timestamp_index] if decoded[timestamp_index][2]         # type: ignore[assignment]
        else [int(value) for value in columns[timestamp_index]]         # type: ignore[call-overload]
    )
    sequence_index = names.index("receive_sequence") if "receive_sequence" in names else None
    sequences: list[int | None]
    if sequence_index is None:
        sequences = [None] * batch.num_rows
    elif decoded[sequence_index][2]:
        sequences = columns[sequence_index]                             # type: ignore[assignment]
    else:
        sequences = [None if value is None else int(value)              # type: ignore[call-overload]
                     for value in columns[sequence_index]]

    lines: Sequence[bytes | None] | None = None
    template = _line_template(names, kind)
    if template is not None and all(literals is not None for _values, literals, _ints in decoded):
        ordered, line = template
        parts = [decoded[names.index(name)][1] for name in ordered]
        # The line's own receive_sequence and timestamp_ns are the integers the event carries.
        sequence_texts = (
            decoded[sequence_index][1] if sequence_index is not None and decoded[sequence_index][2]
            else ["null" if sequence is None else str(sequence) for sequence in sequences]
        )
        timestamp_texts = decoded[timestamp_index][1] if decoded[timestamp_index][2] else list(map(str, timestamps))
        lines = [(line % row).encode("ascii")
                 for row in zip(*parts, sequence_texts, timestamp_texts)]  # type: ignore[arg-type]
    if lines is None:
        lines = [None] * batch.num_rows

    events: list[ReplayEvent] = []
    append = events.append
    for values, timestamp, sequence, canonical in zip(zip(*columns), timestamps, sequences, lines):
        event = _new_object(ReplayEvent)
        _set_timestamp(event, timestamp)
        _set_kind(event, kind)
        _set_payload(event, dict(zip(names, values)))
        _set_receive_sequence(event, sequence)
        _set_canonical(event, canonical)
        append(event)
    return events, timestamps, sequences


def _batch_events_row_by_row(batch: "pa.RecordBatch", timestamp_key: str, kind: str) -> _Batch:
    """The plain decoder, kept for the one shape the column decoder does not take: repeated names."""
    events: list[ReplayEvent] = []
    for row in batch.to_pylist():
        receive_value = row.get("receive_sequence")
        events.append(ReplayEvent(
            timestamp_ns=int(row[timestamp_key]),
            kind=kind,
            payload=row,
            receive_sequence=(int(receive_value) if receive_value is not None else None),
        ))
    return events, [event.timestamp_ns for event in events], [event.receive_sequence for event in events]


def _iter_batches(
    paths: Sequence[Path],
    timestamp_key: str,
    kind: str,
    batch_rows: int,
) -> Iterator[_Batch]:
    """Yield one stream a batch at a time, in file order; never an empty batch."""
    from app.runtime.offline_supervisor import work_advanced

    for path in paths:
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=batch_rows):
            if batch.num_rows:
                work_advanced()
                yield _batch_events(batch, timestamp_key, kind)


def _iter_rows(
    paths: Sequence[Path],
    timestamp_key: str,
    kind: str,
    batch_rows: int,
) -> Iterator[ReplayEvent]:
    for events, _timestamps, _sequences in _iter_batches(paths, timestamp_key, kind, batch_rows):
        yield from events


def _event_key(event: ReplayEvent, use_receive_order: bool) -> tuple[int, int]:
    if use_receive_order and event.receive_sequence is not None:
        return event.receive_sequence, 0 if event.kind == "depth" else 1
    return event.timestamp_ns, 0 if event.kind == "depth" else 1


def _merge_keys(timestamps: list[int], sequences: list[int | None], use_receive_order: bool) -> list[int]:
    """The first element of ``_event_key`` for each event of a batch."""
    if not use_receive_order:
        return timestamps
    if None not in sequences:
        return sequences                    # type: ignore[return-value]
    return [timestamp if sequence is None else sequence for timestamp, sequence in zip(timestamps, sequences)]


def _merged_events(
    depth_paths: Sequence[Path],
    trade_paths: Sequence[Path],
    use_receive_order: bool,
    batch_rows: int,
) -> Iterator[ReplayEvent]:
    """Merge the two streams on ``_event_key``, holding at most one batch of each.

    A depth event goes first while its key is not after the next trade's (depth before trade on a
    tie, because ``(key, 0) <= (other, 1)`` exactly when ``key <= other``). The depth events
    between two trades are yielded as one run instead of one comparison each; the order is the
    same as comparing event by event.
    """
    trades = _iter_rows(trade_paths, "timestamp_ns", "trade", batch_rows)
    trade_next = next(trades, None)
    for depth, timestamps, sequences in _iter_batches(depth_paths, "timestamp", "depth", batch_rows):
        if trade_next is None:
            yield from depth
            continue
        keys = _merge_keys(timestamps, sequences, use_receive_order)
        ascending = keys == sorted(keys)    # true for every recording seen so far; checked, not assumed
        start, count = 0, len(depth)
        while start < count:
            if trade_next is None:
                yield from depth[start:]
                break
            trade_key = _event_key(trade_next, use_receive_order)[0]
            if ascending:
                stop = bisect_right(keys, trade_key, start, count)
            else:
                stop = start
                while stop < count and keys[stop] <= trade_key:
                    stop += 1
            if stop > start:
                yield from depth[start:stop]
                start = stop
            if start < count:               # the next depth event comes after this trade
                yield trade_next
                trade_next = next(trades, None)
    while trade_next is not None:           # depth is finished: the remaining trades
        yield trade_next
        trade_next = next(trades, None)


def stream_session_events(
    session_dir: Path,
    *,
    batch_rows: int = DEFAULT_BATCH_ROWS,
) -> Iterator[ReplayEvent]:
    """Yield one session in causal order using at most one batch per stream."""
    if batch_rows <= 0:
        raise ValueError("batch_rows must be positive")
    depth_paths = _stream_paths(session_dir, "depth")
    trade_paths = _stream_paths(session_dir, "trades")
    use_receive_order = _has_receive_order(depth_paths) and _has_receive_order(trade_paths)
    yield from _merged_events(depth_paths, trade_paths, use_receive_order, batch_rows)


def stream_session_events_with_stats(
    session_dir: Path,
    *,
    batch_rows: int = DEFAULT_BATCH_ROWS,
) -> tuple[Iterator[ReplayEvent], ReplayStats]:
    """Return a replay iterator plus counters completed when it is consumed."""
    depth_paths = _stream_paths(session_dir, "depth")
    trade_paths = _stream_paths(session_dir, "trades")
    has_receive_order = _has_receive_order(depth_paths) and _has_receive_order(trade_paths)
    stats = ReplayStats(
        ordering_mode="receive_sequence" if has_receive_order else "timestamp_fallback",
        receive_order_available=has_receive_order,
    )

    def _counting() -> Iterator[ReplayEvent]:
        if batch_rows <= 0:
            raise ValueError("batch_rows must be positive")
        last_timestamp: int | None = None
        last_trade_sequence: int | None = None
        last_receive_sequence: int | None = None
        # The run of consecutive events sharing one timestamp: a collision is such a run holding
        # both a depth and a trade event.
        run_timestamp: int | None = None
        run_has_depth = run_has_trade = False

        for event in _merged_events(depth_paths, trade_paths, has_receive_order, batch_rows):
            timestamp_ns = event.timestamp_ns
            if timestamp_ns != run_timestamp:
                if run_has_depth and run_has_trade:
                    stats.same_timestamp_collisions += 1
                run_has_depth = run_has_trade = False
                run_timestamp = timestamp_ns

            if last_timestamp is not None and timestamp_ns < last_timestamp:
                stats.timestamp_regressions += 1
            last_timestamp = timestamp_ns

            if event.kind == "depth":
                run_has_depth = True
                stats.depth_events += 1
            else:
                run_has_trade = True
                stats.trade_events += 1
                sequence_value = event.payload.get("sequence_id")
                if sequence_value is not None:
                    sequence_id = int(sequence_value)       # type: ignore[call-overload]
                    if last_trade_sequence is not None:
                        if sequence_id > last_trade_sequence + 1:
                            stats.trade_sequence_gaps += 1
                            stats.missed_trade_events += sequence_id - last_trade_sequence - 1
                        elif sequence_id <= last_trade_sequence:
                            stats.nonmonotonic_trade_sequences += 1
                    last_trade_sequence = sequence_id

            receive_sequence = event.receive_sequence
            if has_receive_order and receive_sequence is not None:
                if last_receive_sequence is not None:
                    if receive_sequence > last_receive_sequence + 1:
                        stats.receive_sequence_gaps += 1
                        stats.missed_receive_events += receive_sequence - last_receive_sequence - 1
                    elif receive_sequence <= last_receive_sequence:
                        stats.nonmonotonic_receive_sequences += 1
                last_receive_sequence = receive_sequence
            yield event

        if run_has_depth and run_has_trade:
            stats.same_timestamp_collisions += 1

    return _counting(), stats


def session_stream_paths(session_dir: Path) -> tuple[Path, ...]:
    """Return the exact Parquet inputs selected for a session replay."""
    return _stream_paths(session_dir, "depth") + _stream_paths(session_dir, "trades")
