"""OS lease and crash recovery for user-confirmed Databento submissions."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

from app.importers.databento_api import DatabentoError, HistoricalClient, RangeRequest
from app.runtime.process_files import SingletonLock


@contextmanager
def submission_lock(folder: Path) -> Iterator[None]:
    """Serialize buyers using the same application store, including other windows/processes."""
    lock = SingletonLock(folder, lock_name="submission.json", guard_name="submission.lock",
                         owner_label="Databento download")
    if not lock.acquire().acquired:
        raise DatabentoError("Another Databento download owns this purchase. Wait for it to finish and check the price again.")
    try:
        yield
    finally:
        lock.release()


def _save(path: Path, payload: dict[str, str]) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def recover_submission(path: Path, client: HistoricalClient,
                       record: Callable[[dict[str, str], str], None]) -> None:
    """Finish publishing a previous paid job even if the PC stopped before updating the ledger."""
    if not path.is_file():
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    request = _restore_request(data)
    job = data.get("job") or client.find_job(request, datetime.fromisoformat(data["since"]))
    if not job:
        raise DatabentoError(
            f"Confirmation is pending for {request.symbol} {request.start} to {request.end}. "
            "The app will check the earlier submission again. Verify it in the Databento Download center.")
    record(data, job)
    path.unlink()


def _restore_request(data: dict[str, str]) -> RangeRequest:
    from datetime import date, time

    window = (time.fromisoformat(data["from"]), time.fromisoformat(data["until"])) if data.get("from") else None
    return RangeRequest(date.fromisoformat(data["start"]), date.fromisoformat(data["end"]),
                        symbol=data["symbol"], schema=data["schema"], window=window,
                        split_duration=data["split"])


def submit_once(path: Path, request: RangeRequest, cost: str,
                submit: Callable[[datetime], str], record: Callable[[dict[str, str], str], None]) -> str:
    """Persist intent before the charge, and retain it through durable publication of the paid ID."""
    if path.exists():
        raise DatabentoError("An earlier Databento submission is awaiting reconciliation. Check the price again.")
    since = datetime.now(UTC) - timedelta(minutes=5)
    data = {"start": str(request.start), "end": str(request.end), "symbol": request.symbol,
            "schema": request.schema, "split": request.split_duration, "cost": cost, "since": since.isoformat()}
    if request.window:
        data.update({"from": request.window[0].isoformat(), "until": request.window[1].isoformat()})
    _save(path, data)
    try:
        job = submit(since)
    except DatabentoError as error:
        # An explicit client error refused the charge. Network failures and malformed success
        # responses may follow a successful debit and must keep the intent for reconciliation.
        if error.status is not None and 400 <= error.status < 500 and error.status not in (408, 429):
            path.unlink()
        raise
    data["job"] = job
    _save(path, data)
    record(data, job)
    path.unlink()
    return job
