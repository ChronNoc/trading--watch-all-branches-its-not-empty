"""Plan, price and run a Databento download, then hand the files to the importer.

The money rules:

* nothing is bought until the user has seen the price and confirmed it;
* a run never spends more than the amount confirmed (every price is checked again just before
  buying, and nothing is bought if the total went up);
* no day is paid for twice: days already imported are left out, and every day bought is written
  to a small ledger (``jobs.json`` in the download folder) the moment the job is submitted, so a
  run that was stopped, timed out or crashed continues from the paid job instead of buying again.
  Only if Databento has expired that job is the day priced again (and confirmed again).

``plan_download`` prices exactly the days still needed; ``download_plan`` buys the new ones,
waits for Databento to prepare them, and downloads the daily CSV files (new and already paid).
Importing them is ``app.importers.databento``'s job, unchanged. Historical only: the live feed
stays Bookmap.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from datetime import time as clock
from decimal import Decimal
from pathlib import Path
from typing import TypeVar

from app.importers.databento import imported_days
from app.importers.databento_purchase import recover_submission, submission_lock, submit_once
from app.importers.databento_api import (
    DatabentoError,
    DatabentoUnreachable,
    HistoricalClient,
    RangeRequest,
    RemoteFile,
)

MAX_DAYS_PER_PLAN = 366
# Regular trading hours, New York: from the opening bell (so the first hour and its levels are
# complete) to just after Lucid's 16:45 auto-close (the governor is flat by 16:40). Starting any
# earlier would compute an "overnight" high/low from a sliver of the night, a level that does not
# exist; starting at the bell leaves the overnight levels honestly unknown. Both ends sit on
# 10-minute boundaries, where Databento's price check is exact.
RTH_WINDOW = (clock(9, 30), clock(16, 50))
DATA_SUFFIX = ".csv.zst"
DOWNLOAD_FOLDER = ".databento_downloads"   # beside data/raw, never inside it
LEDGER_FILE = "jobs.json"
# Written while a buy/download run is going and when it ends, so the import pipeline trains its
# models once the run is over instead of guessing from the ledger's age (a run that stopped with a
# day still at Databento left training waiting for hours).
RUN_STATE_FILE = "download_run.json"
CENT = Decimal("0.01")
_LIVE_STATES = ("received", "queued", "processing", "done")
# A slow reply or dropped connection on a call that buys nothing is tried again after these pauses
# (seconds; about 8 minutes in all) before the run gives up. On 2026-11-09 one 60-second silence
# while a paid job was being prepared ended a whole run.
RETRY_PAUSES = (15.0, 30.0, 60.0, 120.0, 240.0)
# While a paid job is being prepared, this many unanswered status checks in a row (each up to the
# client's timeout, then the poll interval) are waited out before giving up.
SILENT_POLLS = 20
# A purchase of several days buys them one after another this many seconds apart, all before the
# first is downloaded, so Databento prepares them side by side.
SUBMIT_PAUSE_SECONDS = 1.0
# While several purchases are being prepared, each is asked about at most once per this many seconds
# (a round of questions waits at least the poll interval, longer when many purchases are waiting).
POLL_SECONDS_PER_PURCHASE = 2.0
_T = TypeVar("_T")
_PAID_NOTE = ("It is already paid for: later, press Check price and then the Buy or Download button; it "
              "continues from that purchase without paying again.")


@dataclass(frozen=True, slots=True)
class DownloadPlan:
    """What a download would fetch and cost."""

    first_day: date
    last_day: date                                   # inclusive
    runs: tuple[tuple[date, date], ...]              # (start, end exclusive): consecutive days to BUY
    costs: tuple[Decimal, ...]                       # Databento's price of each run, US dollars
    paid_days: tuple[tuple[str, str], ...]           # (day, job id): bought earlier, only to download
    already_imported: tuple[str, ...]                # days left out: already imported
    rth_only: bool = False                           # each day only RTH_WINDOW (one purchase per day)
    ledger_snapshot: tuple[tuple[str, str, str], ...] = ()

    @property
    def total_cost(self) -> Decimal:
        """The price of what would be bought now (days already paid cost nothing)."""
        return sum(self.costs, Decimal("0"))

    @property
    def days_to_buy(self) -> int:
        """How many UTC days would be bought now."""
        return sum((end - start).days for start, end in self.runs)

    @property
    def nothing_to_do(self) -> bool:
        """Every day in the range is already imported."""
        return not self.runs and not self.paid_days


@dataclass(frozen=True, slots=True)
class DownloadEvent:
    """Progress for the window and the command line."""

    stage: str            # pricing | submitting | waiting | downloading | done
    message: str
    done: int = 0
    total: int = 0


ProgressSink = Callable[[DownloadEvent], None]


def download_folder(out_root: Path) -> Path:
    """Where downloaded files wait to be imported: beside ``out_root``, never inside it."""
    return Path(out_root).parent / DOWNLOAD_FOLDER


def latest_available_day(now: datetime | None = None) -> date:
    """The last whole UTC day that can be bought (yesterday, UTC)."""
    now = now or datetime.now(UTC)
    return now.astimezone(UTC).date() - timedelta(days=1)


def recent_trading_days(last: date, count: int) -> list[date]:
    """The last ``count`` weekdays up to and including ``last`` (exchange holidays not removed)."""
    if count < 1:
        raise ValueError("count must be at least 1")
    days: list[date] = []
    day = last
    while len(days) < count:
        if day.weekday() < 5:
            days.append(day)
        day -= timedelta(days=1)
    return sorted(days)


def range_request(start: date, end: date, rth_only: bool) -> RangeRequest:
    """The Databento request for one run: whole days, or one day's regular trading hours."""
    return RangeRequest(start, end, window=RTH_WINDOW if rth_only else None)


def missing_runs(days: Iterable[date]) -> list[tuple[date, date]]:
    """Group days into runs of consecutive days, as (start, end exclusive)."""
    runs: list[tuple[date, date]] = []
    for day in sorted(set(days)):
        if runs and runs[-1][1] == day:
            runs[-1] = (runs[-1][0], day + timedelta(days=1))
        else:
            runs.append((day, day + timedelta(days=1)))
    return runs


# --- the ledger of days already bought -----------------------------------------------------------


def _read_document(folder: Path) -> dict[str, object]:
    try:
        document = json.loads((Path(folder) / LEDGER_FILE).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as error:
        raise DatabentoError("The paid jobs ledger cannot be read. Restore it before buying again.") from error
    try:
        if not isinstance(document, dict) or not isinstance(document.get("days"), dict):
            raise ValueError("invalid ledger")
        days, hours = document["days"], document.get("hours", {})
        if not isinstance(hours, dict) or any(
            not isinstance(job, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", job)
            or date.fromisoformat(day).isoformat() != day for day, job in days.items()
        ) or any(day not in days or kind not in ("full", "rth") for day, kind in hours.items()):
            raise ValueError("invalid paid job or hours")
        if document.get("version") == 2 and days.keys() != hours.keys():
            raise ValueError("missing paid hours")
    except (ValueError, TypeError) as error:
        raise DatabentoError("The paid jobs ledger is invalid. Restore it before buying again.") from error
    return document


def read_ledger(folder: Path) -> dict[str, str]:
    """Day (YYYY-MM-DD) -> the Databento job that bought it."""
    days = _read_document(folder).get("days")
    return {str(day): str(job) for day, job in days.items()} if isinstance(days, dict) else {}


def read_ledger_hours(folder: Path) -> dict[str, str]:
    """Day -> the hours that were bought: ``rth`` or ``full`` (older entries were whole days)."""
    hours = _read_document(folder).get("hours")
    recorded = {str(day): str(kind) for day, kind in hours.items()} if isinstance(hours, dict) else {}
    return {day: recorded.get(day, "full") for day in read_ledger(folder)}


def write_ledger(folder: Path, days: dict[str, str], hours: dict[str, str] | None = None) -> None:
    """Save the ledger atomically: the job behind each day and which hours it bought."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / LEDGER_FILE
    temporary = target.with_name(target.name + ".tmp")
    kinds = {day: (hours or {}).get(day, "full") for day in days}
    document = {"version": 2, "days": dict(sorted(days.items())), "hours": dict(sorted(kinds.items()))}
    temporary.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    os.replace(temporary, target)


def _covers(bought: str, rth_only: bool) -> bool:
    """A whole day bought covers both requests; trading hours bought only cover trading hours."""
    return bought == "full" or rth_only


def _record_purchase(folder: Path, data: dict[str, str], job: str) -> None:
    ledger, hours = read_ledger(folder), read_ledger_hours(folder)
    day, end = date.fromisoformat(data["start"]), date.fromisoformat(data["end"])
    while day < end:
        ledger[str(day)] = job
        hours[str(day)] = "rth" if data.get("from") else "full"
        day += timedelta(days=1)
    write_ledger(folder, ledger, hours)


def _ledger_snapshot(first: date, last: date, ledger: dict[str, str],
                     hours: dict[str, str]) -> tuple[tuple[str, str, str], ...]:
    return tuple(sorted((day, job, hours.get(day, "full")) for day, job in ledger.items()
                        if str(first) <= day <= str(last)))


# --- plan -----------------------------------------------------------------------------------------


def plan_download(
    client: HistoricalClient, out_root: Path, first_day: date, last_day: date, *,
    now: datetime | None = None, progress: ProgressSink | None = None, cancel: Callable[[], bool] | None = None,
    rth_only: bool = False,
) -> DownloadPlan:
    """Price exactly the days of [first_day, last_day] still needed. Spends nothing.

    ``rth_only`` buys only the regular trading hours (``RTH_WINDOW``) of each weekday: weekends
    are left out and every day is its own purchase (a batch job has one start and one end).
    ``cancel`` is checked before every call to Databento, so a price check can be stopped.
    """
    if first_day > last_day:
        raise ValueError("The first day must not be after the last day.")
    latest = latest_available_day(now)
    if last_day > latest:
        raise ValueError(f"Databento history goes up to yesterday (UTC): the last day can be {latest} at most.")
    if (last_day - first_day).days + 1 > MAX_DAYS_PER_PLAN:
        raise ValueError(f"At most {MAX_DAYS_PER_PLAN} days at a time.")
    folder = download_folder(out_root)
    intent = folder / "book_submission.json"
    if intent.exists():
        with submission_lock(folder):
            recover_submission(intent, client, lambda data, job: _record_purchase(folder, data, job))
    imported = imported_days(out_root)
    every_day = [first_day + timedelta(days=offset) for offset in range((last_day - first_day).days + 1)]
    if rth_only:
        from app.research.slow_rules.calendar import expected_minutes

        every_day = [day for day in every_day if expected_minutes(day)]
    needed = [day for day in every_day if day.isoformat() not in imported]
    ledger = read_ledger(download_folder(out_root))
    bought_hours = read_ledger_hours(download_folder(out_root))
    live_jobs: dict[str, bool] = {}
    paid: list[tuple[str, str]] = []
    to_buy: list[date] = []
    for day in needed:
        job = ledger.get(day.isoformat())
        if job is not None and not _covers(bought_hours.get(day.isoformat(), "full"), rth_only):
            job = None   # e.g. only the trading hours were bought, and now the whole day is wanted
        if job is not None and job not in live_jobs:
            _stop_pricing(cancel)
            _emit(progress, "pricing", f"Checking the earlier Databento job {job}", 0, 0)
            live_jobs[job] = client.job_state(job) in _LIVE_STATES
        if job is not None and live_jobs[job]:
            paid.append((day.isoformat(), job))
        else:
            to_buy.append(day)
    runs = [(day, day + timedelta(days=1)) for day in sorted(to_buy)] if rth_only else missing_runs(to_buy)
    costs: list[Decimal] = []
    for index, (start, end) in enumerate(runs, 1):
        _stop_pricing(cancel)
        _emit(progress, "pricing", f"Asking Databento for the price ({index} of {len(runs)})", index - 1, len(runs))
        costs.append(client.get_cost(range_request(start, end, rth_only)))
    already = tuple(day.isoformat() for day in every_day if day.isoformat() in imported)
    return DownloadPlan(first_day, last_day, tuple(runs), tuple(costs), tuple(paid), already, rth_only,
                        _ledger_snapshot(first_day, last_day, ledger, bought_hours))


# --- buy and download -----------------------------------------------------------------------------


def download_plan(
    client: HistoricalClient, plan: DownloadPlan, out_root: Path, *, confirmed_cost: Decimal,
    progress: ProgressSink | None = None, cancel: Callable[[], bool] | None = None,
    sleep: Callable[[float], None] = time.sleep, poll_seconds: float = 10.0, max_wait_seconds: float = 4 * 3600.0,
    on_file: Callable[[Path], None] | None = None,
) -> list[Path]:
    """Buy the new days of ``plan``, download every needed day; returns the files to import.

    Every new day is bought first, before anything is waited for or downloaded, so Databento
    prepares them side by side; then each purchase (earlier or new) is downloaded as soon as it is
    ready, whichever comes first. A purchase Databento makes no progress on for ``max_wait_seconds``
    is left for later (still paid for) while the others are downloaded.

    ``on_file(path)``, when given, is called as soon as each day's file is downloaded and checked,
    BEFORE the next one is fetched: the caller imports (and deletes) it there, so a long range needs
    the disk space of one day's download (1.5-2.7 GB), not of the whole range, and a run that stops
    part-way has already imported what it downloaded.

    ``confirmed_cost`` is the price the user saw and accepted. The runs to buy are priced again
    first, and nothing at all is bought if their total is now above ``confirmed_cost`` (rounded up
    to the cent).
    """
    if plan.nothing_to_do:
        return []
    folder = download_folder(out_root)
    with submission_lock(folder):
        recover_submission(folder / "book_submission.json", client,
                           lambda data, job: _record_purchase(folder, data, job))
        snapshot = _ledger_snapshot(plan.first_day, plan.last_day, read_ledger(folder), read_ledger_hours(folder))
        imported = imported_days(out_root)
        dates_to_buy = (str(start + timedelta(days=i)) for start, end in plan.runs for i in range((end - start).days))
        if snapshot != plan.ledger_snapshot or any(day in imported for day in dates_to_buy):
            raise DatabentoError("Paid jobs or imported days changed after the quote. Check the price again.")
        _write_run_state(folder, running=True)
        try:
            return _buy_and_download(client, plan, folder, confirmed_cost=confirmed_cost, progress=progress,
                                     cancel=cancel, sleep=sleep, poll_seconds=poll_seconds,
                                     max_wait_seconds=max_wait_seconds, on_file=on_file)
        finally:
            _write_run_state(folder, running=False)


def _buy_and_download(
    client: HistoricalClient, plan: DownloadPlan, folder: Path, *, confirmed_cost: Decimal,
    progress: ProgressSink | None, cancel: Callable[[], bool] | None, sleep: Callable[[float], None],
    poll_seconds: float, max_wait_seconds: float, on_file: Callable[[Path], None] | None,
) -> list[Path]:
    ceiling = confirmed_cost.quantize(CENT, rounding="ROUND_CEILING")
    patient = {"sleep": sleep, "progress": progress, "cancel": cancel}
    fresh = Decimal("0")
    for start, end in plan.runs:
        fresh += _patiently(lambda s=start, e=end: client.get_cost(range_request(s, e, plan.rth_only)),
                            "the price", before_buying=True, **patient)
    if fresh > ceiling:
        raise DatabentoError(
            f"The price changed to ${fresh:.2f}, above the ${ceiling:.2f} you confirmed. "
            "Nothing was bought; check the price again.")
    files: list[Path] = []
    # 1. new days: buy them ALL first (each purchase recorded at once), before anything is waited for
    #    or downloaded, so Databento prepares them side by side. Bought one at a time, 15 trading days
    #    took 15 preparations end to end (2026-11-15: 15-19 minutes for each day).
    bought: list[_Purchase] = []
    stopped_buying: DatabentoError | None = None
    for index, (start, end) in enumerate(plan.runs, 1):
        _stop_if(cancel, before_buying=True)
        label = f"{start}" if (end - start).days == 1 else f"{start} to {end - timedelta(days=1)}"
        _emit(progress, "submitting", f"Buying {label} ({index} of {len(plan.runs)})", index - 1, len(plan.runs))
        request = range_request(start, end, plan.rth_only)
        def submit(asked: datetime) -> str:
            try:
                return client.submit_job(request)
            except DatabentoUnreachable:
                return _lost_purchase(client, request, label, asked, sleep=sleep, progress=progress)

        try:
            job = submit_once(folder / "book_submission.json", request, str(plan.costs[index - 1]), submit,
                              lambda data, paid_job: _record_purchase(folder, data, paid_job))
        except DatabentoError as error:
            if not bought and not plan.paid_days:
                raise
            stopped_buying = error                         # keep what is paid for: fetch it, then say why
            break
        dates = frozenset((start + timedelta(days=i)).strftime("%Y%m%d") for i in range((end - start).days))
        bought.append(_Purchase(label, job, dates))
        if index < len(plan.runs):
            sleep(SUBMIT_PAUSE_SECONDS)                    # gentle on Databento's purchase endpoint
    # 2. days paid for earlier and the days just bought: download each as soon as Databento has it
    #    ready, whichever comes first, so one slow purchase never holds back the others.
    by_job: dict[str, list[str]] = {}
    for day, job in plan.paid_days:
        by_job.setdefault(job, []).append(day)
    waiting = [_Purchase(f"{', '.join(days)} (bought earlier)", job, frozenset(d.replace("-", "") for d in days))
               for job, days in by_job.items()]
    waiting += bought
    fetched, stalled, failed = _fetch_as_ready(
        client, waiting, folder, progress=progress, cancel=cancel, sleep=sleep, poll_seconds=poll_seconds,
        max_wait_seconds=max_wait_seconds, on_file=on_file)
    files += fetched
    problems: list[str] = []
    if stopped_buying is not None:
        problems.append(f"Only {len(bought)} of {len(plan.runs)} purchases went through; the days already paid "
                        f"for were downloaded as Databento had them ready. {stopped_buying}")
    problems += failed
    if stalled:
        problems.append(" ".join(stalled) + f" {_PAID_NOTE}")
    if problems:
        raise DatabentoError(" ".join(problems))
    _emit(progress, "done", f"Downloaded {len(files)} file(s); importing them now.", 1, 1)
    return files


def download_run_state(folder: Path) -> dict[str, object] | None:
    """The last buy/download run's state (``running``, ``pid``, ``created``), or None if none recorded."""
    try:
        state = json.loads((Path(folder) / RUN_STATE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return state if isinstance(state, dict) else None


def download_run_active(folder: Path) -> bool | None:
    """True while a buy/download run is going, False once none is; None if no run ever recorded it.

    A run whose process ended without saying so (killed, PC switched off) counts as over: the
    recorded process must still be alive and be the same process (same start time).
    """
    from app.runtime.process_files import pid_alive, process_creation_time

    state = download_run_state(folder)
    if state is None:
        return None
    if not state.get("running"):
        return False
    try:
        pid = int(state.get("pid", 0))  # type: ignore[call-overload]
    except (TypeError, ValueError):
        return False
    if not pid_alive(pid):
        return False
    created, recorded = process_creation_time(pid), state.get("created")
    if created is not None and isinstance(recorded, (int, float)) and abs(created - recorded) > 2.0:
        return False                                   # the number now belongs to another process
    return True


def _write_run_state(folder: Path, *, running: bool) -> None:
    from app.runtime.process_files import process_creation_time

    folder.mkdir(parents=True, exist_ok=True)
    state = {"running": running, "pid": os.getpid(), "created": process_creation_time(os.getpid()),
             "at": time.time()}
    temporary = folder / f"{RUN_STATE_FILE}.{os.getpid()}.tmp"
    try:
        temporary.write_text(json.dumps(state), encoding="utf-8")
        os.replace(temporary, folder / RUN_STATE_FILE)
    except OSError:
        temporary.unlink(missing_ok=True)              # best effort: the pipeline falls back to the ledger


def data_files(files: Sequence[RemoteFile]) -> list[RemoteFile]:
    """The daily data files of a job (not its metadata, condition or symbology files)."""
    return sorted((item for item in files if item.filename.endswith(DATA_SUFFIX)), key=lambda item: item.filename)


def receipt_path(path: Path) -> Path:
    """Return the durable job/file receipt stored outside the cleanup directory."""
    return path.parent.parent / "receipts" / path.parent.name / (path.name + ".json")


def _publish_book_receipt(path: Path, remote: RemoteFile) -> None:
    stamp = re.fullmatch(r"glbx-mdp3-(\d{8})\.mbp-10\.csv\.zst", path.name)
    if not stamp:
        return
    day = datetime.strptime(stamp[1], "%Y%m%d").date()
    folder = path.parent.parent
    if read_ledger(folder).get(str(day)) != path.parent.name:
        raise DatabentoError(f"Paid job ID does not match the owner of {path.name}.")
    hours = read_ledger_hours(folder)[str(day)]
    request = range_request(day, day + timedelta(days=1), hours == "rth")
    digest = remote.sha256
    if not digest:
        raise DatabentoError(f"The provider checksum is missing for {path.name}. Its staged file is kept.")
    receipt = {"job": path.parent.name, "filename": path.name, "request": request.fields(),
               "sha256": digest, "size": path.stat().st_size}
    target = receipt_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(receipt, sort_keys=True), encoding="utf-8")
    os.replace(temporary, target)


def remove_downloads(paths: Iterable[Path]) -> None:
    """Delete downloaded files once they are imported (they can be several GB)."""
    for path in paths:
        try:
            Path(path).unlink(missing_ok=True)
            parent = Path(path).parent
            if parent.is_dir() and not any(parent.iterdir()):
                parent.rmdir()
        except OSError:
            continue


def _fetch(
    client: HistoricalClient, wanted: Sequence[RemoteFile], folder: Path, *,
    progress: ProgressSink | None, cancel: Callable[[], bool] | None, sleep: Callable[[float], None],
    on_file: Callable[[Path], None] | None = None,
) -> list[Path]:
    paths: list[Path] = []
    for number, remote in enumerate(wanted, 1):
        _stop_if(cancel, before_buying=False)
        _emit(progress, "downloading", f"Downloading {remote.filename} ({number} of {len(wanted)})", 0, remote.size)
        paths.append(_patiently(
            lambda remote=remote: client.download(
                remote, folder / remote.filename, cancel=cancel,
                progress=lambda received, total, name=remote.filename: _emit(
                    progress, "downloading", f"Downloading {name}", received, total),
            ),
            remote.filename, sleep=sleep, progress=progress, cancel=cancel,
        ))
        _publish_book_receipt(paths[-1], remote)
        if on_file is not None:
            on_file(paths[-1])   # import (and delete) this day before downloading the next
    return paths


@dataclass(frozen=True, slots=True)
class _Purchase:
    """One Databento job being waited for: its label for the user, and which days to take from it."""

    label: str
    job: str
    stamps: frozenset[str] | None = None   # YYYYMMDD of the days wanted, or None for every data file


def _fetch_as_ready(
    client: HistoricalClient, waiting: Sequence[_Purchase], folder: Path, *, progress: ProgressSink | None,
    cancel: Callable[[], bool] | None, sleep: Callable[[float], None], poll_seconds: float,
    max_wait_seconds: float, on_file: Callable[[Path], None] | None,
) -> tuple[list[Path], list[str], list[str]]:
    """Download each purchase as soon as Databento has prepared it, whichever is ready first.

    Returns the files, the purchases given up on while still paid for (Databento made no progress
    for ``max_wait_seconds``, or stopped answering), and the purchases Databento ended without data.
    On 2026-11-15 one day sat "processing" for hours while the days bought after it would have been
    ready; waiting in date order would have held them all back.
    """
    pending = list(waiting)
    total = len(pending)
    files: list[Path] = []
    stalled: list[str] = []
    failed: list[str] = []
    waited = 0.0                 # since the last purchase became ready
    silent = 0                   # rounds in a row in which Databento answered about none of them
    while pending:
        _stop_if(cancel, before_buying=False, job_id=pending[0].job)
        ready: _Purchase | None = None
        states: dict[str, str] = {}
        for item in pending:
            try:
                states[item.job] = client.job_state(item.job)
            except DatabentoUnreachable:
                continue
            if states[item.job] == "done":
                ready = item
                break
        for item in [item for item in pending if item.job in states and states[item.job] not in _LIVE_STATES]:
            pending.remove(item)
            failed.append(f"Databento job {item.job} for {item.label} ended as {states[item.job]!r}; check the "
                          "price again to buy it again.")
        if ready is not None:
            pending.remove(ready)
            listing = _patiently(lambda j=ready.job: client.list_files(j), "the file list", job_id=ready.job,
                                 sleep=sleep, progress=progress, cancel=cancel)
            wanted = data_files(listing)
            if any(Path(item.filename).name != item.filename or "/" in item.filename or "\\" in item.filename
                   for item in wanted):
                raise DatabentoError(f"Unexpected filename in paid job {ready.job}.")
            if ready.stamps is not None:
                from app.research.slow_rules.calendar import expected_minutes

                daily: dict[str, RemoteFile] = {}
                for item in wanted:
                    match = re.fullmatch(r"glbx-mdp3-(\d{8})\.mbp-10\.csv\.zst", item.filename)
                    if match is None or match[1] in daily:
                        raise DatabentoError(f"Unexpected or duplicate MBP-10 delivery file {item.filename}.")
                    daily[match[1]] = item
                required = {stamp for stamp in ready.stamps if expected_minutes(datetime.strptime(stamp, "%Y%m%d").date())}
                missing = sorted(required - daily.keys())
                if missing:
                    failed.append(f"Paid job {ready.job} has no data files for scheduled dates {', '.join(missing)}. "
                                  "Check price to resume the paid job.")
                wanted = [item for stamp, item in daily.items() if stamp in ready.stamps]
            files += _fetch(client, wanted, folder / ready.job, progress=progress, cancel=cancel, sleep=sleep,
                            on_file=on_file)
            waited, silent = 0.0, 0
            continue                     # ask again at once: another may be ready by now
        if not pending:
            break
        if states:
            silent = 0
        else:
            silent += 1                  # a paid job: a silent Databento is waited out, not given up on
            if silent > SILENT_POLLS:
                stalled += [f"Databento stopped answering while preparing {item.label}." for item in pending]
                break
        if waited >= max_wait_seconds:
            stalled += [f"Databento is still preparing {item.label} after {int(waited // 60)} minutes."
                        for item in pending]
            break
        first = pending[0]
        if not states:
            message = f"Databento did not answer about {first.label}; asking again"
        elif len(pending) == 1:
            message = f"Databento is preparing {first.label} ({states.get(first.job, 'no answer')})"
        else:
            names = ", ".join(item.label for item in pending[:3])
            more = f" and {len(pending) - 3} more" if len(pending) > 3 else ""
            message = (f"Databento is preparing {names}{more} ({total - len(pending)} of {total} "
                       "downloaded so far)")
        _emit(progress, "waiting", message, total - len(pending), total)
        pause = max(poll_seconds, POLL_SECONDS_PER_PURCHASE * len(pending))
        sleep(pause)
        waited += pause
    return files, stalled, failed


def _patiently(
    call: Callable[[], _T], what: str, *, sleep: Callable[[float], None], progress: ProgressSink | None,
    cancel: Callable[[], bool] | None, before_buying: bool = False, job_id: str = "",
) -> _T:
    """Run a call that buys nothing, trying again while Databento is slow or the connection drops."""
    for attempt, pause in enumerate(RETRY_PAUSES, 1):
        try:
            return call()
        except DatabentoUnreachable:
            _stop_if(cancel, before_buying=before_buying, job_id=job_id)
            _emit(progress, "waiting", f"Databento did not answer for {what}; trying again in {int(pause)} "
                  f"seconds ({attempt} of {len(RETRY_PAUSES)}).", 0, 0)
            sleep(pause)
    return call()


def _lost_purchase(
    client: HistoricalClient, request: RangeRequest, label: str, since: datetime, *,
    sleep: Callable[[float], None], progress: ProgressSink | None,
) -> str:
    """The reply to a purchase was lost: ask Databento whether it went through, never buy again.

    Returns the job id when Databento lists the purchase; otherwise raises, telling the user how to
    make sure before buying that day again.
    """
    check = ("Before buying it again, look under Download center in the Databento portal: if a job for "
             f"{label} is there, it is already paid for.")
    for pause in (*RETRY_PAUSES[:2], None):         # a new job can take a moment to appear in the list
        try:
            job = _patiently(lambda: client.find_job(request, since), "the purchase", sleep=sleep,
                             progress=progress, cancel=None)
        except DatabentoError as error:
            raise DatabentoError(
                f"Databento did not confirm the purchase of {label}, and the app could not check whether it went "
                f"through ({error}). {check}") from None
        if job is not None:
            _emit(progress, "submitting", f"Databento's reply was lost, but the purchase of {label} went through "
                  f"(job {job}); continuing.", 0, 0)
            return str(job)
        if pause is not None:
            _emit(progress, "waiting", f"Checking whether the purchase of {label} went through", 0, 0)
            sleep(pause)
    raise DatabentoError(
        f"Databento did not confirm the purchase of {label}, and no job for it appears in your account, so it was "
        f"most likely not bought. {check}")


def _stop_pricing(cancel: Callable[[], bool] | None) -> None:
    if cancel is not None and cancel():
        raise DatabentoError("Price check stopped by you. Nothing was bought.")


def _stop_if(cancel: Callable[[], bool] | None, *, before_buying: bool, job_id: str = "") -> None:
    if cancel is None or not cancel():
        return
    if before_buying:
        raise DatabentoError("Stopped by you before buying anything more.")
    tail = f" (job {job_id})" if job_id else ""
    raise DatabentoError(
        f"Stopped by you. What was already bought is kept{tail}: the next Buy or Download continues it without "
        "paying again.")


def _emit(sink: ProgressSink | None, stage: str, message: str, done: int, total: int) -> None:
    if sink is not None:
        sink(DownloadEvent(stage, message, done, total))
