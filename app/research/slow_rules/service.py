"""Run the slow rules without a person: the strict test when bars arrive, the forward record daily.

The backend's keeper calls :func:`ensure` every few minutes. It only reads small files
(manifests, the ledger, the bar files' sizes) and, when something is due, starts ONE
detached, below-normal-priority worker (``python -m tools.slow_rules run``). It never
starts while the import pipeline's own runner is busy, so heavy jobs are never stacked.

* **The strict test** runs whenever the bought bar files change. The first run with
  enough history is written once as the official verdict and never overwritten.
* **The forward record** adds every settled trading day from the pre-registration on.
"""

from __future__ import annotations

import json
import hashlib
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile

from app.research.slow_rules import forward, prereg
from app.research.slow_rules.integrity import check_history, evaluator_identity


@dataclass(frozen=True, slots=True)
class Paths:
    """Where everything lives, from the recording root (``data/raw``)."""

    raw_root: Path

    @property
    def data_root(self) -> Path:
        return Path(self.raw_root).resolve().parent

    @property
    def bar_root(self) -> Path:
        return self.data_root / "bars" / "ohlcv-1m"

    def store(self, name: str) -> Path:
        return self.bar_root / f"{prereg.SYMBOLS[name]}.parquet"

    @property
    def local_cache(self) -> Path:
        return self.data_root / "bars" / "local" / "MNQ.local.parquet"

    @property
    def research_root(self) -> Path:
        return self.data_root / "research" / "slow_rules"

    @property
    def official(self) -> Path:
        return self.research_root / "official_verdict.json"

    @property
    def last_test(self) -> Path:
        return self.research_root / "last_test.json"

    @property
    def lock(self) -> Path:
        return self.research_root / "runner.lock"

    @property
    def ledger(self) -> Path:
        return self.data_root / "paper" / "slow_rules" / "forward.jsonl"

    @property
    def forward_checkpoint(self) -> Path:
        return self.research_root / "forward_checkpoint.json"

    @property
    def report_root(self) -> Path:
        return self.data_root / "reports" / "slow_rules"


def _read_json(path: Path) -> dict[str, object] | None:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _write_json(path: Path, value: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)


def bar_fingerprint(paths: Paths) -> str | None:
    """Lightweight change token for immutable stores and the verified download metadata."""
    from app.importers.databento_bars import LEDGER_FILE
    from app.importers.databento_download import download_folder
    from app.runtime.file_identity import change_stamp

    parts = []
    for name in prereg.SYMBOLS:
        store = paths.store(name)
        if store.is_file():
            stat = store.stat()
            parts.append(f"{name}:{stat.st_ino}:{change_stamp(store, stat)}:{stat.st_size}:{stat.st_mtime_ns}")
        elif name == "NQ":
            return None
    manifest = download_folder(paths.raw_root) / LEDGER_FILE
    if manifest.is_file():
        parts.append(f"delivery:{_file_digest(manifest)}")
    return "|".join(parts)


def test_due(paths: Paths) -> bool:
    """Whether the historical inputs or evaluator changed since the last check."""
    fingerprint = bar_fingerprint(paths)
    if fingerprint is None:
        return False
    last = _read_json(paths.last_test) or {}
    return (last.get("bar_fingerprint") != fingerprint or last.get("prereg_sha256") != prereg.PINNED_SHA256
            or last.get("evaluator") != evaluator_identity())


def approved_rules(paths: Paths) -> list[str]:
    """The rules the official verdict passed ([] until there is one)."""
    official = _read_json(paths.official) or {}
    return [str(rule) for rule in official.get("passed", []) or []]  # type: ignore[union-attr]


def _file_digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _archive_inputs(paths: Paths, folder: Path, hashes: dict[str, str]) -> None:
    for name, digest in hashes.items():
        source, destination = paths.store(name), folder / paths.store(name).name
        try:
            os.link(source, destination)  # App stores are published by replacement.
        except OSError:
            shutil.copyfile(source, destination)
        if _file_digest(destination) != digest:
            raise ValueError(f"{name} bars changed while the verdict was being prepared")


def _publish_official(path: Path, value: dict[str, object]) -> bool:
    """Publish a complete file exactly once, even if two callers bypass the worker."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        json.dump(value, handle, indent=1, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.link(temp, path)
    except FileExistsError:
        return False
    finally:
        temp.unlink(missing_ok=True)
    return True


def _endpoint(entries: list[dict[str, object]], symbol: str, latest: date) -> date | None:
    """Recover the documented full-history request boundary, including interior hole repairs."""
    cutoffs = []
    for entry in entries:
        if entry.get("symbol") != symbol or entry.get("imported") is not True or entry.get("coverage_version") != 1:
            continue
        if entry.get("schema") != "ohlcv-1m" or not entry.get("files"):
            continue
        end = date.fromisoformat(str(entry["end"]))
        start = date.fromisoformat(str(entry["start"]))
        if (entry.get("coverage_end_exclusive") != str(end) or entry.get("coverage_start") != str(start)
                or not prereg.DATA_START <= start < end):
            raise ValueError(f"Inconsistent verified delivery interval for {symbol}")
        if entry.get("study_last_full_day"):
            cutoff = date.fromisoformat(str(entry["study_last_full_day"]))
        else:
            # Old verified deliveries can establish the boundary only if the original
            # order explicitly ended on the UTC date it was placed.
            paid = entry.get("paid_utc")
            if not paid or datetime.fromisoformat(str(paid)).astimezone(UTC).date() != end:
                continue
            cutoff = end - timedelta(days=1)
        if not end - timedelta(days=1) <= cutoff <= latest:
            raise ValueError(f"Invalid last full day in the verified delivery for {symbol}")
        cutoffs.append(cutoff)
    return max(cutoffs, default=None)


def run_test(paths: Paths, *, now: datetime | None = None) -> dict[str, object] | None:
    """The pre-registered test on the bought bars; None when there are no NQ bars yet."""
    from app.research.slow_rules.bars import read_store, sessions
    from app.research.slow_rules.evaluate import coverage, plain_summary, verdict
    from app.importers.databento_bars import read_bars_ledger
    from app.importers.databento_api import DatabentoError
    from app.importers.databento_download import latest_available_day

    fingerprint = bar_fingerprint(paths)
    if fingerprint is None:
        return None
    digest = prereg.verify()
    now = now or datetime.now(UTC)
    evaluator = evaluator_identity()
    hashes, sample = {}, {}
    problems: dict[str, str] = {}
    try:
        ledger = read_bars_ledger(paths.raw_root)
    except DatabentoError as error:
        ledger = []
        problems["delivery"] = str(error)
    integrity = {}
    for name, symbol in prereg.SYMBOLS.items():
        endpoint = None
        sample[name] = []
        try:
            endpoint = _endpoint(ledger, symbol, latest_available_day(now))
            if paths.store(name).is_file():
                hashes[name] = _file_digest(paths.store(name))
                bars = read_store(paths.store(name), exclude=prereg.HOLDOUT_DATES)
                sample[name] = [s for s in sessions(bars) if s.day >= prereg.DATA_START]
        except (ValueError, KeyError, TypeError, OSError, OverflowError) as error:
            problems[name] = str(error)
        integrity[name] = check_history(sample[name], end=endpoint)
        integrity[name]["verified_download_endpoint"] = endpoint is not None
        if endpoint is None or name in problems:
            integrity[name]["ready"] = False
    ready = all(item["ready"] for item in integrity.values())
    report_coverage = {name: coverage(days) for name, days in sample.items()}
    numerical_ready = all(item["enough"] for item in report_coverage.values())
    if ready and numerical_ready and evaluator["libraries"]["scipy"] != "unavailable":
        result = verdict(sample["NQ"], sample["ES"])
    else:
        result = {"coverage": {**report_coverage, "enough": False}, "passed": [],
                  "rules": {rule: {"status": "INSUFFICIENT_DATA"} for rule in prereg.RULES}}
    if fingerprint != bar_fingerprint(paths):
        raise RuntimeError("The bar stores changed during evaluation. The worker will retry with the new inputs.")
    summary = plain_summary(result)
    if not ready:
        summary += "\nInput integrity • " + " · ".join(
            f"{name} {item['verified_sessions']} verified, {item['missing_sessions']} absent, {item['invalid_sessions']} invalid"
            for name, item in integrity.items())
        if any(not item["verified_download_endpoint"] for item in integrity.values()):
            summary += "\nAwaiting a verified download endpoint for each instrument."
        for name, item in integrity.items():
            if item["data_after_declared_endpoint"]:
                summary += f"\n{name} contains bars beyond its verified download endpoint."
    for name, issue in problems.items():
        summary += f"\n{name} input could not be validated. {issue}"
    if evaluator["libraries"]["scipy"] == "unavailable":
        summary += "\nThe frozen Student t test requires SciPy."
    result.update({
        "prereg_sha256": digest,
        "generated_utc": now.astimezone(UTC).isoformat(),
        "bar_fingerprint": fingerprint,
        "evaluator": evaluator, "input_sha256": hashes, "input_integrity": integrity,
        "input_errors": problems, "state": "complete" if result["coverage"]["enough"] else "awaiting_evidence",
        "historical_cutoffs": {name: info["cutoff"] for name, info in integrity.items()},
        "summary": summary,
    })
    stamp = now.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
    from tempfile import mkdtemp
    paths.report_root.mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(prefix=stamp + "-", dir=paths.report_root))
    _write_json(folder / "report.json", result)
    (folder / "report.md").write_text(
        "# Slow rules: pre-registered test\n\n" + str(result["summary"]) + "\n", encoding="utf-8")
    official = False
    if bool(result["coverage"]["enough"]) and not paths.official.exists():  # type: ignore[index]
        _archive_inputs(paths, folder, hashes)
        official = _publish_official(paths.official, {**result, "official": True, "report": str(folder)})
    _write_json(paths.last_test, {
        "bar_fingerprint": fingerprint, "prereg_sha256": digest, "report": str(folder), "evaluator": evaluator,
        "generated_utc": result["generated_utc"], "official": official, "summary": result["summary"],
        "state": result["state"], "input_errors": problems,
        "passed": result["passed"], "coverage_enough": result["coverage"]["enough"],  # type: ignore[index]
    })
    return result


def run_forward(paths: Paths, *, now: datetime | None = None) -> list[dict[str, object]]:
    """Evaluate new or revised inputs and atomically checkpoint the published ledger."""
    store = paths.store("NQ")
    now = now or datetime.now(UTC)
    source = forward.source_stamp(paths.raw_root, store, now)
    if source is None:
        return []
    last = _read_json(paths.last_test) or {}
    nq_unreadable = "NQ" in (last.get("input_errors") or {})
    rows = forward.update(
        paths.raw_root, paths.ledger, bar_store=store if store.is_file() and not nq_unreadable else None,
        approved=approved_rules(paths), now=now, cache_path=paths.local_cache)
    _write_json(paths.forward_checkpoint, {"source": source, "ledger": _ledger_stamp(paths.ledger)})
    return rows


def _ledger_stamp(path: Path) -> list[int] | None:
    if not path.is_file():
        return None
    stat = path.stat()
    return [stat.st_ino, stat.st_mtime_ns, stat.st_size]


def run(paths: Paths, *, now: datetime | None = None) -> dict[str, object]:
    """Everything that is due, under a single-runner lock."""
    from app.runtime.heavy_work import exclusive_file, heavy_work

    with exclusive_file(paths.lock) as acquired:
        if not acquired:
            return {"skipped": "another slow-rules worker is running"}
        with heavy_work(paths.raw_root, wait=False) as available:
            if not available:
                return {"queued": "waiting for the offline worker"}
            return _run_due(paths, now)


def _run_due(paths: Paths, now: datetime | None) -> dict[str, object]:
    done: dict[str, object] = {}
    if test_due(paths):
        result = run_test(paths, now=now)
        done["test"] = result.get("summary") if result else None
    rows = run_forward(paths, now=now)
    done["forward_rows"] = len(rows)
    from app.research.slow_rules import prospective
    done["prospective"] = prospective.update(paths, now or datetime.now(UTC))
    return done


def worker_alive(paths: Paths) -> bool:
    from app.research.import_pipeline import _exclusive_runner

    with _exclusive_runner(paths.lock) as acquired:
        return not acquired


def work_due(paths: Paths, *, now: datetime | None = None) -> bool:
    """Cheap: manifests, the ledger and the bar files' sizes only."""
    if test_due(paths):
        return True
    now = now or datetime.now(UTC)
    official = _read_json(paths.official) or {}
    if official.get("passed") and official.get("historical_cutoffs"):
        from app.research.slow_rules.bars import NEW_YORK
        study = _read_json(paths.research_root / "prospective_mnq" / "status.json") or {}
        if not study or (study.get("state") == "collecting" and
                         now.astimezone(NEW_YORK).date().isoformat() > str(study["last_scheduled_date"])):
            return True
    source = forward.source_stamp(paths.raw_root, paths.store("NQ"), now)
    checkpoint = _read_json(paths.forward_checkpoint) or {}
    return source is not None and (source != checkpoint.get("source") or _ledger_stamp(paths.ledger) != checkpoint.get("ledger"))


def ensure(raw_root: Path) -> bool:
    """Start the worker if something is due and nothing heavy runs; True when started."""
    from app.research.import_pipeline import runner_is_alive

    paths = Paths(Path(raw_root))
    if not work_due(paths) or worker_alive(paths) or runner_is_alive(Path(raw_root)):
        return False
    _launch(paths)
    return True


def _launch(paths: Paths) -> None:
    repo_root = Path(__file__).resolve().parents[3]
    command = [sys.executable, "-m", "tools.slow_rules", "run", "--raw-root", str(Path(paths.raw_root).resolve())]
    kwargs: dict[str, object] = {
        "cwd": str(repo_root), "stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL, "close_fds": True,
    }
    if sys.platform == "win32":
        kwargs["creationflags"] = (int(getattr(subprocess, "CREATE_NO_WINDOW", 0))
                                   | int(getattr(subprocess, "DETACHED_PROCESS", 0)))
    else:
        kwargs["start_new_session"] = True
    subprocess.Popen(command, **kwargs)  # noqa: S603 - fixed local module, no shell


def status(raw_root: Path) -> dict[str, object]:
    """What a person needs to see: bars, the verdict, and the forward record."""
    paths = Paths(Path(raw_root))
    official = _read_json(paths.official)
    last = _read_json(paths.last_test)
    cutoffs = (official or {}).get("historical_cutoffs") or {}
    cutoff = None
    if isinstance(cutoffs, dict) and all(cutoffs.get(name) for name in prereg.SYMBOLS):
        cutoff = max(date.fromisoformat(str(cutoffs[name])) for name in prereg.SYMBOLS)
    evaluator = (official or {}).get("evaluator")
    audit = forward.summary(paths.ledger)
    certified = forward.summary(paths.ledger, certified_after=cutoff, evaluator_sha256=hashlib.sha256(
        json.dumps(evaluator, sort_keys=True).encode()).hexdigest()) if cutoff and evaluator else None
    return {
        "bars": {name: paths.store(name).is_file() for name in prereg.SYMBOLS},
        "official": None if official is None else {
            "passed": official.get("passed", []), "generated_utc": official.get("generated_utc"),
            "summary": official.get("summary"), "report": official.get("report"),
            "rules": official.get("rules", {}),
        },
        "last_test": last,
        "prospective": _read_json(paths.research_root / "prospective_mnq" / "status.json"),
        "forward": certified if certified is not None else audit,
        "forward_audit": audit,
        "forward_certified": certified,
        "forward_cutoff": cutoff.isoformat() if cutoff else None,
        "forward_from": prereg.FORWARD_FROM.isoformat(),
        "prereg": str(prereg.PREREGISTRATION_PATH),
    }
