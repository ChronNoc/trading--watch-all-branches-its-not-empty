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
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from app.research.slow_rules import forward, prereg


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
    """Sizes and times of the bought bar files, or None while NQ has none."""
    parts = []
    for name in prereg.SYMBOLS:
        store = paths.store(name)
        if store.is_file():
            stat = store.stat()
            parts.append(f"{name}:{stat.st_size}:{stat.st_mtime_ns}")
        elif name == "NQ":
            return None
    return "|".join(parts)


def test_due(paths: Paths) -> bool:
    fingerprint = bar_fingerprint(paths)
    if fingerprint is None:
        return False
    last = _read_json(paths.last_test) or {}
    return last.get("bar_fingerprint") != fingerprint or last.get("prereg_sha256") != prereg.PINNED_SHA256


def approved_rules(paths: Paths) -> list[str]:
    """The rules the official verdict passed ([] until there is one)."""
    official = _read_json(paths.official) or {}
    return [str(rule) for rule in official.get("passed", []) or []]  # type: ignore[union-attr]


def run_test(paths: Paths, *, now: datetime | None = None) -> dict[str, object] | None:
    """The pre-registered test on the bought bars; None when there are no NQ bars yet."""
    from app.research.slow_rules.bars import read_store, sessions
    from app.research.slow_rules.evaluate import plain_summary, verdict

    fingerprint = bar_fingerprint(paths)
    if fingerprint is None:
        return None
    digest = prereg.verify()
    now = now or datetime.now(UTC)
    nq = sessions(read_store(paths.store("NQ")), exclude=prereg.HOLDOUT_DATES)
    es = sessions(read_store(paths.store("ES")), exclude=prereg.HOLDOUT_DATES)
    result = verdict(nq, es)
    result.update({
        "prereg_sha256": digest,
        "generated_utc": now.astimezone(UTC).isoformat(),
        "bar_fingerprint": fingerprint,
        "summary": plain_summary(result),
    })
    stamp = now.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
    folder = paths.report_root / stamp
    _write_json(folder / "report.json", result)
    (folder / "report.md").write_text(
        "# Slow rules: pre-registered test\n\n" + str(result["summary"]) + "\n", encoding="utf-8")
    official = False
    if bool(result["coverage"]["enough"]) and not paths.official.exists():  # type: ignore[index]
        _write_json(paths.official, {**result, "official": True, "report": str(folder)})
        official = True
    _write_json(paths.last_test, {
        "bar_fingerprint": fingerprint, "prereg_sha256": digest, "report": str(folder),
        "generated_utc": result["generated_utc"], "official": official, "summary": result["summary"],
        "passed": result["passed"], "coverage_enough": result["coverage"]["enough"],  # type: ignore[index]
    })
    return result


def run_forward(paths: Paths, *, now: datetime | None = None) -> list[dict[str, object]]:
    store = paths.store("NQ")
    return forward.update(
        paths.raw_root, paths.ledger, bar_store=store if store.is_file() else None,
        approved=approved_rules(paths), now=now, cache_path=paths.local_cache)


def run(paths: Paths, *, now: datetime | None = None) -> dict[str, object]:
    """Everything that is due, under a single-runner lock."""
    from app.research.import_pipeline import _exclusive_runner

    with _exclusive_runner(paths.lock) as acquired:
        if not acquired:
            return {"skipped": "another slow-rules worker is running"}
        done: dict[str, object] = {}
        if test_due(paths):
            result = run_test(paths, now=now)
            done["test"] = result.get("summary") if result else None
        rows = run_forward(paths, now=now)
        done["forward_rows"] = len(rows)
        return done


def worker_alive(paths: Paths) -> bool:
    from app.research.import_pipeline import _exclusive_runner

    with _exclusive_runner(paths.lock) as acquired:
        return not acquired


def work_due(paths: Paths, *, now: datetime | None = None) -> bool:
    """Cheap: manifests, the ledger and the bar files' sizes only."""
    return test_due(paths) or bool(forward.due_days(paths.raw_root, paths.ledger, now=now))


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
    return {
        "bars": {name: paths.store(name).is_file() for name in prereg.SYMBOLS},
        "official": None if official is None else {
            "passed": official.get("passed", []), "generated_utc": official.get("generated_utc"),
            "summary": official.get("summary"), "report": official.get("report"),
        },
        "last_test": last,
        "forward": forward.summary(paths.ledger),
        "forward_from": prereg.FORWARD_FROM.isoformat(),
        "prereg": str(prereg.PREREGISTRATION_PATH),
    }
