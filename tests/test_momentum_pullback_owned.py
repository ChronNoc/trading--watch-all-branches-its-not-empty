"""Only data the user already paid for is used, and nothing in the backtest can buy data."""

from __future__ import annotations

import re
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from app.importers.databento import ImportOptions, import_mbp_file
from app.importers.databento_api import RemoteFile
from app.strategy.momentum_pullback import raw_sessions
from app.strategy.momentum_pullback.config import StrategyConfig
from app.strategy.momentum_pullback.data import NS, DayData, session_start_ns
from app.strategy.momentum_pullback.databento_files import IncompleteDay, build_day, check_coverage
from app.strategy.momentum_pullback.owned import (
    Need,
    cached_day_files,
    fetch_owned,
    import_files,
    root_of,
)

DAY = date(2026, 6, 2)
CONFIG = StrategyConfig()
START = session_start_ns(DAY, CONFIG.session)
REPO = Path(__file__).resolve().parents[1]


def _px(ticks: int) -> int:
    return ticks * 250_000_000


def _mbp_csv(path: Path, symbol: str = "MNQM6", seconds: tuple[int, ...] = (0, 1, 2, 5, 23_399)) -> Path:
    """A small mbp-10 file: a book at each listed second and one buy trade there."""
    levels = ",".join(f"bid_px_{i:02d},ask_px_{i:02d},bid_sz_{i:02d},ask_sz_{i:02d},bid_ct_{i:02d},ask_ct_{i:02d}" for i in range(10))
    rows = [f"ts_recv,ts_event,rtype,publisher_id,instrument_id,action,side,depth,price,size,flags,ts_in_delta,sequence,{levels},symbol"]
    sequence = 0
    for second in seconds:
        bid = 84_000 + second % 7
        book = ",".join(f"{_px(bid - i)},{_px(bid + 1 + i)},{10 + i + second % 3},{20 + i},1,1" for i in range(10))
        ts = START + second * NS + 1_000
        sequence += 1
        rows.append(f"{ts + 5},{ts},10,1,9,A,B,0,{_px(bid)},1,0,0,{sequence},{book},{symbol}")
        sequence += 1
        rows.append(f"{ts + 105},{ts + 100},10,1,9,T,B,0,{_px(bid + 1)},2,0,0,{sequence},{book},{symbol}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


# -- nothing can buy ---------------------------------------------------------------------------


def test_the_backtest_has_no_way_to_buy_data() -> None:
    """No module of the strategy and not the tool names Databento's pricing or purchase calls."""
    files = sorted((REPO / "app/strategy/momentum_pullback").glob("*.py")) + [REPO / "tools/momentum_pullback_backtest.py"]
    assert len(files) > 5
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"\bsubmit_job\b|\bget_cost\b", text), f"{path.name} names a purchase call"


class _PaidJobsOnly:
    """A fake Databento account: buying or pricing fails the test."""

    def __init__(self, jobs: list[dict[str, object]], files: dict[str, list[RemoteFile]]) -> None:
        self.jobs, self.files, self.downloads = jobs, files, []

    def list_jobs(self, since, states):  # noqa: ANN001,ANN201
        assert set(states) <= {"done", "expired"}
        return self.jobs

    def list_files(self, job_id: str) -> list[RemoteFile]:
        return self.files[job_id]

    def download(self, remote: RemoteFile, destination: Path) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(remote.filename, encoding="utf-8")
        self.downloads.append(remote.filename)
        return destination

    def submit_job(self, *_: object) -> str:
        raise AssertionError("tried to buy data")

    def get_cost(self, *_: object) -> object:
        raise AssertionError("tried to price data")


def _remote(name: str) -> RemoteFile:
    return RemoteFile(filename=name, size=1, url=f"https://example.databento.com/{name}")


def test_only_files_of_paid_jobs_are_downloaded(tmp_path: Path) -> None:
    data = replace(CONFIG.data, cache_dir=tmp_path)
    jobs = [
        {"id": "J1", "state": "done", "dataset": "GLBX.MDP3", "schema": "mbp-10", "symbols": "MNQ.v.0"},
        {"id": "J2", "state": "expired", "dataset": "GLBX.MDP3", "schema": "mbp-10", "symbols": ["NQ.v.0"],
         "start": "2025-01-02", "end": "2025-02-01"},
        {"id": "J3", "state": "done", "dataset": "GLBX.MDP3", "schema": "mbp-10", "symbols": "ES.v.0"},
        {"id": "J4", "state": "done", "dataset": "GLBX.MDP3", "schema": "ohlcv-1m", "symbols": "MNQ.v.0"},
    ]
    files = {"J1": [_remote("glbx-mdp3-20260602.mbp-10.csv.zst"), _remote("glbx-mdp3-20260603.mbp-10.csv.zst"),
                    _remote("glbx-mdp3-20990101.mbp-10.csv.zst"), _remote("metadata.json")]}
    client = _PaidJobsOnly(jobs, files)
    report = fetch_owned(client, data, [DAY, date(2026, 6, 3)], log=lambda _: None)
    assert client.downloads == ["glbx-mdp3-20260602.mbp-10.csv.zst", "glbx-mdp3-20260603.mbp-10.csv.zst"]
    assert Need("MNQ.v.0", "mbp-10", DAY).path(tmp_path).is_file()
    assert len(report.expired) == 1 and "J2" in report.expired[0]
    assert report.other_jobs == 2
    again = fetch_owned(client, data, [DAY, date(2026, 6, 3)], log=lambda _: None)
    assert again.downloaded == [] and again.already_cached == 2  # a cached file is never fetched twice


# -- files and sessions already on disk --------------------------------------------------------


def test_csv_files_on_disk_are_linked_by_their_own_symbol(tmp_path: Path) -> None:
    data = replace(CONFIG.data, cache_dir=tmp_path / "cache")
    _mbp_csv(tmp_path / "downloads" / "job1" / "glbx-mdp3-20260602.mbp-10.csv", symbol="MNQM6")
    _mbp_csv(tmp_path / "downloads" / "job2" / "glbx-mdp3-20260603.mbp-10.csv", symbol="ESM6")
    linked = import_files(tmp_path / "downloads", data, log=lambda _: None)
    assert linked == [Need("MNQ.v.0", "mbp-10", DAY).path(data.cache_dir, ".csv")]
    assert import_files(tmp_path / "downloads", data, log=lambda _: None) == []


def test_root_of_symbols() -> None:
    assert [root_of(s) for s in ("MNQ.v.0", "MNQZ6", "NQH27", "NQ.v.0", "ES")] == ["MNQ", "MNQ", "NQ", "NQ", "ES"]


def test_mnq_mbp10_alone_serves_as_execution_and_order_flow(tmp_path: Path) -> None:
    """The app's usual purchase (MNQ mbp-10) is enough; NQ is preferred when it is owned."""
    data = replace(CONFIG.data, cache_dir=tmp_path)
    mnq = _mbp_csv(Need("MNQ.v.0", "mbp-10", DAY).path(tmp_path, ".csv"))
    [files] = cached_day_files(data, [DAY])
    assert files.execution_trades == mnq and files.signal_book == mnq and files.signal_symbol == "MNQ"
    assert cached_day_files(replace(data, signal_fallback=False), [DAY]) == []
    day = build_day(files, CONFIG.session, CONFIG.order_flow)
    assert day.signal_source == "MNQ" and day.has_book
    assert day.exe_close[3] == day.sig_close[3] == 84_002 + 1
    nq = _mbp_csv(Need("NQ.v.0", "mbp-10", DAY).path(tmp_path, ".csv"), symbol="NQM6")
    [files] = cached_day_files(data, [DAY])
    assert files.execution_trades == mnq and files.signal_book == nq and files.signal_symbol == "NQ"


def test_a_day_that_does_not_cover_the_session_is_left_out() -> None:
    ts = START + np.arange(0, 3_600, dtype=np.int64) * NS  # one hour of a 6.5-hour session
    with pytest.raises(IncompleteDay):
        check_coverage(DAY, ts, START, CONFIG.session.length_sec)
    check_coverage(DAY, START + np.array([10, 23_300], dtype=np.int64) * NS, START, CONFIG.session.length_sec)


def test_sessions_the_app_imported_are_read_back(tmp_path: Path) -> None:
    """A day bought and imported by the app (CSV deleted) is rebuilt from data/raw."""
    raw = tmp_path / "raw"
    csv = _mbp_csv(tmp_path / "glbx-mdp3-20260602.mbp-10.csv")
    results = import_mbp_file(csv, ImportOptions(out_root=raw))
    assert [result.status for result in results] == ["imported"], [result.message for result in results]
    data = replace(CONFIG.data, raw_sessions_dir=raw)
    sessions = raw_sessions.find_sessions(raw, data)
    assert [(s.day, s.root) for s in sessions] == [(DAY, "MNQ")]
    pairs = raw_sessions.pairs_by_day(sessions, data)
    execution, signal = pairs[DAY]
    assert execution == signal  # no NQ imported: MNQ supplies the order flow
    assert raw_sessions.pairs_by_day(sessions, replace(data, signal_fallback=False)) == {}
    day = raw_sessions.build_day(execution, signal, CONFIG.session, CONFIG.order_flow)
    from_csv = build_day(_files(csv), CONFIG.session, CONFIG.order_flow)
    assert day.signal_source == "MNQ" and day.has_book
    for name in ("exe_close", "sig_close", "buy_vol", "sell_vol", "bid_px", "ask_px", "bid_sz", "ask_sz"):
        np.testing.assert_array_equal(getattr(day, name), getattr(from_csv, name), err_msg=name)


def _files(csv: Path):  # noqa: ANN202
    from app.strategy.momentum_pullback.databento_files import DayFiles

    return DayFiles(DAY, csv, csv, signal_symbol="MNQ")


def test_signal_source_survives_the_cache(tmp_path: Path) -> None:
    day = build_day(_files(_mbp_csv(tmp_path / "f.csv")), CONFIG.session, CONFIG.order_flow)
    day.save(tmp_path / "d.npz")
    assert DayData.load(tmp_path / "d.npz").signal_source == "MNQ"


def test_the_real_client_only_lists_and_downloads(tmp_path: Path) -> None:
    """Through the real HTTP client: no pricing or purchase endpoint is ever called."""
    from app.importers.databento_api import HistoricalClient
    from tests.test_databento_download import KEY, FakeDatabento

    class PaidAccount(FakeDatabento):
        def as_listed(self, job_id: str) -> dict[str, object]:
            return {**super().as_listed(job_id), "state": "done"}

    fake = PaidAccount({"2026-06-02": b"paid day"})
    fake.jobs["GLBX-0001"] = {"form": {"dataset": "GLBX.MDP3", "schema": "mbp-10", "symbols": "MNQ.v.0",
                                       "start": "2026-06-02", "end": "2026-06-04"}, "polls": 0}
    data = replace(CONFIG.data, cache_dir=tmp_path)
    report = fetch_owned(HistoricalClient(KEY, opener=fake), data, [DAY], log=lambda _: None)
    assert [path.read_bytes() for path in report.downloaded] == [b"paid day"]
    assert set(fake.endpoints()) <= {"batch.list_jobs", "batch.list_files", "glbx-mdp3-20260602.mbp-10.csv.zst"}
    assert fake.bought() == [fake.jobs["GLBX-0001"]["form"]]  # only the job that was already there
