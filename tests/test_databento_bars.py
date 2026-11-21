"""Buying the NQ and ES one-minute bars, only through the import window, and storing them.

The client is a stand-in with Databento's calls; nothing leaves the machine. The pinned
behaviour: a price check buys nothing; a purchase never exceeds the confirmed price; a paid
job is downloaded later without paying again; a later purchase buys only the days since.
"""

from __future__ import annotations

import os
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal as D
from pathlib import Path
from zoneinfo import ZoneInfo

import pyarrow as pa
import pytest

import app.importers.databento_bars as bars_module
from app.importers.databento_api import DatabentoError, RemoteFile
from app.importers.databento_bars import (
    buy_bars,
    import_bar_files,
    plan_bars,
    read_bars_ledger,
    store_path,
)
from app.research.slow_rules.bars import read_store
from app.research.slow_rules.calendar import expected_minutes

LAST = date(2026, 11, 13)
PRICES = {"NQ.v.0": D("21.40"), "ES.v.0": D("19.10")}


def _csv(symbol: str, start: datetime, count: int, *, first_price: float = 20000.0) -> bytes:
    lines = ["ts_event,rtype,publisher_id,instrument_id,open,high,low,close,volume,symbol"]
    for minute in range(count):
        ts = int((start + timedelta(minutes=minute)).timestamp()) * 1_000_000_000
        price = int((first_price + minute) * 1e9)
        lines.append(f"{ts},33,1,4242,{price},{price + int(1e9)},{price - int(1e9)},{price},7,{symbol}")
    return ("\n".join(lines) + "\n").encode()


def _zst(path: Path, payload: bytes) -> bytes:
    with pa.output_stream(str(path), compression="zstd") as out:
        out.write(payload)
    data = path.read_bytes()
    path.unlink()
    return data


class FakeBars:
    """Databento's price, purchase, job and file calls for one-minute bars, in memory."""

    def __init__(self, scratch: Path) -> None:
        self.scratch = scratch
        self.submitted: list[object] = []
        self.priced: list[object] = []
        self.jobs: dict[str, object] = {}
        self.prices = dict(PRICES)
        self.omit_dates: set[date] = set()
        self.override_symbol: str | None = None

    def get_cost(self, request):  # noqa: ANN001, ANN201
        self.priced.append(request)
        return self.prices[request.symbol]

    def submit_job(self, request):  # noqa: ANN001, ANN201
        job = f"GLBX-{len(self.jobs) + 1:04d}"
        self.jobs[job] = request
        self.submitted.append(request)
        return job

    def job_state(self, job):  # noqa: ANN001, ANN201
        return "done"

    def find_job(self, request, since):  # noqa: ANN001, ANN201
        return None

    def list_files(self, job):  # noqa: ANN001, ANN201
        return [RemoteFile(f"glbx-mdp3-{job}.ohlcv-1m.csv.zst", 0, "https://hist.databento.com/download/x"),
                RemoteFile("metadata.json", 10, "https://hist.databento.com/download/m")]

    def download(self, remote, destination, *, progress=None, cancel=None):  # noqa: ANN001, ANN201
        job = destination.parent.name
        request = self.jobs[job]
        pieces: list[bytes] = []
        for i in range((request.end - request.start).days):
            day = request.start + timedelta(days=i)
            count = expected_minutes(day)
            if count and day not in self.omit_dates:
                start = datetime.combine(day, time(9, 30), ZoneInfo("America/New_York")).astimezone(UTC)
                piece = _csv(self.override_symbol or request.symbol, start, count)
                pieces.append(piece if not pieces else piece.split(b"\n", 1)[1])
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(_zst(self.scratch / f"{job}.tmp.zst", b"".join(pieces)))
        return destination


@pytest.fixture(autouse=True)
def _fixed_day(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bars_module, "latest_available_day", lambda now=None: LAST)
    monkeypatch.setattr(bars_module.prereg, "DATA_START", LAST - timedelta(days=2))


def test_a_price_check_prices_both_symbols_from_2010_and_buys_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bars_module.prereg, "DATA_START", date(2010, 6, 6))
    fake = FakeBars(tmp_path)
    plan = plan_bars(fake, tmp_path / "data" / "raw")
    assert [run.symbol for run in plan.runs] == ["NQ.v.0", "ES.v.0"]
    assert all(run.start == date(2010, 6, 6) and run.end == LAST + timedelta(days=1) for run in plan.runs)
    assert all(run.request.schema == "ohlcv-1m" and run.request.split_duration == "month" for run in plan.runs)
    assert plan.total_cost == D("40.50") and fake.submitted == []


def test_nothing_is_bought_above_the_confirmed_price(tmp_path: Path) -> None:
    fake = FakeBars(tmp_path)
    raw = tmp_path / "data" / "raw"
    plan = plan_bars(fake, raw)
    fake.prices["NQ.v.0"] = D("30.00")
    with pytest.raises(DatabentoError, match="price went up"):
        buy_bars(fake, plan, raw, confirmed_cost=plan.total_cost, sleep=lambda _s: None)
    assert fake.submitted == [] and read_bars_ledger(raw) == []


def test_a_purchase_stores_the_bars_and_the_next_one_buys_only_new_days(tmp_path: Path) -> None:
    fake = FakeBars(tmp_path)
    raw = tmp_path / "data" / "raw"
    plan = plan_bars(fake, raw)
    lines = buy_bars(fake, plan, raw, confirmed_cost=plan.total_cost, sleep=lambda _s: None)
    assert len(fake.submitted) == 2 and len(lines) == 2
    bar_root = raw.parent / "bars" / "ohlcv-1m"
    for symbol in ("NQ.v.0", "ES.v.0"):
        stored = read_store(store_path(bar_root, symbol))
        assert len(stored) == 3 * 390 and stored.close[0] == pytest.approx(20000.0)
        assert int(stored.instrument_id[0]) == 4242
    assert all(entry["imported"] and entry["coverage_days"] == 3 and len(entry["files"][0]["sha256"]) == 64
               for entry in read_bars_ledger(raw))
    from app.importers.databento_download import download_folder

    bars_folder = download_folder(raw) / "bars"
    assert bars_folder.is_dir() and not list(bars_folder.rglob("*.csv.zst"))      # deleted once stored
    again = plan_bars(fake, raw)
    assert again.nothing_to_do


def test_a_paid_job_is_downloaded_later_without_paying_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeBars(tmp_path)
    raw = tmp_path / "data" / "raw"
    plan = plan_bars(fake, raw)

    def stalled(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        return [], ["Databento is still preparing it."], []

    fetch = bars_module._fetch_as_ready
    monkeypatch.setattr(bars_module, "_fetch_as_ready", stalled)
    with pytest.raises(DatabentoError, match="without paying again"):
        buy_bars(fake, plan, raw, confirmed_cost=plan.total_cost, sleep=lambda _s: None)
    monkeypatch.setattr(bars_module, "_fetch_as_ready", fetch)
    later = plan_bars(fake, raw)
    assert later.total_cost == D("0") and all(run.job for run in later.runs)
    buy_bars(fake, later, raw, confirmed_cost=D("0"), sleep=lambda _s: None)
    assert len(fake.submitted) == 2                                         # bought once, not twice


def test_a_contract_symbol_in_the_file_finds_its_store(tmp_path: Path) -> None:
    path = tmp_path / "nq.csv"
    path.write_bytes(_csv("NQZ5", datetime(2025, 11, 3, 14, 30, tzinfo=UTC), 3))
    other = tmp_path / "mnq.csv"
    other.write_bytes(_csv("MNQZ5", datetime(2025, 11, 3, 14, 30, tzinfo=UTC), 3))
    lines = import_bar_files([path, other], tmp_path / "bars")
    assert any(line.startswith("NQ.v.0: 3 new bars") for line in lines)
    assert any("mnq.csv: not imported" in line for line in lines)


def test_interior_hole_keeps_staging_and_reuses_paid_jobs(tmp_path: Path) -> None:
    fake = FakeBars(tmp_path)
    raw = tmp_path / "data" / "raw"
    fake.omit_dates.add(LAST - timedelta(days=1))
    plan = plan_bars(fake, raw)
    with pytest.raises(DatabentoError, match="missing or incomplete scheduled sessions"):
        buy_bars(fake, plan, raw, confirmed_cost=plan.total_cost, sleep=lambda _: None)
    assert all(not entry["imported"] for entry in read_bars_ledger(raw))
    assert len(list((raw.parent / ".databento_downloads" / "bars").rglob("*.csv.zst"))) == 2
    assert not list((raw.parent / "bars" / "ohlcv-1m").glob("*.parquet"))
    fake.omit_dates.clear()
    resumed = plan_bars(fake, raw)
    assert resumed.total_cost == 0 and len(resumed.paid) == 2
    buy_bars(fake, resumed, raw, confirmed_cost=D("0"), sleep=lambda _: None)
    assert len(fake.submitted) == 2 and plan_bars(fake, raw).nothing_to_do


def test_manual_history_with_interior_hole_quotes_only_that_day(tmp_path: Path) -> None:
    fake = FakeBars(tmp_path)
    raw = tmp_path / "data" / "raw"
    for day in (LAST - timedelta(days=2), LAST):
        path = tmp_path / f"{day}.csv"
        start = datetime.combine(day, time(9, 30), ZoneInfo("America/New_York")).astimezone(UTC)
        path.write_bytes(_csv("NQZ6", start, expected_minutes(day)))
        import_bar_files([path], bars_module.bar_root_for(raw))
    plan = plan_bars(fake, raw)
    assert [(run.start, run.end) for run in plan.runs if run.symbol == "NQ.v.0"] == [(LAST - timedelta(days=1), LAST)]


def test_legacy_local_fragments_without_a_job_are_flagged_and_excluded_from_purchase(tmp_path: Path) -> None:
    from app.gui.databento_import_window import _bars_plan_text

    fake, raw = FakeBars(tmp_path), tmp_path / "data" / "raw"
    path = tmp_path / "fragment.csv"
    start = datetime.combine(LAST, time(9, 30), ZoneInfo("America/New_York")).astimezone(UTC)
    path.write_bytes(_csv("NQZ6", start, 2))
    import_bar_files([path], bars_module.bar_root_for(raw))
    plan = plan_bars(fake, raw)
    assert "partial local session" in _bars_plan_text(plan)
    assert all(not run.start <= LAST < run.end for run in plan.runs if run.symbol == "NQ.v.0")


def test_unexpected_paid_product_keeps_staging_and_leaves_nq_unpublished(tmp_path: Path) -> None:
    fake = FakeBars(tmp_path)
    fake.override_symbol = "ESZ6"
    raw = tmp_path / "data" / "raw"
    plan = plan_bars(fake, raw)
    with pytest.raises(DatabentoError, match="expected only NQ"):
        buy_bars(fake, plan, raw, confirmed_cost=plan.total_cost, sleep=lambda _: None)
    assert not store_path(bars_module.bar_root_for(raw), "NQ.v.0").exists()
    assert [entry["imported"] for entry in read_bars_ledger(raw)] == [False, True]


def test_mixed_product_manual_file_cannot_enter_a_store(tmp_path: Path) -> None:
    day = datetime(2025, 7, 21, 14, tzinfo=UTC)
    path = tmp_path / "mixed.csv"
    path.write_bytes(_csv("NQZ5", day, 1) + _csv("ESZ5", day + timedelta(minutes=1), 1).split(b"\n", 1)[1])
    assert "not imported" in import_bar_files([path], tmp_path / "bars", symbol="NQ.v.0")[0]
    assert not list((tmp_path / "bars").glob("*.parquet"))


def test_confirming_a_stale_bars_quote_cannot_submit_again(tmp_path: Path) -> None:
    fake = FakeBars(tmp_path)
    raw = tmp_path / "data" / "raw"
    first, second = plan_bars(fake, raw), plan_bars(fake, raw)
    buy_bars(fake, first, raw, confirmed_cost=first.total_cost, sleep=lambda _: None)
    with pytest.raises(DatabentoError, match="changed after the quote"):
        buy_bars(fake, second, raw, confirmed_cost=second.total_cost, sleep=lambda _: None)
    assert len(fake.submitted) == 2


# --- the window ------------------------------------------------------------------------------


def _window(qtbot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake: FakeBars):  # noqa: ANN001, ANN202
    import app.gui.databento_import_window as module
    from app.gui.databento_import_window import DatabentoImportWindow

    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.delenv("DATABENTO_API_KEY", raising=False)
    monkeypatch.setattr(module, "latest_available_day", lambda now=None: LAST)
    window = DatabentoImportWindow(out_root=tmp_path / "data" / "raw", auto_pipeline=False)
    qtbot.addWidget(window)
    window.page.client_factory = lambda key: fake
    assert window.page.set_api_key("db-" + "a" * 29)
    return window


def test_choosing_the_bars_prices_and_buys_them_through_the_same_card(qtbot, tmp_path: Path,  # noqa: ANN001
                                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeBars(tmp_path)
    window = _window(qtbot, tmp_path, monkeypatch, fake)
    page = window.page
    page.data_combo.setCurrentIndex(1)
    assert page.data_combo.objectName() == "import_data"
    assert not page.history_combo.isEnabled() and not page.hours_combo.isEnabled()
    page.check_price()
    qtbot.waitUntil(lambda: not page.running, timeout=30_000)
    assert "$40.50" in page.price_line.text() and fake.submitted == []
    assert page.buy_button.isEnabled() and page.buy_button.text() == "Buy and import ($40.50)"
    questions: list[str] = []
    page.confirm_purchase = lambda title, question: questions.append(question) or True
    page.buy()
    qtbot.waitUntil(lambda: not page.running, timeout=30_000)
    assert "$40.50" in questions[0] and len(fake.submitted) == 2
    assert page.state_badge.text() == "FINISHED" and "slow-rule test" in page.status_line.text()
    assert "NQ.v.0" in page.price_line.text() and "NQ.v.0" not in page.summary.text()


def test_declining_the_confirmation_buys_no_bars(qtbot, tmp_path: Path,  # noqa: ANN001
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeBars(tmp_path)
    window = _window(qtbot, tmp_path, monkeypatch, fake)
    page = window.page
    page.data_combo.setCurrentIndex(1)
    page.check_price()
    qtbot.waitUntil(lambda: not page.running, timeout=30_000)
    page.confirm_purchase = lambda title, question: False
    page.buy()
    assert fake.submitted == [] and page.status_line.text() == "Not bought."


def test_switching_back_to_the_order_book_restores_its_choices(qtbot, tmp_path: Path,  # noqa: ANN001
                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    window = _window(qtbot, tmp_path, monkeypatch, FakeBars(tmp_path))
    page = window.page
    page.data_combo.setCurrentIndex(1)
    page.data_combo.setCurrentIndex(0)
    assert page.history_combo.isEnabled() and page.hours_combo.isEnabled()


# --- the Paper page card -----------------------------------------------------------------------


def test_the_paper_page_shows_every_rule_with_its_verdict_and_forward_record(qtbot) -> None:  # noqa: ANN001
    from app.gui.screens import PaperTradingScreen
    from app.gui.slow_rules_view import build_slow_rules_view
    from app.gui.view_models import AppSnapshot

    view = build_slow_rules_view({
        "bars": {"NQ": False, "ES": False}, "official": None, "last_test": None,
        "forward": {"R1": {"days": 3, "traded": 2, "net_points": 4.2, "net_usd_per_mnq": 8.4, "approved": False}},
    })
    assert "waiting for the NQ and ES one-minute bars" in view.headline
    screen = PaperTradingScreen()
    qtbot.addWidget(screen)
    screen.render(AppSnapshot(slow_rules=view))
    table = screen.slow_rules_table
    assert table.rowCount() == 6 and table.item(0, 0).text() == "R1"
    assert table.item(0, 4).text() == "+$8.40" and table.item(0, 5).text() == "watch only"
    assert table.item(0, 1).text() == "NOT TESTED"
    assert table.item(1, 4).text() == "—"


def test_an_official_verdict_marks_only_the_passed_rules_approved() -> None:
    from app.gui.slow_rules_view import build_slow_rules_view

    view = build_slow_rules_view({
        "bars": {"NQ": True, "ES": True}, "last_test": None, "forward": {},
        "official": {"passed": ["R1b"], "generated_utc": "2026-11-20T10:00:00+00:00"},
    })
    assert "R1b passed" in view.headline
    approved = {row.rule: row.paper for row in view.rows}
    assert approved["R1b"] == "approved" and approved["R1"] == "watch only"
    assert {row.rule: row.verdict for row in view.rows}["R1"] == "NOT TESTED"  # legacy file lacks a per-rule result


def test_the_reader_rebuilds_only_when_a_file_changes(tmp_path: Path) -> None:
    from app.gui.slow_rules_view import SlowRulesReader

    reader = SlowRulesReader(tmp_path / "data" / "raw")
    first = reader()
    assert first is not None and reader() is first
    ledger = tmp_path / "data" / "paper" / "slow_rules" / "forward.jsonl"
    ledger.parent.mkdir(parents=True)
    ledger.write_text('{"day": "2026-11-17", "rule": "R1", "status": "traded", "net_points": 1.0, '
                      '"net_usd_per_mnq": 2.0}\n', encoding="utf-8")
    os.utime(ledger)
    second = reader()
    assert second is not first and {row.rule: row.forward_days for row in second.rows}["R1"] == 1


def test_a_key_change_drops_a_checked_bars_price(qtbot, tmp_path: Path,  # noqa: ANN001
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    window = _window(qtbot, tmp_path, monkeypatch, FakeBars(tmp_path))
    page = window.page
    page.data_combo.setCurrentIndex(1)
    page.check_price()
    qtbot.waitUntil(lambda: not page.running, timeout=30_000)
    assert page.buy_button.isEnabled()
    page.forget_key()
    assert not page.buy_button.isEnabled() and page.buy_button.text() == "Buy and import"
    assert page.price_line.text() == "Check the price to see what this would cost."


def test_an_empty_paid_bars_delivery_explains_the_failed_job(qtbot, tmp_path: Path,  # noqa: ANN001
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeBars(tmp_path)
    fake.list_files = lambda job: [RemoteFile("metadata.json", 10, "https://hist.databento.com/download/m")]
    window = _window(qtbot, tmp_path, monkeypatch, fake)
    page = window.page
    page.data_combo.setCurrentIndex(1)
    page.check_price()
    qtbot.waitUntil(lambda: not page.running, timeout=30_000)
    page.confirm_purchase = lambda title, question: True
    page.buy()
    qtbot.waitUntil(lambda: not page.running, timeout=30_000)
    assert page.state_badge.text() == "NOT DOWNLOADED" and "delivered no bar files" in page.status_line.text()
