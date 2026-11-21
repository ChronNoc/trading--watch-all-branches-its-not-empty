"""Standalone drop-in window for importing Databento files (offline, read-only on the source).

Drop Databento ``mbp-10`` CSV files (or folders, or a ``.zip`` of them) on the window: every
day inside them becomes a recorded session that the rest of the app can replay. The import
itself is ``app/importers/databento.py``; this module is only the page around it.

It can also BUY the data from Databento (the "Download from Databento" card): the user's own
API key, a price check first, a confirmation with the exact price, then the daily files are
downloaded and imported through the same path as a drop (``app/importers/databento_download.py``).

Like the Bidirectional Lab page, it is self-driven: worker threads do all the file and network
work and report through signals, so the Qt thread only formats immutable results. It holds no
backend snapshot, touches no runtime state, and imports no live-execution code. ``render`` is a
deliberate no-op.
"""

from __future__ import annotations

import os
import re
import threading
import json
from collections.abc import Callable, Sequence
from decimal import Decimal
from pathlib import Path

from PySide6.QtCore import QStandardPaths, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QCloseEvent, QDragEnterEvent, QDragLeaveEvent, QDropEvent, QShowEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.gui import design_tokens as dt
from app.gui.screens import DashboardScreen, _value
from app.gui.theme import DASHBOARD_THEMES
from app.gui.view_models import AppSnapshot
from app.gui.widgets import (
    CapabilityEmptyState,
    Card,
    EvidenceTable,
    MetricMeter,
    StatTile,
    StatusBadge,
    stat_grid,
)
from app.importers.databento import ImportOptions, ImportResult, ProgressEvent, import_many
from app.importers.databento_api import DatabentoError, HistoricalClient
from app.importers.databento_bars import BarsPlan, buy_bars, plan_bars
from app.importers.databento_download import (
    DownloadEvent,
    DownloadPlan,
    download_folder,
    download_plan,
    latest_available_day,
    plan_download,
    recent_trading_days,
    remove_downloads,
)
from app.importers.databento_key import (
    ENV_VAR,
    describe_api_key,
    forget_api_key,
    load_api_key,
    save_api_key,
)
from app.machine_learning.training_progress import read_training_progress
from app.research.import_pipeline import (
    enqueue_import_pipeline,
    ensure_import_pipeline,
    progress_path_for,
)

DEFAULT_OUT_ROOT = Path("data/raw")
HISTORY_CHOICES = (("Last trading day", 1), ("Last 5 trading days (a week)", 5),
                   ("Last 20 trading days (a month)", 20), ("Last 60 trading days (3 months)", 60),
                   ("Last 120 trading days (6 months)", 120), ("Last 250 trading days (a year)", 250))
DEFAULT_HISTORY_DAYS = 5
HOURS_CHOICES = (("Trading hours only, 09:30–16:50 New York (cheaper)", True),
                 ("Whole day, 24 hours (costs much more)", False))
DATA_CHOICES = (("MNQ order book: 10 levels and every trade", "book"),
                ("One-minute bars: NQ and ES since 2010 (for the slow-rule test)", "bars"))
ClientFactory = Callable[[str], HistoricalClient]
ConfirmPurchase = Callable[[str, str], bool]

_RESULT_TEXT = {
    "imported": "IMPORTED", "duplicate": "ALREADY IMPORTED", "skipped": "SKIPPED",
    "refused": "NOT IMPORTED", "failed": "FAILED", "cancelled": "STOPPED",
}
_EMPTY_ROW = ("—", "no files imported yet", "—", "—")
_FILE_FILTER = "Databento files (*.csv *.csv.zst *.csv.gz *.zip);;All files (*)"


def _existing_databento_results(raw_root: Path) -> list[ImportResult]:
    """Load imported Databento sessions so Results survives window restarts."""
    results: list[ImportResult] = []
    if not raw_root.is_dir():
        return results
    for manifest_path in sorted(raw_root.glob("*/session_*__databento/session_manifest.json")):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        session_dir = manifest_path.parent
        counts = manifest.get("event_counts") if isinstance(manifest, dict) else {}
        counts = counts if isinstance(counts, dict) else {}
        training_ok = bool(manifest.get("valid_for_real_training", False))
        replay_ok = bool(manifest.get("valid_for_order_flow_replay", False))
        results.append(ImportResult(
            "duplicate",
            session_dir,
            "Already imported and available to the automatic pipeline.",
            day=manifest_path.parent.parent.name,
            session_id=str(manifest.get("session_id") or session_dir.name),
            session_dir=session_dir,
            stats={"trades": int(counts.get("trades", 0) or 0)},
            replay_ok=replay_ok,
            training_ok=training_ok,
        ))
    return results


class _ImportWorker(QThread):
    """Runs the import off the GUI thread; reports through signals and never raises."""

    progress = Signal(object)  # ProgressEvent
    result = Signal(object)    # ImportResult, as soon as each exists
    done = Signal(object, str)  # every ImportResult, and a closing note

    def __init__(self, paths: Sequence[Path], options: ImportOptions) -> None:
        super().__init__()
        self._paths = tuple(paths)
        self._options = options
        self._stop = threading.Event()

    def stop(self) -> None:
        """Ask the import to stop at its next safe point (finished days are kept)."""
        self._stop.set()

    def run(self) -> None:  # noqa: D401 - QThread entry point
        results: list[ImportResult] = []
        note = ""
        try:
            results = import_many(
                self._paths, self._options,
                progress=self.progress.emit, cancel=self._stop.is_set, on_result=self.result.emit,
            )
            if any(item.status == "imported" for item in results) and not self._stop.is_set():
                self.progress.emit(ProgressEvent("finishing", message="Updating the volatility history"))
                note = _refresh_volatility(self._options.out_root)
        except Exception as error:  # noqa: BLE001 - report, never crash the GUI
            failed = ImportResult(
                "failed", Path("."), f"The import stopped unexpectedly: {type(error).__name__}: {error}",
            )
            self.result.emit(failed)
            results.append(failed)
        self.done.emit(results, note)


class _PriceWorker(QThread):
    """Asks Databento for the price of the missing days, off the GUI thread. Buys nothing."""

    progress = Signal(object)    # DownloadEvent
    done = Signal(object, str)   # DownloadPlan or None, and an error message

    def __init__(
        self, client_factory: ClientFactory, key: str, out_root: Path, days: int, rth_only: bool,
    ) -> None:
        super().__init__()
        self._client_factory, self._key, self._out_root, self._days = client_factory, key, out_root, days
        self._rth_only = rth_only
        self._stop = threading.Event()

    def stop(self) -> None:
        """Stop before the next call to Databento (nothing is ever bought here)."""
        self._stop.set()

    def run(self) -> None:  # noqa: D401 - QThread entry point
        try:
            last = latest_available_day()
            first = recent_trading_days(last, self._days)[0]
            plan = plan_download(self._client_factory(self._key), self._out_root, first, last,
                                 progress=self.progress.emit, cancel=self._stop.is_set, rth_only=self._rth_only)
        except (DatabentoError, ValueError) as error:
            self.done.emit(None, str(error))
            return
        except Exception as error:  # noqa: BLE001 - report, never crash the GUI
            self.done.emit(None, f"The price check failed: {type(error).__name__}: {error}")
            return
        self.done.emit(plan, "")


class _DownloadWorker(QThread):
    """Buys every day at once (within the confirmed price), then downloads and imports each in turn; never raises.

    Each day is imported as soon as its file is downloaded, and the file is deleted once the day is
    in, BEFORE the next one is fetched: a long range needs the disk space of one day (1.5-2.7 GB)
    instead of all of them, and a run that stops part-way has already imported what it downloaded.
    """

    progress = Signal(object)          # DownloadEvent (buying, preparing, downloading)
    import_progress = Signal(object)   # ProgressEvent (importing the day just downloaded)
    result = Signal(object)            # ImportResult, as soon as each exists
    done = Signal(object, str)         # the downloaded files, and an error message

    def __init__(
        self, client_factory: ClientFactory, key: str, plan: DownloadPlan, out_root: Path, confirmed: Decimal,
        options: ImportOptions | None = None,
    ) -> None:
        super().__init__()
        self._client_factory, self._key, self._plan = client_factory, key, plan
        self._out_root, self._confirmed = out_root, confirmed
        self._options = options
        self._stop = threading.Event()
        self.imported: list[ImportResult] = []   # read by the window once done (thread has ended)
        self.note = ""

    def stop(self) -> None:
        """Stop at the next safe point (before buying more, between file chunks, or between days)."""
        self._stop.set()

    def _import_day(self, path: Path) -> None:
        if self._options is None:
            return
        day_results = import_many([path], self._options, progress=self.import_progress.emit,
                                  cancel=self._stop.is_set, on_result=self._record)
        if day_results and all(item.status in ("imported", "duplicate") for item in day_results):
            remove_downloads([path])

    def _record(self, result: ImportResult) -> None:
        self.imported.append(result)
        self.result.emit(result)

    def run(self) -> None:  # noqa: D401 - QThread entry point
        error = ""
        files: list[Path] = []
        try:
            files = download_plan(self._client_factory(self._key), self._plan, self._out_root,
                                  confirmed_cost=self._confirmed, progress=self.progress.emit,
                                  cancel=self._stop.is_set,
                                  on_file=self._import_day if self._options is not None else None)
        except DatabentoError as failure:
            error = str(failure)
        except Exception as failure:  # noqa: BLE001 - report, never crash the GUI
            error = f"The download stopped unexpectedly: {type(failure).__name__}: {failure}"
        if any(item.status == "imported" for item in self.imported) and not self._stop.is_set():
            self.import_progress.emit(ProgressEvent("finishing", message="Updating the volatility history"))
            self.note = _refresh_volatility(self._out_root)
        self.done.emit([] if error else files, error)


class _BarsPriceWorker(QThread):
    """Asks Databento for the price of the missing NQ and ES one-minute bars. Buys nothing."""

    progress = Signal(object)    # DownloadEvent
    done = Signal(object, str)   # BarsPlan or None, and an error message

    def __init__(self, client_factory: ClientFactory, key: str, out_root: Path) -> None:
        super().__init__()
        self._client_factory, self._key, self._out_root = client_factory, key, out_root
        self._stop = threading.Event()

    def stop(self) -> None:
        """Stop before the next call to Databento (nothing is ever bought here)."""
        self._stop.set()

    def run(self) -> None:  # noqa: D401 - QThread entry point
        try:
            plan = plan_bars(self._client_factory(self._key), self._out_root,
                             progress=self.progress.emit, cancel=self._stop.is_set)
        except (DatabentoError, ValueError) as error:
            self.done.emit(None, str(error))
            return
        except Exception as error:  # noqa: BLE001 - report, never crash the GUI
            self.done.emit(None, f"The price check failed: {type(error).__name__}: {error}")
            return
        self.done.emit(plan, "")


class _BarsDownloadWorker(QThread):
    """Buys the planned bars (within the confirmed price), downloads and stores them; never raises."""

    progress = Signal(object)    # DownloadEvent
    done = Signal(object, str)   # one plain line per symbol stored, and an error message

    def __init__(self, client_factory: ClientFactory, key: str, plan: BarsPlan, out_root: Path,
                 confirmed: Decimal) -> None:
        super().__init__()
        self._client_factory, self._key, self._plan = client_factory, key, plan
        self._out_root, self._confirmed = out_root, confirmed
        self._stop = threading.Event()

    def stop(self) -> None:
        """Stop at the next safe point (before buying more, or between file chunks)."""
        self._stop.set()

    def run(self) -> None:  # noqa: D401 - QThread entry point
        try:
            lines = buy_bars(self._client_factory(self._key), self._plan, self._out_root,
                             confirmed_cost=self._confirmed, progress=self.progress.emit, cancel=self._stop.is_set)
        except DatabentoError as failure:
            self.done.emit([], str(failure))
            return
        except Exception as failure:  # noqa: BLE001 - report, never crash the GUI
            self.done.emit([], f"The download stopped unexpectedly: {type(failure).__name__}: {failure}")
            return
        self.done.emit(lines, "")


def _refresh_volatility(raw_root: Path) -> str:
    """Bring the volatility-regime history up to date so the new days can be labelled.

    Offline and read-only on the recordings; a failure here never fails the import.
    """
    try:
        from app.research.session_volatility import default_cache_path, update_cache

        summary = update_cache(raw_root, default_cache_path(raw_root))
    except Exception as error:  # noqa: BLE001 - optional step
        return (
            f"The volatility history was not updated ({type(error).__name__}). "
            "Run py -m tools.session_volatility later."
        )
    unreadable = f" {len(summary.errors)} could not be read." if summary.errors else ""
    return f"Volatility history updated: {summary.analysed} session(s) analysed.{unreadable}"


def _detail(result: ImportResult) -> str:
    """What happened to one session or file, in plain words."""
    if result.status == "imported":
        stats = result.stats
        parts = [f"{stats.get('symbol', '')}: {int(stats.get('depth_changes', 0)):,} book changes, "
                 f"{int(stats.get('trades', 0)):,} trades."]
        if result.replay_ok:
            parts.append("Usable for replay." + (" Model training allowed." if result.training_ok else ""))
            if result.problems:
                parts.append("Problems: " + " ".join(result.problems))
        else:
            parts.append("Not usable for replay: " + "; ".join(result.replay_reasons or result.problems) + ".")
        return " ".join(parts)
    prefix = f"{result.day}: "
    text = result.headline[len(prefix):] if result.day and result.headline.startswith(prefix) else result.headline
    # The File column already names the file, so the sentence need not start with it again.
    return re.sub(r"^.{1,200}? was not imported\. ", "", text)


def _plan_text(plan: DownloadPlan) -> str:
    """One line: what would be bought, for how much, and what is left out."""
    if plan.nothing_to_do:
        return f"Every day from {plan.first_day} to {plan.last_day} is already imported. Nothing to buy."
    parts = []
    if plan.days_to_buy:
        parts.append(f"{plan.days_to_buy} day(s) to buy for ${plan.total_cost:.2f}")
    if plan.paid_days:
        parts.append(f"{len(plan.paid_days)} day(s) already paid for (download only)")
    if plan.already_imported:
        parts.append(f"{len(plan.already_imported)} day(s) already imported")
    hours = "trading hours only" if plan.rth_only else "whole days"
    return f"{plan.first_day} to {plan.last_day}, {hours}: " + "; ".join(parts) + "."


def _bars_plan_text(plan: BarsPlan) -> str:
    """One line: which one-minute bars would be bought, for how much, and what is already there."""
    if plan.nothing_to_do and not plan.partial:
        return f"The NQ and ES one-minute bars already reach {plan.last_day}. Nothing to buy."
    parts = [f"{run.label}: ${run.cost:.2f}" if run.job is None else f"{run.label}: already paid (download only)"
             for run in plan.runs]
    if plan.up_to_date:
        parts.append(f"{', '.join(plan.up_to_date)} already up to date")
    parts.extend(plan.partial)
    return "; ".join(parts) + f". Total ${plan.total_cost:.2f}."


def _result_text(result: ImportResult) -> str:
    text = _RESULT_TEXT.get(result.status, result.status.upper())
    if result.status == "imported" and (result.problems or not result.replay_ok):
        return "IMPORTED WITH PROBLEMS"
    return text


class DatabentoImportScreen(DashboardScreen):
    """Drop Databento files here; every day in them becomes a replayable session."""

    def __init__(self, out_root: Path = DEFAULT_OUT_ROOT, *, auto_pipeline: bool = True) -> None:
        super().__init__(
            "screen_databento_import", "Import Databento data",
            "Drop your Databento files here, or buy and download them below. Every day in them becomes a "
            "recorded session you can replay. Your original files are only read, never changed.",
        )
        self._out_root = Path(out_root)
        self._auto_pipeline = bool(auto_pipeline)
        self._worker: _ImportWorker | None = None
        self._results: list[ImportResult] = _existing_databento_results(self._out_root)
        self._note = ""
        # Download from Databento: the key is the user's own, typed by them; tests swap the factory.
        self.client_factory: ClientFactory = HistoricalClient
        self.confirm_purchase: ConfirmPurchase | None = None
        self._api_key = load_api_key()
        self._price_worker: _PriceWorker | None = None
        self._download_worker: _DownloadWorker | None = None
        self._plan: DownloadPlan | None = None
        self._bars_plan: BarsPlan | None = None
        self._bars_price_worker: _BarsPriceWorker | None = None
        self._bars_download_worker: _BarsDownloadWorker | None = None
        self._downloaded: list[Path] = []
        self._stopped_by_user = False

        add = Card("Add files", "import_drop_card")
        self.drop_area = CapabilityEmptyState("import_drop_area")
        add.body.addWidget(self.drop_area)
        buttons = QHBoxLayout()
        self.files_button = QPushButton("Choose files…")
        self.files_button.setObjectName("import_choose_files")
        self.files_button.setProperty("variant", "primary")
        self.files_button.clicked.connect(self._choose_files)
        self.folder_button = QPushButton("Choose folder…")
        self.folder_button.setObjectName("import_choose_folder")
        self.folder_button.setProperty("variant", "secondary")
        self.folder_button.clicked.connect(self._choose_folder)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setObjectName("import_stop")
        self.stop_button.setProperty("variant", "secondary")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self._stop_clicked)
        for button in (self.files_button, self.folder_button, self.stop_button):
            buttons.addWidget(button)
        buttons.addStretch(1)
        add.body.addLayout(buttons)
        self.training_option = QCheckBox("Let machine learning train on this data")
        self.training_option.setObjectName("import_allow_training")
        self.training_option.setChecked(True)
        add.body.addWidget(self.training_option)
        training_note = QLabel(
            "On by default for the automatic OFFLINE pipeline. Imported data can always be replayed and analysed; "
            "untick this to skip model training. No model is promoted to PAPER, DEMO, or LIVE automatically. "
            "Imported order books show 10 price levels, live recordings up to 20."
        )
        training_note.setObjectName("import_training_note")
        training_note.setWordWrap(True)
        training_note.setProperty("role", "muted")
        add.body.addWidget(training_note)
        self.content_layout.addWidget(add)

        download = Card("Download from Databento", "import_download_card")
        download_note = QLabel(
            "Buys MNQ order-book history (10 levels and every trade) with your own Databento account, then "
            "imports it like a drop. You always see the price first and confirm it; days you already have are "
            "never bought again. History runs up to yesterday. Trading hours only is much cheaper and covers "
            "everything the paper account trades; the overnight high and low are then unknown. The one-minute "
            "bars are for the pre-registered slow-rule test: NQ and ES from 2010, bought once; a later purchase "
            "only buys the days since, and the test then runs by itself."
        )
        download_note.setObjectName("import_download_note")
        download_note.setWordWrap(True)
        download_note.setProperty("role", "muted")
        download.body.addWidget(download_note)
        self.key_status = _value("import_key_status", "")
        self.key_status.setWordWrap(True)
        download.body.addWidget(self.key_status)
        key_buttons = QHBoxLayout()
        self.set_key_button = QPushButton("Set key…")
        self.set_key_button.setObjectName("import_set_key")
        self.set_key_button.setProperty("variant", "secondary")
        self.set_key_button.clicked.connect(self._set_key_clicked)
        self.forget_key_button = QPushButton("Forget key")
        self.forget_key_button.setObjectName("import_forget_key")
        self.forget_key_button.setProperty("variant", "secondary")
        self.forget_key_button.clicked.connect(self._forget_key_clicked)
        for button in (self.set_key_button, self.forget_key_button):
            key_buttons.addWidget(button)
        key_buttons.addStretch(1)
        download.body.addLayout(key_buttons)
        form = QFormLayout()
        self.data_combo = QComboBox()
        self.data_combo.setObjectName("import_data")
        for label, kind in DATA_CHOICES:
            self.data_combo.addItem(label, kind)
        self.data_combo.currentIndexChanged.connect(self._history_changed)
        form.addRow("Data", self.data_combo)
        self.history_combo = QComboBox()
        self.history_combo.setObjectName("import_history")
        for label, days in HISTORY_CHOICES:
            self.history_combo.addItem(label, days)
        self.history_combo.setCurrentIndex([days for _, days in HISTORY_CHOICES].index(DEFAULT_HISTORY_DAYS))
        self.history_combo.currentIndexChanged.connect(self._history_changed)
        form.addRow("History", self.history_combo)
        self.hours_combo = QComboBox()
        self.hours_combo.setObjectName("import_hours")
        for label, rth_only in HOURS_CHOICES:
            self.hours_combo.addItem(label, rth_only)
        self.hours_combo.currentIndexChanged.connect(self._history_changed)
        form.addRow("Hours", self.hours_combo)
        download.body.addLayout(form)
        self.price_line = _value("import_price", "Check the price to see what this would cost.")
        self.price_line.setWordWrap(True)
        download.body.addWidget(self.price_line)
        buy_buttons = QHBoxLayout()
        self.price_button = QPushButton("Check price")
        self.price_button.setObjectName("import_check_price")
        self.price_button.setProperty("variant", "secondary")
        self.price_button.clicked.connect(self._check_price_clicked)
        self.buy_button = QPushButton("Buy and import")
        self.buy_button.setObjectName("import_buy")
        self.buy_button.setProperty("variant", "primary")
        self.buy_button.clicked.connect(self._buy_clicked)
        for button in (self.price_button, self.buy_button):
            buy_buttons.addWidget(button)
        buy_buttons.addStretch(1)
        download.body.addLayout(buy_buttons)
        self.content_layout.addWidget(download)

        progress = Card("Progress", "import_progress_card")
        state_row = QHBoxLayout()
        self.state_badge = StatusBadge("READY", "import_state", "neutral")
        self.status_line = _value("import_status", "Waiting for files.")
        self.status_line.setWordWrap(True)
        state_row.addWidget(self.state_badge, 0, Qt.AlignmentFlag.AlignVCenter)  # keep the pill its own height
        state_row.addWidget(self.status_line, 1)
        progress.body.addLayout(state_row)
        self.rows_meter = MetricMeter("Rows / automatic pipeline", "import_rows_meter")
        progress.body.addWidget(self.rows_meter)
        self.content_layout.addWidget(progress)

        results = Card("Results", "import_results_card")
        self.imported_tile = StatTile("Sessions imported", "import_imported")
        self.already_tile = StatTile("Already imported", "import_already")
        self.refused_tile = StatTile("Not imported", "import_refused")
        self.trades_tile = StatTile("Trades imported", "import_trades")
        results.body.addLayout(stat_grid(
            (self.imported_tile, self.already_tile, self.refused_tile, self.trades_tile), 4))
        self.summary = _value("import_summary", "Nothing imported yet.")
        self.summary.setWordWrap(True)
        results.body.addWidget(self.summary)
        self.results_table = EvidenceTable(("Day", "File", "Result", "What happened"), "import_results_table")
        self.results_table.setMinimumHeight(dt.SPACE_HUGE * 5)  # a month of days must not be squeezed to a few rows
        results.body.addWidget(self.results_table)
        self.content_layout.addWidget(results)

        info = Card("Where it goes", "import_info_card")
        info_text = QLabel(
            f"Sessions are saved under {self._out_root}, one folder per day, and show up on the Sessions and "
            "Replay page of the main app within about half a minute. Importing the same data twice is skipped, "
            f"so it is safe to drop a file again. Downloads wait in {download_folder(self._out_root)} and are "
            "deleted once imported. Your Databento key is kept in your Windows profile, outside the project folder."
        )
        info_text.setObjectName("import_info_text")
        info_text.setWordWrap(True)
        info.body.addWidget(info_text)
        self.content_layout.addWidget(info)
        self.content_layout.addStretch(1)  # short cards keep their own height instead of filling the window

        self._show_key()
        self._set_idle()
        if self._results:
            self.summary.setText(
                f"{len(self._results)} existing Databento session(s) found. "
                "They remain available after this window closes."
            )
            self._update_tiles()
        self._pipeline_timer = QTimer(self)
        self._pipeline_timer.setInterval(1000)
        self._pipeline_timer.timeout.connect(self._refresh_pipeline_progress)
        self._pipeline_timer.start()
        if self._auto_pipeline:
            ensure_import_pipeline(self._out_root)
        QTimer.singleShot(0, self._refresh_pipeline_progress)

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        # The table measured its columns before the theme's header padding existed.
        self.results_table.set_rows(self._table_rows())

    # -- the window feeds this page, not the backend snapshot ------------------------------

    def render(self, snapshot: AppSnapshot) -> None:
        """Self-driven: the import worker feeds this page; nothing is rendered per frame."""
        return None

    @property
    def running(self) -> bool:
        """True while an import, a price check or a download is in progress."""
        return any(worker is not None and worker.isRunning() for worker in self._workers())

    def _workers(self) -> tuple[QThread | None, ...]:
        return (self._worker, self._price_worker, self._download_worker,
                self._bars_price_worker, self._bars_download_worker)

    def _wants_bars(self) -> bool:
        return self.data_combo.currentData() == "bars"

    def show_drag(self, active: bool) -> None:
        """Tell the user the files will be taken if they let go (text only; no extra styling)."""
        if self.running:
            return
        if active:
            self.drop_area.set_reason("Release to import", "The files will be read and imported straight away.")
        else:
            self._set_idle()

    def start_import(self, paths: Sequence[Path]) -> None:
        """Begin importing what was dropped or chosen. A second request while busy is declined."""
        if not paths:
            return
        if self.running:
            self.status_line.setText("An import is already running. Drop the files again when it has finished.")
            return
        options = ImportOptions(out_root=self._out_root, allow_model_training=self.training_option.isChecked())
        self._results = []
        self._note = ""
        self.results_table.set_rows(self._table_rows())
        self._update_tiles()
        self._set_busy()
        self.state_badge.set_status("READING", "neutral")
        self.status_line.setText("Looking at your files…")
        self.rows_meter.set_fraction(0.0, "—")
        worker = _ImportWorker(paths, options)
        worker.progress.connect(self.apply_progress)
        worker.result.connect(self.apply_result)
        worker.done.connect(self.apply_done)
        self._worker = worker
        worker.start()

    def stop_import(self) -> None:
        """Stop at the next safe point; days already imported stay, the day in progress is dropped.

        A download stops too: nothing more is bought, and what was bought is kept for the next run.
        """
        for downloading in (self._download_worker, self._bars_download_worker):
            if downloading is not None and downloading.isRunning():
                downloading.stop()
                self.stop_button.setEnabled(False)
                self.state_badge.set_status("STOPPING", "warn")
                self.status_line.setText("Stopping the download… nothing more will be bought.")
                return
        if self._bars_price_worker is not None and self._bars_price_worker.isRunning():
            self._stopped_by_user = True
            self._bars_price_worker.stop()
            self.stop_button.setEnabled(False)
            self.state_badge.set_status("STOPPING", "warn")
            self.status_line.setText("Stopping the price check…")
            return
        if self._price_worker is not None and self._price_worker.isRunning():
            self._stopped_by_user = True
            self._price_worker.stop()
            self.stop_button.setEnabled(False)
            self.state_badge.set_status("STOPPING", "warn")
            self.status_line.setText("Stopping the price check…")
            return
        if self._worker is not None and self._worker.isRunning():
            self._worker.stop()
            self.stop_button.setEnabled(False)
            self.state_badge.set_status("STOPPING", "warn")
            self.status_line.setText("Stopping… the day in progress will not be saved.")

    def wait_until_stopped(self, timeout_ms: int = 20_000) -> bool:
        """Block (used when the window closes) until every worker has ended; False on timeout."""
        return all(worker is None or worker.wait(timeout_ms) for worker in self._workers())

    # -- download from Databento ------------------------------------------------------------------

    def check_price(self) -> None:
        """Ask Databento what the chosen history would cost (buys nothing)."""
        if self.running or not self._api_key:
            return
        self._plan = None
        self._bars_plan = None
        self._stopped_by_user = False
        if self._wants_bars():
            self._set_busy("Checking the price with Databento…")
            self.state_badge.set_status("PRICING", "neutral")
            self.status_line.setText("Asking Databento for the price…")
            bars_worker = _BarsPriceWorker(self.client_factory, self._api_key, self._out_root)
            bars_worker.progress.connect(self.apply_download_progress)
            bars_worker.done.connect(self.apply_bars_price)
            self._bars_price_worker = bars_worker
            bars_worker.start()
            return
        self._set_busy("Checking the price with Databento…")
        self.state_badge.set_status("PRICING", "neutral")
        self.status_line.setText("Asking Databento for the price…")
        worker = _PriceWorker(self.client_factory, self._api_key, self._out_root,
                              int(self.history_combo.currentData()), bool(self.hours_combo.currentData()))
        worker.progress.connect(self.apply_download_progress)
        worker.done.connect(self.apply_price)
        self._price_worker = worker
        worker.start()

    def apply_price(self, plan: DownloadPlan | None, error: str) -> None:
        """Show what the history would cost, and what the buy button would buy."""
        self._finish_worker("_price_worker")
        self._plan = plan
        self._set_idle()
        if plan is None:
            if self._stopped_by_user:
                self.state_badge.set_status("STOPPED", "warn")
                self.status_line.setText("Price check stopped. Nothing was bought.")
                self.price_line.setText("Check the price to see what this would cost.")
            else:
                self.state_badge.set_status("NO PRICE", "fail")
                self.status_line.setText("The price check did not finish.")
                self.price_line.setText(f"No price: {error}")
            return
        self.state_badge.set_status("READY", "neutral")
        self.status_line.setText("Price checked. Nothing has been bought.")
        self.price_line.setText(_plan_text(plan))

    def apply_bars_price(self, plan: BarsPlan | None, error: str) -> None:
        """Show what the one-minute bars would cost, and what the buy button would buy."""
        self._finish_worker("_bars_price_worker")
        self._bars_plan = plan
        self._set_idle()
        if plan is None:
            if self._stopped_by_user:
                self.state_badge.set_status("STOPPED", "warn")
                self.status_line.setText("Price check stopped. Nothing was bought.")
                self.price_line.setText("Check the price to see what this would cost.")
            else:
                self.state_badge.set_status("NO PRICE", "fail")
                self.status_line.setText("The price check did not finish.")
                self.price_line.setText(f"No price: {error}")
            return
        self.state_badge.set_status("READY", "neutral")
        self.status_line.setText("Price checked. Nothing has been bought.")
        self.price_line.setText(_bars_plan_text(plan))

    def buy_bars(self) -> None:
        """Confirm the exact price with the user, then buy, download and store the bars."""
        plan = self._bars_plan
        if self.running or plan is None or plan.nothing_to_do or not self._api_key:
            return
        if plan.total_cost > 0:
            question = (
                f"Buy NQ and ES one-minute bars from Databento for ${plan.total_cost:.2f}?\n\n"
                + "\n".join(f"  {run.label}" for run in plan.to_buy)
                + ("\n\n" + "\n".join(plan.partial) if plan.partial else "")
                + "\n\nIt is charged to your Databento account (any free credit is used first). Bars you already "
                "have are not bought again."
            )
        else:
            question = "Download the bars you already paid for? Nothing new is bought."
        if not self._confirm("Buy Databento bars", question):
            self.status_line.setText("Not bought.")
            return
        self._set_busy("Buying and downloading from Databento…")
        self.state_badge.set_status("BUYING", "neutral")
        self.status_line.setText("Starting…")
        self.rows_meter.set_fraction(0.0, "—")
        worker = _BarsDownloadWorker(self.client_factory, self._api_key, plan, self._out_root, plan.total_cost)
        worker.progress.connect(self.apply_download_progress)
        worker.done.connect(self.apply_bars_done)
        self._bars_download_worker = worker
        worker.start()

    def apply_bars_done(self, lines: list[str], error: str) -> None:
        """Say what was stored, and start the slow-rule test in the background."""
        self._finish_worker("_bars_download_worker")
        self._bars_plan = None
        self._set_idle()
        if error:
            self.state_badge.set_status("NOT DOWNLOADED", "fail")
            self.status_line.setText(error)
            self.price_line.setText("Check the price again before buying.")
            self._sync_summary()
            return
        if not lines:
            self.state_badge.set_status("NO DATA", "warn")
            self.status_line.setText("Databento delivered no new bars for this range.")
            self.price_line.setText("Check the price to see what this would cost.")
            self._sync_summary()
            return
        self.state_badge.set_status("FINISHED", "ok")
        self.rows_meter.set_fraction(1.0, "done")
        self.status_line.setText("Bars stored. The pre-registered slow-rule test runs by itself in the background.")
        self.price_line.setText(" ".join(lines))
        self._note = " ".join(lines)          # the page's text summary keeps what was stored
        self._sync_summary()
        if self._auto_pipeline:
            from app.research.slow_rules.service import ensure as ensure_slow_rules

            ensure_slow_rules(self._out_root)

    def buy(self) -> None:
        """Confirm the exact price with the user, then buy, download and import."""
        if self._wants_bars():
            self.buy_bars()
            return
        plan = self._plan
        if self.running or plan is None or plan.nothing_to_do or not self._api_key:
            return
        title = "Buy Databento data"
        if plan.total_cost > 0:
            hours = "trading hours (09:30–16:50 New York)" if plan.rth_only else "whole days (24 hours)"
            question = (
                f"Buy {plan.days_to_buy} day(s) of MNQ order-book data, {hours}, from Databento for "
                f"${plan.total_cost:.2f}?\n\nIt is charged to your Databento account (any free credit is used "
                "first). Days you already have are not bought again."
            )
        else:
            question = "Download the days you already paid for, and import them? Nothing new is bought."
        if not self._confirm(title, question):
            self.status_line.setText("Not bought.")
            return
        self._downloaded = []
        self._results = []
        self._note = ""
        self.results_table.set_rows(self._table_rows())
        self._update_tiles()
        self._set_busy("Buying and downloading from Databento…")
        self.state_badge.set_status("BUYING", "neutral")
        self.status_line.setText("Starting…")
        self.rows_meter.set_fraction(0.0, "—")
        options = ImportOptions(out_root=self._out_root, allow_model_training=self.training_option.isChecked())
        worker = _DownloadWorker(self.client_factory, self._api_key, plan, self._out_root, plan.total_cost,
                                 options=options)
        worker.progress.connect(self.apply_download_progress)
        worker.import_progress.connect(self.apply_progress)    # each day is imported as it lands
        worker.result.connect(self.apply_result)
        worker.done.connect(self.apply_download_done)
        self._download_worker = worker
        worker.start()

    def apply_download_progress(self, event: DownloadEvent) -> None:
        """Show buying, waiting and downloading in the shared Progress card."""
        badge = {"pricing": "PRICING", "submitting": "BUYING", "waiting": "PREPARING",
                 "downloading": "DOWNLOADING", "done": "DOWNLOADED"}.get(event.stage, "WORKING")
        self.state_badge.set_status(badge, "neutral")
        self.status_line.setText(event.message)
        if event.stage == "downloading" and event.total:
            self.rows_meter.set_fraction(
                event.done / event.total, f"{event.done / 1_048_576:,.0f} of {event.total / 1_048_576:,.0f} MB")

    def apply_download_done(self, files: list[Path], error: str) -> None:
        """Show what the download imported (day by day, as each landed), or say why it stopped."""
        # The done signal can arrive while the worker's thread is still returning; let it end
        # before its results are read and the page is made idle again.
        worker = self._download_worker
        self._finish_worker("_download_worker")
        imported = list(worker.imported) if worker is not None else []
        note = worker.note if worker is not None else ""
        self._plan = None
        self.buy_button.setText("Buy and import")
        if error:
            self._set_idle()
            self.state_badge.set_status("NOT DOWNLOADED", "fail")
            days_in = sum(item.status == "imported" for item in imported)
            self.status_line.setText(error + (f" {days_in} day(s) were imported before it stopped." if days_in else ""))
            self.price_line.setText("Check the price again before buying.")
            if imported:
                self.results_table.set_rows(self._table_rows())
                self._update_tiles()
                self._queue_automatic_pipeline(imported)
            return
        if not files:
            self._set_idle()
            self.state_badge.set_status("NO DATA", "warn")
            self.status_line.setText(
                "Databento delivered no data files for these days (for example a weekend or a holiday).")
            self.price_line.setText("Check the price to see what this would cost.")
            return
        self.price_line.setText("Check the price to see what this would cost.")
        self.apply_done(imported, note)   # every day is already imported: show the summary

    def set_api_key(self, key: str) -> bool:
        """Save the user's key (validated); False with the reason shown when it is refused."""
        try:
            save_api_key(key)
        except ValueError as error:
            self.key_status.setText(f"Key not saved: {error}")
            return False
        self._api_key = load_api_key()
        self._plan = None
        self._bars_plan = None
        self._show_key()
        if not self.running:
            self._set_idle()
        return True

    def forget_key(self) -> None:
        """Delete the saved key (a key in the environment variable stays)."""
        forget_api_key()
        self._api_key = load_api_key()
        self._plan = None
        self._bars_plan = None
        self._show_key()
        if not self.running:
            self._set_idle()

    def _finish_worker(self, attribute: str) -> None:
        """Wait for a worker that has reported done (it is only returning) and drop it."""
        worker = getattr(self, attribute)
        if worker is not None:
            worker.wait(5_000)
            setattr(self, attribute, None)

    def _confirm(self, title: str, question: str) -> bool:
        if self.confirm_purchase is not None:
            return self.confirm_purchase(title, question)
        answer = QMessageBox.question(
            self, title, question,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return answer == QMessageBox.StandardButton.Yes

    def _show_key(self) -> None:
        if not self._api_key:
            self.key_status.setText(
                "Databento key: not set. Copy it from your Databento portal (API Keys) and press Set key.")
        elif os.environ.get(ENV_VAR, "").strip():
            self.key_status.setText(
                f"Databento key: {describe_api_key(self._api_key)} (from the {ENV_VAR} environment variable; "
                "Forget key does not remove that)")
        else:
            self.key_status.setText(f"Databento key: {describe_api_key(self._api_key)}")
        if not self._plan and not self._bars_plan:
            self.price_line.setText("Check the price to see what this would cost.")

    def _set_key_clicked(self) -> None:
        key, accepted = QInputDialog.getText(
            self, "Databento API key", "Paste your Databento API key (it starts with db-):",
            QLineEdit.EchoMode.Password)
        if accepted and key.strip():
            self.set_api_key(key)

    def _forget_key_clicked(self) -> None:
        self.forget_key()

    def _check_price_clicked(self) -> None:
        self.check_price()

    def _buy_clicked(self) -> None:
        self.buy()

    def _history_changed(self, _index: int) -> None:
        if self._plan is not None or self._bars_plan is not None:
            self._plan = None
            self._bars_plan = None
            self.price_line.setText("The data, history or hours changed: check the price again.")
        self._set_idle()

    # -- applying immutable results (Qt thread, no I/O) ----------------------------------------

    def apply_progress(self, event: ProgressEvent) -> None:
        where = f"File {event.file_index} of {event.file_count} · " if event.file_count > 1 else ""
        if event.stage == "queued":
            self.state_badge.set_status("QUEUED", "neutral")
            self.status_line.setText(event.message)
        elif event.stage == "scanning":
            self.state_badge.set_status("READING", "neutral")
            self.status_line.setText(f"{where}Reading {event.file} to see which days it holds…")
            self.rows_meter.set_fraction(0.0, f"{event.done:,} rows scanned")
        elif event.stage == "converting":
            self.state_badge.set_status("IMPORTING", "neutral")
            self.status_line.setText(f"{where}{event.message}")
            fraction = event.done / event.total if event.total else 0.0
            self.rows_meter.set_fraction(fraction, f"{event.done:,} of {event.total:,}")
        elif event.stage == "finishing":
            self.status_line.setText(event.message or "Saving…")
        else:
            self.status_line.setText(event.message or "Checking your files…")

    def apply_result(self, result: ImportResult) -> None:
        self._results.append(result)
        self.results_table.set_rows(self._table_rows())
        self._update_tiles()

    def apply_done(self, results: list[ImportResult], note: str) -> None:
        self._note = note
        if self._downloaded:
            # Bought files are deleted once imported (they are large); refused or failed ones are kept.
            sources = {Path(r.source) for r in results if r.status in ("imported", "duplicate")}
            troubled = {Path(r.source) for r in results if r.status not in ("imported", "duplicate")}
            remove_downloads(path for path in self._downloaded if path in sources and path not in troubled)
            self._downloaded = []
        self._set_idle()
        counts = self._counts()
        if counts["cancelled"]:
            state, text = ("STOPPED", "warn"), "Stopped."
        elif counts["failed"]:
            state, text = ("FAILED", "fail"), "Finished with errors."
        elif not counts["imported"] and not counts["duplicate"]:
            state, text = ("NOTHING IMPORTED", "warn"), "Nothing was imported."
        elif counts["with_problems"]:
            state, text = ("FINISHED WITH PROBLEMS", "warn"), "Finished."
        else:
            state, text = ("FINISHED", "ok"), "Finished."
        self.state_badge.set_status(*state)
        self.status_line.setText(text)
        if counts["cancelled"]:
            self.rows_meter.set_fraction(self.rows_meter.bar.value() / 1000, "stopped")
        elif counts["imported"] or counts["duplicate"]:
            self.rows_meter.set_fraction(1.0, "done")
        else:
            self.rows_meter.set_fraction(0.0, "—")
        parts = [f"{counts['imported']} session(s) imported ({counts['usable']} usable for replay)"]
        if counts["duplicate"]:
            parts.append(f"{counts['duplicate']} already imported")
        if counts["refused"] or counts["failed"]:
            parts.append(f"{counts['refused'] + counts['failed']} not imported")
        if counts["skipped"]:
            parts.append(f"{counts['skipped']} file(s) skipped because they are not needed")
        self.summary.setText(", ".join(parts) + "." + (f" {note}" if note else ""))
        self.results_table.set_rows(self._table_rows())
        self._sync_summary()
        self._queue_automatic_pipeline(results)

    def _queue_automatic_pipeline(self, results: Sequence[ImportResult]) -> None:
        """Continue imported sessions through replay, research, training, and reports."""
        if not self._auto_pipeline:
            return
        imported = [item for item in results if item.status == "imported" and item.session_id]
        if not imported:
            return
        allow_training = any(bool(item.training_ok) for item in imported)
        request = enqueue_import_pipeline(
            self._out_root,
            [item.session_id for item in imported],
            allow_training=allow_training,
        )
        if request is not None:
            self.state_badge.set_status("QUEUED", "neutral")
            self.status_line.setText(
                "Import finished. Replay labels, entry research, offline training, and reports are queued automatically."
            )

    def _refresh_pipeline_progress(self) -> None:
        """Mirror persistent automatic-pipeline progress in this page's Progress card."""
        if self.running:
            return
        view = read_training_progress(progress_path_for(self._out_root))
        if view is None:
            return
        if view.state == "running":
            self.state_badge.set_status("TRAINING", "neutral")
        elif view.state == "queued":
            self.state_badge.set_status("QUEUED", "neutral")
        elif view.state == "finished":
            self.state_badge.set_status("PIPELINE FINISHED", "ok")
        elif view.state == "failed":
            self.state_badge.set_status("PIPELINE FAILED", "fail")
        else:
            self.state_badge.set_status("PIPELINE STOPPED", "warn")
        self.status_line.setText(view.headline + (f" — {view.detail}" if view.detail else ""))
        self.rows_meter.set_fraction(view.fraction, f"{view.fraction:.0%}")

    # -- internals ----------------------------------------------------------------------------

    def _table_rows(self) -> tuple[tuple[str, ...], ...]:
        return tuple(
            (item.day or "—", item.source.name or "—", _result_text(item), _detail(item))
            for item in self._results
        ) or (_EMPTY_ROW,)

    def _counts(self) -> dict[str, int]:
        by_status = {status: sum(r.status == status for r in self._results) for status in _RESULT_TEXT}
        imported = [r for r in self._results if r.status == "imported"]
        return {
            **by_status,
            "usable": sum(bool(r.replay_ok) for r in imported),
            "with_problems": sum(bool(r.problems) or not r.replay_ok for r in imported),
        }

    def _update_tiles(self) -> None:
        counts = self._counts()
        trades = sum(int(r.stats.get("trades", 0)) for r in self._results if r.status == "imported")
        self.imported_tile.set_value(f"{counts['imported']:,}", f"{counts['usable']:,} usable for replay")
        self.already_tile.set_value(f"{counts['duplicate']:,}", "skipped, nothing repeated")
        self.refused_tile.set_value(f"{counts['refused'] + counts['failed']:,}", "see the table below")
        self.trades_tile.set_value(f"{trades:,}", "across the imported sessions")
        self._sync_summary()

    def _set_busy(self, doing: str = "Importing…") -> None:
        self.files_button.setEnabled(False)
        self.folder_button.setEnabled(False)
        self.training_option.setEnabled(False)
        for control in (self.set_key_button, self.forget_key_button, self.data_combo, self.history_combo,
                        self.hours_combo, self.price_button, self.buy_button):
            control.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.drop_area.set_reason(doing, "You can drop more files when this finishes.")

    def _set_idle(self) -> None:
        self.files_button.setEnabled(True)
        self.folder_button.setEnabled(True)
        self.training_option.setEnabled(True)
        self.stop_button.setEnabled(False)
        has_key = bool(self._api_key)
        plan: DownloadPlan | BarsPlan | None = self._bars_plan if self._wants_bars() else self._plan
        self.set_key_button.setEnabled(True)
        self.forget_key_button.setEnabled(has_key)
        self.data_combo.setEnabled(True)
        self.history_combo.setEnabled(not self._wants_bars())   # the bars always run from 2010
        self.hours_combo.setEnabled(not self._wants_bars())
        self.price_button.setEnabled(has_key)
        self.buy_button.setEnabled(has_key and plan is not None and not plan.nothing_to_do)
        if plan is not None and not plan.nothing_to_do:
            self.buy_button.setText(
                f"Buy and import (${plan.total_cost:.2f})" if plan.total_cost > 0
                else "Download and import (already paid)")
        else:
            self.buy_button.setText("Buy and import")
        self.drop_area.set_reason(
            "Drop files here",
            "Databento .csv, .csv.zst or .csv.gz files, folders of them, or a .zip. One file can hold a whole month.",
        )
        self.results_table.set_rows(self._table_rows())

    def _sync_summary(self) -> None:
        counts = self._counts()
        lines = [
            f"Import: {self.state_badge.text()}   {self.status_line.text()}",
            f"Sessions imported {counts['imported']}   already imported {counts['duplicate']}   "
            f"not imported {counts['refused'] + counts['failed']}",
            *[f"  {r.day or '—'}  {r.source.name}  {_result_text(r)}  {_detail(r)}" for r in self._results[:40]],
        ]
        if self._note:
            lines += ["", self._note]
        self.set_summary(lines)

    def _choose_files(self) -> None:
        downloads = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DownloadLocation)
        chosen, _ = QFileDialog.getOpenFileNames(self, "Choose Databento files", downloads, _FILE_FILTER)
        self.start_import([Path(name) for name in chosen])

    def _choose_folder(self) -> None:
        downloads = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DownloadLocation)
        chosen = QFileDialog.getExistingDirectory(self, "Choose a folder of Databento files", downloads)
        if chosen:
            self.start_import([Path(chosen)])

    def _stop_clicked(self) -> None:
        self.stop_import()


class DatabentoImportWindow(QMainWindow):
    """The drop-in window: the page above, the shared dashboard theme, and drag-and-drop."""

    def __init__(
        self,
        *,
        out_root: Path = DEFAULT_OUT_ROOT,
        initial_paths: Sequence[Path] = (),
        theme: str = "dark",
        auto_pipeline: bool = True,
    ) -> None:
        super().__init__()
        self.setWindowTitle("Import Databento data")
        self.resize(980, 760)
        self.setMinimumSize(720, 560)
        self.setAcceptDrops(True)
        self._theme = "dark"

        root = QWidget()
        root.setObjectName("root")
        layout = QVBoxLayout(root)
        layout.setContentsMargins(dt.SPACE_MD, dt.SPACE_SM, dt.SPACE_MD, dt.SPACE_XS)
        layout.setSpacing(dt.SPACE_XS)
        self.page = DatabentoImportScreen(out_root, auto_pipeline=auto_pipeline)
        layout.addWidget(self.page, 1)
        self.setCentralWidget(root)
        self.apply_theme(theme)
        if initial_paths:
            paths = list(initial_paths)
            QTimer.singleShot(0, lambda: self.page.start_import(paths))

    # -- drag and drop: only reads the dropped paths; the worker does every file operation -------

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802 - Qt API
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            self.page.show_drag(True)
        else:
            event.ignore()

    def dragLeaveEvent(self, event: QDragLeaveEvent) -> None:  # noqa: N802 - Qt API
        self.page.show_drag(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802 - Qt API
        paths = [Path(url.toLocalFile()) for url in event.mimeData().urls() if url.isLocalFile()]
        event.acceptProposedAction()
        self.page.show_drag(False)
        self.page.start_import(paths)

    # -- appearance and lifecycle ----------------------------------------------------------------

    def apply_theme(self, theme: str) -> None:
        """Apply the authoritative dark or light dashboard palette."""
        self._theme = theme if theme in DASHBOARD_THEMES else "dark"
        self.setStyleSheet(DASHBOARD_THEMES[self._theme])

    @property
    def theme(self) -> str:
        """Return the active theme name."""
        return self._theme

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 - Qt API
        """Never close on a running worker: ask it to stop (finished days stay) and wait for it."""
        if self.page.running:
            self.page.stop_import()
            if not self.page.wait_until_stopped():
                event.ignore()
                return
        super().closeEvent(event)
