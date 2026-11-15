"""Best-effort local Windows notifications for long offline jobs."""

from __future__ import annotations

import sys


def notify_pipeline_finished(message: str, *, timeout_ms: int = 12_000) -> bool:
    """Show a local system-tray notification without affecting pipeline success."""
    if sys.platform != "win32":
        return False
    try:
        from PySide6.QtCore import QEventLoop, QTimer
        from PySide6.QtGui import QIcon
        from PySide6.QtWidgets import QApplication, QStyle, QSystemTrayIcon

        app = QApplication.instance()
        owns_app = app is None
        if app is None:
            app = QApplication(["mnq-pipeline-notification"])
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return False
        icon = app.style().standardIcon(QStyle.StandardPixmap.SP_DialogApplyButton)
        tray = QSystemTrayIcon(icon if not icon.isNull() else QIcon(), app)
        tray.setToolTip("MNQ Order-Flow Assistant")
        tray.show()
        app.processEvents()
        tray.showMessage(
            "MNQ offline pipeline finished",
            message,
            QSystemTrayIcon.MessageIcon.Information,
            timeout_ms,
        )
        if owns_app:
            loop = QEventLoop()
            QTimer.singleShot(min(timeout_ms, 12_000), loop.quit)
            loop.exec()
        tray.hide()
        return True
    except Exception:  # noqa: BLE001 - notification failure must never fail research
        return False
