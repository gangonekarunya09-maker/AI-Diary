"""Desktop entry point."""

from __future__ import annotations

import logging
import sys
import traceback

from PySide6.QtCore import QLockFile
from PySide6.QtWidgets import QApplication, QMessageBox

from .config import CONFIG_PATH, load_settings
from .context import AppContext
from .ui.main_window import MainWindow
from .ui.theme import apply_theme

log = logging.getLogger("aidairy")


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("AI Diary")
    app.setApplicationDisplayName("AI Diary")
    app.setOrganizationName("Local")
    apply_theme(app)

    try:
        settings = load_settings()
        settings.ensure_dirs()
        if not CONFIG_PATH.is_file():
            settings.save()
    except Exception as exc:  # noqa: BLE001
        QMessageBox.critical(None, "AI Diary", f"Could not prepare storage:\n{exc}")
        return 1

    lock = QLockFile(str(settings.home_dir / "ai-diary.lock"))
    lock.setStaleLockTime(30000)
    if not lock.tryLock(100):
        QMessageBox.information(
            None,
            "AI Diary is already open",
            "Only one copy can use the diary at a time. Switch to the other window.",
        )
        return 0

    try:
        ctx = AppContext(settings)
    except Exception as exc:  # noqa: BLE001
        QMessageBox.critical(None, "AI Diary", f"Could not start:\n{exc}")
        lock.unlock()
        return 1

    window = MainWindow(ctx)
    window.show()

    def excepthook(exc_type, exc_value, exc_tb) -> None:
        log.error(
            "unhandled exception:\n%s",
            "".join(traceback.format_exception(exc_type, exc_value, exc_tb)),
        )
        QMessageBox.critical(
            window, "AI Diary", f"Something went wrong:\n{exc_value}"
        )

    sys.excepthook = excepthook
    try:
        code = app.exec()
    finally:
        ctx.close()
        lock.unlock()
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
