"""Main window: a quiet sidebar, five pages, live model status."""

from __future__ import annotations

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..context import AppContext
from .companion_page import CompanionPage
from .diary_page import DiaryPage
from .memories_page import MemoriesPage
from .record_page import RecordPage
from .settings_page import SettingsPage
from .theme import ACCENT, AMBER, MUTED
from .workers import TaskRunner


class EventBridge(QObject):
    event = Signal(str, str)


class MainWindow(QMainWindow):
    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        self.runner = TaskRunner()
        self.setWindowTitle("AI Diary")
        self.resize(1180, 780)
        self.setMinimumSize(980, 660)

        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        layout.addWidget(self._build_sidebar())

        self.stack = QStackedWidget()
        self.stack.setObjectName("Content")
        layout.addWidget(self.stack, 1)

        self.record_page = RecordPage(ctx, self.runner)
        self.diary_page = DiaryPage(ctx, self.runner)
        self.companion_page = CompanionPage(ctx, self.runner)
        self.memories_page = MemoriesPage(ctx, self.runner)
        self.settings_page = SettingsPage(ctx, self.runner)
        for page in (
            self.record_page,
            self.diary_page,
            self.companion_page,
            self.memories_page,
            self.settings_page,
        ):
            self.stack.addWidget(page)

        self.record_page.entry_saved.connect(self._on_entry_saved)
        self.diary_page.manage_memories.connect(lambda: self._navigate(3))
        self.memories_page.open_entry.connect(self._open_entry)

        self._bridge = EventBridge()
        self._bridge.event.connect(self._on_model_event)
        self.ctx.add_event_listener(self._bridge.event.emit)

        self._status_timer = QTimer(self)
        self._status_timer.setInterval(2000)
        self._status_timer.timeout.connect(self._update_status)
        self._status_timer.start()
        self._update_status()

        self._navigate(0)
        QTimer.singleShot(600, self._preload_speech)

    # -- sidebar -------------------------------------------------------
    def _build_sidebar(self) -> QWidget:
        sidebar = QWidget()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(218)
        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(16, 22, 16, 18)
        layout.setSpacing(6)

        brand = QLabel("AI Diary")
        brand.setObjectName("Brand")
        sub = QLabel("private · local")
        sub.setObjectName("BrandSub")
        layout.addWidget(brand)
        layout.addWidget(sub)
        layout.addSpacing(22)

        self._nav_group = QButtonGroup(self)
        self._nav_group.setExclusive(True)
        self._nav_buttons: list[QPushButton] = []

        layout.addWidget(self._nav_section("WRITE"))
        self._add_nav(layout, "  Today", 0)
        layout.addSpacing(10)
        layout.addWidget(self._nav_section("LOOK BACK"))
        self._add_nav(layout, "  Diary", 1)
        self._add_nav(layout, "  Companion", 2)
        self._add_nav(layout, "  Memory", 3)
        layout.addSpacing(10)
        layout.addWidget(self._nav_section("SYSTEM"))
        self._add_nav(layout, "  Settings", 4)
        layout.addStretch(1)

        self.model_dot = QLabel("●")
        self.model_dot.setStyleSheet(f"color: {MUTED}; font-size: 8pt;")
        self.model_text = QLabel("model: starting...")
        self.model_text.setObjectName("SidebarStatus")
        self.model_text.setWordWrap(True)
        model_row = QHBoxLayout()
        model_row.setSpacing(4)
        model_row.addWidget(self.model_dot, 0, Qt.AlignTop)
        model_row.addWidget(self.model_text, 1)
        layout.addLayout(model_row)

        self.speech_dot = QLabel("●")
        self.speech_dot.setStyleSheet(f"color: {MUTED}; font-size: 8pt;")
        self.speech_text = QLabel("whisper: loading...")
        self.speech_text.setObjectName("SidebarStatus")
        self.speech_text.setWordWrap(True)
        speech_row = QHBoxLayout()
        speech_row.setSpacing(4)
        speech_row.addWidget(self.speech_dot, 0, Qt.AlignTop)
        speech_row.addWidget(self.speech_text, 1)
        layout.addLayout(speech_row)

        self.event_label = QLabel("")
        self.event_label.setObjectName("SidebarStatus")
        self.event_label.setWordWrap(True)
        layout.addWidget(self.event_label)
        return sidebar

    def _nav_section(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("NavSection")
        return label

    def _add_nav(self, layout: QVBoxLayout, text: str, index: int) -> None:
        button = QPushButton(text)
        button.setObjectName("Nav")
        button.setCheckable(True)
        button.setCursor(Qt.PointingHandCursor)
        button.clicked.connect(lambda _=False, i=index: self._navigate(i))
        self._nav_group.addButton(button, index)
        self._nav_buttons.append(button)
        layout.addWidget(button)

    # -- navigation ----------------------------------------------------
    def _navigate(self, index: int) -> None:
        if index < 0 or index >= self.stack.count():
            return
        self.stack.setCurrentIndex(index)
        if 0 <= index < len(self._nav_buttons):
            self._nav_buttons[index].setChecked(True)
        if index == 0:
            self.record_page.refresh_date()
        elif index == 1:
            if not self.diary_page._editing:
                self.diary_page.refresh()
        elif index == 3:
            self.memories_page.refresh()
        elif index == 4:
            self.settings_page.refresh_status()
            self.settings_page.refresh_speech_status()

    def _on_entry_saved(self, entry_id: int) -> None:
        self._navigate(1)
        self.diary_page.open_entry(entry_id)

    def _open_entry(self, entry_id: int) -> None:
        self._navigate(1)
        self.diary_page.open_entry(entry_id)

    # -- status --------------------------------------------------------
    def _preload_speech(self) -> None:
        self.runner.run(
            self.ctx.transcriber.preload,
            on_done=lambda _: self._update_status(),
            on_error=lambda message: self.speech_text.setText(
                f"whisper: failed ({message[:60]})"
            ),
        )

    def _update_status(self) -> None:
        status = self.ctx.llm.status()
        if status.state == "unloaded":
            color, text = MUTED, "model: unloaded"
        elif status.state == "busy":
            color, text = AMBER, f"model: working · {status.model or ''}".strip()
        else:
            color = ACCENT
            text = f"model: loaded · {status.model or ''}".strip()
        self.model_dot.setStyleSheet(f"color: {color}; font-size: 8pt;")
        self.model_text.setText(text)

        transcriber = self.ctx.transcriber
        if transcriber.ready:
            self.speech_dot.setStyleSheet(f"color: {ACCENT}; font-size: 8pt;")
            self.speech_text.setText("whisper: resident")
        elif transcriber.loading:
            self.speech_dot.setStyleSheet(f"color: {AMBER}; font-size: 8pt;")
            self.speech_text.setText("whisper: loading...")
        elif transcriber.error:
            self.speech_dot.setStyleSheet(f"color: #9C3D2E; font-size: 8pt;")
            self.speech_text.setText("whisper: unavailable")
        else:
            self.speech_dot.setStyleSheet(f"color: {MUTED}; font-size: 8pt;")
            self.speech_text.setText("whisper: not loaded")

        if self.stack.currentIndex() == 4:
            self.settings_page.refresh_status()
            self.settings_page.refresh_speech_status()

    def _on_model_event(self, level: str, message: str) -> None:
        self.event_label.setText(message[:140])
        if level == "error":
            self.event_label.setStyleSheet("color: #E0A08F; font-size: 7.5pt;")
        else:
            self.event_label.setStyleSheet("")

    # -- shutdown ------------------------------------------------------
    def closeEvent(self, event) -> None:  # noqa: N802
        if self.ctx.recorder.is_recording:
            answer = QMessageBox.question(
                self,
                "Recording in progress",
                "Discard the current recording and quit?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                event.ignore()
                return
            self.ctx.recorder.cancel()
        self._status_timer.stop()
        self.runner.wait(1500)
        self.ctx.close()
        event.accept()
