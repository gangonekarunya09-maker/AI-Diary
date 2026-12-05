"""Reusable widgets: cards, meters, mood history, photos, chat bubbles."""

from __future__ import annotations

import math
from pathlib import Path

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFontMetricsF, QPainter, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QMenu,
    QScrollArea,
    QSizePolicy,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from .theme import ACCENT, CARD, LINE, MUTED, mood_color


def clear_layout(layout: QLayout) -> None:
    while layout.count():
        item = layout.takeAt(0)
        widget = item.widget()
        child = item.layout()
        if widget is not None:
            widget.deleteLater()
        elif child is not None:
            clear_layout(child)


def make_card(padding: int = 18) -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setObjectName("Card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(padding, padding, padding, padding)
    layout.setSpacing(10)
    return frame, layout


def section_label(text: str) -> QLabel:
    label = QLabel(text.upper())
    label.setObjectName("Section")
    return label


def muted(text: str, *, wrap: bool = False) -> QLabel:
    label = QLabel(text)
    label.setObjectName("Muted")
    label.setWordWrap(wrap)
    return label


def divider() -> QFrame:
    line = QFrame()
    line.setObjectName("Divider")
    line.setFrameShape(QFrame.HLine)
    return line


def scroll_page() -> tuple[QScrollArea, QWidget, QVBoxLayout]:
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.NoFrame)
    content = QWidget()
    content.setObjectName("Content")
    layout = QVBoxLayout(content)
    layout.setContentsMargins(34, 28, 34, 32)
    layout.setSpacing(16)
    area.setWidget(content)
    return area, content, layout


class LevelMeter(QWidget):
    """A calm bar meter driven by microphone RMS."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._value = 0.0
        self.setMinimumHeight(46)
        self.setMinimumWidth(200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_level(self, value: float) -> None:
        value = max(0.0, min(1.0, float(value)))
        if abs(value - self._value) > 0.005:
            self._value = value
            self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        width = self.width()
        height = self.height()
        bars = 34
        gap = 3.0
        bar_width = max(2.0, (width - gap * (bars - 1)) / bars)
        painter.setPen(Qt.NoPen)
        for index in range(bars):
            pattern = 0.35 + 0.65 * abs(math.sin(index * 0.55 + 0.7))
            level = self._value * pattern
            bar_height = max(3.0, level * (height - 6))
            x = index * (bar_width + gap)
            y = (height - bar_height) / 2
            color = QColor(ACCENT)
            color.setAlphaF(0.35 + 0.65 * min(1.0, level * 1.6))
            painter.setBrush(color)
            painter.drawRoundedRect(
                QRectF(x, y, bar_width, bar_height), bar_width / 2, bar_width / 2
            )


class MoodHistoryWidget(QWidget):
    """One small bar per recent entry, coloured by mood."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._rows: list[dict] = []
        self.setMinimumHeight(70)
        self.setMouseTracking(True)

    def set_entries(self, rows: list[dict]) -> None:
        self._rows = rows[:32][::-1]
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        if not self._rows:
            painter.setPen(QColor(MUTED))
            painter.drawText(self.rect(), Qt.AlignCenter, "No mood history yet")
            return
        count = len(self._rows)
        width = self.width()
        height = self.height()
        gap = 4.0
        bar_width = max(4.0, (width - gap * (count - 1)) / count)
        baseline = height - 12
        for index, row in enumerate(self._rows):
            confidence = row.get("mood_confidence")
            confidence = 0.5 if confidence is None else max(0.15, min(1.0, confidence))
            bar_height = 14 + confidence * (baseline - 18)
            x = index * (bar_width + gap)
            painter.setPen(Qt.NoPen)
            painter.setBrush(mood_color(row.get("mood")))
            painter.drawRoundedRect(
                QRectF(x, baseline - bar_height, bar_width, bar_height),
                min(3.0, bar_width / 2),
                min(3.0, bar_width / 2),
            )

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if not self._rows:
            return
        width = self.width()
        gap = 4.0
        bar_width = max(4.0, (width - gap * (len(self._rows) - 1)) / len(self._rows))
        index = int(event.position().x() / (bar_width + gap))
        if 0 <= index < len(self._rows):
            row = self._rows[index]
            confidence = row.get("mood_confidence")
            suffix = f" · confidence {confidence:.2f}" if confidence is not None else ""
            QToolTip.showText(
                event.globalPosition().toPoint(),
                f"{row.get('entry_date')} — {row.get('mood') or 'no mood'}{suffix}",
                self,
            )
        super().mouseMoveEvent(event)


class PhotoThumb(QLabel):
    clicked = Signal(str)
    remove_requested = Signal(int)

    def __init__(self, photo: dict, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.photo = photo
        self.setFixedSize(118, 118)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet(
            f"border: 1px solid {LINE}; border-radius: 10px; background: {CARD};"
        )
        pixmap = QPixmap(photo["path"])
        if pixmap.isNull():
            self.setText("unreadable")
            self.setObjectName("Muted")
        else:
            self.setPixmap(
                pixmap.scaled(
                    110,
                    110,
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation,
                )
            )
        self.setToolTip(photo.get("caption") or Path(photo["path"]).name)
        self.setCursor(Qt.PointingHandCursor)
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._menu)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton:
            self.clicked.emit(self.photo["path"])
        super().mouseReleaseEvent(event)

    def _menu(self, position) -> None:  # noqa: ANN001
        menu = QMenu(self)
        action = menu.addAction("Remove photo")
        chosen = menu.exec(self.mapToGlobal(position))
        if chosen == action:
            self.remove_requested.emit(int(self.photo["id"]))


class PhotoStrip(QScrollArea):
    open_requested = Signal(str)
    remove_requested = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFixedHeight(138)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._inner = QWidget()
        self._layout = QHBoxLayout(self._inner)
        self._layout.setContentsMargins(0, 4, 0, 4)
        self._layout.setSpacing(8)
        self._layout.addStretch(1)
        self.setWidget(self._inner)

    def set_photos(self, photos: list[dict]) -> None:
        clear_layout(self._layout)
        for photo in photos:
            thumb = PhotoThumb(photo)
            thumb.clicked.connect(self.open_requested)
            thumb.remove_requested.connect(self.remove_requested)
            self._layout.addWidget(thumb)
        self._layout.addStretch(1)
        if not photos:
            hint = muted("No photos attached yet.")
            self._layout.addWidget(hint)
            self._layout.addStretch(1)


class ChatBubble(QFrame):
    """A single message.  Only the message text is shown.

    Retrieval citations are still produced and stored by the companion service;
    they are deliberately not rendered here so the conversation stays readable.
    """

    def __init__(
        self,
        role: str,
        text: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.role = role
        self.setObjectName("BubbleUser" if role == "user" else "BubbleAssistant")
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Minimum)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 11, 16, 11)
        layout.setSpacing(0)

        self.text_label = QLabel(text)
        self.text_label.setWordWrap(True)
        self.text_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.text_label.setStyleSheet(
            "background: transparent; font-size: 10.5pt;"
        )
        layout.addWidget(self.text_label)
        self._fit_width(text)

    def _fit_width(self, text: str) -> None:
        """Keep short messages compact and long ones at a readable measure."""
        metrics = QFontMetricsF(self.text_label.font())
        lines = text.splitlines() or [""]
        widest = max(metrics.horizontalAdvance(line) for line in lines)
        width = int(min(600, max(150, widest + 34)))
        self.setFixedWidth(width)

    def set_text(self, text: str) -> None:
        self.text_label.setText(text)
        self._fit_width(text)

    def text(self) -> str:
        return self.text_label.text()
