"""Memory-aware companion chat page with streaming replies."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ..context import AppContext
from .widgets import ChatBubble, muted


class CompanionPage(QWidget):
    def __init__(self, ctx: AppContext, runner, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.runner = runner
        self._conversation_id: int | None = None
        self._generating = False
        self._streaming_bubble: ChatBubble | None = None
        self._stream_buffer = ""

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        page = QWidget()
        page_layout = QVBoxLayout(page)
        page_layout.setContentsMargins(34, 28, 34, 24)
        page_layout.setSpacing(14)

        header = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(2)
        title = QLabel("Companion")
        title.setObjectName("PageTitle")
        subtitle = QLabel(
            "A conversation grounded in what you have actually written."
        )
        subtitle.setObjectName("PageSub")
        titles.addWidget(title)
        titles.addWidget(subtitle)
        header.addLayout(titles)
        header.addStretch(1)
        self.new_btn = QPushButton("New conversation")
        self.new_btn.setObjectName("Ghost")
        header.addWidget(self.new_btn)
        page_layout.addLayout(header)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.chat_content = QWidget()
        self.chat_layout = QVBoxLayout(self.chat_content)
        self.chat_layout.setContentsMargins(2, 8, 12, 8)
        self.chat_layout.setSpacing(14)
        self.chat_layout.addStretch(1)
        self.scroll.setWidget(self.chat_content)
        page_layout.addWidget(self.scroll, 1)

        input_frame, input_layout = self._build_input()
        page_layout.addWidget(input_frame)
        outer.addWidget(page)

        self.new_btn.clicked.connect(self._new_conversation)
        self.send_btn.clicked.connect(self._send)
        shortcut = QShortcut(QKeySequence("Ctrl+Return"), self.input)
        shortcut.activated.connect(self._send)

        self._load_conversation()

    def _build_input(self) -> tuple[QFrame, QVBoxLayout]:
        frame = QFrame()
        frame.setObjectName("Card")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(6)

        row = QHBoxLayout()
        self.input = QPlainTextEdit()
        self.input.setPlaceholderText(
            "Tell me about your day, or ask about something you wrote before..."
        )
        self.input.setMaximumHeight(86)
        self.input.setMinimumHeight(56)
        row.addWidget(self.input, 1)
        self.send_btn = QPushButton("Send")
        self.send_btn.setObjectName("Primary")
        self.send_btn.setFixedWidth(92)
        row.addWidget(self.send_btn, 0, Qt.AlignBottom)
        layout.addLayout(row)
        layout.addWidget(muted("Ctrl+Enter to send · replies run locally"))
        return frame, layout

    # -- conversation --------------------------------------------------
    def _load_conversation(self) -> None:
        self._conversation_id = self.ctx.companion.current_conversation()
        history = self.ctx.companion.history(self._conversation_id)
        self._clear_chat()
        if not history:
            opening = self.ctx.companion.opening_message()
            self.ctx.db.add_message(self._conversation_id, "assistant", opening)
            self._add_bubble("assistant", opening)
        else:
            for message in history:
                self._add_bubble(message["role"], message["content"])
        self._scroll_to_bottom()

    def _new_conversation(self) -> None:
        if self._generating:
            return
        self._conversation_id = self.ctx.companion.new_conversation()
        opening = self.ctx.companion.opening_message()
        self.ctx.db.add_message(self._conversation_id, "assistant", opening)
        self._clear_chat()
        self._add_bubble("assistant", opening)

    def _clear_chat(self) -> None:
        while self.chat_layout.count():
            item = self.chat_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self.chat_layout.addStretch(1)
        self._streaming_bubble = None
        self._stream_buffer = ""

    def _add_bubble(self, role: str, text: str) -> ChatBubble:
        bubble = ChatBubble(role, text)
        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        if role == "user":
            row_layout.addStretch(1)
            row_layout.addWidget(bubble)
        else:
            row_layout.addWidget(bubble)
            row_layout.addStretch(1)
        self.chat_layout.insertWidget(self.chat_layout.count() - 1, row)
        return bubble

    def _scroll_to_bottom(self) -> None:
        bar = self.scroll.verticalScrollBar()
        QTimer.singleShot(0, lambda: bar.setValue(bar.maximum()))

    # -- sending -------------------------------------------------------
    def _send(self) -> None:
        if self._generating or self._conversation_id is None:
            return
        text = self.input.toPlainText().strip()
        if not text:
            return
        self.input.clear()
        self._add_bubble("user", text)
        self._stream_buffer = ""
        self._streaming_bubble = self._add_bubble("assistant", "…")
        self._generating = True
        self.send_btn.setEnabled(False)
        self.input.setEnabled(False)
        self._scroll_to_bottom()

        conversation_id = self._conversation_id

        def work(emit_delta):
            return self.ctx.companion.respond(
                conversation_id, text, on_delta=emit_delta
            )

        self.runner.run(
            work,
            with_delta=True,
            on_delta=self._on_delta,
            on_done=self._on_reply,
            on_error=self._on_error,
        )

    def _on_delta(self, piece: str) -> None:
        self._stream_buffer += piece
        if self._streaming_bubble is not None:
            self._streaming_bubble.set_text(self._stream_buffer)
            self._scroll_to_bottom()

    def _on_reply(self, payload) -> None:
        reply, _citations = payload
        if self._streaming_bubble is not None:
            self._streaming_bubble.set_text(reply)
        self._finish_generation()

    def _on_error(self, message: str) -> None:
        if self._streaming_bubble is not None:
            self._streaming_bubble.set_text(
                "I couldn't reach the local model, so I haven't answered. "
                "Your message is saved — check Settings → Local model, then "
                "try again."
            )
        self._finish_generation()

    def _finish_generation(self) -> None:
        self._generating = False
        self._streaming_bubble = None
        self._stream_buffer = ""
        self.send_btn.setEnabled(True)
        self.input.setEnabled(True)
        self.input.setFocus()
        self._scroll_to_bottom()
