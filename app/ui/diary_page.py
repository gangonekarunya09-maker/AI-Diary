"""Diary browsing, search, editing and photo attachment."""

from __future__ import annotations

import json
import os
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..context import AppContext
from .theme import ACCENT, MUTED
from .widgets import (
    MoodHistoryWidget,
    PhotoStrip,
    clear_layout,
    make_card,
    muted,
    section_label,
)


class DiaryPage(QWidget):
    manage_memories = Signal()

    def __init__(self, ctx: AppContext, runner, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.runner = runner
        self._current_id: int | None = None
        self._editing = False
        self._populating = False
        self._original_mood = ""
        self._search_token = 0

        root = QVBoxLayout(self)
        root.setContentsMargins(34, 28, 34, 32)
        root.setSpacing(14)

        header = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(2)
        title = QLabel("Diary")
        title.setObjectName("PageTitle")
        subtitle = QLabel("Browse, search and correct what you have saved.")
        subtitle.setObjectName("PageSub")
        titles.addWidget(title)
        titles.addWidget(subtitle)
        header.addLayout(titles)
        header.addStretch(1)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search entries and memories...")
        self.search.setFixedWidth(280)
        header.addWidget(self.search)
        root.addLayout(header)

        body = QHBoxLayout()
        body.setSpacing(22)

        # -- left column -------------------------------------------------
        left = QWidget()
        left.setFixedWidth(320)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(10)

        self.list = QListWidget()
        self.list.setSpacing(2)
        self.list.setWordWrap(True)
        left_layout.addWidget(self.list, 1)

        left_layout.addWidget(section_label("Recent mood"))
        mood_card, mood_layout = make_card(10)
        self.mood_widget = MoodHistoryWidget()
        mood_layout.addWidget(self.mood_widget)
        left_layout.addWidget(mood_card)
        body.addWidget(left)

        # -- right column -------------------------------------------------
        self.right_stack = QWidget()
        right_layout = QVBoxLayout(self.right_stack)
        right_layout.setContentsMargins(0, 0, 0, 0)

        self.empty_detail = QLabel(
            "Select an entry to read it.\n\n"
            "New entries come from the Today page: talk, organise, save."
        )
        self.empty_detail.setObjectName("Muted")
        self.empty_detail.setAlignment(Qt.AlignCenter)
        self.empty_detail.setWordWrap(True)
        right_layout.addWidget(self.empty_detail, 1)

        self.detail_scroll = QScrollArea()
        self.detail_scroll.setWidgetResizable(True)
        self.detail_scroll.setFrameShape(QFrame.NoFrame)
        self.detail_content = QWidget()
        self.detail_layout = QVBoxLayout(self.detail_content)
        self.detail_layout.setContentsMargins(2, 2, 12, 12)
        self.detail_layout.setSpacing(12)
        self.detail_scroll.setWidget(self.detail_content)
        right_layout.addWidget(self.detail_scroll, 1)
        body.addWidget(self.right_stack, 1)
        root.addLayout(body, 1)

        self._build_detail()
        self.detail_scroll.hide()

        self._search_timer = QTimer(self)
        self._search_timer.setSingleShot(True)
        self._search_timer.setInterval(320)
        self._search_timer.timeout.connect(self._do_search)

        self.search.textChanged.connect(lambda _: self._search_timer.start())
        self.list.currentItemChanged.connect(self._on_selected)
        self.refresh()

    # -- detail widgets ------------------------------------------------
    def _build_detail(self) -> None:
        top = QHBoxLayout()
        self.detail_title = QLineEdit()
        self.detail_title.setObjectName("TitleEdit")
        self.detail_title.setReadOnly(True)
        self.detail_title.setProperty("editing", False)
        top.addWidget(self.detail_title, 1)
        self.detail_layout.addLayout(top)

        self.detail_meta = QLabel()
        self.detail_meta.setObjectName("Muted")
        self.detail_layout.addWidget(self.detail_meta)

        mood_row = QHBoxLayout()
        mood_row.addWidget(muted("Mood"))
        self.detail_mood = QLineEdit()
        self.detail_mood.setReadOnly(True)
        self.detail_mood.setFixedWidth(230)
        mood_row.addWidget(self.detail_mood)
        self.mood_note = muted("")
        mood_row.addWidget(self.mood_note)
        mood_row.addStretch(1)
        self.detail_layout.addLayout(mood_row)

        actions = QHBoxLayout()
        self.edit_btn = QPushButton("Edit")
        self.edit_btn.setObjectName("Ghost")
        self.save_btn = QPushButton("Save changes")
        self.save_btn.setObjectName("Primary")
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setObjectName("Ghost")
        self.photo_btn = QPushButton("Add photo")
        self.photo_btn.setObjectName("Ghost")
        self.audio_btn = QPushButton("Open recording")
        self.audio_btn.setObjectName("Ghost")
        self.delete_btn = QPushButton("Delete entry")
        self.delete_btn.setObjectName("Danger")
        for button in (
            self.edit_btn,
            self.save_btn,
            self.cancel_btn,
            self.photo_btn,
            self.audio_btn,
        ):
            actions.addWidget(button)
        actions.addStretch(1)
        actions.addWidget(self.delete_btn)
        self.detail_layout.addLayout(actions)
        self.save_btn.hide()
        self.cancel_btn.hide()

        self.detail_text = QPlainTextEdit()
        self.detail_text.setReadOnly(True)
        self.detail_text.setMinimumHeight(250)
        self.detail_text.setStyleSheet(
            "QPlainTextEdit { background: transparent; border: none; "
            "font-family: Georgia, 'Iowan Old Style', serif; font-size: 11.5pt; }"
        )
        self.detail_layout.addWidget(self.detail_text)

        self.photos_label = section_label("Photos")
        self.detail_layout.addWidget(self.photos_label)
        self.photos = PhotoStrip()
        self.detail_layout.addWidget(self.photos)

        self.insights_label = QLabel()
        self.insights_label.setObjectName("Muted")
        self.insights_label.setWordWrap(True)
        self.detail_layout.addWidget(self.insights_label)

        memories_header = QHBoxLayout()
        memories_header.addWidget(section_label("Extracted memories"))
        memories_header.addStretch(1)
        self.manage_btn = QPushButton("Manage")
        self.manage_btn.setObjectName("Ghost")
        memories_header.addWidget(self.manage_btn)
        self.detail_layout.addLayout(memories_header)
        self.memories_box = QVBoxLayout()
        self.memories_box.setSpacing(4)
        self.detail_layout.addLayout(self.memories_box)

        self.raw_toggle = QToolButton()
        self.raw_toggle.setText("Show raw transcript")
        self.raw_toggle.setCheckable(True)
        self.raw_toggle.setStyleSheet(
            "QToolButton { border: none; color: %s; padding: 2px; }" % MUTED
        )
        self.detail_layout.addWidget(self.raw_toggle, 0, Qt.AlignLeft)
        self.raw_edit = QPlainTextEdit()
        self.raw_edit.setReadOnly(True)
        self.raw_edit.setMinimumHeight(120)
        self.raw_edit.hide()
        self.detail_layout.addWidget(self.raw_edit)
        self.detail_layout.addStretch(1)

        self.edit_btn.clicked.connect(lambda: self._set_editing(True))
        self.save_btn.clicked.connect(self._save_changes)
        self.cancel_btn.clicked.connect(self._cancel_edit)
        self.delete_btn.clicked.connect(self._delete)
        self.photo_btn.clicked.connect(self._add_photo)
        self.audio_btn.clicked.connect(self._open_audio)
        self.manage_btn.clicked.connect(self.manage_memories)
        self.photos.open_requested.connect(self._open_photo)
        self.photos.remove_requested.connect(self._remove_photo)
        self.raw_toggle.toggled.connect(self._toggle_raw)

    # -- list / search -------------------------------------------------
    def refresh(self, select_id: int | None = None) -> None:
        self._search_token += 1
        entries = self.ctx.db.list_entries(limit=300)
        self._populate(entries)
        if select_id is not None:
            if not self._select_by_id(select_id):
                self._clear_detail()
        elif self._current_id is not None:
            if not self._select_by_id(self._current_id):
                self._clear_detail()
        self.mood_widget.set_entries(self.ctx.db.mood_history(limit=30))

    def _populate(self, entries: list[dict]) -> None:
        self._populating = True
        self.list.clear()
        for entry in entries:
            item = QListWidgetItem(
                f"{entry.get('title') or 'Untitled'}\n"
                f"{entry.get('entry_date')}  ·  {entry.get('mood') or 'no mood'}"
            )
            item.setData(Qt.UserRole, int(entry["id"]))
            summary = entry.get("summary") or ""
            if summary:
                item.setToolTip(summary)
            self.list.addItem(item)
        self._populating = False

    def _select_by_id(self, entry_id: int) -> bool:
        for index in range(self.list.count()):
            item = self.list.item(index)
            if int(item.data(Qt.UserRole)) == entry_id:
                self._populating = True
                self.list.setCurrentItem(item)
                self._populating = False
                self._load_detail(entry_id)
                return True
        return False

    def open_entry(self, entry_id: int) -> None:
        self.search.blockSignals(True)
        self.search.clear()
        self.search.blockSignals(False)
        self.refresh(select_id=entry_id)

    def _on_selected(self, current: QListWidgetItem | None, previous) -> None:
        if self._populating or current is None:
            return
        entry_id = int(current.data(Qt.UserRole))
        self._load_detail(entry_id)

    def _do_search(self) -> None:
        query = self.search.text().strip()
        self._search_token += 1
        token = self._search_token
        if not query:
            self.refresh()
            return
        self.empty_detail.setText("Searching...")
        self.empty_detail.show()
        self.detail_scroll.hide()
        self.runner.run(
            lambda: self._search_entries(query),
            on_done=lambda entries: self._show_search(entries, token),
            on_error=lambda message: self._show_search_error(message, token),
        )

    def _search_entries(self, query: str) -> list[dict]:
        found: dict[int, dict] = {}
        for entry in self.ctx.db.search_entries(query, limit=50):
            found[int(entry["id"])] = entry
        try:
            hits = self.ctx.index.search(query, object_types=("entry",), limit=25)
            for hit in hits:
                if hit.object_id not in found:
                    entry = self.ctx.db.get_entry(hit.object_id)
                    if entry:
                        found[hit.object_id] = entry
        except Exception:
            # Keyword results are still useful if embeddings are unavailable.
            pass
        return sorted(
            found.values(),
            key=lambda e: (e.get("entry_date") or "", e.get("id") or 0),
            reverse=True,
        )

    def _show_search(self, entries: list[dict], token: int) -> None:
        if token != self._search_token:
            return
        self._populate(entries)
        if self._current_id and any(
            int(e["id"]) == self._current_id for e in entries
        ):
            self._select_by_id(self._current_id)
        else:
            self._clear_detail()
        if not entries:
            self.empty_detail.setText("Nothing matched that search.")
            self.empty_detail.show()
            self.detail_scroll.hide()

    def _show_search_error(self, message: str, token: int) -> None:
        if token != self._search_token:
            return
        self._populate([])
        self._clear_detail()
        self.empty_detail.setText(f"Search failed: {message}")
        self.empty_detail.show()

    # -- detail --------------------------------------------------------
    def _load_detail(self, entry_id: int) -> None:
        entry = self.ctx.db.get_entry(entry_id)
        if not entry:
            self._clear_detail()
            return
        self._current_id = entry_id
        self._set_editing(False)
        self.empty_detail.hide()
        self.detail_scroll.show()

        self.detail_title.setText(entry.get("title") or "Untitled")
        created = (entry.get("created_at") or "").replace("T", " ")[:16]
        source = entry.get("analysis_source") or "none"
        self.detail_meta.setText(
            f"{entry.get('entry_date')}  ·  saved {created}  ·  analysis: {source}"
        )
        self._original_mood = entry.get("mood") or ""
        self.detail_mood.setText(self._original_mood)
        confidence = entry.get("mood_confidence")
        if entry.get("mood"):
            note = (
                f"inferred · {confidence:.0%} confidence"
                if confidence is not None
                else "as recorded"
            )
        else:
            note = "no mood recorded"
        self.mood_note.setText(note)
        self.detail_text.setPlainText(entry.get("text") or "")
        self.raw_edit.setPlainText(entry.get("raw_transcript") or "")
        self.raw_toggle.setChecked(False)
        self.raw_edit.hide()

        audio = entry.get("audio_path")
        self.audio_btn.setVisible(bool(audio and Path(audio).is_file()))

        self.photos.set_photos(self.ctx.diary.photos(entry_id))
        self._render_insights(entry)
        self._render_memories(entry_id)

    def _clear_detail(self) -> None:
        self._current_id = None
        self._editing = False
        self.detail_scroll.hide()
        self.empty_detail.setText(
            "Select an entry to read it.\n\n"
            "New entries come from the Today page: talk, organise, save."
        )
        self.empty_detail.show()

    def _render_insights(self, entry: dict) -> None:
        lines: list[str] = []
        try:
            data = json.loads(entry.get("analysis_json") or "{}")
        except ValueError:
            data = {}
        if data.get("events"):
            lines.append("Events: " + "; ".join(data["events"]))
        if data.get("thoughts"):
            lines.append("Thoughts: " + "; ".join(data["thoughts"]))
        people = data.get("people") or []
        if people:
            names = ", ".join(
                f"{p.get('name')} ({p.get('context')})"
                if isinstance(p, dict) and p.get("context")
                else (p.get("name") if isinstance(p, dict) else str(p))
                for p in people
            )
            lines.append("People: " + names)
        if data.get("followups"):
            lines.append("Could revisit: " + "; ".join(data["followups"]))
        emotions = self.ctx.db.emotions_for(int(entry["id"]))
        if emotions:
            rendered = ", ".join(
                e["label"]
                + (
                    f" {e['confidence']:.0%}"
                    if e.get("confidence") is not None
                    else ""
                )
                for e in emotions
            )
            lines.append("Emotions (inferred): " + rendered)
        self.insights_label.setText("\n".join(lines))
        self.insights_label.setVisible(bool(lines))

    def _render_memories(self, entry_id: int) -> None:
        clear_layout(self.memories_box)
        memories = self.ctx.db.memories_for(entry_id)
        if not memories:
            self.memories_box.addWidget(
                muted("No structured memories were extracted for this entry.")
            )
            return
        for memory in memories:
            label = QLabel(
                f"• {memory['text']}\n   {memory['kind']} · {memory['status']} · "
                f"confidence {memory.get('confidence', 0):.2f}"
            )
            label.setWordWrap(True)
            label.setStyleSheet("font-size: 9.5pt;")
            self.memories_box.addWidget(label)

    # -- editing -------------------------------------------------------
    def _set_editing(self, editing: bool) -> None:
        self._editing = editing
        self.detail_title.setReadOnly(not editing)
        self.detail_title.setProperty("editing", editing)
        self.detail_title.style().unpolish(self.detail_title)
        self.detail_title.style().polish(self.detail_title)
        self.detail_mood.setReadOnly(not editing)
        self.detail_text.setReadOnly(not editing)
        if editing:
            self.detail_text.setStyleSheet(
                "QPlainTextEdit { background: #FFFDF8; border: 1px solid #E3DACB; "
                "border-radius: 8px; padding: 8px; font-family: Georgia, "
                "'Iowan Old Style', serif; font-size: 11.5pt; }"
            )
        else:
            self.detail_text.setStyleSheet(
                "QPlainTextEdit { background: transparent; border: none; "
                "font-family: Georgia, 'Iowan Old Style', serif; font-size: 11.5pt; }"
            )
        self.edit_btn.setVisible(not editing)
        self.save_btn.setVisible(editing)
        self.cancel_btn.setVisible(editing)
        self.delete_btn.setVisible(not editing)
        self.photo_btn.setVisible(not editing)

    def _cancel_edit(self) -> None:
        if self._current_id is not None:
            self._load_detail(self._current_id)

    def _save_changes(self) -> None:
        if self._current_id is None:
            return
        title = self.detail_title.text().strip() or "Untitled"
        text = self.detail_text.toPlainText().strip()
        if not text:
            QMessageBox.warning(self, "Empty entry", "An entry needs some text.")
            return
        mood = self.detail_mood.text().strip()
        fields = {"title": title, "text": text, "mood": mood or None}
        if mood != self._original_mood:
            fields["mood_confidence"] = None
        entry_id = self._current_id
        self.save_btn.setEnabled(False)
        self.runner.run(
            lambda: self.ctx.diary.update_entry(entry_id, **fields),
            on_done=lambda _: self._on_changes_saved(entry_id),
            on_error=self._on_changes_error,
        )

    def _on_changes_saved(self, entry_id: int) -> None:
        self.save_btn.setEnabled(True)
        if self._current_id == entry_id:
            self._load_detail(entry_id)
        self.refresh()

    def _on_changes_error(self, message: str) -> None:
        self.save_btn.setEnabled(True)
        QMessageBox.critical(self, "Could not save", message)

    def _delete(self) -> None:
        if self._current_id is None:
            return
        answer = QMessageBox.question(
            self,
            "Delete entry",
            "Delete this diary entry, its photos, its memories and its recording?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return
        try:
            self.ctx.diary.delete_entry(self._current_id)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Could not delete", str(exc))
            return
        self._current_id = None
        self._clear_detail()
        self.refresh()

    # -- photos / audio ------------------------------------------------
    def _add_photo(self) -> None:
        if self._current_id is None:
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Attach a photo",
            str(Path.home()),
            "Images (*.png *.jpg *.jpeg *.webp *.bmp *.gif)",
        )
        if not path:
            return
        try:
            self.ctx.diary.attach_photo(self._current_id, path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Could not attach photo", str(exc))
            return
        self.photos.set_photos(self.ctx.diary.photos(self._current_id))

    def _open_photo(self, path: str) -> None:
        try:
            os.startfile(path)  # type: ignore[attr-defined]
        except OSError as exc:
            QMessageBox.warning(self, "Could not open photo", str(exc))

    def _remove_photo(self, photo_id: int) -> None:
        answer = QMessageBox.question(
            self,
            "Remove photo",
            "Remove this photo from the entry and delete the local copy?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return
        self.ctx.diary.delete_photo(photo_id)
        if self._current_id is not None:
            self.photos.set_photos(self.ctx.diary.photos(self._current_id))

    def _open_audio(self) -> None:
        if self._current_id is None:
            return
        entry = self.ctx.db.get_entry(self._current_id)
        if entry and entry.get("audio_path"):
            try:
                os.startfile(entry["audio_path"])  # type: ignore[attr-defined]
            except OSError as exc:
                QMessageBox.warning(self, "Could not open recording", str(exc))

    def _toggle_raw(self, checked: bool) -> None:
        self.raw_edit.setVisible(checked)
        self.raw_toggle.setText(
            "Hide raw transcript" if checked else "Show raw transcript"
        )
