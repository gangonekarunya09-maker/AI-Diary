"""Structured memory browser: correct, confirm, delete; and people."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..context import AppContext
from .widgets import clear_layout, make_card, muted, section_label


class MemoriesPage(QWidget):
    open_entry = Signal(int)

    def __init__(self, ctx: AppContext, runner, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.runner = runner
        self._current_id: int | None = None
        self._current_person: int | None = None
        self._load_token = 0

        root = QVBoxLayout(self)
        root.setContentsMargins(34, 28, 34, 32)
        root.setSpacing(12)

        titles = QVBoxLayout()
        titles.setSpacing(2)
        title = QLabel("Memory")
        title.setObjectName("PageTitle")
        subtitle = QLabel(
            "What the app believes it knows. Nothing is treated as certain until "
            "you confirm it."
        )
        subtitle.setObjectName("PageSub")
        titles.addWidget(title)
        titles.addWidget(subtitle)
        root.addLayout(titles)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_memories_tab(), "Memories")
        self.tabs.addTab(self._build_people_tab(), "People")
        root.addWidget(self.tabs, 1)

        self.tabs.currentChanged.connect(self._on_tab_changed)
        self.refresh()

    # -- memories tab --------------------------------------------------
    def _build_memories_tab(self) -> QWidget:
        page = QWidget()
        layout = QHBoxLayout(page)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(18)

        left = QWidget()
        left.setFixedWidth(330)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(8)

        self.filter = QComboBox()
        self.filter.addItem("All kinds", None)
        self.filter.addItem("Daily", "daily")
        self.filter.addItem("Long-term", "longterm")
        self.filter.addItem("Episodic", "episodic")
        left_layout.addWidget(self.filter)

        self.search = QLineEdit()
        self.search.setPlaceholderText("Search memories...")
        left_layout.addWidget(self.search)

        self.memory_list = QListWidget()
        self.memory_list.setWordWrap(True)
        left_layout.addWidget(self.memory_list, 1)
        layout.addWidget(left)

        self.memory_editor = QWidget()
        editor_layout = QVBoxLayout(self.memory_editor)
        editor_layout.setContentsMargins(0, 0, 0, 0)
        editor_layout.setSpacing(10)

        self.memory_empty = QLabel("Select a memory to review it.")
        self.memory_empty.setObjectName("Muted")
        self.memory_empty.setAlignment(Qt.AlignCenter)
        editor_layout.addWidget(self.memory_empty, 1)

        self.memory_form = QWidget()
        form = QVBoxLayout(self.memory_form)
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(8)

        form.addWidget(section_label("Memory text"))
        self.memory_text = QPlainTextEdit()
        self.memory_text.setMinimumHeight(120)
        form.addWidget(self.memory_text)

        row = QHBoxLayout()
        kind_box = QVBoxLayout()
        kind_box.addWidget(section_label("Kind"))
        self.kind_combo = QComboBox()
        self.kind_combo.addItem("Daily", "daily")
        self.kind_combo.addItem("Long-term", "longterm")
        self.kind_combo.addItem("Episodic", "episodic")
        kind_box.addWidget(self.kind_combo)
        row.addLayout(kind_box)

        status_box = QVBoxLayout()
        status_box.addWidget(section_label("Certainty"))
        self.status_combo = QComboBox()
        self.status_combo.addItem("Inferred (unconfirmed)", "inferred")
        self.status_combo.addItem("Confirmed by me", "confirmed")
        status_box.addWidget(self.status_combo)
        row.addLayout(status_box)

        confidence_box = QVBoxLayout()
        confidence_box.addWidget(section_label("Confidence"))
        self.confidence = QDoubleSpinBox()
        self.confidence.setRange(0.0, 1.0)
        self.confidence.setSingleStep(0.05)
        self.confidence.setDecimals(2)
        confidence_box.addWidget(self.confidence)
        row.addLayout(confidence_box)
        form.addLayout(row)

        self.memory_source = muted("")
        self.memory_source.setWordWrap(True)
        form.addWidget(self.memory_source)

        buttons = QHBoxLayout()
        self.open_entry_btn = QPushButton("Open source entry")
        self.open_entry_btn.setObjectName("Ghost")
        self.delete_btn = QPushButton("Delete memory")
        self.delete_btn.setObjectName("Danger")
        self.save_btn = QPushButton("Save")
        self.save_btn.setObjectName("Primary")
        buttons.addWidget(self.open_entry_btn)
        buttons.addWidget(self.delete_btn)
        buttons.addStretch(1)
        buttons.addWidget(self.save_btn)
        form.addLayout(buttons)
        form.addStretch(1)
        editor_layout.addWidget(self.memory_form, 1)
        self.memory_form.hide()

        layout.addWidget(self.memory_editor, 1)

        self._search_timer = QTimer(self)
        self._search_timer.setSingleShot(True)
        self._search_timer.setInterval(320)
        self._search_timer.timeout.connect(self._load_memories)

        self.filter.currentIndexChanged.connect(lambda _: self._load_memories())
        self.search.textChanged.connect(lambda _: self._search_timer.start())
        self.memory_list.currentItemChanged.connect(self._on_memory_selected)
        self.save_btn.clicked.connect(self._save_memory)
        self.delete_btn.clicked.connect(self._delete_memory)
        self.open_entry_btn.clicked.connect(self._open_source)
        return page

    def _load_memories(self) -> None:
        query = self.search.text().strip()
        kind = self.filter.currentData()
        self._load_token += 1
        token = self._load_token
        if query:
            self.runner.run(
                lambda: self._search_memories(query, kind),
                on_done=lambda ordered: self._show_memories(ordered, query, token),
                on_error=lambda message: self._show_memories([], query, token),
            )
            return
        memories = {
            int(memory["id"]): memory
            for memory in self.ctx.db.list_memories(kind=kind, limit=400)
        }
        ordered = sorted(
            memories.values(), key=lambda m: m.get("updated_at") or "", reverse=True
        )
        self._show_memories(ordered, "", token)

    def _search_memories(self, query: str, kind: str | None) -> list[dict]:
        memories: dict[int, dict] = {}
        try:
            for hit in self.ctx.index.search(
                query, object_types=("memory",), limit=40
            ):
                memory = self.ctx.db.get_memory(hit.object_id)
                if memory and (kind is None or memory["kind"] == kind):
                    memories[int(memory["id"])] = memory
        except Exception:
            pass
        for memory in self.ctx.db.search_memories(query, limit=60):
            if kind is None or memory["kind"] == kind:
                memories[int(memory["id"])] = memory
        return sorted(
            memories.values(), key=lambda m: m.get("updated_at") or "", reverse=True
        )

    def _show_memories(self, ordered: list[dict], query: str, token: int) -> None:
        if token != self._load_token:
            return
        self.memory_list.blockSignals(True)
        self.memory_list.clear()
        for memory in ordered:
            text = memory["text"]
            first = text if len(text) <= 90 else text[:87] + "..."
            item = QListWidgetItem(
                f"{first}\n{memory['kind']} · {memory['status']} · "
                f"{memory.get('confidence', 0):.2f}"
            )
            item.setData(Qt.UserRole, int(memory["id"]))
            item.setToolTip(text)
            self.memory_list.addItem(item)
        self.memory_list.blockSignals(False)

        if self._current_id is not None and any(
            int(m["id"]) == self._current_id for m in ordered
        ):
            self._select_memory(self._current_id)
        else:
            self._current_id = None
            self.memory_form.hide()
            self.memory_empty.show()
            self.memory_empty.setText(
                "Nothing matched that search."
                if query and not ordered
                else "Select a memory to review it."
            )

    def _select_memory(self, memory_id: int) -> None:
        for index in range(self.memory_list.count()):
            item = self.memory_list.item(index)
            if int(item.data(Qt.UserRole)) == memory_id:
                self.memory_list.blockSignals(True)
                self.memory_list.setCurrentItem(item)
                self.memory_list.blockSignals(False)
                break
        memory = self.ctx.db.get_memory(memory_id)
        if not memory:
            return
        self._current_id = memory_id
        self.memory_empty.hide()
        self.memory_form.show()
        self.memory_text.setPlainText(memory["text"])
        _set_combo(self.kind_combo, memory["kind"])
        _set_combo(self.status_combo, memory["status"])
        self.confidence.setValue(float(memory.get("confidence") or 0.0))
        source = f"Created {(memory.get('created_at') or '')[:16].replace('T', ' ')}"
        if memory.get("entry_id"):
            entry = self.ctx.db.get_entry(int(memory["entry_id"]))
            if entry:
                source += f" · from entry “{entry.get('title')}” ({entry.get('entry_date')})"
        self.memory_source.setText(source)
        self.open_entry_btn.setVisible(bool(memory.get("entry_id")))

    def _on_memory_selected(self, current, previous) -> None:
        if current is None:
            return
        self._select_memory(int(current.data(Qt.UserRole)))

    def _save_memory(self) -> None:
        if self._current_id is None:
            return
        text = self.memory_text.toPlainText().strip()
        if not text:
            QMessageBox.warning(self, "Empty memory", "A memory needs some text.")
            return
        try:
            self.ctx.db.update_memory(
                self._current_id,
                text=text,
                kind=self.kind_combo.currentData(),
                status=self.status_combo.currentData(),
                confidence=float(self.confidence.value()),
            )
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Could not save memory", str(exc))
            return
        memory_id = self._current_id
        self.runner.run(lambda: self.ctx.index.index_memory(memory_id))
        self._load_memories()
        self._select_memory(self._current_id)

    def _delete_memory(self) -> None:
        if self._current_id is None:
            return
        answer = QMessageBox.question(
            self,
            "Delete memory",
            "Delete this stored memory? The original diary entry stays.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return
        self.ctx.db.delete_memory(self._current_id)
        self._current_id = None
        self.memory_form.hide()
        self.memory_empty.show()
        self._load_memories()

    def _open_source(self) -> None:
        if self._current_id is None:
            return
        memory = self.ctx.db.get_memory(self._current_id)
        if memory and memory.get("entry_id"):
            self.open_entry.emit(int(memory["entry_id"]))

    # -- people tab ----------------------------------------------------
    def _build_people_tab(self) -> QWidget:
        page = QWidget()
        layout = QHBoxLayout(page)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(18)

        self.people_list = QListWidget()
        self.people_list.setFixedWidth(330)
        self.people_list.currentItemChanged.connect(self._on_person_selected)
        layout.addWidget(self.people_list)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(8)
        self.person_empty = QLabel(
            "People mentioned in your entries appear here. "
            "They are only names the diary extracted, not profiles."
        )
        self.person_empty.setObjectName("Muted")
        self.person_empty.setAlignment(Qt.AlignCenter)
        self.person_empty.setWordWrap(True)
        right_layout.addWidget(self.person_empty, 1)

        self.person_form = QWidget()
        person_layout = QVBoxLayout(self.person_form)
        person_layout.setContentsMargins(0, 0, 0, 0)
        person_layout.setSpacing(8)
        self.person_name = QLabel()
        self.person_name.setObjectName("PageTitle")
        person_layout.addWidget(self.person_name)
        self.person_meta = muted("")
        person_layout.addWidget(self.person_meta)
        person_layout.addWidget(section_label("Notes"))
        self.person_notes = QPlainTextEdit()
        self.person_notes.setReadOnly(True)
        self.person_notes.setMinimumHeight(90)
        person_layout.addWidget(self.person_notes)
        person_layout.addWidget(section_label("Mentioned in"))
        self.person_contexts = QVBoxLayout()
        self.person_contexts.setSpacing(4)
        person_layout.addLayout(self.person_contexts)
        person_layout.addStretch(1)
        right_layout.addWidget(self.person_form, 1)
        self.person_form.hide()
        layout.addWidget(right, 1)
        return page

    def _load_people(self) -> None:
        people = self.ctx.db.people_with_counts()
        self.people_list.blockSignals(True)
        self.people_list.clear()
        for person in people:
            item = QListWidgetItem(
                f"{person['name']}\n{person.get('entry_count', 0)} entry mention(s)"
            )
            item.setData(Qt.UserRole, int(person["id"]))
            self.people_list.addItem(item)
        self.people_list.blockSignals(False)
        if not people:
            self.person_form.hide()
            self.person_empty.show()

    def _on_person_selected(self, current, previous) -> None:
        if current is None:
            return
        person_id = int(current.data(Qt.UserRole))
        people = {int(p["id"]): p for p in self.ctx.db.list_people()}
        person = people.get(person_id)
        if not person:
            return
        self._current_person = person_id
        self.person_empty.hide()
        self.person_form.show()
        self.person_name.setText(person["name"])
        contexts = self.ctx.db.person_contexts(person_id)
        self.person_meta.setText(f"{len(contexts)} mention(s)")
        self.person_notes.setPlainText(person.get("notes") or "No notes stored.")
        clear_layout(self.person_contexts)
        for context in contexts[:20]:
            text = context.get("context") or "(mentioned)"
            label = QLabel(f"• {text}  —  {context.get('entry_date')}")
            label.setWordWrap(True)
            label.setStyleSheet("font-size: 9.5pt;")
            self.person_contexts.addWidget(label)

    # -- shared --------------------------------------------------------
    def _on_tab_changed(self, index: int) -> None:
        if index == 1:
            self._load_people()

    def refresh(self) -> None:
        self._load_memories()
        if self.tabs.currentIndex() == 1:
            self._load_people()


def _set_combo(combo: QComboBox, value: str) -> None:
    for index in range(combo.count()):
        if combo.itemData(index) == value:
            combo.setCurrentIndex(index)
            return
