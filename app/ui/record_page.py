"""Voice diary page: record, transcribe, organise, edit, save."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..context import AppContext
from ..memory.extraction import AnalysisResult
from ..speech.recorder import load_wav
from .theme import ACCENT
from .widgets import LevelMeter, divider, make_card, muted, scroll_page, section_label


class RecordPage(QWidget):
    entry_saved = Signal(int)

    def __init__(self, ctx: AppContext, runner, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.runner = runner
        self._state = "idle"
        self._audio_path: Path | None = None
        self._analysis: AnalysisResult | None = None
        self._transcript: str = ""
        self._job_token = 0

        scroll, _content, root = scroll_page()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

        header = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(2)
        title = QLabel("Today")
        title.setObjectName("PageTitle")
        self.date_label = QLabel(datetime.now().strftime("%A, %d %B %Y"))
        self.date_label.setObjectName("PageSub")
        titles.addWidget(title)
        titles.addWidget(self.date_label)
        header.addLayout(titles)
        header.addStretch(1)
        self.status_label = QLabel("Ready when you are.")
        self.status_label.setObjectName("Hint")
        self.status_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        header.addWidget(self.status_label)
        root.addLayout(header)

        record_card, record_layout = make_card(24)
        record_layout.setSpacing(14)
        self.timer_label = QLabel("00:00")
        self.timer_label.setObjectName("Timer")
        self.timer_label.setAlignment(Qt.AlignCenter)
        record_layout.addWidget(self.timer_label)

        self.meter = LevelMeter()
        meter_row = QHBoxLayout()
        meter_row.addStretch(1)
        meter_row.addWidget(self.meter, 3)
        meter_row.addStretch(1)
        record_layout.addLayout(meter_row)

        self.record_btn = QPushButton("Start recording")
        self.record_btn.setObjectName("Primary")
        self.pause_btn = QPushButton("Pause")
        self.pause_btn.setObjectName("Ghost")
        self.finish_btn = QPushButton("Finish")
        self.finish_btn.setObjectName("Primary")
        self.discard_btn = QPushButton("Discard")
        self.discard_btn.setObjectName("Danger")
        controls = QHBoxLayout()
        controls.addStretch(1)
        controls.addWidget(self.record_btn)
        controls.addWidget(self.pause_btn)
        controls.addWidget(self.finish_btn)
        controls.addWidget(self.discard_btn)
        controls.addStretch(1)
        record_layout.addLayout(controls)

        self.hint_label = muted(
            "Speak naturally. Nothing leaves this computer. Pause whenever you need.",
            wrap=True,
        )
        self.hint_label.setAlignment(Qt.AlignCenter)
        record_layout.addWidget(self.hint_label)
        root.addWidget(record_card)

        self.error_label = QLabel()
        self.error_label.setObjectName("Error")
        self.error_label.setWordWrap(True)
        self.error_label.hide()
        root.addWidget(self.error_label)

        # --- transcript -------------------------------------------------
        self.transcript_card, transcript_layout = make_card()
        transcript_layout.addWidget(section_label("Transcript"))
        transcript_layout.addWidget(
            muted(
                "Your exact words, kept separately from the cleaned entry. "
                "Fix a word here before organising if you like.",
                wrap=True,
            )
        )
        self.transcript_edit = QPlainTextEdit()
        self.transcript_edit.setPlaceholderText("Your words will appear here...")
        self.transcript_edit.setMinimumHeight(140)
        transcript_layout.addWidget(self.transcript_edit)
        transcript_row = QHBoxLayout()
        self.vad_label = muted("")
        transcript_row.addWidget(self.vad_label)
        transcript_row.addStretch(1)
        self.retry_btn = QPushButton("Retry transcription")
        self.retry_btn.setObjectName("Ghost")
        self.retry_btn.hide()
        self.organise_btn = QPushButton("Organise entry")
        self.organise_btn.setObjectName("Primary")
        transcript_row.addWidget(self.retry_btn)
        transcript_row.addWidget(self.organise_btn)
        transcript_layout.addLayout(transcript_row)
        self.transcript_card.hide()
        root.addWidget(self.transcript_card)

        # --- cleaned entry ---------------------------------------------
        self.entry_card, entry_layout = make_card()
        entry_layout.addWidget(section_label("Diary entry"))
        self.entry_title = QLineEdit()
        self.entry_title.setPlaceholderText("Title")
        entry_layout.addWidget(self.entry_title)

        mood_row = QHBoxLayout()
        mood_row.addWidget(muted("Mood"))
        self.mood_edit = QLineEdit()
        self.mood_edit.setPlaceholderText("e.g. tired but hopeful")
        mood_row.addWidget(self.mood_edit, 2)
        self.mood_note = muted("")
        mood_row.addWidget(self.mood_note, 1)
        entry_layout.addLayout(mood_row)

        self.entry_edit = QPlainTextEdit()
        self.entry_edit.setMinimumHeight(230)
        entry_layout.addWidget(self.entry_edit)

        self.insights_label = QLabel()
        self.insights_label.setWordWrap(True)
        self.insights_label.setObjectName("Muted")
        self.insights_label.hide()
        entry_layout.addWidget(self.insights_label)

        self.source_label = QLabel()
        self.source_label.setObjectName("Warning")
        self.source_label.setWordWrap(True)
        self.source_label.hide()
        entry_layout.addWidget(self.source_label)

        save_row = QHBoxLayout()
        save_row.addStretch(1)
        self.save_btn = QPushButton("Save entry")
        self.save_btn.setObjectName("Primary")
        self.cancel_entry_btn = QPushButton("Discard")
        self.cancel_entry_btn.setObjectName("Danger")
        save_row.addWidget(self.cancel_entry_btn)
        save_row.addWidget(self.save_btn)
        entry_layout.addLayout(save_row)
        self.entry_card.hide()
        root.addWidget(self.entry_card)
        root.addStretch(1)

        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._tick)

        self.record_btn.clicked.connect(self._start)
        self.pause_btn.clicked.connect(self._toggle_pause)
        self.finish_btn.clicked.connect(self._finish)
        self.discard_btn.clicked.connect(self._discard)
        self.organise_btn.clicked.connect(self._organise)
        self.retry_btn.clicked.connect(self._retry)
        self.save_btn.clicked.connect(self._save)
        self.cancel_entry_btn.clicked.connect(self._discard)
        self.mood_edit.textChanged.connect(self._update_mood_note)
        self.transcript_edit.textChanged.connect(self._apply_state)
        self._apply_state()

    # -- state ---------------------------------------------------------
    def _apply_state(self) -> None:
        state = self._state
        recording = state == "recording"
        paused = state == "paused"
        idle = state == "idle"
        self.record_btn.setEnabled(idle)
        self.pause_btn.setEnabled(recording or paused)
        self.finish_btn.setEnabled(recording or paused)
        self.discard_btn.setEnabled(not idle and state != "saving")
        self.cancel_entry_btn.setEnabled(state != "saving")
        self.pause_btn.setText("Resume" if paused else "Pause")
        self.record_btn.setText("Start recording" if idle else "Recording")
        self.organise_btn.setEnabled(state in {"transcribed", "failed"} and bool(
            self.transcript_edit.toPlainText().strip()
        ))

    def _set_status(self, text: str) -> None:
        self.status_label.setText(text)

    def _show_error(self, message: str) -> None:
        self.error_label.setText(message)
        self.error_label.show()

    def _clear_error(self) -> None:
        self.error_label.hide()

    # -- recording -----------------------------------------------------
    def _start(self) -> None:
        self._clear_error()
        if not self.ctx.recorder.available:
            self._show_error(self.ctx.recorder.error or "microphone unavailable")
            return
        try:
            self.ctx.recorder.start()
        except Exception as exc:  # noqa: BLE001
            self._show_error(str(exc))
            return
        self._state = "recording"
        self._audio_path = None
        self._analysis = None
        self._transcript = ""
        self._job_token += 1
        self.transcript_card.hide()
        self.entry_card.hide()
        self.transcript_edit.clear()
        self.entry_edit.clear()
        self.entry_title.clear()
        self.mood_edit.clear()
        self.source_label.hide()
        self.insights_label.hide()
        self._timer.start()
        self._set_status("Listening...")
        self._apply_state()

    def _toggle_pause(self) -> None:
        if self._state == "recording":
            self.ctx.recorder.pause()
            self._state = "paused"
            self._set_status("Paused.")
            self.meter.set_level(0.0)
        elif self._state == "paused":
            self.ctx.recorder.resume()
            self._state = "recording"
            self._set_status("Listening...")
        self._apply_state()

    def _finish(self) -> None:
        if self._state not in {"recording", "paused"}:
            return
        path = self.ctx.recorder.finish()
        self._timer.stop()
        self.meter.set_level(0.0)
        if path is None:
            self._state = "idle"
            self._set_status("Nothing was captured.")
            self._apply_state()
            return
        self._audio_path = path
        self._state = "transcribing"
        self._set_status("Transcribing on this computer...")
        self._apply_state()
        self._transcribe(path)

    def _retry(self) -> None:
        if self._audio_path and self._audio_path.is_file():
            self._state = "transcribing"
            self._clear_error()
            self._set_status("Transcribing on this computer...")
            self._apply_state()
            self._transcribe(self._audio_path)

    def _transcribe(self, path: Path) -> None:
        token = self._job_token

        def work():
            audio = load_wav(path, self.ctx.settings.sample_rate)
            vad = self.ctx.vad.analyse(audio)
            result = self.ctx.transcriber.transcribe(path)
            return result, vad

        self.runner.run(
            work,
            on_done=lambda payload: self._on_transcribed(payload, token),
            on_error=lambda message: self._on_transcribe_error(message, token),
        )

    def _on_transcribed(self, payload, token: int) -> None:
        if token != self._job_token:
            return
        result, vad = payload
        self._transcript = result.text
        self.transcript_edit.setPlainText(result.text)
        self.transcript_card.show()
        self.retry_btn.hide()
        self.vad_label.setText(
            f"{result.duration:.1f}s audio · {vad.backend} VAD: "
            f"{vad.speech_ratio * 100:.0f}% speech"
        )
        if result.text.strip():
            self._state = "transcribed"
            self._set_status("Transcribed. Organise it when you're ready.")
        else:
            self._state = "failed"
            self._set_status("No speech detected.")
            self.retry_btn.show()
            self._show_error(
                "No speech was recognised. You can retry, or type what you meant "
                "in the transcript box and organise it."
            )
        self._apply_state()

    def _on_transcribe_error(self, message: str, token: int) -> None:
        if token != self._job_token:
            return
        self._state = "failed"
        self._show_error(f"Transcription failed: {message}")
        self.retry_btn.show()
        self.transcript_card.show()
        self._set_status("Transcription failed.")
        self._apply_state()

    # -- organisation --------------------------------------------------
    def _organise(self) -> None:
        transcript = self.transcript_edit.toPlainText().strip()
        if not transcript:
            self._show_error("Add some words before organising the entry.")
            return
        self._clear_error()
        self.organise_btn.setEnabled(False)
        self._set_status("Organising with the local model...")
        token = self._job_token
        self.runner.run(
            lambda: self.ctx.diary.organize(transcript),
            on_done=lambda analysis: self._on_organised(analysis, token),
            on_error=lambda message: self._on_organise_error(message, token),
        )

    def _on_organised(self, analysis: AnalysisResult, token: int) -> None:
        if token != self._job_token:
            return
        self._analysis = analysis
        self._transcript = self.transcript_edit.toPlainText().strip()
        self.entry_title.setText(analysis.title)
        self.entry_edit.setPlainText(analysis.entry_text)
        self.mood_edit.setText(analysis.mood or "")
        self._update_mood_note()
        self._render_insights(analysis)
        if analysis.source == "rules":
            self.source_label.setText(
                "Organised with rule-based cleanup, not the language model. "
                + (f"Reason: {analysis.warning}" if analysis.warning else "")
            )
            self.source_label.show()
        else:
            self.source_label.hide()
        self.entry_card.show()
        self._state = "ready"
        self._set_status("Edit anything you like, then save.")
        self._apply_state()

    def _on_organise_error(self, message: str, token: int) -> None:
        if token != self._job_token:
            return
        self._show_error(f"Could not organise the entry: {message}")
        self._set_status("Ready to try again.")
        self.organise_btn.setEnabled(True)
        self._apply_state()

    def _render_insights(self, analysis: AnalysisResult) -> None:
        lines: list[str] = []
        if analysis.people:
            names = ", ".join(
                f"{p.name} ({p.context})" if p.context else p.name
                for p in analysis.people
            )
            lines.append(f"People: {names}")
        if analysis.events:
            lines.append("Events: " + "; ".join(analysis.events))
        if analysis.thoughts:
            lines.append("Thoughts: " + "; ".join(analysis.thoughts))
        if analysis.followups:
            lines.append("Could revisit: " + "; ".join(analysis.followups))
        if analysis.emotions:
            emotions = ", ".join(
                f"{e.label}" + (f" {e.confidence:.0%}" if e.confidence else "")
                for e in analysis.emotions
            )
            lines.append(f"Emotions (inferred): {emotions}")
        if lines:
            self.insights_label.setText("\n".join(lines))
            self.insights_label.show()
        else:
            self.insights_label.hide()

    def _update_mood_note(self) -> None:
        text = self.mood_edit.text().strip()
        if not text:
            self.mood_note.setText("")
            return
        if self._analysis and self._analysis.mood == text:
            confidence = self._analysis.mood_confidence
            if confidence is not None:
                self.mood_note.setText(f"inferred · {confidence:.0%} confidence")
                return
        self.mood_note.setText("set by you")

    # -- save / discard ------------------------------------------------
    def _save(self) -> None:
        if self._analysis is None:
            return
        text = self.entry_edit.toPlainText().strip()
        if not text:
            self._show_error("The diary entry is empty.")
            return
        analysis = self._analysis
        analysis.entry_text = text
        analysis.title = self.entry_title.text().strip() or analysis.title
        mood = self.mood_edit.text().strip()
        if mood != (analysis.mood or ""):
            analysis.mood = mood or None
            analysis.mood_confidence = None
        transcript = self._transcript or self.transcript_edit.toPlainText().strip()
        audio = str(self._audio_path) if self._audio_path else None
        token = self._job_token
        self._state = "saving"
        self.save_btn.setEnabled(False)
        self._apply_state()
        self._set_status("Saving...")
        self.runner.run(
            lambda: self.ctx.diary.save(transcript, analysis, audio_path=audio),
            on_done=lambda entry_id: self._on_saved(entry_id, token),
            on_error=lambda message: self._on_save_error(message, token),
        )

    def _on_saved(self, entry_id: int, token: int) -> None:
        if token != self._job_token:
            return
        self._reset()
        self.entry_saved.emit(entry_id)

    def _on_save_error(self, message: str, token: int) -> None:
        if token != self._job_token:
            return
        self._state = "ready"
        self.save_btn.setEnabled(True)
        self._apply_state()
        self._show_error(f"Could not save the entry: {message}")

    def _discard(self) -> None:
        if self.ctx.recorder.is_recording:
            self.ctx.recorder.cancel()
        if self._audio_path and self._audio_path.is_file():
            try:
                self._audio_path.unlink()
            except OSError:
                pass
        self._reset()

    def _reset(self) -> None:
        self._job_token += 1
        self._state = "idle"
        self._audio_path = None
        self._analysis = None
        self._transcript = ""
        self._timer.stop()
        self.timer_label.setText("00:00")
        self.meter.set_level(0.0)
        self.transcript_edit.clear()
        self.entry_edit.clear()
        self.entry_title.clear()
        self.mood_edit.clear()
        self.mood_note.setText("")
        self.vad_label.setText("")
        self.transcript_card.hide()
        self.entry_card.hide()
        self.retry_btn.hide()
        self.source_label.hide()
        self.insights_label.hide()
        self._clear_error()
        self._set_status("Ready when you are.")
        self._apply_state()

    def _tick(self) -> None:
        seconds = int(self.ctx.recorder.elapsed)
        self.timer_label.setText(f"{seconds // 60:02d}:{seconds % 60:02d}")
        self.meter.set_level(self.ctx.recorder.level)

    def refresh_date(self) -> None:
        self.date_label.setText(datetime.now().strftime("%A, %d %B %Y"))
