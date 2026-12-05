"""Settings: local model, speech, data and privacy."""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..context import AppContext
from .widgets import divider, make_card, muted, scroll_page, section_label


class SettingsPage(QWidget):
    def __init__(self, ctx: AppContext, runner, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.runner = runner

        scroll, _content, root = scroll_page()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

        title = QLabel("Settings")
        title.setObjectName("PageTitle")
        root.addWidget(title)
        root.addWidget(
            muted(
                "Everything here runs on this machine. There are no accounts and "
                "no cloud calls.",
                wrap=True,
            )
        )

        root.addWidget(self._build_model_card())
        root.addWidget(self._build_speech_card())
        root.addWidget(self._build_data_card())

        privacy = QLabel(
            "Privacy: diary text, audio, photos and memories stay in the data "
            "folder shown above. The only network use is the one-time download of "
            "model weights you explicitly start."
        )
        privacy.setObjectName("Hint")
        privacy.setWordWrap(True)
        root.addWidget(privacy)
        root.addStretch(1)

    # -- model ---------------------------------------------------------
    def _build_model_card(self) -> QWidget:
        card, layout = make_card()
        layout.addWidget(section_label("Local language model"))
        self.model_status = QLabel()
        self.model_status.setWordWrap(True)
        layout.addWidget(self.model_status)
        self.model_detail = QLabel()
        self.model_detail.setObjectName("Muted")
        self.model_detail.setWordWrap(True)
        layout.addWidget(self.model_detail)

        form = QFormLayout()
        form.setSpacing(8)
        form.setLabelAlignment(Qt.AlignRight)

        server_row = QHBoxLayout()
        self.server_path = QLineEdit(self.ctx.settings.llm_server_path)
        browse_server = QPushButton("Browse")
        browse_server.setObjectName("Ghost")
        browse_server.clicked.connect(self._browse_server)
        server_row.addWidget(self.server_path, 1)
        server_row.addWidget(browse_server)
        form.addRow("llama-server.exe", server_row)

        model_row = QHBoxLayout()
        self.model_path = QLineEdit(self.ctx.settings.llm_model_path)
        self.model_path.setPlaceholderText("empty = first .gguf in data/models")
        browse_model = QPushButton("Browse")
        browse_model.setObjectName("Ghost")
        browse_model.clicked.connect(self._browse_model)
        model_row.addWidget(self.model_path, 1)
        model_row.addWidget(browse_model)
        form.addRow("GGUF model", model_row)

        self.idle_minutes = QSpinBox()
        self.idle_minutes.setRange(1, 240)
        self.idle_minutes.setSuffix(" min")
        self.idle_minutes.setValue(max(1, self.ctx.settings.llm_idle_timeout_s // 60))
        form.addRow("Unload after", self.idle_minutes)

        self.ctx_size = QSpinBox()
        self.ctx_size.setRange(1024, 32768)
        self.ctx_size.setSingleStep(512)
        self.ctx_size.setValue(self.ctx.settings.llm_ctx)
        form.addRow("Context size", self.ctx_size)

        self.gpu_layers = QSpinBox()
        self.gpu_layers.setRange(0, 99)
        self.gpu_layers.setValue(self.ctx.settings.llm_gpu_layers)
        form.addRow("GPU layers requested", self.gpu_layers)

        self.threads = QSpinBox()
        self.threads.setRange(0, 64)
        self.threads.setValue(self.ctx.settings.llm_threads)
        self.threads.setSpecialValueText("auto")
        form.addRow("CPU threads", self.threads)
        layout.addLayout(form)

        buttons = QHBoxLayout()
        save = QPushButton("Save model settings")
        save.setObjectName("Primary")
        unload = QPushButton("Unload model now")
        unload.setObjectName("Ghost")
        test = QPushButton("Test model")
        test.setObjectName("Ghost")
        buttons.addWidget(save)
        buttons.addWidget(unload)
        buttons.addWidget(test)
        buttons.addStretch(1)
        layout.addLayout(buttons)

        self.test_output = QLabel()
        self.test_output.setObjectName("Hint")
        self.test_output.setWordWrap(True)
        self.test_output.hide()
        layout.addWidget(self.test_output)

        save.clicked.connect(self._save_model)
        unload.clicked.connect(self._unload_model)
        test.clicked.connect(self._test_model)
        self.refresh_status()
        return card

    def _save_model(self) -> None:
        settings = self.ctx.settings
        settings.llm_server_path = self.server_path.text().strip()
        settings.llm_model_path = self.model_path.text().strip()
        settings.llm_idle_timeout_s = int(self.idle_minutes.value()) * 60
        settings.llm_ctx = int(self.ctx_size.value())
        settings.llm_gpu_layers = int(self.gpu_layers.value())
        settings.llm_threads = int(self.threads.value())
        settings.save()
        self.ctx.llm.stop_server(reason="settings changed")
        self.test_output.setText("Saved. The model will reload on the next request.")
        self.test_output.show()
        self.refresh_status()

    def _browse_server(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select llama-server.exe", str(Path.home()), "Executable (*.exe);;All files (*)"
        )
        if path:
            self.server_path.setText(path)

    def _browse_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select a GGUF model",
            str(self.ctx.settings.models_dir),
            "GGUF models (*.gguf);;All files (*)",
        )
        if path:
            self.model_path.setText(path)

    def _unload_model(self) -> None:
        self.ctx.llm.stop_server(reason="manual unload")
        self.refresh_status()

    def _test_model(self) -> None:
        self.test_output.setText("Starting the model and asking for one word...")
        self.test_output.show()
        self.runner.run(
            lambda: self.ctx.llm.chat(
                [{"role": "user", "content": "Reply with the single word: ready"}],
                temperature=0.0,
                max_tokens=16,
            ),
            on_done=self._on_test_done,
            on_error=self._on_test_error,
        )

    def _on_test_done(self, reply) -> None:
        self.test_output.setText(f"Model replied: {str(reply).strip()[:200]}")
        self.test_output.show()
        self.refresh_status()

    def _on_test_error(self, message: str) -> None:
        self.test_output.setText(f"Model test failed: {message}")
        self.test_output.show()
        self.refresh_status()

    # -- speech --------------------------------------------------------
    def _build_speech_card(self) -> QWidget:
        card, layout = make_card()
        layout.addWidget(section_label("Speech recognition"))
        self.speech_status = QLabel()
        self.speech_status.setWordWrap(True)
        layout.addWidget(self.speech_status)

        form = QFormLayout()
        form.setSpacing(8)
        form.setLabelAlignment(Qt.AlignRight)

        self.stt_model = QComboBox()
        self.stt_model.setEditable(True)
        for size in ("tiny", "base", "small", "medium", "large-v3"):
            self.stt_model.addItem(size)
        self.stt_model.setCurrentText(self.ctx.settings.stt_model)
        form.addRow("Whisper model", self.stt_model)

        self.stt_device = QComboBox()
        for device in ("auto", "cpu", "cuda"):
            self.stt_device.addItem(device)
        self.stt_device.setCurrentText(self.ctx.settings.stt_device)
        form.addRow("Device", self.stt_device)

        self.stt_language = QLineEdit(self.ctx.settings.stt_language)
        self.stt_language.setPlaceholderText("empty = auto-detect")
        form.addRow("Language", self.stt_language)

        self.stt_compute = QComboBox()
        for compute in ("int8", "float16", "int8_float16", "auto"):
            self.stt_compute.addItem(compute)
        self.stt_compute.setCurrentText(self.ctx.settings.stt_compute_type)
        form.addRow("Compute type", self.stt_compute)
        layout.addLayout(form)

        buttons = QHBoxLayout()
        save = QPushButton("Save speech settings")
        save.setObjectName("Primary")
        reload_btn = QPushButton("Reload Whisper")
        reload_btn.setObjectName("Ghost")
        buttons.addWidget(save)
        buttons.addWidget(reload_btn)
        buttons.addStretch(1)
        layout.addLayout(buttons)

        save.clicked.connect(self._save_speech)
        reload_btn.clicked.connect(self._reload_whisper)
        self.refresh_speech_status()
        return card

    def _save_speech(self) -> None:
        settings = self.ctx.settings
        settings.stt_model = self.stt_model.currentText().strip() or "small"
        settings.stt_device = self.stt_device.currentText()
        settings.stt_language = self.stt_language.text().strip()
        settings.stt_compute_type = self.stt_compute.currentText()
        settings.save()
        self._reload_whisper()

    def _reload_whisper(self) -> None:
        self.ctx.transcriber.unload()
        self.speech_status.setText("Loading Whisper...")
        self.runner.run(
            self.ctx.transcriber.preload,
            on_done=lambda _: self.refresh_speech_status(),
            on_error=lambda message: self.speech_status.setText(
                f"Whisper failed to load: {message}"
            ),
        )

    # -- data ----------------------------------------------------------
    def _build_data_card(self) -> QWidget:
        card, layout = make_card()
        layout.addWidget(section_label("Your data"))
        home = QLabel(str(self.ctx.settings.home_dir))
        home.setWordWrap(True)
        home.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(home)
        self.stats_label = QLabel()
        self.stats_label.setObjectName("Muted")
        layout.addWidget(self.stats_label)
        self.refresh_stats()

        layout.addWidget(divider())
        self.include_recordings = QCheckBox(
            "Include audio recordings in the backup (larger file)"
        )
        layout.addWidget(self.include_recordings)

        buttons = QHBoxLayout()
        backup_btn = QPushButton("Back up now")
        backup_btn.setObjectName("Primary")
        restore_btn = QPushButton("Restore backup...")
        restore_btn.setObjectName("Ghost")
        open_btn = QPushButton("Open data folder")
        open_btn.setObjectName("Ghost")
        reindex_btn = QPushButton("Rebuild memory index")
        reindex_btn.setObjectName("Ghost")
        buttons.addWidget(backup_btn)
        buttons.addWidget(restore_btn)
        buttons.addWidget(open_btn)
        buttons.addWidget(reindex_btn)
        buttons.addStretch(1)
        layout.addLayout(buttons)

        backup_btn.clicked.connect(self._backup)
        restore_btn.clicked.connect(self._restore)
        open_btn.clicked.connect(self._open_data)
        reindex_btn.clicked.connect(self._reindex)
        return card

    def _reindex(self) -> None:
        self.stats_label.setText("Rebuilding the memory index...")
        self.runner.run(
            self.ctx.index.reindex_all,
            on_done=self._on_reindexed,
            on_error=lambda message: QMessageBox.critical(
                self, "Re-index failed", message
            ),
        )

    def _on_reindexed(self, count) -> None:
        self.refresh_stats()
        QMessageBox.information(
            self,
            "Memory index rebuilt",
            f"Re-indexed {count} entries and memories with the current embedding "
            "model.",
        )

    def _backup(self) -> None:
        include = self.include_recordings.isChecked()
        self.runner.run(
            lambda: self.ctx.backup.create(include_recordings=include),
            on_done=self._on_backup_done,
            on_error=lambda message: QMessageBox.critical(
                self, "Backup failed", message
            ),
        )

    def _on_backup_done(self, path) -> None:
        self.refresh_stats()
        QMessageBox.information(
            self,
            "Backup created",
            f"Saved to:\n{path}\n\nCopy this file somewhere safe.",
        )

    def _restore(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select an AI Diary backup",
            str(self.ctx.settings.backups_dir),
            "Zip archives (*.zip)",
        )
        if not path:
            return
        self.runner.run(
            lambda: self.ctx.backup.stage_restore(path),
            on_done=self._on_staged,
            on_error=lambda message: QMessageBox.critical(
                self, "Restore failed", message
            ),
        )

    def _on_staged(self, payload) -> None:
        staging, manifest = payload
        created = manifest.get("created_at", "unknown date")
        stats = manifest.get("stats", {})
        answer = QMessageBox.question(
            self,
            "Restore backup",
            "This will replace the current diary database, photos and (if present) "
            f"recordings with the backup from {created}.\n\n"
            f"Backup contains {stats.get('entries', '?')} entries and "
            f"{stats.get('photos', manifest.get('photos', '?'))} photos.\n\n"
            "The app will close so the restored data loads cleanly. Continue?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            self.ctx.backup.cleanup_staging(staging)
            return
        try:
            self.ctx.close_database()
            self.ctx.backup.apply_staged(staging)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(
                self,
                "Restore failed",
                f"{exc}\n\nThe app will close now. Open it again to continue with "
                "your existing data.",
            )
            QApplication.instance().quit()
            return
        finally:
            self.ctx.backup.cleanup_staging(staging)
        QMessageBox.information(
            self,
            "Restore complete",
            "The diary has been restored. The app will now close; open it again "
            "to use the restored data.",
        )
        QApplication.instance().quit()

    def _open_data(self) -> None:
        try:
            os.startfile(str(self.ctx.settings.home_dir))  # type: ignore[attr-defined]
        except OSError as exc:
            QMessageBox.warning(self, "Could not open folder", str(exc))

    # -- refresh -------------------------------------------------------
    def refresh_status(self) -> None:
        status = self.ctx.llm.status()
        model = self.ctx.settings.resolved_model_path()
        self.model_status.setText(
            f"State: {status.state}"
            + (f" · {status.model}" if status.model else "")
            + (" · busy" if status.busy else "")
        )
        details = [f"GPU: {status.gpu.as_text()}"]
        if status.pid:
            details.append(f"pid {status.pid} on port {status.port}")
        if status.seconds_since_use is not None:
            details.append(f"idle {status.seconds_since_use / 60:.1f} min")
        details.append(
            f"model file: {model.name if model else 'not configured'}"
        )
        details.append(f"log: {self.ctx.settings.llama_log_path}")
        self.model_detail.setText(" · ".join(details))
        if hasattr(self, "stats_label"):
            self.refresh_stats()

    def refresh_speech_status(self) -> None:
        self.speech_status.setText(self.ctx.transcriber.status_text())

    def refresh_stats(self) -> None:
        stats = self.ctx.stats()
        self.stats_label.setText(
            f"{stats['entries']} entries · {stats['memories']} memories · "
            f"{stats['people']} people · {stats['photos']} photos"
        )
