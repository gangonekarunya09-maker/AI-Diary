"""Application context: wires storage, models, speech and domain services.

The UI receives one context object instead of constructing services itself.
Nothing expensive happens at import time; the LLM is not loaded here, Whisper
is only preloaded when the UI explicitly asks for it.
"""

from __future__ import annotations

import logging
import logging.handlers
from typing import Callable

from .backup import BackupService
from .companion import CompanionService
from .config import Settings
from .db import Database
from .diary import DiaryService
from .llm import LlamaServerManager
from .memory.embeddings import Embedder, MemoryIndex
from .memory.extraction import DiaryAnalyzer
from .memory.retrieval import Retriever
from .speech import Recorder, Transcriber, VoiceActivityDetector

log = logging.getLogger("aidairy")


def setup_logging(settings: Settings) -> None:
    settings.logs_dir.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    if getattr(root, "_aidairy_configured", False):
        return
    root.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
    )
    file_handler = logging.handlers.RotatingFileHandler(
        settings.logs_dir / "app.log",
        maxBytes=2_000_000,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    root.addHandler(console)
    root._aidairy_configured = True  # type: ignore[attr-defined]


class AppContext:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.settings.ensure_dirs()
        setup_logging(settings)

        self._event_listeners: list[Callable[[str, str], None]] = []

        self.db = Database(settings.db_path)
        self.llm = LlamaServerManager(settings, on_event=self._llm_event)
        self.llm.start()

        self.embedder = Embedder(settings)
        self.index = MemoryIndex(self.db, self.embedder)
        self.retriever = Retriever(self.db, self.index, self.embedder, settings)
        self.analyzer = DiaryAnalyzer(self.llm, settings)
        self.diary = DiaryService(self.db, self.analyzer, self.index, settings)
        self.companion = CompanionService(
            self.db, self.llm, self.retriever, settings
        )

        self.transcriber = Transcriber(settings)
        self.recorder = Recorder(settings)
        self.vad = VoiceActivityDetector(settings)
        self.backup = BackupService(self.db, settings)

        self._closed = False

    # -- events --------------------------------------------------------
    def add_event_listener(self, listener: Callable[[str, str], None]) -> None:
        self._event_listeners.append(listener)

    def _llm_event(self, level: str, message: str) -> None:
        log.log(logging.ERROR if level == "error" else logging.INFO, message)
        for listener in list(self._event_listeners):
            try:
                listener(level, message)
            except Exception:
                pass

    # -- lifecycle -----------------------------------------------------
    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.llm.stop()
        except Exception:
            log.exception("failed to stop the model server")
        try:
            self.transcriber.unload()
        except Exception:
            pass
        try:
            self.db.close()
        except Exception:
            log.exception("failed to close the database")

    def close_database(self) -> None:
        """Used by restore: release the file before it is replaced."""
        self.db.close()

    def stats(self) -> dict:
        return self.db.stats()
