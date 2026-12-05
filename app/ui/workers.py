"""Background work: blocking model/audio calls must never touch the UI thread."""

from __future__ import annotations

import logging
import traceback
from typing import Callable

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal

log = logging.getLogger("aidairy.ui")


class WorkerSignals(QObject):
    """Signals are created in the UI thread, so deliveries are queued back to it."""

    finished = Signal(int, object)
    failed = Signal(int, str)
    delta = Signal(int, str)


class Worker(QRunnable):
    def __init__(
        self, task_id: int, fn: Callable, *, with_delta: bool = False
    ) -> None:
        super().__init__()
        self.task_id = task_id
        self.fn = fn
        self.with_delta = with_delta
        self.signals = WorkerSignals()
        self.setAutoDelete(True)

    def run(self) -> None:  # noqa: D401 - QRunnable entry point
        try:
            if self.with_delta:
                result = self.fn(
                    lambda piece: self.signals.delta.emit(self.task_id, piece)
                )
            else:
                result = self.fn()
            self.signals.finished.emit(self.task_id, result)
        except Exception as exc:  # noqa: BLE001 - reported to the UI
            log.error("background task failed: %s\n%s", exc, traceback.format_exc())
            self.signals.failed.emit(self.task_id, str(exc))


class TaskRunner(QObject):
    """Runs blocking work and delivers callbacks on the UI thread."""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.pool = QThreadPool()
        self.pool.setMaxThreadCount(
            max(2, min(4, QThreadPool.globalInstance().maxThreadCount()))
        )
        self._active: list[Worker] = []
        self._callbacks: dict[int, tuple[Worker, Callable | None, Callable | None, Callable | None]] = {}
        self._next_id = 1

    def run(
        self,
        fn: Callable,
        *,
        on_done: Callable[[object], None] | None = None,
        on_error: Callable[[str], None] | None = None,
        on_delta: Callable[[str], None] | None = None,
        with_delta: bool = False,
    ) -> None:
        task_id = self._next_id
        self._next_id += 1
        worker = Worker(task_id, fn, with_delta=with_delta)
        self._active.append(worker)
        self._callbacks[task_id] = (worker, on_done, on_error, on_delta)
        worker.signals.finished.connect(self._on_finished)
        worker.signals.failed.connect(self._on_failed)
        worker.signals.delta.connect(self._on_delta)
        self.pool.start(worker)

    def _release(self, task_id: int) -> tuple:
        entry = self._callbacks.pop(task_id, None)
        if entry is None:
            return (None, None, None, None)
        worker = entry[0]
        try:
            self._active.remove(worker)
        except ValueError:
            pass
        return entry

    def _on_finished(self, task_id: int, result: object) -> None:
        _, on_done, _, _ = self._release(task_id)
        if on_done is not None:
            on_done(result)

    def _on_failed(self, task_id: int, message: str) -> None:
        _, _, on_error, _ = self._release(task_id)
        if on_error is not None:
            on_error(message)

    def _on_delta(self, task_id: int, piece: str) -> None:
        entry = self._callbacks.get(task_id)
        if entry is not None and entry[3] is not None:
            entry[3](piece)

    def wait(self, timeout_ms: int = 3000) -> None:
        self.pool.waitForDone(timeout_ms)
