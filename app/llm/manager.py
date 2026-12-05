"""Lazy, idle-unloading manager for a local llama.cpp server.

Lifecycle (deliberately mirrors the observed Nixi architecture):

* nothing is loaded at application start;
* the first request that needs the model spawns ``llama-server.exe``;
* every request touches an activity timestamp and reuses the same process;
* a watchdog stops the server after ``idle_timeout_s`` of *genuine* inactivity;
* a request in flight blocks the unload (busy counter);
* the server is a child process assigned to a Windows job object with
  kill-on-close, so it cannot outlive the application;
* switching models stops the old server before starting the new one.

The manager knows nothing about diaries, memories or the UI.  It only exposes
``ensure_loaded``, ``chat``, ``stream_chat``, ``switch_model``, ``stop`` and
``status``.
"""

from __future__ import annotations

import ctypes
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator, Sequence

from ..config import Settings
from . import client as llama_http
from .client import ChatMessage, LlamaHTTPError


class ModelNotConfigured(RuntimeError):
    """No llama-server binary or no GGUF model file could be resolved."""


class ModelError(RuntimeError):
    """The server could not be started, or died while running."""


# ---------------------------------------------------------------------------
# Windows job object: kill the child when the app dies, even on a crash.
# ---------------------------------------------------------------------------

_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
_PROCESS_SET_QUOTA = 0x0100
_PROCESS_TERMINATE = 0x0001
_BELOW_NORMAL_PRIORITY_CLASS = 0x00004000


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", ctypes.c_uint32),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", ctypes.c_uint32),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", ctypes.c_uint32),
        ("SchedulingClass", ctypes.c_uint32),
    ]


class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", _IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class _JobObject:
    """Thin, best-effort wrapper; failure simply disables the guard."""

    def __init__(self) -> None:
        self.handle = None
        if sys.platform != "win32":
            return
        try:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.CreateJobObjectW.restype = ctypes.c_void_p
            handle = kernel32.CreateJobObjectW(None, None)
            if not handle:
                return
            info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            ok = kernel32.SetInformationJobObject(
                ctypes.c_void_p(handle),
                _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                ctypes.byref(info),
                ctypes.sizeof(info),
            )
            if not ok:
                kernel32.CloseHandle(ctypes.c_void_p(handle))
                return
            self._kernel32 = kernel32
            self.handle = handle
        except (OSError, AttributeError):
            self.handle = None

    def assign(self, pid: int) -> bool:
        if not self.handle or sys.platform != "win32":
            return False
        try:
            kernel32 = self._kernel32
            kernel32.OpenProcess.restype = ctypes.c_void_p
            process = kernel32.OpenProcess(
                _PROCESS_SET_QUOTA | _PROCESS_TERMINATE, False, pid
            )
            if not process:
                return False
            try:
                return bool(
                    kernel32.AssignProcessToJobObject(
                        ctypes.c_void_p(self.handle), ctypes.c_void_p(process)
                    )
                )
            finally:
                kernel32.CloseHandle(ctypes.c_void_p(process))
        except (OSError, AttributeError):
            return False

    def close(self) -> None:
        if self.handle and sys.platform == "win32":
            try:
                self._kernel32.CloseHandle(ctypes.c_void_p(self.handle))
            except (OSError, AttributeError):
                pass
            self.handle = None


# ---------------------------------------------------------------------------


@dataclass
class GpuStatus:
    requested_layers: int
    detected: bool | None = None      # None = not verified yet
    offloaded_layers: int | None = None
    total_layers: int | None = None
    backend: str | None = None
    evidence: str | None = None

    def as_text(self) -> str:
        if self.detected is None:
            return "not verified"
        if self.detected:
            detail = ""
            if self.offloaded_layers is not None and self.total_layers:
                detail = f" ({self.offloaded_layers}/{self.total_layers} layers)"
            backend = f" via {self.backend}" if self.backend else ""
            return f"offloaded{detail}{backend}"
        if self.backend:
            return f"not verified ({self.backend} mentioned, no offload line)"
        return "not verified (no GPU offload line)"


@dataclass
class ManagerStatus:
    state: str
    model: str | None
    pid: int | None
    port: int | None
    idle_timeout_s: int
    seconds_since_use: float | None
    busy: int
    gpu: GpuStatus
    last_error: str | None = None

    def as_dict(self) -> dict:
        return {
            "state": self.state,
            "model": self.model,
            "pid": self.pid,
            "port": self.port,
            "idle_timeout_s": self.idle_timeout_s,
            "seconds_since_use": self.seconds_since_use,
            "busy": self.busy,
            "gpu": self.gpu.as_text(),
            "last_error": self.last_error,
        }


class LlamaServerManager:
    """Owns exactly one llama-server child process at a time."""

    def __init__(
        self,
        settings: Settings,
        *,
        on_event: Callable[[str, str], None] | None = None,
        command_override: Sequence[str] | None = None,
    ) -> None:
        self.settings = settings
        self._on_event = on_event or (lambda level, message: None)
        # Test seam: a fixed command template.  {port} and {model} are filled in.
        self._command_override = list(command_override) if command_override else None

        self._lock = threading.RLock()
        self._request_lock = threading.Lock()
        self._spawn_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._watchdog: threading.Thread | None = None

        self._proc: subprocess.Popen | None = None
        self._port: int | None = None
        self._model_path: Path | None = None
        self._log_handle = None
        self._busy = 0
        self._last_use: float | None = None
        self._gpu = GpuStatus(requested_layers=settings.llm_gpu_layers)
        self._last_error: str | None = None
        self._job = _JobObject()

    # -- public API ----------------------------------------------------
    @property
    def busy(self) -> int:
        with self._lock:
            return self._busy

    @property
    def loaded(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def status(self) -> ManagerStatus:
        with self._lock:
            running = self._proc is not None and self._proc.poll() is None
            if running:
                state = "busy" if self._busy else "loaded (idle)"
            else:
                state = "unloaded"
            since = None
            if self._last_use is not None:
                since = max(0.0, time.monotonic() - self._last_use)
            return ManagerStatus(
                state=state,
                model=self._model_path.name if self._model_path else None,
                pid=self._proc.pid if running else None,
                port=self._port if running else None,
                idle_timeout_s=self.settings.llm_idle_timeout_s,
                seconds_since_use=since,
                busy=self._busy,
                gpu=self._gpu,
                last_error=self._last_error,
            )

    def start(self) -> None:
        """Start the idle watchdog.  Does **not** load a model."""
        with self._lock:
            if self._watchdog and self._watchdog.is_alive():
                return
            self._stop_event.clear()
            self._watchdog = threading.Thread(
                target=self._idle_loop, name="llm-idle-watchdog", daemon=True
            )
            self._watchdog.start()
        self._on_event("info", "model manager ready (no model loaded)")

    def ensure_loaded(self) -> None:
        """Spawn the server if it is not running.  Safe to call repeatedly."""
        with self._spawn_lock:
            with self._lock:
                if self._proc is not None and self._proc.poll() is None:
                    return
                dead = self._proc
                if dead is not None:
                    self._cleanup_locked()
            if dead is not None:
                try:
                    dead.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    pass
            self._start_process()

    def chat(
        self,
        messages: Sequence[ChatMessage | dict],
        *,
        temperature: float = 0.7,
        max_tokens: int = 512,
        timeout: float | None = None,
        stop: list[str] | None = None,
    ) -> str:
        with self._activity():
            port = self._require_port()
            try:
                return llama_http.chat(
                    port,
                    messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=timeout or self.settings.llm_request_timeout_s,
                    stop=stop,
                )
            except LlamaHTTPError as exc:
                self._fail(f"chat request failed: {exc}")
                raise ModelError(str(exc)) from exc

    def stream_chat(
        self,
        messages: Sequence[ChatMessage | dict],
        *,
        temperature: float = 0.7,
        max_tokens: int = 512,
        timeout: float | None = None,
        stop: list[str] | None = None,
    ) -> Iterator[str]:
        with self._activity():
            port = self._require_port()
            try:
                yield from llama_http.stream_chat(
                    port,
                    messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=timeout or self.settings.llm_request_timeout_s,
                    stop=stop,
                )
            except LlamaHTTPError as exc:
                self._fail(f"stream request failed: {exc}")
                raise ModelError(str(exc)) from exc

    def switch_model(self, model_path: str | Path) -> None:
        """Stop the current server (if any) and select a new GGUF.

        The new model is *not* loaded until the next request, which keeps the
        "on demand" contract intact.
        """
        target = Path(model_path).expanduser()
        if not target.is_file():
            raise ModelNotConfigured(f"model file not found: {target}")
        with self._request_lock:
            self.stop_server(reason="model switch")
        with self._lock:
            self.settings.llm_model_path = str(target)
            self._gpu = GpuStatus(requested_layers=self.settings.llm_gpu_layers)
        self._on_event("info", f"model selected: {target.name} (loads on next request)")

    def stop_server(self, *, reason: str = "shutdown") -> None:
        """Terminate the child process and release its memory."""
        with self._lock:
            proc = self._detach_locked()
        if proc is None:
            return
        self._on_event("info", f"stopping llama-server ({reason})")
        _terminate_process(proc)

    def stop(self) -> None:
        self._stop_event.set()
        watchdog = self._watchdog
        if watchdog and watchdog.is_alive():
            watchdog.join(timeout=3)
        self.stop_server(reason="shutdown")
        with self._lock:
            self._job.close()
            self._cleanup_locked()

    # -- internals -----------------------------------------------------
    @contextmanager
    def _activity(self) -> Iterator[None]:
        """Mark a request as in flight and keep the idle timer fresh."""
        with self._lock:
            self._busy += 1
            self._last_use = time.monotonic()
        try:
            self.ensure_loaded()
            yield
        finally:
            with self._lock:
                self._busy = max(0, self._busy - 1)
                self._last_use = time.monotonic()

    def _require_port(self) -> int:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                raise ModelError("llama-server is not running")
            if self._port is None:
                raise ModelError("llama-server port is unknown")
            return self._port

    def _idle_loop(self) -> None:
        interval = max(1.0, min(5.0, self.settings.llm_idle_timeout_s / 4))
        while not self._stop_event.wait(interval):
            with self._lock:
                proc = self._proc
                if proc is None or proc.poll() is not None:
                    continue
                if self._busy:
                    continue
                if self._last_use is None:
                    self._last_use = time.monotonic()
                    continue
                idle_for = time.monotonic() - self._last_use
                if idle_for < self.settings.llm_idle_timeout_s:
                    continue
                minutes = self.settings.llm_idle_timeout_s / 60
                self._on_event(
                    "info", f"model idle for {minutes:.0f} min: unloading"
                )
                proc = self._detach_locked()
            if proc is not None:
                _terminate_process(proc)

    def _build_command(self, model: Path, port: int) -> list[str]:
        if self._command_override:
            return [
                part.format(port=port, model=str(model))
                for part in self._command_override
            ]
        server = self.settings.resolved_server_path()
        if server is None:
            raise ModelNotConfigured(
                "llama-server.exe not found; run scripts/fetch_models.py or set "
                "llm_server_path in config.json"
            )
        threads = self.settings.effective_threads()
        return [
            str(server),
            "-m", str(model),
            "--host", "127.0.0.1",
            "--port", str(port),
            "-c", str(self.settings.llm_ctx),
            "-ngl", str(self.settings.llm_gpu_layers),
            "-t", str(threads),
            "-np", "1",
            "-lv", "4",
            "--jinja",
            "--no-webui",
            *self.settings.llm_extra_args,
        ]

    def _start_process(self) -> None:
        """Launch the child process, then wait for readiness outside the lock.

        The state lock is only held for quick bookkeeping so that the UI can
        keep polling ``status()`` while a large model loads.
        """
        model = self.settings.resolved_model_path()
        if model is None:
            raise ModelNotConfigured(
                "no GGUF model found; put one in data/models or run "
                "scripts/fetch_models.py"
            )
        port = _free_port()
        command = self._build_command(model, port)
        self.settings.logs_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.settings.llama_log_path
        self._on_event("info", f"loading model {model.name} on port {port}")

        try:
            # Truncate per spawn: GPU detection scans this file, and stale lines
            # from a previous run must not be mistaken for the current process.
            log_handle = open(log_path, "wb", buffering=0)
        except OSError:
            log_handle = None

        creationflags = 0
        if sys.platform == "win32":
            creationflags = subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]

        try:
            proc = subprocess.Popen(
                command,
                cwd=str(model.parent),
                stdin=subprocess.DEVNULL,
                stdout=log_handle or subprocess.DEVNULL,
                stderr=subprocess.STDOUT,
                creationflags=creationflags,
            )
        except OSError as exc:
            if log_handle is not None:
                log_handle.close()
            raise ModelError(f"could not start llama-server: {exc}") from exc

        with self._lock:
            self._log_handle = log_handle
            self._proc = proc
            self._port = port
            self._model_path = model
            self._last_use = time.monotonic()
            self._gpu = GpuStatus(requested_layers=self.settings.llm_gpu_layers)

        self._job.assign(proc.pid)
        _set_below_normal_priority(proc)

        try:
            self._wait_until_ready(proc, port)
        except ModelError:
            self._abort_start(proc)
            raise

        with self._lock:
            cancelled = self._proc is not proc
            if not cancelled:
                gpu = _detect_gpu(log_path, self.settings.llm_gpu_layers)
                self._gpu = gpu
        if cancelled:
            _terminate_process(proc)
            raise ModelError("model start cancelled")
        self._on_event(
            "info",
            f"model ready: {model.name} (pid {proc.pid}, gpu: {gpu.as_text()})",
        )

    def _abort_start(self, proc: subprocess.Popen) -> None:
        with self._lock:
            if self._proc is proc:
                self._detach_locked()
        _terminate_process(proc)

    def _wait_until_ready(self, proc: subprocess.Popen, port: int) -> None:
        deadline = time.monotonic() + self.settings.llm_start_timeout_s
        while time.monotonic() < deadline:
            with self._lock:
                if self._proc is not proc:
                    raise ModelError("model start cancelled")
            if proc.poll() is not None:
                raise ModelError(
                    "llama-server exited during startup "
                    f"(code {proc.returncode}); see {self.settings.llama_log_path}"
                )
            if llama_http.health(port, timeout=1.0):
                return
            time.sleep(0.25)
        raise ModelError(
            "llama-server did not become ready in "
            f"{self.settings.llm_start_timeout_s}s; see {self.settings.llama_log_path}"
        )

    def _detach_locked(self) -> subprocess.Popen | None:
        proc = self._proc
        if proc is None:
            return None
        self._proc = None
        self._port = None
        self._gpu = GpuStatus(requested_layers=self.settings.llm_gpu_layers)
        self._close_log_locked()
        return proc

    def _cleanup_locked(self) -> None:
        self._proc = None
        self._port = None
        self._gpu = GpuStatus(requested_layers=self.settings.llm_gpu_layers)
        self._close_log_locked()

    def _close_log_locked(self) -> None:
        if self._log_handle is not None:
            try:
                self._log_handle.close()
            except OSError:
                pass
            self._log_handle = None

    def _fail(self, message: str) -> None:
        with self._lock:
            self._last_error = message
        self._on_event("error", message)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _terminate_process(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
    except OSError:
        pass


def _set_below_normal_priority(proc: subprocess.Popen) -> None:
    if sys.platform != "win32":
        return
    handle = getattr(proc, "_handle", None)
    if not handle:
        return
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.SetPriorityClass(ctypes.c_void_p(handle), _BELOW_NORMAL_PRIORITY_CLASS)
    except (OSError, AttributeError):
        pass


_GPU_PATTERNS = (
    (re.compile(r"offloaded\s+(\d+)/(\d+)\s+layers?\s+to\s+GPU", re.I), "layers"),
    (re.compile(r"offloading\s+(\d+)/(\d+)\s+layers?\s+to\s+GPU", re.I), "layers"),
)
_GPU_DEVICE_RE = re.compile(
    r"-\s+(Vulkan|CUDA)\d*\s*:\s*([^\r\n]+)", re.I
)


def _gpu_backend(tail: str) -> str | None:
    """Name the device that llama.cpp actually selected, when the log says so."""
    selected = re.search(
        r"\|\s*-\s*(Vulkan|CUDA)\d*\s*\(([^)]+)\)\s*\|", tail, re.I
    )
    if selected:
        return f"{selected.group(1).title()} ({selected.group(2).strip()})"
    devices = _GPU_DEVICE_RE.findall(tail)
    if devices:
        kind, name = devices[-1]
        return f"{kind.title()} ({name.strip()})"
    lowered = tail.lower()
    if "vulkan" in lowered:
        return "Vulkan"
    if "cuda" in lowered:
        return "CUDA"
    return None


def _detect_gpu(log_path: Path, requested: int) -> GpuStatus:
    """Read the server log and verify whether offload actually happened.

    Requesting ``-ngl 99`` is not evidence.  Only a log line that reports
    offloaded layers counts as verification.
    """
    status = GpuStatus(requested_layers=requested)
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return status
    tail = text[-200_000:]
    for pattern, _kind in _GPU_PATTERNS:
        matches = list(pattern.finditer(tail))
        if matches:
            last = matches[-1]
            status.offloaded_layers = int(last.group(1))
            status.total_layers = int(last.group(2))
            status.detected = status.offloaded_layers > 0
            status.evidence = last.group(0)
            break
    status.backend = _gpu_backend(tail)
    if status.detected is None:
        # A backend being mentioned is not evidence that layers were offloaded.
        status.detected = False
        if status.backend:
            status.evidence = (
                f"{status.backend} mentioned, but no layer-offload line was found"
            )
        else:
            status.evidence = "no GPU offload line in server log"
    return status


def status_json(manager: LlamaServerManager) -> str:
    return json.dumps(manager.status().as_dict(), indent=2)
