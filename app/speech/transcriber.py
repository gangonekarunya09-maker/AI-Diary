"""faster-whisper speech recognition, loaded once and kept resident.

Unlike the LLM, this model is *not* governed by the idle timer.  It is
preloaded at application start and stays in memory for the whole session so
that wake-word/dictation latency stays low.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..config import Settings

log = logging.getLogger("aidairy.speech")


class TranscriptionError(RuntimeError):
    pass


@dataclass
class Segment:
    start: float
    end: float
    text: str


@dataclass
class TranscriptResult:
    text: str
    language: str | None
    language_probability: float | None
    duration: float
    segments: list[Segment] = field(default_factory=list)
    backend: str = "faster-whisper"


class Transcriber:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = threading.RLock()
        self._model = None
        self._device: str | None = None
        self._compute_type: str | None = None
        self._error: str | None = None
        self._loading = False
        self._force_cpu = False
        # Set while no load is running.  A second caller waits instead of
        # returning with no model (which used to surface as "not available").
        self._load_done = threading.Event()
        self._load_done.set()

    # -- state ---------------------------------------------------------
    @property
    def ready(self) -> bool:
        with self._lock:
            return self._model is not None

    @property
    def loading(self) -> bool:
        with self._lock:
            return self._loading

    @property
    def error(self) -> str | None:
        with self._lock:
            return self._error

    @property
    def device(self) -> str | None:
        with self._lock:
            return self._device

    @property
    def compute_type(self) -> str | None:
        with self._lock:
            return self._compute_type

    def status_text(self) -> str:
        with self._lock:
            if self._model is not None:
                return (
                    f"Whisper '{self.settings.stt_model}' resident on "
                    f"{self._device}/{self._compute_type}"
                )
            if self._loading:
                return "Loading Whisper..."
            if self._error:
                return f"Whisper unavailable: {self._error}"
            return "Whisper not loaded"

    # -- lifecycle -----------------------------------------------------
    def preload(self) -> None:
        """Load the model.  Concurrent callers wait for the in-flight load.

        Called from a worker thread at startup and again from transcription.
        Waiting here is what prevents a second caller from seeing "no model and
        no error" while the first one is still downloading/loading.
        """
        with self._lock:
            if self._model is not None:
                return
            if self._loading:
                wait = True
            else:
                wait = False
                self._loading = True
                self._error = None
                self._load_done.clear()
        if wait:
            self._load_done.wait(timeout=self.settings.stt_load_timeout_s)
            return
        try:
            model, device, compute = self._load_model()
        except Exception as exc:  # noqa: BLE001 - surface any load failure
            with self._lock:
                self._loading = False
                self._error = str(exc)
            self._load_done.set()
            return
        with self._lock:
            self._model = model
            self._device = device
            self._compute_type = compute
            self._loading = False
            self._error = None
        self._load_done.set()

    def _load_model(self):
        try:
            from faster_whisper import WhisperModel
        except Exception as exc:  # pragma: no cover
            raise TranscriptionError(
                "faster-whisper is not installed; run pip install -r requirements.txt"
            ) from exc

        device = self.settings.stt_device
        if self._force_cpu:
            device = "cpu"
        elif device == "auto":
            device = "cuda" if _cuda_available() else "cpu"
        compute = self.settings.stt_compute_type
        if device == "cuda" and compute in {"int8", "auto"}:
            compute = "float16"
        if device == "cpu" and compute == "auto":
            compute = "int8"

        attempts = [(device, compute)]
        if device == "cuda":
            attempts.append(("cpu", "int8"))

        whisper_cache = self.settings.models_dir / "whisper"
        cached = whisper_cache.is_dir() and any(whisper_cache.iterdir())
        last_error: Exception | None = None
        phases = (True, False) if cached else (False,)
        for local_only in phases:
            for candidate_device, candidate_compute in attempts:
                try:
                    model = self._construct(
                        WhisperModel,
                        candidate_device,
                        candidate_compute,
                        local_only=local_only,
                    )
                except Exception as exc:  # noqa: BLE001
                    last_error = exc
                    continue
                if candidate_device == "cuda":
                    # ctranslate2 can report a CUDA device while the cuBLAS /
                    # cuDNN DLLs are missing.  Constructing the model succeeds
                    # and inference then fails, so prove it with one tiny run.
                    try:
                        self._probe(model)
                    except Exception as exc:  # noqa: BLE001
                        last_error = exc
                        log.warning(
                            "Whisper CUDA is not usable (%s); falling back to CPU",
                            exc,
                        )
                        del model
                        continue
                return model, candidate_device, candidate_compute
        raise TranscriptionError(
            f"could not load faster-whisper model "
            f"'{self.settings.stt_model}': {last_error}"
        )

    def _probe(self, model) -> None:
        """Run a fraction of a second of silence through the model."""
        import numpy as np

        segments, _info = model.transcribe(
            np.zeros(16000, dtype=np.float32),
            beam_size=1,
            language=self.settings.stt_language or None,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        for _segment in segments:
            pass

    def _construct(
        self, model_cls, device: str, compute: str, *, local_only: bool
    ):
        """Build a Whisper model, preferring an already-downloaded copy.

        ``local_files_only`` keeps a normal launch fully offline; the caller
        retries with the network only when the weights are genuinely missing.
        """
        return model_cls(
            self.settings.stt_model,
            device=device,
            compute_type=compute,
            download_root=str(self.settings.models_dir / "whisper"),
            local_files_only=local_only,
        )

    def unload(self) -> None:
        """Release the model.  A later preload re-evaluates CUDA from scratch."""
        with self._lock:
            self._model = None
            self._device = None
            self._compute_type = None
            self._force_cpu = False

    # -- inference -----------------------------------------------------
    def transcribe(self, audio_path: str | Path) -> TranscriptResult:
        path = Path(audio_path)
        if not path.is_file():
            raise TranscriptionError(f"recording not found: {path}")

        for attempt in range(2):
            model, device = self._ensure_model()
            try:
                return self._run(model, path)
            except Exception as exc:  # noqa: BLE001
                if attempt == 0 and device == "cuda":
                    # CUDA worked at load time but failed now (driver reset, OOM,
                    # or a DLL removed).  Reload on CPU and retry once.
                    log.warning(
                        "Whisper CUDA inference failed (%s); retrying on CPU", exc
                    )
                    self.unload()
                    with self._lock:
                        self._force_cpu = True
                    continue
                raise TranscriptionError(f"transcription failed: {exc}") from exc
        raise TranscriptionError("transcription failed")  # pragma: no cover

    def _ensure_model(self):
        if not self.ready:
            self.preload()
        with self._lock:
            model = self._model
            loading = self._loading
            error = self._error
            device = self._device
        if model is None:
            if loading:
                raise TranscriptionError(
                    "the speech model is still loading; try again in a moment"
                )
            raise TranscriptionError(error or "speech model is not available")
        return model, device

    def _run(self, model, path: Path) -> TranscriptResult:
        started = time.monotonic()
        # Decode with the standard library instead of PyAV: our recorder
        # writes PCM WAV, and this keeps transcription independent of the
        # installed PyAV build (whose API has changed across releases).
        from .recorder import load_wav

        audio = load_wav(path, 16000)
        if audio.size == 0:
            raise TranscriptionError("recording is empty")
        segments_iter, info = model.transcribe(
            audio,
            beam_size=self.settings.stt_beam_size,
            language=self.settings.stt_language or None,
            vad_filter=True,
            vad_parameters={
                "min_silence_duration_ms": self.settings.vad_min_silence_ms,
                "speech_pad_ms": 200,
            },
            condition_on_previous_text=False,
        )
        segments: list[Segment] = []
        parts: list[str] = []
        for segment in segments_iter:
            text = (segment.text or "").strip()
            if not text:
                continue
            segments.append(Segment(segment.start, segment.end, text))
            parts.append(text)

        elapsed = time.monotonic() - started
        text = " ".join(parts).strip()
        duration = float(getattr(info, "duration", 0.0) or 0.0)
        return TranscriptResult(
            text=text,
            language=getattr(info, "language", None),
            language_probability=getattr(info, "language_probability", None),
            duration=duration or elapsed,
            segments=segments,
        )


def _cuda_available() -> bool:
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False
