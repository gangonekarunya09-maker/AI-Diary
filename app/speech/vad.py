"""Voice activity detection.

Silero VAD is used when its ONNX asset is available (it ships inside the
``faster-whisper`` package).  A small energy detector is kept as an explicit,
labelled fallback so the recorder still works if ONNX Runtime is missing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import Settings


@dataclass
class VadResult:
    speech_seconds: float
    total_seconds: float
    backend: str
    threshold: float

    @property
    def speech_ratio(self) -> float:
        if self.total_seconds <= 0:
            return 0.0
        return self.speech_seconds / self.total_seconds

    @property
    def has_speech(self) -> bool:
        return self.speech_seconds >= 0.3


class VoiceActivityDetector:
    """Chunked Silero VAD with a documented energy fallback."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._session = None
        self._input_names: set[str] = set()
        self._variant = ""
        self.backend = "energy"
        self._load()

    def _load(self) -> None:
        try:
            import onnxruntime as ort
        except Exception:
            return
        asset = _silero_asset()
        if asset is None:
            return
        try:
            options = ort.SessionOptions()
            options.inter_op_num_threads = 1
            options.intra_op_num_threads = 1
            options.log_severity_level = 3
            session = ort.InferenceSession(
                str(asset), sess_options=options, providers=["CPUExecutionProvider"]
            )
            names = {i.name for i in session.get_inputs()}
            if "input" not in names:
                return
            # Silero v4 exposes a single ``state`` tensor; v5/v6 expose ``h``/``c``.
            if "state" in names:
                self._variant = "v4"
            elif {"h", "c"} <= names:
                self._variant = "v5"
            else:
                return
            self._session = session
            self._input_names = names
            self.backend = "silero"
        except Exception:
            self._session = None
            self.backend = "energy"

    def analyse(self, audio: np.ndarray, sample_rate: int | None = None) -> VadResult:
        rate = sample_rate or self.settings.sample_rate
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        total = len(audio) / float(rate) if rate else 0.0
        if audio.size == 0:
            return VadResult(0.0, 0.0, self.backend, self.settings.vad_threshold)
        if self._session is not None:
            try:
                seconds = self._silero_speech_seconds(audio)
                return VadResult(
                    seconds, total, "silero", self.settings.vad_threshold
                )
            except Exception:
                self._session = None
                self.backend = "energy"
        return VadResult(
            self._energy_speech_seconds(audio, rate),
            total,
            "energy",
            self.settings.vad_threshold,
        )

    # -- backends ------------------------------------------------------
    def _silero_speech_seconds(self, audio: np.ndarray) -> float:
        assert self._session is not None
        chunk = 512
        rate = self.settings.sample_rate
        threshold = self.settings.vad_threshold
        if self._variant == "v4":
            state = np.zeros((2, 1, 128), dtype=np.float32)
            speech_chunks = 0
            chunks = 0
            for start in range(0, len(audio) - chunk + 1, chunk):
                block = audio[start : start + chunk].reshape(1, -1)
                feeds = {"input": block, "state": state}
                if "sr" in self._input_names:
                    feeds["sr"] = np.array(rate, dtype=np.int64)
                outputs = self._session.run(None, feeds)
                prob = float(np.asarray(outputs[0]).reshape(-1)[0])
                if len(outputs) > 1:
                    state = np.asarray(outputs[1], dtype=np.float32)
                if prob >= threshold:
                    speech_chunks += 1
                chunks += 1
            return speech_chunks * chunk / float(rate) if chunks else 0.0

        # v5/v6: each step is 64 samples of context followed by 512 new samples.
        context_size = 64
        h = np.zeros((1, 1, 128), dtype=np.float32)
        c = np.zeros((1, 1, 128), dtype=np.float32)
        context = np.zeros((1, context_size), dtype=np.float32)
        speech_chunks = 0
        chunks = 0
        for start in range(0, len(audio) - chunk + 1, chunk):
            block = audio[start : start + chunk].reshape(1, -1)
            model_input = np.concatenate([context, block], axis=1).astype(np.float32)
            feeds = {"input": model_input, "h": h, "c": c}
            if "sr" in self._input_names:
                feeds["sr"] = np.array(rate, dtype=np.int64)
            outputs = self._session.run(None, feeds)
            prob = float(np.asarray(outputs[0]).reshape(-1)[0])
            if len(outputs) > 2:
                h = np.asarray(outputs[1], dtype=np.float32)
                c = np.asarray(outputs[2], dtype=np.float32)
            context = block[:, -context_size:].astype(np.float32)
            if prob >= threshold:
                speech_chunks += 1
            chunks += 1
        return speech_chunks * chunk / float(rate) if chunks else 0.0

    def _energy_speech_seconds(self, audio: np.ndarray, rate: int) -> float:
        frame = max(1, int(rate * 0.03))
        hop = frame
        energies = []
        for start in range(0, len(audio) - frame + 1, hop):
            block = audio[start : start + frame]
            energies.append(float(np.sqrt(np.mean(np.square(block)))))
        if not energies:
            return 0.0
        noise = float(np.percentile(energies, 20))
        peak = float(np.percentile(energies, 95))
        threshold = max(0.004, noise * 2.5, peak * 0.12)
        voiced = sum(1 for e in energies if e >= threshold)
        return voiced * hop / float(rate)


def _silero_asset() -> Path | None:
    try:
        import faster_whisper  # type: ignore

        assets = Path(faster_whisper.__file__).parent / "assets"
        for name in ("silero_vad_v6.onnx", "silero_vad_v5.onnx", "silero_vad.onnx"):
            candidate = assets / name
            if candidate.is_file():
                return candidate
    except Exception:
        pass
    return None


def rms(audio: np.ndarray) -> float:
    if audio.size == 0:
        return 0.0
    return float(math.sqrt(float(np.mean(np.square(audio)))))
