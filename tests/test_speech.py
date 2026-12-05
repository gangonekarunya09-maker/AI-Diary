import json
import threading
import time
import wave
from pathlib import Path

import numpy as np
import pytest

from app.config import Settings
from app.speech.recorder import load_wav
from app.speech.transcriber import Transcriber, TranscriptionError
from app.speech.vad import VoiceActivityDetector


def test_settings_round_trip_and_unknown_keys(tmp_path: Path):
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps({"llm_ctx": 2048, "not_a_field": "ignored", "stt_model": "base"}),
        encoding="utf-8",
    )
    settings = Settings.load(path)
    assert settings.llm_ctx == 2048
    assert settings.stt_model == "base"
    assert not hasattr(settings, "not_a_field")

    settings.llm_ctx = 3072
    settings.save(path)
    again = Settings.load(path)
    assert again.llm_ctx == 3072


def test_environment_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    home = tmp_path / "custom-home"
    monkeypatch.setenv("AIDIARY_HOME", str(home))
    monkeypatch.setenv("AIDIARY_LLM_IDLE_SECONDS", "42")
    monkeypatch.setenv("AIDIARY_STT_MODEL", "base")
    settings = Settings.load(tmp_path / "absent.json")
    assert settings.home_dir == home.resolve()
    assert settings.llm_idle_timeout_s == 42
    assert settings.stt_model == "base"
    assert settings.db_path.parent == home.resolve()


def test_load_wav_resamples_to_mono_float(tmp_path: Path):
    path = tmp_path / "sample.wav"
    rate = 22050
    samples = (np.sin(np.linspace(0, 40, rate)) * 0.5 * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(samples.tobytes())

    audio = load_wav(path, 16000)
    assert audio.dtype == np.float32
    assert abs(audio.size - 16000) <= 2
    assert float(np.max(np.abs(audio))) <= 1.0


def test_concurrent_preload_waits_for_inflight_load(settings, monkeypatch):
    transcriber = Transcriber(settings)
    started = threading.Event()
    release = threading.Event()

    def slow_load():
        started.set()
        release.wait(5)
        return object(), "cpu", "int8"

    monkeypatch.setattr(transcriber, "_load_model", slow_load)
    first = threading.Thread(target=transcriber.preload)
    first.start()
    assert started.wait(2)

    second = threading.Thread(target=transcriber.preload)
    second.start()
    time.sleep(0.1)
    assert second.is_alive(), "second caller should wait, not return without a model"

    release.set()
    first.join(2)
    second.join(2)
    assert transcriber.ready
    assert transcriber.error is None


def test_transcribe_explains_a_still_running_load(settings, tmp_path):
    settings.stt_load_timeout_s = 0
    transcriber = Transcriber(settings)
    transcriber._loading = True
    transcriber._load_done.clear()
    recording = tmp_path / "fake.wav"
    recording.write_bytes(b"RIFF")
    with pytest.raises(TranscriptionError, match="still loading"):
        transcriber.transcribe(recording)


def test_cuda_probe_failure_falls_back_to_cpu(settings, monkeypatch):
    import app.speech.transcriber as module

    transcriber = module.Transcriber(settings)
    settings.stt_device = "auto"
    calls: list[str] = []

    class FakeModel:
        def __init__(self, device: str) -> None:
            self.device = device

        def transcribe(self, *args, **kwargs):
            if self.device == "cuda":
                raise RuntimeError("Library cublas64_12.dll is not found")
            return iter(()), object()

    def fake_construct(cls, device, compute, *, local_only):
        calls.append(device)
        return FakeModel(device)

    monkeypatch.setattr(module, "_cuda_available", lambda: True)
    monkeypatch.setattr(transcriber, "_construct", fake_construct)

    _model, device, _compute = transcriber._load_model()
    assert calls[:2] == ["cuda", "cpu"]
    assert device == "cpu"


def test_vad_silence_has_no_speech(settings):
    detector = VoiceActivityDetector(settings)
    silence = np.zeros(settings.sample_rate * 2, dtype=np.float32)
    result = detector.analyse(silence)
    assert result.total_seconds == pytest.approx(2.0, abs=0.01)
    assert result.speech_seconds == 0.0
    assert result.has_speech is False


def test_vad_uses_silero_when_asset_present(settings):
    pytest.importorskip("onnxruntime")
    detector = VoiceActivityDetector(settings)
    if detector.backend != "silero":
        pytest.skip("Silero ONNX asset is not bundled with this faster-whisper build")
    assert detector.analyse(np.zeros(settings.sample_rate, dtype=np.float32)).backend == (
        "silero"
    )
