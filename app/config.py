"""Central configuration.

Every path, port, timeout and hardware assumption lives here (or in
``config.json`` next to this project).  Modules must not hard-code them.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.json"


def _env(name: str) -> str | None:
    value = os.environ.get(name)
    return value if value else None


@dataclass
class Settings:
    # --- storage -------------------------------------------------------
    home: str = str(PROJECT_ROOT / "data")

    # --- LLM (llama.cpp server) ---------------------------------------
    llm_server_path: str = str(PROJECT_ROOT / "runtime" / "llama" / "llama-server.exe")
    llm_model_path: str = ""          # empty -> first *.gguf found in models dir
    llm_port: int = 0                 # 0 -> pick a free loopback port
    llm_ctx: int = 4096
    llm_gpu_layers: int = 99          # requested offload; verified from server log
    llm_threads: int = 0              # 0 -> max(2, cpu_count // 2)
    llm_idle_timeout_s: int = 600     # 10 minutes, Nixi-style
    llm_start_timeout_s: int = 180
    llm_request_timeout_s: int = 240
    llm_extra_args: list[str] = field(default_factory=list)

    # --- speech --------------------------------------------------------
    stt_model: str = "small"          # faster-whisper size or local path
    stt_device: str = "auto"          # auto | cuda | cpu
    stt_compute_type: str = "int8"
    stt_beam_size: int = 5
    stt_language: str = "en"          # "" -> auto-detect
    stt_load_timeout_s: int = 300     # wait for a concurrent load/download
    sample_rate: int = 16000
    vad_threshold: float = 0.5
    vad_min_silence_ms: int = 500
    vad_min_speech_ms: int = 200

    # --- memory / embeddings ------------------------------------------
    embedding_backend: str = "auto"   # auto | fastembed | hash
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    max_context_memories: int = 8
    max_context_entries: int = 3
    chat_history_messages: int = 12

    # --- UI ------------------------------------------------------------
    font_family: str = "Segoe UI"
    font_size: int = 11

    # ------------------------------------------------------------------
    def __post_init__(self) -> None:
        self.home = str(Path(self.home).expanduser().resolve())

    # Derived paths -----------------------------------------------------
    @property
    def home_dir(self) -> Path:
        return Path(self.home)

    @property
    def db_path(self) -> Path:
        return self.home_dir / "diary.db"

    @property
    def photos_dir(self) -> Path:
        return self.home_dir / "photos"

    @property
    def recordings_dir(self) -> Path:
        return self.home_dir / "recordings"

    @property
    def logs_dir(self) -> Path:
        return self.home_dir / "logs"

    @property
    def models_dir(self) -> Path:
        return self.home_dir / "models"

    @property
    def backups_dir(self) -> Path:
        return self.home_dir / "backups"

    @property
    def cache_dir(self) -> Path:
        return self.home_dir / "cache"

    @property
    def llama_log_path(self) -> Path:
        return self.logs_dir / "llama-server.log"

    def ensure_dirs(self) -> None:
        for path in (
            self.home_dir,
            self.photos_dir,
            self.recordings_dir,
            self.logs_dir,
            self.models_dir,
            self.backups_dir,
            self.cache_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    # Model / binary resolution ----------------------------------------
    def resolved_server_path(self) -> Path | None:
        candidate = Path(self.llm_server_path).expanduser()
        if candidate.is_file():
            return candidate
        return None

    def resolved_model_path(self) -> Path | None:
        if self.llm_model_path:
            candidate = Path(self.llm_model_path).expanduser()
            if candidate.is_file():
                return candidate
            return None
        for directory in (self.models_dir, PROJECT_ROOT / "runtime" / "models"):
            if not directory.is_dir():
                continue
            found = sorted(directory.glob("*.gguf"))
            if found:
                return found[0]
        return None

    def effective_threads(self) -> int:
        if self.llm_threads > 0:
            return self.llm_threads
        return max(2, (os.cpu_count() or 4) // 2)

    # Persistence -------------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: Path | None = None) -> Path:
        target = path or CONFIG_PATH
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Path | None = None) -> "Settings":
        source = path or CONFIG_PATH
        data: dict = {}
        if source.is_file():
            try:
                data = json.loads(source.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                data = {}
        known = {f.name for f in fields(cls)}
        clean = {k: v for k, v in data.items() if k in known}
        settings = cls(**clean)

        # Environment overrides (documented in RESOURCES.md).
        if home := _env("AIDIARY_HOME"):
            settings.home = str(Path(home).expanduser().resolve())
        if server := _env("AIDIARY_LLM_SERVER"):
            settings.llm_server_path = server
        if model := _env("AIDIARY_LLM_MODEL"):
            settings.llm_model_path = model
        if idle := _env("AIDIARY_LLM_IDLE_SECONDS"):
            try:
                settings.llm_idle_timeout_s = int(idle)
            except ValueError:
                pass
        if stt := _env("AIDIARY_STT_MODEL"):
            settings.stt_model = stt

        settings.ensure_dirs()
        return settings


def load_settings() -> Settings:
    return Settings.load()
