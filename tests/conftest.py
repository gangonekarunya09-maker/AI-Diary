import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from app.config import Settings


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    settings = Settings(
        home=str(tmp_path / "home"),
        embedding_backend="hash",
        llm_server_path=str(tmp_path / "missing" / "llama-server.exe"),
        llm_model_path=str(tmp_path / "missing" / "model.gguf"),
        stt_device="cpu",
        llm_idle_timeout_s=600,
    )
    settings.ensure_dirs()
    return settings
