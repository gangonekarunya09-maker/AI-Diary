#!/usr/bin/env python3
"""Report whether the local runtime is ready.  Never downloads anything."""

from __future__ import annotations

import importlib
import json
import os
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config.json"

PACKAGES = [
    "PySide6",
    "faster_whisper",
    "ctranslate2",
    "sounddevice",
    "onnxruntime",
    "fastembed",
    "numpy",
    "requests",
]


def main() -> int:
    print(f"Python {sys.version.split()[0]} on {platform.platform()}")
    print(f"Project: {ROOT}")
    print()

    missing = []
    for name in PACKAGES:
        try:
            module = importlib.import_module(name)
            version = getattr(module, "__version__", "")
            print(f"  ok      {name} {version}")
        except Exception as exc:  # noqa: BLE001
            missing.append(name)
            print(f"  MISSING {name} ({exc})")

    print()
    config: dict = {}
    if CONFIG.is_file():
        try:
            config = json.loads(CONFIG.read_text(encoding="utf-8"))
        except ValueError:
            print("config.json exists but is not valid JSON")
    else:
        print("config.json not created yet (it appears after the first launch)")

    server = Path(config.get("llm_server_path") or ROOT / "runtime" / "llama" / "llama-server.exe")
    home = Path(
        os.environ.get("AIDIARY_HOME") or config.get("home") or ROOT / "data"
    ).expanduser()
    model_value = config.get("llm_model_path") or os.environ.get("AIDIARY_LLM_MODEL") or ""
    if model_value:
        model = Path(model_value)
    else:
        candidates = sorted((home / "models").glob("*.gguf"))
        model = candidates[0] if candidates else None

    print(f"llama-server: {'found' if server.is_file() else 'MISSING'}  {server}")
    if model and model.is_file():
        print(f"GGUF model:   found  {model} ({model.stat().st_size / 1e9:.2f} GB)")
    else:
        print("GGUF model:   MISSING (run scripts/fetch_models.py)")

    whisper = home / "models" / "whisper"
    if whisper.is_dir() and any(whisper.iterdir()):
        print(f"Whisper cache: found  {whisper}")
    else:
        print("Whisper cache: not downloaded yet (happens on first launch)")

    print()
    if missing:
        print("Install the missing packages: .venv\\Scripts\\python -m pip install -r requirements.txt")
        return 1
    if not server.is_file() or not model or not model.is_file():
        print("The app can start and record, but the companion and LLM cleanup need")
        print("a server + model. Run: python scripts/fetch_models.py")
        return 1
    print("Everything needed for the full local pipeline is present.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
