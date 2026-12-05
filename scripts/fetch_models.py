#!/usr/bin/env python3
"""Fetch the local runtime pieces this app needs.

Downloads (only when you run this script):

* a Windows ``llama.cpp`` release zip from the official GitHub releases API and
  extracts ``llama-server.exe`` plus its DLLs into ``runtime/llama``;
* one Qwen GGUF model from Hugging Face into ``data/models``.

The script discovers asset and file names through the official APIs instead of
hard-coding URLs, then writes the resolved paths into ``config.json``.

Usage:
    python scripts/fetch_models.py
    python scripts/fetch_models.py --model qwen2.5-1.5b-instruct
    python scripts/fetch_models.py --llama-only
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from urllib.parse import quote

import requests

ROOT = Path(__file__).resolve().parent.parent
RUNTIME = ROOT / "runtime" / "llama"
MODELS = ROOT / "data" / "models"
CONFIG = ROOT / "config.json"
USER_AGENT = {"User-Agent": "ai-diary-setup/0.1"}

CATALOG = {
    "qwen2.5-1.5b-instruct": {
        "repo": "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        "quant": "q4_k_m",
        "note": "smallest option, ~1.0 GB; comfortable on 6 GB VRAM",
    },
    "qwen2.5-3b-instruct": {
        "repo": "Qwen/Qwen2.5-3B-Instruct-GGUF",
        "quant": "q4_k_m",
        "note": "default; ~2.1 GB, fits a 6 GB laptop GPU with room for context",
    },
    "qwen3-4b": {
        "repo": "Qwen/Qwen3-4B-GGUF",
        "quant": "q4_k_m",
        "note": "larger; ~2.5 GB, slower on CPU",
    },
}


def log(message: str) -> None:
    print(message, flush=True)


def download(url: str, target: Path, *, force: bool = False) -> Path:
    if target.is_file() and not force:
        log(f"already present: {target}")
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    log(f"downloading {url}")
    with requests.get(url, stream=True, timeout=60, headers=USER_AGENT) as response:
        response.raise_for_status()
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        with partial.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                handle.write(chunk)
                done += len(chunk)
                if total:
                    percent = done * 100 / total
                    print(
                        f"\r  {done / 1e6:7.1f} / {total / 1e6:.1f} MB "
                        f"({percent:5.1f}%)",
                        end="",
                        flush=True,
                    )
    print()
    partial.replace(target)
    return target


def _windows_assets() -> tuple[dict, list[dict]] | tuple[None, list[dict]]:
    """Find the newest llama.cpp release that actually ships Windows x64 zips.

    The repository's "latest" release is sometimes a source-only tag, so the
    script walks back through recent releases until it finds binaries.
    """
    headers = USER_AGENT
    releases = requests.get(
        "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=20",
        timeout=30,
        headers=headers,
    ).json()
    for release in releases:
        assets = [
            asset
            for asset in release.get("assets", [])
            if asset.get("name", "").lower().endswith(".zip")
            and "win" in asset["name"].lower()
            and "x64" in asset["name"].lower()
            and not asset["name"].lower().startswith("cudart")
        ]
        if assets:
            return release, assets
    return None, []


def fetch_llama(force: bool = False) -> Path | None:
    existing = RUNTIME / "llama-server.exe"
    if existing.is_file() and not force:
        log(f"llama-server already present: {existing}")
        return existing

    log("looking for the newest llama.cpp Windows release with binaries...")
    release, zips = _windows_assets()
    if release is None or not zips:
        log("no Windows zip asset found in recent releases.")
        log("Open https://github.com/ggml-org/llama.cpp/releases and download one manually.")
        return None

    def score(asset: dict) -> tuple[int, int]:
        name = asset["name"].lower()
        if "vulkan" in name:
            return (3, 0)
        if "cpu" in name:
            return (2, 0)
        if "cuda" in name:
            return (1, 0)
        return (0, 0)

    chosen = max(zips, key=score)
    log(f"selected release: {release.get('tag_name')} / {chosen['name']}")

    with tempfile.TemporaryDirectory(prefix="llama-dl-") as temp:
        temp_path = Path(temp)
        archive = download(chosen["browser_download_url"], temp_path / "llama.zip", force=True)
        with zipfile.ZipFile(archive) as zip_file:
            zip_file.extractall(temp_path / "extracted")
        server = next((temp_path / "extracted").rglob("llama-server.exe"), None)
        if server is None:
            log("the release zip did not contain llama-server.exe")
            return None
        source_dir = server.parent
        RUNTIME.mkdir(parents=True, exist_ok=True)
        for item in source_dir.iterdir():
            target = RUNTIME / item.name
            if item.is_dir():
                shutil.copytree(item, target, dirs_exist_ok=True)
            else:
                shutil.copy2(item, target)
    log(f"installed llama-server: {RUNTIME / 'llama-server.exe'}")
    return RUNTIME / "llama-server.exe"


def fetch_model(key: str, *, force: bool = False, quant: str | None = None) -> Path | None:
    entry = CATALOG[key]
    repo = entry["repo"]
    wanted_quant = (quant or entry["quant"]).lower()
    api = f"https://huggingface.co/api/models/{repo}"
    log(f"querying {repo}...")
    response = requests.get(api, timeout=30, headers=USER_AGENT)
    if response.status_code != 200:
        log(f"could not read the model repo ({response.status_code}).")
        log(f"Check that {repo} exists on Hugging Face.")
        return None
    data = response.json()
    files = [sibling["rfilename"] for sibling in data.get("siblings", [])]
    candidates = [
        name
        for name in files
        if name.lower().endswith(".gguf")
        and wanted_quant in name.lower()
        and "mmproj" not in name.lower()
    ]
    if not candidates:
        log(f"no *{wanted_quant}*.gguf file found in {repo}.")
        log("Available GGUF files:")
        for name in files:
            if name.lower().endswith(".gguf"):
                log(f"  {name}")
        return None
    candidates.sort(key=lambda name: (len(name), name))
    filename = candidates[0]
    url = f"https://huggingface.co/{repo}/resolve/main/{quote(filename)}"
    target = MODELS / Path(filename).name
    log(f"selected model file: {filename}")
    return download(url, target, force=force)


def update_config(server: Path | None, model: Path | None) -> None:
    config: dict = {}
    if CONFIG.is_file():
        try:
            config = json.loads(CONFIG.read_text(encoding="utf-8"))
        except ValueError:
            config = {}
    if server:
        config["llm_server_path"] = str(server)
    if model:
        config["llm_model_path"] = str(model)
    CONFIG.write_text(json.dumps(config, indent=2), encoding="utf-8")
    log(f"updated {CONFIG}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=sorted(CATALOG),
        default="qwen2.5-3b-instruct",
        help="which Qwen GGUF to download",
    )
    parser.add_argument("--quant", default=None, help="override the quant tag")
    parser.add_argument("--llama-only", action="store_true")
    parser.add_argument("--model-only", action="store_true")
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    args = parser.parse_args()

    server = None
    model = None
    if not args.model_only:
        server = fetch_llama(force=args.force)
    if not args.llama_only:
        log(f"model choice: {args.model} ({CATALOG[args.model]['note']})")
        model = fetch_model(args.model, force=args.force, quant=args.quant)
    update_config(server, model)

    if server and model:
        log("\nReady. Start the app with: run.bat  (or python -m app)")
    elif server:
        log("\nllama-server installed. Run this script again without --llama-only for a model.")
    elif model:
        log("\nModel downloaded. Put llama-server.exe in runtime/llama or set llm_server_path.")
    else:
        log("\nNothing was installed. See RESOURCES.md for manual download links.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
