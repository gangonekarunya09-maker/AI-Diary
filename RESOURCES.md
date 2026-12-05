# Resources

Everything the project needs, where it comes from, and where it lives.
Download URLs below were checked against the official APIs on 2026-12-05. No URL
in this file is invented; the setup script resolves the current file names
through those APIs instead of assuming them.

---

## 1. Models

| Purpose | Model | Source | Format / size | How it arrives |
|---|---|---|---|---|
| Speech recognition | faster-whisper **small** | https://huggingface.co/Systran/faster-whisper-small | CTranslate2 directory, ~460 MB | `faster-whisper` downloads it on first use into `data/models/whisper` |
| Voice activity | **Silero VAD** | https://github.com/snakers4/silero-vad | ONNX, ~2 MB | ships inside the `faster-whisper` package as `assets/silero_vad_v6.onnx` (v4/v5 layouts are also handled); loaded by `app/speech/vad.py` |
| Embeddings | **all-MiniLM-L6-v2** | https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 | ONNX via fastembed, ~90 MB | fastembed downloads into `data/models/fastembed` on first embedding |
| LLM (smallest) | **Qwen2.5-1.5B-Instruct** Q4_K_M | https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF | GGUF, file `qwen2.5-1.5b-instruct-q4_k_m.gguf`, ~1.0 GB | `python scripts/fetch_models.py --model qwen2.5-1.5b-instruct` |
| LLM (default) | **Qwen2.5-3B-Instruct** Q4_K_M | https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF | GGUF, file `qwen2.5-3b-instruct-q4_k_m.gguf`, ~2.1 GB | `python scripts/fetch_models.py` |
| LLM (larger) | **Qwen3-4B** Q4_K_M | https://huggingface.co/Qwen/Qwen3-4B-GGUF | GGUF, file `Qwen3-4B-Q4_K_M.gguf`, ~2.5 GB | `python scripts/fetch_models.py --model qwen3-4b` |

Notes:

- Sizes are approximate and depend on the quantisation file; the API response is
  the authority.
- The Qwen2.5 instruct models are used without a separate chat template file:
  llama-server receives `--jinja` and applies the template embedded in the GGUF.
- Qwen3 may emit thinking tokens depending on the template; if replies feel slow
  or include reasoning, prefer the 2.5 models for this app.
- No model is required to record, transcribe, browse, search, attach photos or
  back up. Only cleanup-by-LLM and companion chat need a GGUF.

### Inference runtime

| Component | Source | Format | Install location |
|---|---|---|---|
| llama.cpp `llama-server` | https://github.com/ggml-org/llama.cpp/releases | Windows x64 zip; Vulkan build preferred, CPU fallback | `runtime/llama/` |

At verification time the newest release with Windows binaries was **b12994**;
the repository's `releases/latest` endpoint pointed at a source-only tag, so
`scripts/fetch_models.py` walks recent releases until it finds a Windows x64 zip
(excluding `cudart-*` runtime-only archives) and prefers
`llama-*-bin-win-vulkan-x64.zip`.

Manual alternative: download any recent Windows x64 release zip, extract it so
that `runtime/llama/llama-server.exe` exists (DLLs beside it), then point
Settings → *llama-server.exe* at it.

---

## 2. Python packages

Installed and tested in `.venv` with Python **3.13.15**:

| Package | Tested version | Why |
|---|---|---|
| PySide6 | 6.12.1 | desktop UI |
| faster-whisper | 1.2.1 | local speech recognition |
| ctranslate2 | 4.9.2 | inference backend pulled in by faster-whisper |
| sounddevice | 0.5.6 | PortAudio microphone capture |
| onnxruntime | 1.32.0 | Silero VAD execution |
| fastembed | 0.9.1 | all-MiniLM-L6-v2 ONNX embeddings |
| numpy | 2.5.5 | audio buffers and vectors |
| requests | 2.34.2 | setup/download scripts only |
| pytest | 9.2.0 | tests |

`requirements.txt` keeps compatible ranges rather than hard pins. Python 3.14 is
not supported yet because Qt wheels are not available for it at the time of
writing; use 3.13.

No package requires a cloud account. `faster-whisper`, `fastembed` and
`huggingface-hub` may contact Hugging Face once to fetch weights.

---

## 3. Runtime dependencies

- Windows 11 x64.
- A working microphone and PortAudio (bundled with the `sounddevice` wheel).
- Vulkan-capable GPU driver for GPU offload (RTX 4050 on the target machine).
  Without it, llama.cpp runs on CPU.
- faster-whisper GPU transcription additionally needs the CUDA 12 runtime
  libraries (cuBLAS + cuDNN). They are not bundled; the app probes CUDA at load
  and falls back to CPU `int8` when they are absent. CPU transcription of a few
  seconds of speech takes a few seconds and needs no extra setup.
- ~6 GB free disk for the default 3B model + Whisper small + embeddings.
- No CUDA toolkit is required for the Vulkan build. A CUDA build of llama.cpp
  would require matching CUDA/cuDNN DLLs; the setup script avoids that.

---

## 4. Configuration variables

`config.json` is created on first launch. Every field can also be changed from
Settings where it matters.

| Field | Default | Meaning |
|---|---|---|
| `home` | `<project>/data` | data root (DB, audio, photos, models, logs) |
| `llm_server_path` | `<project>/runtime/llama/llama-server.exe` | llama.cpp binary |
| `llm_model_path` | `""` | explicit GGUF; empty = first `*.gguf` in `data/models` |
| `llm_port` | `0` | 0 = pick a free loopback port per spawn |
| `llm_ctx` | `4096` | context window |
| `llm_gpu_layers` | `99` | requested `-ngl`; verification comes from the log |
| `llm_threads` | `0` | 0 = `max(2, cpu_count // 2)` |
| `llm_idle_timeout_s` | `600` | unload after this much genuine inactivity |
| `llm_start_timeout_s` | `180` | health-check deadline |
| `llm_request_timeout_s` | `240` | HTTP request deadline |
| `llm_extra_args` | `[]` | appended to the server command |
| `stt_model` | `small` | faster-whisper size or local path |
| `stt_device` | `auto` | `auto` / `cpu` / `cuda` |
| `stt_compute_type` | `int8` | CTranslate2 compute type |
| `stt_beam_size` | `5` | transcription beam |
| `stt_language` | `en` | empty = auto-detect |
| `stt_load_timeout_s` | `300` | how long a concurrent caller waits for an in-flight load |
| `sample_rate` | `16000` | recording rate |
| `vad_threshold` | `0.5` | Silero speech probability threshold |
| `vad_min_silence_ms` | `500` | faster-whisper VAD silence |
| `vad_min_speech_ms` | `200` | reserved for segmenting |
| `embedding_backend` | `auto` | `auto` / `fastembed` / `hash` |
| `embedding_model` | `sentence-transformers/all-MiniLM-L6-v2` | fastembed model id |
| `max_context_memories` | `8` | retrieved memories per reply |
| `max_context_entries` | `3` | reserved for entry context |
| `chat_history_messages` | `12` | messages sent to the model |
| `font_family` / `font_size` | Segoe UI / 11 | UI typography |

Environment overrides: `AIDIARY_HOME`, `AIDIARY_LLM_SERVER`,
`AIDIARY_LLM_MODEL`, `AIDIARY_LLM_IDLE_SECONDS`, `AIDIARY_STT_MODEL`.

---

## 5. Local storage

```
data/
  diary.db                 SQLite (WAL)
  recordings/*.wav         16 kHz mono PCM
  photos/                  copied attachments
  logs/app.log             rotating app log
  logs/llama-server.log    llama.cpp output (GPU verification reads this)
  models/*.gguf            LLM weights
  models/whisper/          faster-whisper cache
  models/fastembed/        embedding cache
  backups/*.zip            user-created backups
runtime/llama/             llama-server.exe + DLLs
config.json                resolved settings
```

Backups contain `diary.db`, `photos/`, optionally `recordings/`, and a manifest.
Restore validates the manifest, path safety and SQLite `quick_check`, closes the
database, replaces the data, and asks the app to restart.

---

## 6. Setup and execution

```bat
cd "C:\Users\karunya\Desktop\AI Diary"
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python scripts\fetch_models.py
run.bat
```

Checks:

```bat
.venv\Scripts\python scripts\check_setup.py
.venv\Scripts\python -m pytest
```

First launch downloads Whisper small (~460 MB) and, when the first memory is
indexed, the MiniLM ONNX model (~90 MB). Both are cached under `data/models`.
Once cached, startup reads them locally and makes no network request.

---

## 7. Hardware notes (target machine)

- Intel i5-1340H, 16 GB RAM, RTX 4050 6 GB, Windows 11.
- Default: Qwen2.5-3B Q4_K_M with `-ngl 99`, `-c 4096`, half the CPU cores as a
  fallback, `BELOW_NORMAL_PRIORITY_CLASS`.
- Whisper small is resident. With `stt_device=auto` it may use CUDA and occupy
  VRAM alongside the LLM. If both compete, set Whisper to `cpu` / `int8` in
  Settings; the app never assumes both fit.
- Only one LLM process exists at a time. Switching models stops the old server
  before the next load.
- If Vulkan is unavailable, use the CPU build; generation is slower but the
  lifecycle and privacy properties are unchanged.
