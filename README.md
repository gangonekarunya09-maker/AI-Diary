# AI Diary

A private, voice-first diary and companion that runs entirely on your own computer.

Talk about your day, get a readable diary entry that keeps your voice, and build a
memory you can talk to later. No accounts, no cloud APIs, no analytics.

---

## What works today

| Area | Status |
|---|---|
| Voice recording (start / pause / resume / finish) | Working |
| Local transcription with faster-whisper | Working (model downloads on first use) |
| Silero VAD speech check | Working (Silero ONNX, energy fallback) |
| Diary cleanup + mood / people / events / follow-ups | Working; LLM when configured, labelled rule-based fallback otherwise |
| SQLite diary, FTS search, mood history | Working |
| Structured memories (daily / long-term / episodic) + confirmation workflow | Working |
| Semantic retrieval (all-MiniLM-L6-v2 via fastembed) | Working; lexical fallback if unavailable |
| Companion chat grounded in memories, with provenance kept in storage | Working when a GGUF model is installed |
| Lazy LLM loading + 10-minute idle unload + job-object cleanup | Working (real llama.cpp lifecycle) |
| Photos attached to entries | Working |
| Backup / restore | Working |
| Tests | 30 automated tests passing |

The app is usable without a language model: recording, transcription, the diary,
browsing, search, photos and backups all work. The companion and LLM-based entry
cleanup need the model files described below.

---

## Quick start (Windows)

Requirements: Windows 11, Python **3.13** (3.14 does not yet have Qt wheels),
a microphone, and about 6 GB of free disk for the default model + Whisper.

```bat
cd "C:\Users\karunya\Desktop\AI Diary"

py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt

:: downloads llama.cpp (Vulkan build when available) and Qwen2.5-3B-Instruct Q4_K_M
.venv\Scripts\python scripts\fetch_models.py

run.bat
```

On the first launch the app downloads the faster-whisper `small` model
(~460 MB) from Hugging Face. That is the only other network access; after that
everything is local. Later launches read the cached weights without touching the
network.

Verified on the target machine (2026-12-05): Whisper small transcribed a 6 s
sample accurately (on CPU/int8 — the CUDA probe detects that cuBLAS is missing
and falls back automatically); the 3B model answered through a real Vulkan
`llama-server` with all 37/37 layers offloaded to the RTX 4050, reused the
process for a second request, unloaded after the idle timeout, and reloaded with
a new PID on demand.

To check the installation without downloading anything:

```bat
.venv\Scripts\python scripts\check_setup.py
```

### Smaller / larger models

```bat
.venv\Scripts\python scripts\fetch_models.py --model qwen2.5-1.5b-instruct
.venv\Scripts\python scripts\fetch_models.py --model qwen3-4b
```

`qwen2.5-3b-instruct` is the default: it fits a 6 GB laptop GPU alongside a
4096-token context. The 1.5B is faster on CPU; the 4B is slower and needs more
VRAM headroom.

---

## Using it

- **Today** — press *Start recording*, talk, *Pause* if you need to, then
  *Finish*. The transcript appears first; fix a word if you like, then
  *Organise entry*. Edit the title, mood or text and save.
- **Diary** — browse by date, search across entries, read the mood strip, edit,
  delete, attach photos, or open the original recording.
- **Companion** — chat. The companion retrieves relevant stored memories before
  replying and uses them to stay grounded, but the conversation shows only your
  message and its natural reply. Source details and confidence stay in storage,
  not in the chat.
- **Memory** — review every extracted memory, change its kind, confirm it, or
  delete it. The *People* tab lists names the diary has seen, with the contexts
  they appeared in.
- **Settings** — model paths, idle timeout, Whisper model/device, backups,
  restore, and live model/GPU status.

The LLM is **not** loaded at startup. The first request starts
`llama-server.exe`; later requests reuse it; after 10 quiet minutes it is
unloaded. Whisper, by contrast, is preloaded at startup and stays resident.

---

## Privacy

- Diary text, audio, photos, embeddings and memories live under `data/`.
- Inference and transcription are local processes.
- No cloud API, no telemetry, no accounts.
- Network access happens only when **you** run `scripts/fetch_models.py` or when
  faster-whisper/fastembed download their model weights the first time.
- Backups are plain zip files you control.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full data flow and
[RESOURCES.md](RESOURCES.md) for every model, package and path.

---

## Development

```bat
.venv\Scripts\python -m pytest
.venv\Scripts\python -m app
```

Tests use a fake llama-server process for the lifecycle tests, so they do not
need a model or GPU. The UI tests run with Qt's offscreen platform.

Project knowledge base:

- [ARCHITECTURE.md](ARCHITECTURE.md) — current technical design
- [CHANGES.md](CHANGES.md) — chronological development log
- [RESOURCES.md](RESOURCES.md) — models, packages, config, storage

---

## Design notes

- One accent colour, serif entry text, no dashboards.
- The model manager has no knowledge of diaries or UI; the diary has no knowledge
  of process lifecycle.
- Uncertain interpretations are stored as `inferred` and shown that way. The app
  never silently turns a guess into a fact.
- If the LLM is missing, cleanup falls back to a conservative rule-based tidy and
  the UI says so.
