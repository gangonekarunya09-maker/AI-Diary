# Architecture

Current as of 2026-12-05. This file describes what the code actually does, not an
aspiration. Update it whenever a module, lifecycle or schema changes.

---

## 1. System shape

```
┌──────────────────────────────────────────────────────────────────────┐
│ PySide6 desktop app (heynixi-style separation, independent code)     │
│                                                                      │
│  Today ─ Diary ─ Companion ─ Memory ─ Settings                       │
│        │          │                                               │
│        └──────────┴──────────────┐                                 │
│                                  ▼                                 │
│                         AppContext (composition root)              │
│   ┌──────────────┬───────────────┬──────────────┬───────────────┐  │
│   ▼              ▼               ▼              ▼               ▼  │
│ DiaryService  CompanionService  Retriever   BackupService   Transcriber
│   │              │               │              │               │  │
│   ▼              ▼               ▼              ▼               ▼  │
│ Analyzer      LlamaServerManager  Embedder      zip/SQLite    faster-whisper
│   │              │               │                             (resident)
│   ▼              ▼               ▼                                 │
│ SQLite ◄──── MemoryIndex ──► embeddings table                      │
│                                                                     │
│  Recorder ──► WAV ──► VoiceActivityDetector (Silero/energy)        │
└───────────────────────────────┬──────────────────────────────────────┘
                                │ HTTP 127.0.0.1:<free port>
                                ▼
                 llama-server.exe (child process, GGUF, Vulkan/CPU)
```

The app never imports model code into the UI. The only cross-process boundary is
the local HTTP server; the only cross-thread boundary is the Qt task runner.

---

## 2. Module responsibilities

| Path | Responsibility |
|---|---|
| `app/config.py` | One `Settings` dataclass. All paths, ports, timeouts, model choices and hardware assumptions. Persisted to `config.json`; environment overrides. |
| `app/context.py` | Composition root. Builds DB, model manager, embedder, index, retriever, analyzer, diary, companion, speech objects, backup. Owns shutdown. |
| `app/db.py` | SQLite schema, migrations-by-`CREATE IF NOT EXISTS`, FTS5 triggers, CRUD for entries, memories, people, photos, follow-ups, conversations, embeddings. |
| `app/llm/manager.py` | Lazy `llama-server` lifecycle: spawn, health check, busy tracking, idle unload, model switching, job object, GPU verification, status. |
| `app/llm/client.py` | OpenAI-compatible HTTP calls (`/health`, `/v1/chat/completions`, streaming SSE). No model knowledge. |
| `app/speech/recorder.py` | 16 kHz mono microphone capture to WAV, pause/resume, RMS level, WAV loader. |
| `app/speech/vad.py` | Silero VAD ONNX (asset shipped by faster-whisper) with a labelled energy fallback. |
| `app/speech/transcriber.py` | faster-whisper model, preloaded at startup, resident for the session, CUDA→CPU fallback. |
| `app/memory/extraction.py` | Prompt + strict JSON parsing + validation + conservative rule fallback. |
| `app/memory/embeddings.py` | fastembed all-MiniLM-L6-v2; deterministic 256-d hash fallback; embedding storage helpers. |
| `app/memory/retrieval.py` | Merges cosine search and FTS; produces `Citation` objects with date/confidence/status. |
| `app/diary/service.py` | Organise a transcript, persist entry + emotions + people + memories + follow-ups, index, photos. |
| `app/companion/service.py` | Builds the grounded system prompt, streams a reply, persists messages and citations. |
| `app/backup.py` | Zip backup, validation/staging, integrity check, apply-on-restart restore. |
| `app/ui/*` | Presentation only. Blocking work goes through `TaskRunner`; no model or SQL logic in widgets. |
| `scripts/fetch_models.py` | Resolves and downloads llama.cpp binaries + GGUF via official APIs, writes config. |
| `scripts/check_setup.py` | Read-only environment/model readiness report. |

---

## 3. Voice pipeline

```
microphone
   │  sounddevice InputStream, 16 kHz, mono float32
   ▼
Recorder (callback appends chunks, computes smoothed RMS)
   │  pause: chunks are dropped; resume: continues
   ▼
finish() → data/recordings/recording-YYYYMMDD-HHMMSS.wav (PCM16)
   │
   ├─► load_wav() → float32 mono (stdlib decoder, no PyAV dependency)
   │        └─► VoiceActivityDetector.analyse()
   │              Silero VAD ONNX (64-sample context + 512 window = 576 input)
   │              fallback: adaptive energy threshold
   │
   └─► Transcriber.transcribe()
          faster-whisper, beam size from config, vad_filter=True,
          condition_on_previous_text=False, language from config
          └─► TranscriptResult(text, segments, language, duration)
   ▼
Transcript editor (raw text is preserved separately from the cleaned entry)
   │  user may correct words
   ▼
DiaryAnalyzer.organize()
   │  LLM JSON when available; rule-based tidy when not
   ▼
Editable entry → DiaryService.save()
```

Whisper is loaded by `Transcriber.preload()` from `MainWindow` shortly after
startup and is **never** governed by the LLM idle timer. Concurrent callers wait
for an in-flight load (bounded by `stt_load_timeout_s`) instead of failing with
“model not available”. Before a CUDA model is accepted, one second of silence is
run through it: ctranslate2 can report a CUDA device while cuBLAS/cuDNN DLLs are
missing, in which case the loader falls back to CPU `int8` and the status line
reports the real device. If CUDA fails during a later transcription, it reloads
on CPU and retries once. The model is built with `local_files_only=True` first,
so a launch with cached weights makes no network request; the download path is
used only when the weights are missing. Audio is decoded by the stdlib
`load_wav()` and passed to faster-whisper as a numpy array, which avoids
depending on a particular PyAV release.

The VAD uses the Silero ONNX asset shipped inside `faster-whisper`
(`assets/silero_vad_v6.onnx`); v4/v5 assets with a different input layout are
also handled, and a labelled energy detector is used if the asset is missing.

---

## 4. LLM pipeline and lifecycle

### Process contract

- Binary: `settings.llm_server_path` (default `runtime/llama/llama-server.exe`).
- Model: `settings.llm_model_path`, else first `*.gguf` in `data/models`, else
  `runtime/models`.
- Port: a free loopback port chosen per spawn (`bind(127.0.0.1:0)`).
- Command:

```
llama-server -m <model> --host 127.0.0.1 --port <port>
             -c <ctx> -ngl <gpu_layers> -t <threads> -np 1
             -lv 4 --jinja --no-webui [extra args]
```

- Threads: `max(2, cpu_count // 2)` unless configured.
- Priority: `BELOW_NORMAL_PRIORITY_CLASS`.
- Stdout/stderr: `data/logs/llama-server.log` (rewritten on each spawn, so GPU
  detection only sees the current process).
- Job object: `CreateJobObjectW` + `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` +
  `AssignProcessToJobObject`; the child dies with the app even on a crash.
- Readiness: poll `/health` until `status == ok` or the start timeout expires.

### State machine

```
                 first chat / test request
   UNLOADED ────────────────────────────────► STARTING
      ▲                                          │ health ok
      │ idle timeout, no busy requests           ▼
   UNLOADING ◄──────────── LOADED (idle) ◄─── READY
      ▲                       │  ▲
      │                       │  │ request completes
      │ manual stop / switch  │  └── BUSY (busy counter > 0)
      └───────────────────────┘
```

Rules implemented in `LlamaServerManager`:

1. `start()` only starts the watchdog; **no model is loaded**.
2. `ensure_loaded()` returns immediately if the process is alive; otherwise it
   spawns one. Duplicate launches are prevented by the manager lock.
3. Every `chat`/`stream_chat` enters `_activity()`: increments `_busy`, sets
   `_last_use`, ensures the server, and decrements in `finally`.
4. The watchdog wakes every `max(1, min(5, idle_timeout/4))` seconds. It unloads
   only when the process is alive, `_busy == 0`, and
   `now - last_use >= idle_timeout`. The default is 600 s.
5. Unload detaches the process under the lock, then terminates it outside the
   lock (terminate → 8 s → kill) so the UI thread is not blocked.
6. `switch_model()` stops the current server first and selects the new file; the
   new model loads lazily on the next request.
7. `stop()` stops the watchdog, terminates the child, closes the job handle and
   clears state.
8. GPU offload is **verified**, not assumed: the manager parses
   `offloaded N/M layers to GPU` from the server log. `-ngl 99` alone is only a
   request; status shows “not verified” / “CPU only” when no evidence exists.
   `-lv 4` is required because recent llama.cpp builds omit device/offload lines
   at the default verbosity. On the target machine this reports
   `offloaded (37/37 layers) via Vulkan (RTX 4050 Laptop GPU)`.
9. A failed start raises `ModelError` with the log path; a failed request records
   `last_error` and surfaces the message to the caller.

### Request paths

- `DiaryAnalyzer` → non-streaming JSON chat, temperature 0.2, ~1400 tokens.
- `CompanionService` → streaming SSE chat, temperature 0.7, ~420 tokens.
- `Settings → Test model` → one-word non-streaming call.

If the manager is not configured, `ModelNotConfigured` is raised before any
process is started. The diary catches it and uses the labelled rule fallback; the
companion shows an explicit “no reply” message and keeps the user's message.

---

## 5. Memory extraction and retrieval

### Extraction

The prompt asks for strict JSON:

```
title, entry, mood, mood_confidence, summary, emotions[],
events[], people[], thoughts[], memories[], followups[]
```

Validation (`_build_result`):

- strings are whitespace-collapsed; empty → `None`;
- confidences/intensities are clamped to `0..1`, NaN rejected;
- memory `kind` must be `daily | longterm | episodic`, else `daily`;
- missing entry text falls back to the conservative tidy of the transcript;
- mood confidence is dropped if mood is absent.

Every automatically extracted memory is stored with `status='inferred'` and its
model confidence. Only the user can set `confirmed` in the Memory page. The
companion prompt labels inferred items as unconfirmed.

Rule fallback changes only whitespace, sentence capitalisation and final
punctuation. It creates one `daily` memory containing the tidied entry text
(a direct quote, not an interpretation) and leaves mood/emotions/people empty.
`analysis_source` records `llm` or `rules`; the UI displays the difference.

### Indexing

- `MemoryIndex.index_entry` embeds title + text + summary.
- `MemoryIndex.index_memory` embeds memory text.
- Vectors are float32 blobs with the embedding model name and dimension.
- fastembed is constructed with `local_files_only=True` first; the one-time
  weight download happens only if the cache is missing.
- If the backend changes, stale rows are skipped until re-indexed. Settings →
  *Rebuild memory index* calls `MemoryIndex.reindex_all()`.

### Retrieval

`Retriever.retrieve(query)`:

1. cosine top-k over `embeddings` for memories and entries (if any exist);
2. SQLite FTS5 keyword results for memories and entries;
3. dedupe by `(kind, id)`, keep the highest score;
4. sort and truncate to `max_context_memories`.

Each `Citation` carries date, confidence, `inferred|confirmed` and a human label.
`render_for_prompt` emits lines such as:

```
- [longterm memory from 2026-12-04, confidence 0.80 (inferred, unconfirmed)] ...
```

`recent_context()` provides entries/memories when there is no query; open
follow-ups are added separately.

---

## 6. Companion prompt

The system prompt states that the companion is software, not a human; must use
only supplied memories; must phrase inferred items as guesses; must not invent
people/events/dates; must be warm but not saccharine; must avoid generic advice;
may push back; replies in 2–5 sentences with at most one follow-up question.

History is the last `chat_history_messages` messages in chronological order
(SQL subquery selects the newest N, then re-sorts). The new user message is saved
before building the prompt. Assistant replies are saved with their citations as
JSON. If generation fails, no assistant row is written.

Citations are kept for grounding, audit and future features, but the chat UI
renders only the message text. `ChatBubble` has no metadata line or tooltip;
memory labels, dates, confidence and “inferred, unconfirmed” wording never enter
the conversation view. Model/GPU status is shown in the sidebar and Settings,
not as a banner above the chat. Bubble width is measured from the text and
clamped to a readable measure so short messages stay compact.

---

## 7. Database schema (SQLite, WAL)

```
entries(id, created_at, entry_date, raw_transcript, text, title, mood,
        mood_confidence, summary, audio_path, analysis_json,
        analysis_source)
emotions(id, entry_id→entries, label, intensity, confidence)
people(id, name UNIQUE NOCASE, notes, created_at)
entry_people(entry_id, person_id, context, PK(entry_id, person_id))
memories(id, kind CHECK daily|longterm|episodic, text, entry_id, person_id,
         confidence, status CHECK inferred|confirmed, created_at, updated_at)
followups(id, entry_id, text, status CHECK open|done, created_at)
photos(id, entry_id, path, caption, created_at)
conversations(id, started_at, title)
messages(id, conversation_id, role CHECK user|assistant|system, content,
         citations JSON, created_at)
embeddings(id, object_type, object_id, model, dim, vector BLOB,
           updated_at, UNIQUE(object_type, object_id))
meta(key PRIMARY KEY, value)
```

FTS5 virtual tables `entries_fts(text, raw_transcript)` and `memories_fts(text)`
are external-content tables kept in sync by insert/update/delete triggers. If FTS
is unavailable, search falls back to `LIKE`.

Cascade behaviour: deleting an entry removes its emotions, people links, memories,
follow-ups and photos; the service deletes photo/recording files and embeddings
explicitly. Deleting a memory removes its embedding.

---

## 8. File storage

```
<project>/
  config.json                  resolved settings (created on first launch)
  data/
    diary.db                   SQLite database (+ -wal/-shm while open)
    photos/                    copied attachments
    recordings/                original WAVs
    logs/app.log               rotating application log
    logs/llama-server.log      child stdout/stderr
    models/                    GGUF files, whisper/, fastembed/
    backups/                   ai-diary-backup-YYYYMMDD-HHMMSS.zip
    cache/
  runtime/llama/               llama-server.exe + DLLs (downloaded)
  runtime/models/              optional bundled models
```

`AIDIARY_HOME` can relocate the data root; derived paths follow it.

---

## 9. Configuration

`Settings` (see `app/config.py`) is the only place defaults live:

- storage: `home`
- LLM: server/model path, port (0 = auto), ctx, gpu layers, threads, idle
  timeout, start/request timeouts, extra args
- speech: model, device, compute type, beam size, language, sample rate, VAD
  thresholds
- memory: embedding backend/model, context sizes, chat history length
- UI: font family/size

Environment overrides: `AIDIARY_HOME`, `AIDIARY_LLM_SERVER`, `AIDIARY_LLM_MODEL`,
`AIDIARY_LLM_IDLE_SECONDS`, `AIDIARY_STT_MODEL`.

`config.json` is written by the app on first launch and by Settings; the setup
script merges only `llm_server_path` / `llm_model_path`.

---

## 10. Threading and concurrency

- UI thread: Qt widgets only.
- `TaskRunner` (QThreadPool, up to 4 workers) runs transcription, analysis,
  companion streaming, model tests, semantic search, diary save/edit, backup and
  restore staging. Callbacks are bound slots on a UI-thread `QObject`, so results
  are queued back to the UI thread rather than invoked on the worker.
- Streaming deltas cross threads via `WorkerSignals.delta` (queued Qt signal).
- `LlamaServerManager` uses an `RLock` for state and a separate request lock for
  model switching. Multiple chat calls may overlap; llama-server queues them
  (`-np 1`). The busy counter prevents idle unload during any call.
- SQLite uses one connection with `check_same_thread=False`, WAL and an `RLock`
  around every operation/transaction.
- The recorder callback only appends numpy blocks and updates a smoothed level;
  the UI polls level/elapsed on a 100 ms timer.

---

## 11. Error handling

| Failure | Behaviour |
|---|---|
| No microphone / PortAudio missing | Record page shows the error; app still runs |
| Whisper load fails | Status shows unavailable; retry button on the record page; app still runs |
| Transcription fails | Recording is kept; error + retry; transcript can be typed manually |
| LLM not configured | Diary uses rule fallback (labelled); companion explains and keeps the message |
| llama-server dies | `ModelError` with log path; next request respawns |
| GPU offload absent | Status says CPU only / not verified; no false claim |
| JSON invalid | One parse attempt; falls back to rules with the reason shown |
| Backup invalid | Manifest/integrity/path checks reject it before any file is replaced |
| Restore | DB closed first, staged data applied, app quits for a clean reload |
| Second app instance | `QLockFile` blocks it with a clear message |

---

## 12. Startup and shutdown

Startup:

1. `QApplication`, theme, settings load/create, data directories.
2. Single-instance lock.
3. `AppContext`: DB schema, model manager watchdog (no model), embedder/index
   (lazy), services, VAD, backup.
4. `MainWindow`: build pages, load the latest conversation, show.
5. 600 ms later: preload Whisper in a worker; status updates to resident.
6. Status timer every 2 s reads manager/transcriber state. No model spawn.

Shutdown:

1. If recording, confirm and cancel.
2. Stop timers; wait up to 1.5 s for workers.
3. `AppContext.close()`: stop llama-server + close job object, release Whisper,
   close DB.
4. Release the single-instance lock.

---

## 13. Privacy and security

- No outbound requests at runtime except model downloads initiated by the user or
  by faster-whisper/fastembed on first use.
- The LLM server binds `127.0.0.1` on a random port; `--no-webui`.
- Photos are copied into the data folder; original files are untouched.
- Restore validates zip member paths (no absolute paths, no `..`), manifest and
  SQLite `quick_check` before replacing anything.
- No secrets are stored. `config.json` contains paths only.

---

## 14. Testing

`pytest` (30 tests, no GPU or real model required):

- `test_db.py` — entry CRUD/search, FTS, emotions, follow-ups, memories, people,
  embeddings, cascade delete, last-N message ordering, idempotent close.
- `test_extraction.py` — tidy rules, fenced JSON, clamping, invalid kind, rule
  fallback labelling.
- `test_retrieval.py` — semantic + keyword merge, inferred provenance, hash
  fallback.
- `test_companion.py` — memory injection, streaming callback, message/citation
  persistence.
- `test_manager.py` — fake HTTP server: lazy spawn, reuse, idle unload, reload,
  GPU log verification (including “not verified” when the line is absent and
  stale-log discard on respawn), switch model, missing configuration.
- `test_speech.py` — WAV decode, Silero asset detection, VAD segment shape,
  concurrent-preload waiting, CUDA-probe CPU fallback, clear “still loading”
  error.
- `test_backup.py` — round-trip backup/restore, invalid archive rejection.
- `test_ui_smoke.py` — offscreen window builds, all five pages navigate, saved
  entry renders in the diary detail, chat bubble shows only message text.

Real-model verification is tracked in CHANGES.md.

---

## 15. Known limitations

- No wake-word listener, global hotkey, TTS or music HUD: outside the requested
  product scope.
- One LLM request queue slot (`-np 1`); concurrent chats serialize at the server.
- Vision projectors are not wired into the UI.
- The rule fallback is intentionally minimal; it does not extract mood/people.
- Embedding fallback is lexical, not semantic; it is labelled in the UI/docs.
- GPU verification depends on llama.cpp log text, which can change between
  releases; unknown text yields “not verified”, never a false positive.
