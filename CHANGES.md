# Changes

Chronological log. Newest first.

---

## 2026-12-05 — Companion chat cleanup

The conversation view showed retrieval bookkeeping and model status. Both are now
out of the chat while the backend keeps working unchanged.

### UI changes

- Removed the `Remembered: daily memory …` line and its hover tooltip from
  `ChatBubble`. A bubble now contains only the message text.
- Removed the “You” / “Companion” labels inside bubbles; alignment and colour
  distinguish the two speakers.
- Removed the model/GPU status banner from the Companion page. Model and Whisper
  status remain in the sidebar and Settings.
- Removed the raw exception text from the in-chat failure message; the calm
  message points to Settings, and the full error stays in the log.
- Increased message spacing (14 px) and bubble padding, and sized bubbles from
  the text width (clamped to 150–600 px) so long replies get a comfortable
  reading measure instead of a narrow column.
- Stored conversations now render only `content`; citation JSON is ignored by
  the view.

### Backend unchanged

- Retrieval, confidence, inferred/confirmed status, dates and citation records
  are still produced by `Retriever`, returned by `CompanionService.respond()`
  and persisted with each assistant message.
- The system prompt still receives provenance-labelled memories, so replies
  remain grounded and honest about uncertainty.
- No database, retrieval or extraction code was changed.

### Tests

`pytest`: **30 passed**, including a new UI test asserting a chat bubble exposes
only its message text.

---

## 2026-12-05 — Milestone 2: real-runtime verification and UI-thread hardening

Milestone 1 built the app against fakes. This pass ran the real models on the
target machine and fixed what that exposed.

### Real-runtime results

- **Whisper small**: loaded in ~3.3 s from cache, transcribed a 6.07 s spoken
  sample as “I went for a walk in the park with my friend Maya, the air was cold
  and I felt calm.” This machine lacks the CUDA 12 cuBLAS/cuDNN DLLs, so the
  loader probes CUDA, detects the failure and stays resident on CPU/int8.
- **Silero VAD**: the bundled `silero_vad_v6.onnx` (576-sample input + `h`/`c`
  state) detected 4.26 s of speech in the same sample; `backend: silero`.
- **LLM lifecycle** with the real Vulkan `llama-server` and Qwen2.5-3B Q4_K_M:
  - first request loaded the server in ~5 s (warm disk cache) and replied
    correctly;
  - a second request reused the same PID in ~0.1 s;
  - after the idle timeout the server unloaded and the next request spawned a
    **new** PID and replied;
  - GPU offload verified from the log:
    `offloaded (37/37 layers) via Vulkan (RTX 4050 Laptop GPU)`;
  - `stop()` left the manager `unloaded`.
- **End-to-end**: companion reply streamed with citations to an inferred memory
  and a diary entry; diary analysis produced a title, cleaned entry, mood
  (`relieved 0.8`), person, emotion, memory and follow-up, and saved with
  `analysis_source=llm`.
- **Startup**: LLM `unloaded`, Whisper resident, five pages built, no model spawn
  and no network request once weights were cached.

### Fixes and changes

- **GPU verification was silently failing.** Recent llama.cpp builds omit
  device/offload lines at default verbosity, so status said “not verified” even
  with a full offload. The manager now passes `-lv 4`; parsing also extracts the
  device name from `device_info` / the memory breakdown.
- **Transcription race fixed.** If a recording finished while Whisper was still
  loading/downloading, `preload()` returned immediately because another thread
  held the load, leaving no model and no error — surfacing as “speech model is
  not available”. Concurrent callers now wait for the in-flight load (bounded by
  `stt_load_timeout_s`) and a still-running load reports “still loading”.
- **False CUDA detection fixed.** `ctranslate2` reported a CUDA device while
  `cublas64_12.dll` was missing, so Whisper loaded as `cuda/float16` and every
  transcription failed. The loader now proves CUDA with one second of silence
  and falls back to CPU `int8`; a later CUDA failure reloads on CPU and retries
  once.
- **Stale GPU evidence removed.** `llama-server.log` is truncated on each spawn,
  so a previous run's offload line can never be attributed to a new CPU-only run.
- **Offline startup.** `Transcriber` and `Embedder` now try `local_files_only=True`
  first and only use the network when weights are missing. Startup no longer
  contacts Hugging Face with a cached model.
- **Cross-thread UI callbacks.** `TaskRunner` workers now carry a task id and
  deliver results through bound slots on a UI-thread `QObject`, so callbacks are
  queued rather than run on the worker thread.
- **Semantic search, diary save/edit and memory search no longer block the UI
  thread**; each runs through the task runner with stale-result tokens.
- **Backups take a consistent snapshot**: `PRAGMA wal_checkpoint(TRUNCATE)` before
  copying, and stale `-wal`/`-shm` sidecars are removed on restore.
- **Record page**: saving is asynchronous and the state machine disables buttons
  during save; discard/reset invalidates in-flight callbacks.
- **Settings**: added *Rebuild memory index*.
- **Extraction**: `"null"`/`"none"` mood strings are treated as absent; invalid
  memory confidence falls back to 0.5 rather than truthiness.
- Removed the unused `AppContext.create()` path that wrote `config.json` as a
  side effect.

### Tests performed

`pytest`: **29 passed** (added `test_speech.py` concurrency and CUDA-probe cases,
the GPU-log “not verified” case, a stale-log respawn test and an
idempotent-close test). Offscreen startup smoke test with the real cached Whisper
model. A real concurrent load + transcription race was reproduced and now
succeeds while the load is in flight.

### Known issues

- No live microphone was available in this environment; capture was validated
  with generated WAV audio, not a physical mic.
- First LLM load time varies with disk cache (observed 5–19 s).
- GPU verification still depends on llama.cpp log wording, but `-lv 4` now
  exposes it; unknown wording remains “not verified”, never a false positive.

---

## 2026-12-05 — Milestone 1: complete local voice diary foundation

### Features implemented

- **Voice diary**: start / pause / resume / finish recording, 16 kHz mono WAV,
  level meter, timer, discard, raw transcript preserved separately from the
  cleaned entry, editable before saving.
- **Local transcription**: faster-whisper small preloaded at startup and kept
  resident; CUDA→CPU fallback; Silero VAD check with labelled energy fallback.
- **Entry generation**: LLM JSON analysis for title, cleaned text, mood,
  emotions, events, people, thoughts, memories and follow-ups; strict validation
  and confidence clamping; conservative rule-based cleanup with a visible warning
  when the model is unavailable.
- **SQLite storage**: entries, emotions, people, entry–people links, memories,
  follow-ups, photos, conversations, messages, embeddings, meta; WAL; FTS5 with
  triggers; cascade cleanup.
- **Structured memory**: daily / long-term / episodic kinds; every automatic
  memory stored as `inferred` with confidence; user can edit, confirm or delete.
- **Semantic retrieval**: all-MiniLM-L6-v2 via fastembed, cosine search merged
  with FTS, provenance-rich citations; deterministic hash fallback clearly
  labelled.
- **Companion**: streaming replies grounded in retrieved memories; explicit
  uncertainty for inferred items; no invented facts; conversation history and
  citations persisted; opening message built from the last entry/follow-ups.
- **Model manager**: lazy llama-server spawn, reuse, busy counter, 10-minute idle
  unload, reload, model switching, Windows job object kill-on-close, health
  checks, log capture, verified GPU-offload reporting, clean shutdown.
- **Photos**: attach local images to entries, thumbnails, open/remove.
- **Browsing**: entry list, full-text + semantic search, mood history strip,
  edit/delete, raw transcript toggle, source recording open.
- **Backup/restore**: zip with manifest, optional recordings, staged validation,
  SQLite integrity check, path-safety checks, apply-on-restart.
- **Settings**: model paths/timeout/context/GPU layers/threads, model test and
  unload, Whisper model/device/language/compute, backup/restore, live status.
- **Setup tooling**: `scripts/fetch_models.py` resolves llama.cpp Windows
  binaries and Qwen GGUF files via official APIs; `scripts/check_setup.py`
  reports readiness without downloading.
- **UX**: warm paper theme, serif entry text, one accent, five quiet pages,
  offscreen-testable UI, single-instance lock, rotating logs.

### Files created

```
app/__init__.py  app/__main__.py  app/main.py  app/config.py  app/db.py
app/context.py  app/backup.py
app/llm/{__init__,client,manager}.py
app/speech/{__init__,recorder,vad,transcriber}.py
app/memory/{__init__,embeddings,extraction,retrieval}.py
app/diary/{__init__,service}.py
app/companion/{__init__,service}.py
app/ui/{__init__,theme,widgets,workers,record_page,diary_page,
        companion_page,memories_page,settings_page,main_window}.py
scripts/{fetch_models,check_setup}.py
tests/{conftest,test_db,test_extraction,test_retrieval,test_companion,
       test_manager,test_backup,test_ui_smoke}.py
README.md  ARCHITECTURE.md  CHANGES.md  RESOURCES.md
requirements.txt  run.bat  pytest.ini  .gitignore
```

### Bugs found and fixed during the build

- `SettingsPage.refresh_status()` was called before the data card existed,
  raising `AttributeError`; stats refresh is now guarded.
- `DiaryPage.refresh(select_id=…)` called `open_entry()`, which called
  `refresh()` again — an infinite recursion. It now selects directly.
- `QShortcut(..., activated=…)` is not a valid PySide6 constructor keyword;
  replaced with an explicit `.connect()`.
- The discard button was disabled after transcription, trapping the user; it is
  now enabled for every non-idle state.
- `messages()` returned the *first* N rows instead of the newest N; fixed with a
  subquery that selects newest then re-sorts chronologically.
- Idle unload held the manager lock during process termination and could block
  UI status polling; detach now happens under the lock and termination outside.
- Embedding loader had a dead no-op branch; removed.
- GitHub's `releases/latest` can be a source-only tag (observed `v1.1.1` with no
  Windows assets); the fetch script now walks recent releases for real binaries.
- App startup wrote `config.json` from the context (a global side effect in
  tests); moved to the entry point.

### Tests performed

`pytest`: **18 passed** (Milestone 1; superseded by 29 in Milestone 2).

- DB CRUD, FTS, last-N history, cascade delete.
- Extraction: tidy rules, fenced JSON, clamping, invalid kinds, fallback labels.
- Retrieval: semantic + keyword merge, inferred provenance, hash fallback.
- Companion: memory injection, streaming deltas, persisted messages/citations.
- Manager (fake HTTP server): lazy load, PID reuse, idle unload, reload, GPU log
  verification, model switch, missing-config error.
- Backup: round-trip restore, invalid zip rejection.
- UI (offscreen): five pages build and navigate; saved entry renders.

Manual verification:

- Real llama.cpp Vulkan binary + Qwen2.5-3B Q4_K_M downloaded via
  `scripts/fetch_models.py`; real `llama-server` start, reply, GPU status and idle
  unload exercised (see the entry below when complete).
- Source URLs checked against GitHub/Hugging Face APIs on 2026-12-05.

### Current working status

- App launches, records, transcribes, organises, saves, browses, searches,
  attaches photos, backs up and restores.
- Companion works with a configured GGUF; without one it explains the missing
  model and preserves the user's message.
- No cloud calls at runtime.

### Known issues

- No real microphone was available in the build environment for a live capture
  test; WAV/transcription paths were tested with generated audio and fakes.
- GPU offload depends on llama.cpp log wording; unknown wording reports
  “not verified” rather than guessing.
- `--no-webui` requires a reasonably recent llama.cpp build; very old binaries
  may reject the flag.
- Vision projectors are not exposed in the UI.
- No wake word, global hotkey or TTS (outside the requested scope).

### Next development task (completed in Milestone 2)

1. ~~Run a real transcription of a spoken sample.~~
2. ~~Exercise the real companion and verify load, idle unload and reload.~~
3. ~~Add a “re-index embeddings” action in Settings.~~
4. Consider a per-entry “re-analyse” action that previews memory changes before
   replacing existing inferred memories.
