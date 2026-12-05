"""Diary use-cases: analyse a transcript, persist an entry, manage photos."""

from __future__ import annotations

import hashlib
import logging
import shutil
from datetime import datetime
from pathlib import Path

from ..config import Settings
from ..db import Database
from ..memory.embeddings import MemoryIndex
from ..memory.extraction import AnalysisResult, DiaryAnalyzer

log = logging.getLogger("aidairy.diary")


class DiaryError(RuntimeError):
    pass


class DiaryService:
    def __init__(
        self,
        db: Database,
        analyzer: DiaryAnalyzer,
        index: MemoryIndex,
        settings: Settings,
    ) -> None:
        self.db = db
        self.analyzer = analyzer
        self.index = index
        self.settings = settings

    # -- analysis ------------------------------------------------------
    def organize(
        self, transcript: str, *, when: datetime | None = None
    ) -> AnalysisResult:
        if not (transcript or "").strip():
            raise DiaryError("there is no transcript to organise")
        return self.analyzer.analyze(transcript, when=when)

    # -- persistence ---------------------------------------------------
    def save(
        self,
        transcript: str,
        analysis: AnalysisResult,
        *,
        entry_date: str | None = None,
        audio_path: str | None = None,
    ) -> int:
        entry_id = self.db.add_entry(
            raw_transcript=transcript,
            text=analysis.entry_text,
            title=analysis.title,
            mood=analysis.mood,
            mood_confidence=analysis.mood_confidence,
            summary=analysis.summary,
            audio_path=audio_path,
            analysis_json=analysis.as_json(),
            entry_date=entry_date,
            analysis_source=analysis.source,
        )

        for emotion in analysis.emotions:
            self.db.add_emotion(
                entry_id, emotion.label, emotion.intensity, emotion.confidence
            )

        for person in analysis.people:
            person_id = self.db.upsert_person(person.name, person.context)
            self.db.link_person(entry_id, person_id, person.context)

        for candidate in analysis.memories:
            memory_id = self.db.add_memory(
                kind=candidate.kind,
                text=candidate.text,
                entry_id=entry_id,
                confidence=candidate.confidence,
                status="inferred",
            )
            self._index_quietly("memory", memory_id)

        for followup in analysis.followups:
            self.db.add_followup(entry_id, followup)

        self._index_quietly("entry", entry_id)
        return entry_id

    def _index_quietly(self, kind: str, object_id: int) -> None:
        """Indexing is auxiliary: a failed embedding must not lose the entry."""
        try:
            if kind == "memory":
                self.index.index_memory(object_id)
            else:
                self.index.index_entry(object_id)
        except Exception as exc:  # noqa: BLE001
            log.warning("could not index %s %s: %s", kind, object_id, exc)

    def update_entry(self, entry_id: int, **fields) -> None:
        self.db.update_entry(entry_id, **fields)
        self._index_quietly("entry", entry_id)

    def delete_entry(self, entry_id: int) -> None:
        for photo in self.db.photos_for(entry_id):
            try:
                Path(photo["path"]).unlink(missing_ok=True)
            except OSError:
                pass
        entry = self.db.get_entry(entry_id)
        self.db.delete_entry(entry_id)
        if entry and entry.get("audio_path"):
            try:
                Path(entry["audio_path"]).unlink(missing_ok=True)
            except OSError:
                pass

    # -- photos --------------------------------------------------------
    def attach_photo(self, entry_id: int, source: str | Path) -> dict:
        entry = self.db.get_entry(entry_id)
        if not entry:
            raise DiaryError("entry not found")
        source_path = Path(source)
        if not source_path.is_file():
            raise DiaryError(f"photo not found: {source_path}")
        suffix = source_path.suffix.lower()
        if suffix not in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}:
            raise DiaryError(f"unsupported image type: {suffix}")
        digest = hashlib.sha1(source_path.read_bytes()).hexdigest()[:8]
        target = (
            self.settings.photos_dir
            / f"{entry.get('entry_date') or 'undated'}-{entry_id}-{digest}{suffix}"
        )
        self.settings.photos_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, target)
        photo_id = self.db.add_photo(entry_id, str(target), source_path.stem)
        return {
            "id": photo_id,
            "entry_id": entry_id,
            "path": str(target),
            "caption": source_path.stem,
        }

    def photos(self, entry_id: int) -> list[dict]:
        return self.db.photos_for(entry_id)

    def delete_photo(self, photo_id: int) -> None:
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT path FROM photos WHERE id=?", (photo_id,)
            ).fetchone()
        if row:
            try:
                Path(row["path"]).unlink(missing_ok=True)
            except OSError:
                pass
        self.db.delete_photo(photo_id)
