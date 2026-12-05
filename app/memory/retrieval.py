"""Memory retrieval for the companion and for diary context.

Retrieval merges semantic cosine search with SQLite FTS keyword search.  Every
returned item carries provenance (date, confidence, confirmed/inferred) so the
companion prompt can distinguish remembered facts from guesses.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..config import Settings
from ..db import Database
from .embeddings import Embedder, MemoryIndex


@dataclass
class Citation:
    kind: str                 # memory | entry | followup
    id: int
    text: str
    date: str | None = None
    confidence: float | None = None
    status: str | None = None
    score: float = 0.0
    memory_kind: str | None = None

    @property
    def label(self) -> str:
        if self.kind == "entry":
            base = f"Diary entry {self.date or ''}".strip()
        elif self.kind == "followup":
            base = "Open follow-up"
        else:
            base = f"{self.memory_kind or 'memory'} memory"
            if self.date:
                base += f" from {self.date}"
        if self.status == "inferred":
            base += " (inferred, unconfirmed)"
        elif self.status == "confirmed":
            base += " (confirmed)"
        return base

    def as_dict(self) -> dict:
        return {
            "kind": self.kind,
            "id": self.id,
            "label": self.label,
            "text": self.text,
            "date": self.date,
            "confidence": self.confidence,
            "status": self.status,
            "score": round(self.score, 4),
        }


class Retriever:
    def __init__(
        self,
        db: Database,
        index: MemoryIndex,
        embedder: Embedder,
        settings: Settings,
    ) -> None:
        self.db = db
        self.index = index
        self.embedder = embedder
        self.settings = settings

    def retrieve(self, query: str, *, limit: int | None = None) -> list[Citation]:
        limit = limit or self.settings.max_context_memories
        found: dict[tuple[str, int], Citation] = {}

        # 1. semantic search (skipped silently when no embeddings exist yet)
        try:
            hits = self.index.search(
                query, object_types=("memory", "entry"), limit=limit * 3
            )
        except Exception:
            hits = []
        for hit in hits:
            citation = self._load(hit.object_type, hit.object_id, hit.score)
            if citation:
                _keep_best(found, citation)

        # 2. keyword search, useful when the embedding backend is degraded
        for memory in self.db.search_memories(query, limit=limit):
            citation = self._memory_citation(memory, 0.5)
            _keep_best(found, citation)
        for entry in self.db.search_entries(query, limit=limit):
            citation = self._entry_citation(entry, 0.45)
            _keep_best(found, citation)

        ordered = sorted(found.values(), key=lambda c: c.score, reverse=True)
        return ordered[:limit]

    def recent_context(
        self, *, entries: int = 3, memories: int = 8
    ) -> list[Citation]:
        citations: list[Citation] = []
        for entry in self.db.recent_entries(limit=entries):
            citations.append(self._entry_citation(entry, 0.2))
        for memory in self.db.list_memories(limit=memories):
            citations.append(self._memory_citation(memory, 0.2))
        return citations

    def open_followups(self, limit: int = 5) -> list[Citation]:
        return [
            Citation(
                kind="followup",
                id=row["id"],
                text=row["text"],
                date=(row.get("created_at") or "")[:10] or None,
                score=0.3,
            )
            for row in self.db.open_followups(limit=limit)
        ]

    def render_for_prompt(self, citations: list[Citation]) -> str:
        if not citations:
            return "No stored memories matched this conversation yet."
        lines = []
        for citation in citations:
            confidence = (
                f", confidence {citation.confidence:.2f}"
                if citation.confidence is not None
                else ""
            )
            lines.append(
                f"- [{citation.label}{confidence}] {citation.text}"
            )
        return "\n".join(lines)

    # -- helpers -------------------------------------------------------
    def _load(self, object_type: str, object_id: int, score: float) -> Citation | None:
        if object_type == "memory":
            memory = self.db.get_memory(object_id)
            return self._memory_citation(memory, score) if memory else None
        if object_type == "entry":
            entry = self.db.get_entry(object_id)
            return self._entry_citation(entry, score) if entry else None
        return None

    def _memory_citation(self, memory: dict, score: float) -> Citation:
        date = None
        if memory.get("entry_id"):
            entry = self.db.get_entry(int(memory["entry_id"]))
            if entry:
                date = entry.get("entry_date")
        if not date:
            date = (memory.get("created_at") or "")[:10] or None
        return Citation(
            kind="memory",
            id=int(memory["id"]),
            text=memory["text"],
            date=date,
            confidence=memory.get("confidence"),
            status=memory.get("status"),
            score=score,
            memory_kind=memory.get("kind"),
        )

    def _entry_citation(self, entry: dict, score: float) -> Citation:
        text = (entry.get("summary") or entry.get("text") or "").strip()
        if len(text) > 400:
            text = text[:397].rstrip() + "..."
        return Citation(
            kind="entry",
            id=int(entry["id"]),
            text=text,
            date=entry.get("entry_date"),
            confidence=None,
            status=None,
            score=score,
        )


def _keep_best(store: dict[tuple[str, int], Citation], citation: Citation) -> None:
    key = (citation.kind, citation.id)
    existing = store.get(key)
    if existing is None or citation.score > existing.score:
        store[key] = citation
