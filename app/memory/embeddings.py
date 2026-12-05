"""Local embeddings and semantic retrieval.

Primary backend: ``fastembed`` running all-MiniLM-L6-v2 on CPU.  If the model
cannot be downloaded or ONNX Runtime is unavailable, a deterministic hashed
bag-of-words embedding is used and clearly labelled as a lexical fallback.
Nothing here contacts a cloud API; fastembed only downloads model weights once.
"""

from __future__ import annotations

import hashlib
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from ..config import Settings

HASH_MODEL = "hash-256-lexical"
_TOKEN_RE = re.compile(r"[a-z0-9']+", re.IGNORECASE)


class EmbeddingError(RuntimeError):
    pass


class Embedder:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = threading.RLock()
        self._model = None
        self._model_name: str | None = None
        self._degraded = False
        self._error: str | None = None
        self._dim = 256

    @property
    def model_name(self) -> str:
        with self._lock:
            if self._model_name:
                return self._model_name
        return self.settings.embedding_model

    @property
    def degraded(self) -> bool:
        with self._lock:
            return self._degraded

    @property
    def error(self) -> str | None:
        with self._lock:
            return self._error

    def status_text(self) -> str:
        with self._lock:
            if self._model is not None:
                return f"embeddings: {self._model_name} ({self._dim}d)"
            if self._degraded:
                return f"embeddings: {HASH_MODEL} (fallback)"
            return "embeddings: not loaded"

    def _load(self) -> None:
        backend = self.settings.embedding_backend
        if backend in {"auto", "fastembed"}:
            try:
                from fastembed import TextEmbedding

                cache = self.settings.models_dir / "fastembed"
                cache.mkdir(parents=True, exist_ok=True)
                cached = any(cache.iterdir())
                try:
                    if not cached:
                        raise FileNotFoundError("embedding cache is empty")
                    model = TextEmbedding(
                        model_name=self.settings.embedding_model,
                        cache_dir=str(cache),
                        local_files_only=True,
                    )
                except Exception:
                    # Not cached yet: allow the one-time weight download.
                    model = TextEmbedding(
                        model_name=self.settings.embedding_model,
                        cache_dir=str(cache),
                        local_files_only=False,
                    )
                vector = next(iter(model.embed(["warm up"])))
                with self._lock:
                    self._model = model
                    self._model_name = self.settings.embedding_model
                    self._dim = int(np.asarray(vector).reshape(-1).shape[0])
                    self._degraded = False
                    self._error = None
                return
            except Exception as exc:  # noqa: BLE001 - fall back explicitly
                with self._lock:
                    self._error = str(exc)
                if backend == "fastembed":
                    raise EmbeddingError(
                        f"fastembed could not load {self.settings.embedding_model}: {exc}"
                    ) from exc
        with self._lock:
            self._model = None
            self._model_name = HASH_MODEL
            self._dim = 256
            self._degraded = True

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        texts = [t or "" for t in texts]
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        with self._lock:
            if not self._degraded and self._model is None:
                self._load()
            model = self._model
            degraded = self._degraded
        if model is not None:
            try:
                vectors = [np.asarray(v, dtype=np.float32) for v in model.embed(texts)]
                return _normalise(np.vstack(vectors))
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    self._error = str(exc)
                    self._degraded = True
                    self._model = None
                    self._model_name = HASH_MODEL
                    self._dim = 256
                degraded = True
        if not degraded:
            raise EmbeddingError(self._error or "embedding backend unavailable")
        return _normalise(np.vstack([_hash_vector(t, 256) for t in texts]))

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]


def _normalise(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def _hash_vector(text: str, dim: int) -> np.ndarray:
    vector = np.zeros(dim, dtype=np.float32)
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        return vector
    for token in tokens:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        index = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if digest[4] & 1 else -1.0
        vector[index] += sign
    return vector


def vector_to_blob(vector: np.ndarray) -> bytes:
    return np.asarray(vector, dtype=np.float32).tobytes()


def blob_to_vector(blob: bytes, dim: int) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32, count=dim).astype(np.float32)


@dataclass
class SearchHit:
    object_type: str
    object_id: int
    score: float


class MemoryIndex:
    """Keeps the embeddings table in sync with entries and memories."""

    def __init__(self, db, embedder: Embedder) -> None:
        self.db = db
        self.embedder = embedder

    def index_entry(self, entry_id: int) -> None:
        entry = self.db.get_entry(entry_id)
        if not entry:
            return
        text = _entry_text(entry)
        self._store("entry", entry_id, text)

    def index_memory(self, memory_id: int) -> None:
        memory = self.db.get_memory(memory_id)
        if not memory:
            return
        self._store("memory", memory_id, memory["text"])

    def remove(self, object_type: str, object_id: int) -> None:
        self.db.delete_embedding(object_type, object_id)

    def reindex_all(self) -> int:
        count = 0
        for entry in self.db.list_entries(limit=100000):
            self.index_entry(entry["id"])
            count += 1
        for memory in self.db.all_memories_for_index():
            self.index_memory(memory["id"])
            count += 1
        return count

    def _store(self, object_type: str, object_id: int, text: str) -> None:
        vector = self.embedder.embed_one(text)
        self.db.upsert_embedding(
            object_type,
            object_id,
            self.embedder.model_name,
            vector_to_blob(vector),
            int(vector.shape[0]),
        )

    def search(
        self,
        query: str,
        *,
        object_types: Iterable[str] = ("memory", "entry"),
        limit: int = 8,
    ) -> list[SearchHit]:
        types = tuple(object_types)
        rows = self.db.iter_embeddings(types)
        if not rows:
            return []
        model = self.embedder.model_name
        usable = [r for r in rows if r["model"] == model and r["dim"]]
        if not usable:
            return []
        query_vector = self.embedder.embed_one(query)
        hits: list[SearchHit] = []
        for row in usable:
            vector = blob_to_vector(row["vector"], row["dim"])
            if vector.shape[0] != query_vector.shape[0]:
                continue
            score = float(np.dot(query_vector, vector))
            hits.append(SearchHit(row["object_type"], int(row["object_id"]), score))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:limit]


def _entry_text(entry: dict) -> str:
    parts = [entry.get("title") or "", entry.get("text") or ""]
    if entry.get("summary"):
        parts.append(entry["summary"])
    return "\n".join(p for p in parts if p)


def embed_texts(embedder: Embedder, texts: Sequence[str]) -> np.ndarray:
    return embedder.embed(texts)
