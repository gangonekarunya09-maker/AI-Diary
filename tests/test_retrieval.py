from app.db import Database
from app.memory.embeddings import Embedder, MemoryIndex
from app.memory.retrieval import Retriever


def build(settings):
    db = Database(settings.db_path)
    embedder = Embedder(settings)
    index = MemoryIndex(db, embedder)
    retriever = Retriever(db, index, embedder, settings)
    return db, index, retriever


def test_semantic_and_keyword_retrieval(settings):
    db, index, retriever = build(settings)
    entry_id = db.add_entry(
        raw_transcript="raw",
        text="I hiked up the hill with Maya and we saw the sea.",
        title="Hill walk",
        mood="happy",
        mood_confidence=0.7,
    )
    memory_id = db.add_memory(
        kind="longterm",
        text="Maya is a close friend who loves hiking",
        entry_id=entry_id,
        confidence=0.8,
        status="inferred",
    )
    index.index_entry(entry_id)
    index.index_memory(memory_id)

    hits = retriever.retrieve("hiking with Maya")
    kinds = {(c.kind, c.id) for c in hits}
    assert ("memory", memory_id) in kinds
    assert any(c.kind == "entry" and c.id == entry_id for c in hits)

    memory = next(c for c in hits if c.kind == "memory")
    assert memory.status == "inferred"
    assert "unconfirmed" in memory.label
    rendered = retriever.render_for_prompt(hits)
    assert "Maya" in rendered
    assert "inferred" in rendered

    recent = retriever.recent_context(entries=1, memories=1)
    assert any(c.kind == "entry" for c in recent)
    db.close()


def test_hash_fallback_is_labelled(settings):
    db, index, _ = build(settings)
    index.index_entry(
        db.add_entry(raw_transcript="raw", text="A walk by the river", title="River")
    )
    assert index.embedder.degraded
    assert index.embedder.model_name.startswith("hash")
    assert index.search("river", object_types=("entry",))
    db.close()
