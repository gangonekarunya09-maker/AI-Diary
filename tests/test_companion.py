from app.companion.service import CompanionService
from app.db import Database
from app.memory.embeddings import Embedder, MemoryIndex
from app.memory.retrieval import Retriever


class FakeStreamingLLM:
    def __init__(self, pieces):
        self.pieces = pieces
        self.messages = None

    def stream_chat(self, messages, **kwargs):
        self.messages = messages
        for piece in self.pieces:
            yield piece


def test_companion_uses_memories_and_saves_messages(settings):
    db = Database(settings.db_path)
    embedder = Embedder(settings)
    index = MemoryIndex(db, embedder)
    retriever = Retriever(db, index, embedder, settings)
    llm = FakeStreamingLLM(["That sounds ", "like a good day."])
    companion = CompanionService(db, llm, retriever, settings)

    entry_id = db.add_entry(
        raw_transcript="raw",
        text="Maya and I walked by the river.",
        title="River walk",
    )
    memory_id = db.add_memory(
        kind="longterm",
        text="Maya is a close friend",
        entry_id=entry_id,
        confidence=0.8,
        status="inferred",
    )
    index.index_entry(entry_id)
    index.index_memory(memory_id)

    conversation = companion.current_conversation()
    deltas = []
    reply, citations = companion.respond(
        conversation, "I saw Maya today", on_delta=deltas.append
    )
    assert reply == "That sounds like a good day."
    assert "".join(deltas) == reply
    assert citations
    assert any("Maya" in c.text for c in citations)

    system = llm.messages[0]
    assert system["role"] == "system"
    assert "Maya" in system["content"]
    assert "inferred, unconfirmed" in system["content"]

    history = companion.history(conversation)
    assert [m["role"] for m in history] == ["user", "assistant"]
    assert history[0]["content"] == "I saw Maya today"
    db.close()
