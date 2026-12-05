from app.db import Database


def make_db(settings) -> Database:
    return Database(settings.db_path)


def test_close_is_idempotent(settings):
    db = make_db(settings)
    db.close()
    db.close()
    assert db.stats()["entries"] == 0


def test_entry_crud_and_search(settings):
    db = make_db(settings)
    entry_id = db.add_entry(
        raw_transcript="i walked in the garden with maya",
        text="I walked in the garden with Maya.",
        title="Garden walk",
        mood="calm",
        mood_confidence=0.6,
    )
    assert db.get_entry(entry_id)["title"] == "Garden walk"
    assert db.list_entries()[0]["id"] == entry_id
    assert db.entries_on(db.get_entry(entry_id)["entry_date"])[0]["id"] == entry_id
    assert db.dates_with_entries()[0]["count"] == 1

    results = db.search_entries("garden")
    assert [row["id"] for row in results] == [entry_id]

    db.update_entry(entry_id, text="I walked in the garden with Maya and Sam.")
    assert "Sam" in db.get_entry(entry_id)["text"]
    assert db.search_entries("Sam")[0]["id"] == entry_id

    db.add_emotion(entry_id, "calm", 0.5, 0.6)
    assert db.emotions_for(entry_id)[0]["label"] == "calm"

    db.add_followup(entry_id, "Ask how the garden is doing")
    assert db.open_followups()[0]["text"].startswith("Ask how")

    db.delete_entry(entry_id)
    assert db.get_entry(entry_id) is None
    assert db.emotions_for(entry_id) == []
    assert db.open_followups() == []
    db.close()


def test_memories_people_and_embeddings(settings):
    db = make_db(settings)
    entry_id = db.add_entry(raw_transcript="raw", text="Maya loves the sea.", title="Sea")
    person_id = db.upsert_person("Maya", "sister")
    db.link_person(entry_id, person_id, "sister")
    memory_id = db.add_memory(
        kind="longterm",
        text="Maya is the user's sister",
        entry_id=entry_id,
        person_id=person_id,
        confidence=0.8,
        status="inferred",
    )
    assert db.memories_for(entry_id)[0]["id"] == memory_id
    assert db.search_memories("sister")[0]["id"] == memory_id
    assert db.people_with_counts()[0]["entry_count"] == 1
    assert db.person_contexts(person_id)[0]["context"] == "sister"

    db.upsert_embedding("memory", memory_id, "hash-256-lexical", b"\x00\x00\x80?", 1)
    rows = db.iter_embeddings(["memory"])
    assert rows[0]["object_id"] == memory_id

    db.update_memory(memory_id, status="confirmed", confidence=1.0)
    assert db.get_memory(memory_id)["status"] == "confirmed"

    db.delete_memory(memory_id)
    assert db.get_memory(memory_id) is None
    db.close()


def test_conversation_history_returns_last_messages(settings):
    db = make_db(settings)
    conversation = db.create_conversation("Test")
    for index in range(5):
        db.add_message(conversation, "user", f"message {index}")
    messages = db.messages(conversation, limit=2)
    assert [m["content"] for m in messages] == ["message 3", "message 4"]
    db.close()
