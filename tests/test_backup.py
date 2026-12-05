from app.backup import BackupService
from app.db import Database


def test_backup_and_restore_round_trip(settings):
    db = Database(settings.db_path)
    entry_id = db.add_entry(
        raw_transcript="raw words",
        text="A day worth keeping.",
        title="Kept day",
    )
    (settings.photos_dir / "photo.jpg").write_bytes(b"fake image bytes")
    db.add_photo(entry_id, str(settings.photos_dir / "photo.jpg"), "test")

    backup = BackupService(db, settings)
    archive = backup.create()
    assert archive.is_file()

    manifest = backup.inspect(archive)
    assert manifest["stats"]["entries"] == 1
    assert manifest["photos"] == 1

    db.add_entry(raw_transcript="later", text="A later day.", title="Later")
    db.close()

    staging, manifest = backup.stage_restore(archive)
    try:
        backup.apply_staged(staging)
    finally:
        backup.cleanup_staging(staging)

    restored = Database(settings.db_path)
    try:
        entries = restored.list_entries()
        assert len(entries) == 1
        assert entries[0]["title"] == "Kept day"
        assert restored.photos_for(entries[0]["id"])[0]["caption"] == "test"
    finally:
        restored.close()


def test_rejects_non_backup_zip(settings, tmp_path):
    import zipfile

    db = Database(settings.db_path)
    backup = BackupService(db, settings)
    bogus = tmp_path / "bogus.zip"
    with zipfile.ZipFile(bogus, "w") as archive:
        archive.writestr("hello.txt", "not a diary")
    try:
        backup.inspect(bogus)
    except Exception as exc:
        assert "manifest" in str(exc).lower() or "backup" in str(exc).lower()
    else:
        raise AssertionError("expected the backup to be rejected")
    finally:
        db.close()
