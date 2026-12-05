"""Local backup and restore of diary data.

A backup is a plain zip containing the SQLite database, attached photos and an
optional copy of the recordings.  Restore is staged and validated first; the
caller must close the database before applying it (the UI quits afterwards so
the restored data is loaded cleanly on the next start).
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path

from .config import Settings
from .db import Database

MANIFEST = "manifest.json"
ALLOWED_ROOTS = ("diary.db", "photos/", "recordings/", MANIFEST)


class BackupError(RuntimeError):
    pass


class BackupService:
    def __init__(self, db: Database, settings: Settings) -> None:
        self.db = db
        self.settings = settings

    def create(self, *, include_recordings: bool = False) -> Path:
        self.settings.backups_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        target = self.settings.backups_dir / f"ai-diary-backup-{stamp}.zip"

        self.db.checkpoint()

        stats = self.db.stats()
        manifest = {
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "stats": stats,
            "include_recordings": include_recordings,
            "app": "AI Diary",
        }

        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
            if self.settings.db_path.is_file():
                archive.write(self.settings.db_path, "diary.db")
            for photo in sorted(self.settings.photos_dir.glob("*")):
                if photo.is_file():
                    archive.write(photo, f"photos/{photo.name}")
            if include_recordings:
                for recording in sorted(self.settings.recordings_dir.glob("*")):
                    if recording.is_file():
                        archive.write(recording, f"recordings/{recording.name}")
            archive.writestr(MANIFEST, json.dumps(manifest, indent=2))
        return target

    def inspect(self, zip_path: str | Path) -> dict:
        path = Path(zip_path)
        if not path.is_file():
            raise BackupError(f"backup not found: {path}")
        try:
            with zipfile.ZipFile(path) as archive:
                names = archive.namelist()
                if MANIFEST not in names:
                    raise BackupError("not an AI Diary backup (manifest missing)")
                manifest = json.loads(archive.read(MANIFEST).decode("utf-8"))
        except zipfile.BadZipFile as exc:
            raise BackupError("the selected file is not a valid zip archive") from exc
        except (OSError, ValueError) as exc:
            raise BackupError(f"could not read backup: {exc}") from exc
        manifest["files"] = len(names)
        manifest["photos"] = sum(1 for n in names if n.startswith("photos/"))
        manifest["recordings"] = sum(1 for n in names if n.startswith("recordings/"))
        return manifest

    def stage_restore(self, zip_path: str | Path) -> tuple[Path, dict]:
        """Extract to a temp folder and verify the database opens."""
        manifest = self.inspect(zip_path)
        staging = Path(tempfile.mkdtemp(prefix="ai-diary-restore-"))
        try:
            with zipfile.ZipFile(zip_path) as archive:
                for member in archive.infolist():
                    name = member.filename.replace("\\", "/")
                    if not any(
                        name == root or name.startswith(root) for root in ALLOWED_ROOTS
                    ):
                        raise BackupError(f"unexpected file in backup: {name}")
                    if name.startswith("/") or ".." in Path(name).parts:
                        raise BackupError(f"unsafe path in backup: {name}")
                    archive.extract(member, staging)
        except zipfile.BadZipFile as exc:
            raise BackupError("the selected file is not a valid zip archive") from exc

        database = staging / "diary.db"
        if not database.is_file():
            raise BackupError("backup does not contain diary.db")
        try:
            connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
            try:
                check = connection.execute("PRAGMA quick_check").fetchone()
                tables = {
                    row[0]
                    for row in connection.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    )
                }
            finally:
                connection.close()
        except sqlite3.Error as exc:
            raise BackupError(f"backup database is unreadable: {exc}") from exc
        if not check or check[0] != "ok":
            raise BackupError("backup database failed its integrity check")
        if "entries" not in tables:
            raise BackupError("backup database has no diary entries table")
        return staging, manifest

    def apply_staged(self, staging: str | Path) -> None:
        """Replace local data with a staged backup.

        The caller must close the database first.  Existing photos and
        recordings are cleared so the database and files stay consistent.
        """
        staging_path = Path(staging)
        database = staging_path / "diary.db"
        if not database.is_file():
            raise BackupError("staged backup is missing diary.db")

        self.settings.photos_dir.mkdir(parents=True, exist_ok=True)
        for suffix in ("-wal", "-shm"):
            sidecar = Path(str(self.settings.db_path) + suffix)
            sidecar.unlink(missing_ok=True)
        shutil.copy2(database, self.settings.db_path)

        _replace_directory(staging_path / "photos", self.settings.photos_dir)
        if (staging_path / "recordings").is_dir():
            _replace_directory(
                staging_path / "recordings", self.settings.recordings_dir
            )

    def cleanup_staging(self, staging: str | Path) -> None:
        shutil.rmtree(staging, ignore_errors=True)


def _replace_directory(source: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for existing in target.glob("*"):
        if existing.is_file():
            try:
                existing.unlink()
            except OSError:
                pass
    if not source.is_dir():
        return
    for item in source.glob("*"):
        if item.is_file():
            shutil.copy2(item, target / item.name)
