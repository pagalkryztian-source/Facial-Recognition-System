"""Dedicated local SQLite database. Embeddings and photos are Fernet-encrypted at rest.

Schema v2 (user_version = 2):
    students(id, full_name, school_id UNIQUE NOCASE, photo, registered_at)
    embeddings(id, student_id -> students ON DELETE CASCADE, pose, embedding)
    meta(key, value)   'generation' counts every change to the stored biometrics; the saved
                       search index carries the generation it was built from.
A v1 database (no user_version) is migrated in one transaction after a file backup.
"""
import os
import shutil
import sqlite3
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
from cryptography.fernet import Fernet, InvalidToken

import config

SCHEMA_VERSION = 2

SCHEMA = """
CREATE TABLE IF NOT EXISTS students (
    id            TEXT PRIMARY KEY,
    full_name     TEXT NOT NULL CHECK (length(trim(full_name)) > 0),
    school_id     TEXT NOT NULL UNIQUE COLLATE NOCASE CHECK (length(trim(school_id)) > 0),
    photo         BLOB NOT NULL,
    registered_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS embeddings (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id TEXT NOT NULL REFERENCES students(id) ON DELETE CASCADE,
    pose       TEXT NOT NULL DEFAULT 'front',
    embedding  BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS idx_embeddings_student ON embeddings(student_id);
CREATE INDEX IF NOT EXISTS idx_students_name ON students(full_name COLLATE NOCASE);
"""


class DatabaseError(RuntimeError):
    pass


class DuplicateSchoolIdError(DatabaseError):
    pass


class StudentNotFoundError(DatabaseError):
    pass


@dataclass(frozen=True)
class Student:
    id: str
    full_name: str
    school_id: str
    photo: bytes          # decrypted JPEG
    registered_at: str


@dataclass(frozen=True)
class StudentRow:
    id: str
    full_name: str
    school_id: str


def _like(text: str) -> str:
    return "%" + text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"


class Database:
    def __init__(self, path=config.DB_PATH, key_path=config.KEY_PATH):
        self.path, self._key_path = path, key_path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fernet = Fernet(self._load_key(first_run=not self.path.exists()))
        self._open_and_migrate()

    # ---- key + blobs ----
    def _load_key(self, first_run: bool) -> bytes:
        if self._key_path.exists():
            return self._key_path.read_bytes()
        if not first_run:
            raise DatabaseError(
                f"The encryption key {self._key_path.name} is missing, so the existing "
                "records cannot be decrypted. Restore the key file next to the database.")
        key = Fernet.generate_key()
        fd = os.open(self._key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(key)
        return key

    def encrypt_blob(self, data: bytes) -> bytes:
        return self._fernet.encrypt(data)

    def decrypt_blob(self, token: bytes) -> bytes:
        """Raises cryptography's InvalidToken when the data was not written with this key."""
        return self._fernet.decrypt(token)

    def _decrypt(self, blob: bytes) -> bytes:
        try:
            return self.decrypt_blob(blob)
        except InvalidToken as e:
            raise DatabaseError("Stored data cannot be decrypted with the current key.") from e

    # ---- connection + migration ----
    @contextmanager
    def _conn(self):
        try:
            conn = sqlite3.connect(self.path, timeout=10)
        except sqlite3.Error as e:
            raise DatabaseError(f"Cannot open database: {e}") from e
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            with conn:                      # commit on success, roll back on error
                yield conn
        except sqlite3.IntegrityError as e:
            if "UNIQUE" in str(e):
                raise DuplicateSchoolIdError("That school ID is already registered.") from e
            raise DatabaseError(str(e)) from e
        except sqlite3.Error as e:
            raise DatabaseError(str(e)) from e
        finally:
            conn.close()

    def _open_and_migrate(self):
        with self._conn() as conn:
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            has_students = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='students'").fetchone()
        if version == SCHEMA_VERSION:
            return
        if version > SCHEMA_VERSION:
            raise DatabaseError(f"This database is from a newer CAMPUS ID (schema {version}).")
        if has_students:                                   # v1 -> v2: keep a copy, then migrate
            shutil.copy2(self.path, self.path.with_name(self.path.name + ".v1.bak"))
        self._migrate_to_v2(has_students is not None)

    def _migrate_to_v2(self, existing: bool):
        conn = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("BEGIN IMMEDIATE")
            if existing:
                cols = {r[1] for r in conn.execute("PRAGMA table_info(embeddings)")}
                if "pose" not in cols:                     # v1 samples were all frontal captures
                    conn.execute("ALTER TABLE embeddings ADD COLUMN pose TEXT NOT NULL DEFAULT 'front'")
            for statement in SCHEMA.split(";"):
                if statement.strip():
                    conn.execute(statement)
            conn.execute("INSERT OR IGNORE INTO meta VALUES ('generation', 1)")
            conn.execute("UPDATE meta SET value = value + 1 WHERE key = 'generation'")  # stale index files
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            conn.execute("COMMIT")
        except sqlite3.Error as e:
            conn.execute("ROLLBACK") if conn.in_transaction else None
            raise DatabaseError(f"Database migration failed (your data was not changed): {e}") from e
        finally:
            conn.close()

    @staticmethod
    def _id_taken(conn, school_id, exclude_id=None) -> bool:
        """True if another student has this School ID, whatever the dash placement or case."""
        return conn.execute(
            "SELECT 1 FROM students WHERE replace(school_id, '-', '') = ? COLLATE NOCASE AND id IS NOT ?",
            (school_id.replace("-", ""), exclude_id)).fetchone() is not None

    @staticmethod
    def _bump(conn):
        conn.execute("UPDATE meta SET value = value + 1 WHERE key = 'generation'")

    # ---- writes ----
    def add_student(self, full_name, school_id, samples, photo_jpeg) -> str:
        """samples: [(pose, embedding)]. Student + embeddings are inserted in ONE transaction."""
        student_id = uuid.uuid4().hex
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._conn() as conn:
            if self._id_taken(conn, school_id):
                raise DuplicateSchoolIdError("That school ID is already registered.")
            conn.execute("INSERT INTO students VALUES (?, ?, ?, ?, ?)",
                         (student_id, full_name, school_id, self._fernet.encrypt(photo_jpeg), now))
            conn.executemany(
                "INSERT INTO embeddings (student_id, pose, embedding) VALUES (?, ?, ?)",
                [(student_id, pose, self._fernet.encrypt(np.asarray(e, np.float32).tobytes()))
                 for pose, e in samples])
            self._bump(conn)
        return student_id

    def add_students(self, records) -> tuple[list, list]:
        """Bulk import in ONE transaction. records: (name, school_id, samples, photo, registered_at).
        Existing School IDs are skipped, never overwritten. Returns (added ids, skipped school IDs)."""
        added, skipped = [], []
        with self._conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            taken = {r[0].replace("-", "").lower() for r in conn.execute("SELECT school_id FROM students")}
            for name, school_id, samples, photo, registered_at in records:
                key = school_id.replace("-", "").lower()
                if key in taken:
                    skipped.append(school_id)
                    continue
                student_id = uuid.uuid4().hex
                conn.execute("INSERT INTO students VALUES (?, ?, ?, ?, ?)",
                             (student_id, name, school_id, self._fernet.encrypt(photo), registered_at))
                conn.executemany(
                    "INSERT INTO embeddings (student_id, pose, embedding) VALUES (?, ?, ?)",
                    [(student_id, pose, self._fernet.encrypt(np.asarray(e, np.float32).tobytes()))
                     for pose, e in samples])
                taken.add(key)
                added.append(student_id)
            if added:
                self._bump(conn)
        return added, skipped

    def update_student(self, student_id, full_name, school_id) -> None:
        """Edits the existing row in place; a duplicate School ID is refused by the UNIQUE index."""
        with self._conn() as conn:
            if self._id_taken(conn, school_id, exclude_id=student_id):
                raise DuplicateSchoolIdError("That school ID is already registered.")
            cur = conn.execute("UPDATE students SET full_name = ?, school_id = ? WHERE id = ?",
                               (full_name, school_id, student_id))
            if cur.rowcount != 1:
                raise StudentNotFoundError("That student no longer exists.")

    def delete_student(self, student_id) -> None:
        """Removes the student, the reference photo and every embedding (ON DELETE CASCADE)."""
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM students WHERE id = ?", (student_id,))
            if cur.rowcount != 1:
                raise StudentNotFoundError("That student no longer exists.")
            self._bump(conn)

    # ---- reads ----
    def generation(self) -> int:
        with self._conn() as conn:
            return conn.execute("SELECT value FROM meta WHERE key = 'generation'").fetchone()[0]

    def school_id_exists(self, school_id, exclude_id=None) -> bool:
        with self._conn() as conn:
            return self._id_taken(conn, school_id, exclude_id)

    def count_students(self) -> int:
        with self._conn() as conn:
            return conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]

    def count_embeddings(self, student_id=None) -> int:
        with self._conn() as conn:
            if student_id is None:
                return conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
            return conn.execute("SELECT COUNT(*) FROM embeddings WHERE student_id = ?",
                                (student_id,)).fetchone()[0]

    def search_students(self, query="", limit=config.MANAGE_LIST_LIMIT) -> list[StudentRow]:
        """Students whose name or School ID contains `query`, ordered by name. No photos loaded."""
        text = query.strip()
        clauses, params = ["full_name LIKE ? ESCAPE '\\'", "school_id LIKE ? ESCAPE '\\'"], [_like(text)] * 2
        if text.replace("-", ""):                          # "250448" finds 25-0448-810 (and old IDs)
            clauses.append("replace(school_id, '-', '') LIKE ? ESCAPE '\\'")
            params.append(_like(text.replace("-", "")))
        with self._conn() as conn:
            rows = conn.execute(
                f"SELECT id, full_name, school_id FROM students WHERE {' OR '.join(clauses)} "
                "ORDER BY full_name COLLATE NOCASE, school_id LIMIT ?", (*params, limit)).fetchall()
        return [StudentRow(*r) for r in rows]

    def get_student(self, student_id) -> Student:
        with self._conn() as conn:
            row = conn.execute("SELECT id, full_name, school_id, photo, registered_at "
                               "FROM students WHERE id = ?", (student_id,)).fetchone()
        if row is None:
            raise StudentNotFoundError(f"No student with record ID {student_id}.")
        return Student(row[0], row[1], row[2], self._decrypt(row[3]), row[4])

    def load_samples(self) -> list[tuple[str, str, np.ndarray]]:
        """(student_id, pose, embedding) for every stored sample. Used to (re)build the index."""
        with self._conn() as conn:
            rows = conn.execute("SELECT student_id, pose, embedding FROM embeddings").fetchall()
        return [(sid, pose, np.frombuffer(self._decrypt(blob), dtype=np.float32).copy())
                for sid, pose, blob in rows]
