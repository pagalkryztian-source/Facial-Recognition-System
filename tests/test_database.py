import os
import sqlite3
import sys

import numpy as np
import pytest
from cryptography.fernet import Fernet

from database.database import (Database, DatabaseError, DuplicateSchoolIdError, StudentNotFoundError)

PHOTO = b"\xff\xd8PHOTO-MARKER-123456\xff\xd9"


def emb(seed):
    return np.random.default_rng(seed).standard_normal(512).astype(np.float32)


def samples(*seeds, pose="front"):
    return [(pose, emb(s)) for s in seeds]


def test_first_launch_creates_v2_database_and_key(tmp_path):
    Database(tmp_path / "x" / "campus_id.db", tmp_path / "x" / "campus_id.key")
    con = sqlite3.connect(tmp_path / "x" / "campus_id.db")
    assert con.execute("PRAGMA user_version").fetchone()[0] == 2
    assert {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")} >= \
        {"students", "embeddings", "meta"}
    idx = {r[1] for r in con.execute("SELECT * FROM sqlite_master WHERE type='index'")}
    assert {"idx_embeddings_student", "idx_students_name"} <= idx


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions")
def test_key_file_is_owner_only(db):
    assert os.stat(db._key_path).st_mode & 0o777 == 0o600


def test_register_and_read_back(db):
    sid = db.add_student("Ana Reyes", "21-0001", [("front", emb(1)), ("left", emb(2))], PHOTO)
    s = db.get_student(sid)
    assert (s.full_name, s.school_id, s.photo) == ("Ana Reyes", "21-0001", PHOTO)
    rows = db.load_samples()
    assert sorted(r[1] for r in rows) == ["front", "left"] and all(r[0] == sid for r in rows)
    assert np.array_equal(next(r[2] for r in rows if r[1] == "left"), emb(2))


def test_duplicate_school_id_rejected_case_insensitively_and_leaves_nothing_behind(db):
    db.add_student("Ana", "ab-123", samples(1), PHOTO)
    g = db.generation()
    with pytest.raises(DuplicateSchoolIdError):
        db.add_student("Ben", "AB-123", samples(2, 3), PHOTO)
    assert db.count_students() == 1 and db.count_embeddings() == 1 and db.generation() == g


def test_update_edits_in_place_and_never_creates_a_student(db):
    a = db.add_student("Ana", "1", samples(1), PHOTO)
    db.add_student("Ben", "2", samples(2), PHOTO)
    emb_rows, gen = db.count_embeddings(), db.generation()
    db.update_student(a, "Ana Maria", "1-A")
    s = db.get_student(a)
    assert (s.full_name, s.school_id, s.photo) == ("Ana Maria", "1-A", PHOTO)
    assert db.count_students() == 2 and db.count_embeddings() == emb_rows
    assert db.generation() == gen            # biometrics untouched: the index stays valid


def test_update_to_an_existing_school_id_is_refused_and_changes_nothing(db):
    a = db.add_student("Ana", "1", samples(1), PHOTO)
    db.add_student("Ben", "2", samples(2), PHOTO)
    with pytest.raises(DuplicateSchoolIdError):
        db.update_student(a, "Changed Name", "2")
    assert db.get_student(a).full_name == "Ana" and db.get_student(a).school_id == "1"
    db.update_student(a, "Ana", "1")        # keeping your own ID is fine
    assert not db.school_id_exists("1", exclude_id=a) and db.school_id_exists("1")


def test_update_missing_student(db):
    with pytest.raises(StudentNotFoundError):
        db.update_student("nope", "X Y", "9")


def test_delete_removes_photo_and_every_embedding(db):
    a = db.add_student("Ana", "1", samples(1, 2, 3), PHOTO)
    b = db.add_student("Ben", "2", samples(4), PHOTO)
    g = db.generation()
    db.delete_student(a)
    assert db.count_students() == 1 and db.count_embeddings() == 1
    assert {r[0] for r in db.load_samples()} == {b}
    assert db.generation() == g + 1
    with pytest.raises(StudentNotFoundError):
        db.get_student(a)
    raw = sqlite3.connect(db.path)
    assert raw.execute("SELECT COUNT(*) FROM embeddings WHERE student_id=?", (a,)).fetchone()[0] == 0
    with pytest.raises(StudentNotFoundError):
        db.delete_student(a)


def test_search_by_name_or_id_is_case_insensitive_and_escapes_wildcards(db):
    db.add_student("Maria Santos", "21-0001", samples(1), PHOTO)
    db.add_student("Mario Cruz", "21-0002", samples(2), PHOTO)
    db.add_student("100% Real_Name", "X-1", samples(3), PHOTO)
    names = lambda q: [r.full_name for r in db.search_students(q)]
    assert names("") == ["100% Real_Name", "Maria Santos", "Mario Cruz"]
    assert names("mari") == ["Maria Santos", "Mario Cruz"]
    assert names("0002") == ["Mario Cruz"] and names("21-") == ["Maria Santos", "Mario Cruz"]
    assert names("%") == ["100% Real_Name"] and names("_") == ["100% Real_Name"]
    assert len(db.search_students("", limit=2)) == 2


def test_records_survive_reopening(tmp_path):
    paths = (tmp_path / "a.db", tmp_path / "a.key")
    sid = Database(*paths).add_student("Ana", "1", samples(1), PHOTO)
    again = Database(*paths)
    assert again.count_students() == 1 and again.get_student(sid).full_name == "Ana"


def test_embeddings_and_photo_are_encrypted_at_rest(db):
    e = emb(5)
    db.add_student("Ana", "1", [("front", e)], PHOTO)
    raw = db.path.read_bytes()
    assert PHOTO not in raw and e.tobytes()[:64] not in raw


def test_missing_key_for_existing_database_is_an_error_not_a_silent_new_key(tmp_path):
    paths = (tmp_path / "a.db", tmp_path / "a.key")
    Database(*paths).add_student("Ana", "1", samples(1), PHOTO)
    paths[1].unlink()
    with pytest.raises(DatabaseError, match="key"):
        Database(*paths)


def test_wrong_key_is_reported(tmp_path):
    paths = (tmp_path / "a.db", tmp_path / "a.key")
    sid = Database(*paths).add_student("Ana", "1", samples(1), PHOTO)
    paths[1].write_bytes(Fernet.generate_key())
    with pytest.raises(DatabaseError, match="decrypt"):
        Database(*paths).get_student(sid)


# ---------------- migration from the v1 database shipped with the first release ----------------
V1_SCHEMA = """
CREATE TABLE students (id TEXT PRIMARY KEY, full_name TEXT NOT NULL,
    school_id TEXT NOT NULL UNIQUE COLLATE NOCASE, photo BLOB NOT NULL, registered_at TEXT NOT NULL);
CREATE TABLE embeddings (id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id TEXT NOT NULL REFERENCES students(id) ON DELETE CASCADE, embedding BLOB NOT NULL);
CREATE INDEX idx_embeddings_student ON embeddings(student_id);
"""


def make_v1(tmp_path, n_students=3, per=8):
    """Build a genuine v1 database (no user_version, no pose column) using the same key format."""
    paths = (tmp_path / "v1.db", tmp_path / "v1.key")
    key = Fernet.generate_key()
    paths[1].write_bytes(key)
    f = Fernet(key)
    con = sqlite3.connect(paths[0])
    con.executescript(V1_SCHEMA)
    for i in range(n_students):
        con.execute("INSERT INTO students VALUES (?,?,?,?,?)",
                    (f"id{i}", f"Student {i}", f"S-{i}", f.encrypt(PHOTO), "2026-01-01T00:00:00+00:00"))
        for j in range(per):
            con.execute("INSERT INTO embeddings (student_id, embedding) VALUES (?,?)",
                        (f"id{i}", f.encrypt(emb(i * 100 + j).tobytes())))
    con.commit()
    con.close()
    return paths


def test_v1_database_migrates_without_losing_a_single_record(tmp_path):
    paths = make_v1(tmp_path)
    before = paths[0].read_bytes()
    db = Database(*paths)
    assert sqlite3.connect(paths[0]).execute("PRAGMA user_version").fetchone()[0] == 2
    assert db.count_students() == 3 and db.count_embeddings() == 24
    assert paths[0].with_name("v1.db.v1.bak").read_bytes() == before      # untouched backup
    s = db.get_student("id1")
    assert (s.full_name, s.school_id, s.photo) == ("Student 1", "S-1", PHOTO)
    rows = db.load_samples()
    assert {r[1] for r in rows} == {"front"}                              # v1 samples were all frontal
    assert np.array_equal(next(r[2] for r in rows if r[0] == "id2"), emb(200))
    db.add_student("New", "N-1", [("left", emb(9))], PHOTO)               # and it is fully usable
    assert Database(*paths).count_students() == 4                         # reopening does not re-migrate


def test_failed_migration_leaves_the_data_untouched(tmp_path, monkeypatch):
    paths = make_v1(tmp_path, 2, 2)
    monkeypatch.setattr("database.database.SCHEMA", "CREATE TABLE broken (")
    with pytest.raises(DatabaseError, match="migration failed"):
        Database(*paths)
    con = sqlite3.connect(paths[0])
    assert con.execute("PRAGMA user_version").fetchone()[0] == 0
    assert con.execute("SELECT COUNT(*) FROM students").fetchone()[0] == 2
    assert "pose" not in {r[1] for r in con.execute("PRAGMA table_info(embeddings)")}   # rolled back
