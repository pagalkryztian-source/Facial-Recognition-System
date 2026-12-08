import zipfile

import cv2
import numpy as np
import pytest

from database.database import Database, DatabaseError
from database.transfer import BundleError, export_bundle, import_bundle
from recognition.service import StudentService

PHOTO = cv2.imencode(".jpg", np.zeros((32, 32, 3), np.uint8))[1].tobytes()
RNG = np.random.default_rng(1)


def machine(path):
    path.mkdir()
    return StudentService(Database(path / "s.db", path / "s.key"), path / "i.bin")


def add(svc, n):
    e = RNG.normal(size=512).astype(np.float32)
    e /= np.linalg.norm(e)
    return svc.register("Test Student", f"{n:09d}", [("front", e)], PHOTO), e


def test_transfer_skips_existing_and_recognises(tmp_path):
    a, b = machine(tmp_path / "a"), machine(tmp_path / "b")
    made = [add(a, n) for n in range(1000)]
    add(b, 0)
    f = tmp_path / "x.cid"
    assert export_bundle(a.db, [i for i, _ in made], f) == 1000
    r = import_bundle(b, f)
    assert (r.imported, r.skipped, r.failed) == (999, 1, [])
    assert b.db.count_students() == 1000
    best = b.index.best(made[5][1])
    assert best.score > 0.99 and b.db.get_student(best.student_id).photo == PHOTO
    assert import_bundle(b, f).imported == 0
    one = tmp_path / "one.cid"
    assert export_bundle(a.db, [made[3][0]], one) == 1


def test_bad_files_and_rollback(tmp_path, monkeypatch):
    a, b = machine(tmp_path / "a"), machine(tmp_path / "b")
    ids = [add(a, n)[0] for n in range(3)]
    f, bad = tmp_path / "x.cid", tmp_path / "bad.cid"
    export_bundle(a.db, ids, f)
    bad.write_bytes(f.read_bytes()[:200])
    with pytest.raises(BundleError):
        import_bundle(b, bad)
    with zipfile.ZipFile(f) as z, zipfile.ZipFile(bad, "w") as out:
        out.writestr("manifest.json", z.read("manifest.json"))
        out.writestr("students.json", b"[]")
    with pytest.raises(BundleError):
        import_bundle(b, bad)
    calls = []
    real = b.db._fernet.encrypt

    class Failing:
        def encrypt(self, data):
            calls.append(1)
            if len(calls) > 3:
                raise DatabaseError("disk full")
            return real(data)

    monkeypatch.setattr(b.db, "_fernet", Failing())
    with pytest.raises(DatabaseError):
        import_bundle(b, f)
    assert b.db.count_students() == 0 and b.db.count_embeddings() == 0
