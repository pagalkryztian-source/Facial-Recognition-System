import numpy as np
import pytest

import config
from database.database import DuplicateSchoolIdError
from recognition.index import FaceIndex
from recognition.matching import normalize
from recognition.service import StudentService
from validation import ValidationError

PHOTO = b"\xff\xd8photo\xff\xd9"
ID1, ID2, ID3 = "25-0001-111", "25-0002-222", "25-0003-333"


def unit(seed):
    return normalize(np.random.default_rng(seed).standard_normal(config.EMBEDDING_DIM))


def samples(base_seed):
    """Three poses x 2 noisy samples of one 'person'."""
    out = []
    for p, pose in enumerate(config.POSES):
        centre = unit(base_seed * 10 + p)
        out += [(pose, normalize(centre + 0.05 * unit(1000 + base_seed * 10 + p * 2 + k))) for k in range(2)]
    return out


def assert_consistent(svc):
    """The invariant: the live index holds exactly the templates implied by the database."""
    fresh = StudentService.__new__(StudentService)
    fresh.db = svc.db
    rebuilt = FaceIndex(256)
    by = {}
    for sid, pose, emb in svc.db.load_samples():
        by.setdefault(sid, []).append((pose, emb))
    from recognition.matching import templates_from_samples
    for sid, ss in by.items():
        for pose, t in templates_from_samples(ss).items():
            rebuilt.upsert(sid, pose, t)
    assert len(svc.index) == len(rebuilt) == svc.db.count_students()
    assert svc.index.template_count == rebuilt.template_count
    for sid in by:
        for pose in config.POSES:
            a, b = svc.index._row.get((sid, pose)), rebuilt._row.get((sid, pose))
            assert (a is None) == (b is None)
            if a is not None:
                assert np.allclose(svc.index._mat[a], rebuilt._mat[b], atol=1e-6)
    assert svc.index.generation == svc.db.generation()


def test_register_updates_database_and_index_together(service):
    sid = service.register("Ana Reyes", ID1, samples(1), PHOTO)
    assert service.db.count_students() == 1 and service.db.count_embeddings() == 6
    assert service.index.template_count == 3 and sid in service.index
    assert service.index.search(samples(1)[0][1]).student_id == sid
    assert_consistent(service)


def test_register_validates_input(service):
    for name, sid in [("", ID1), ("A", ID1), ("Ana1", ID1), ("Ana_B", ID1), ("Ana", ""), ("Ana", "bad id!"), ("Ana", "25-0001"), ("Ana", "1")]:
        with pytest.raises(ValidationError):
            service.register(name, sid, samples(1), PHOTO)
    assert service.db.count_students() == 0 and len(service.index) == 0


def test_duplicate_school_id_changes_neither_database_nor_index(service):
    service.register("Ana", ID1, samples(1), PHOTO)
    with pytest.raises(DuplicateSchoolIdError):
        service.register("Ben", ID1, samples(2), PHOTO)
    assert service.db.count_students() == 1 and len(service.index) == 1
    assert_consistent(service)


def test_find_duplicate_catches_the_same_face_but_not_a_new_one(service):
    sid = service.register("Ana", ID1, samples(1), PHOTO)
    again = [(p, normalize(e + 0.02 * unit(77))) for p, e in samples(1)]
    assert service.find_duplicate(again)[0] == sid
    assert service.find_duplicate(samples(2)) is None


def test_delete_removes_photo_embeddings_and_index_entries(service):
    a = service.register("Ana", ID1, samples(1), PHOTO)
    b = service.register("Ben", ID2, samples(2), PHOTO)
    service.delete(a)
    assert service.db.count_students() == 1 and service.db.count_embeddings() == 6
    assert a not in service.index and b in service.index and service.index.template_count == 3
    assert service.index.search(samples(1)[0][1]).student_id != a
    assert_consistent(service)


def test_edit_changes_the_record_not_the_biometrics(service):
    a = service.register("Ana", ID1, samples(1), PHOTO)
    gen, templates = service.db.generation(), service.index.template_count
    service.update(a, "  Ana   Maria ", "25-0009-999")
    s = service.db.get_student(a)
    assert (s.full_name, s.school_id) == ("Ana Maria", "25-0009-999")
    assert service.db.count_students() == 1 and service.index.template_count == templates
    assert service.db.generation() == gen
    with pytest.raises(ValidationError):
        service.update(a, "", "25-0009-999")
    assert service.db.get_student(a).full_name == "Ana Maria"


def test_saved_index_is_reused_only_when_it_matches_the_database(db, tmp_path):
    path = tmp_path / "idx.bin"
    svc = StudentService(db, path)
    for i in range(1, 4):
        svc.register(f"Student {'ABC'[i - 1]}", f"25-000{i}-111", samples(i), PHOTO)
    svc.flush()
    again = StudentService(db, path)
    assert again.index.generation == db.generation() and len(again.index) == 3
    assert_consistent(again)


@pytest.mark.parametrize("damage", ["stale", "corrupt", "deleted"])
def test_stale_corrupt_or_missing_index_is_rebuilt_from_the_database(db, tmp_path, damage):
    path = tmp_path / "idx.bin"
    svc = StudentService(db, path)
    a = svc.register("Ana", ID1, samples(1), PHOTO)
    svc.flush()
    if damage == "stale":                    # DB changed after the index file was written (a crash)
        db.add_student("Ben", ID2, [("front", unit(5))], PHOTO)
    elif damage == "corrupt":
        path.write_bytes(b"garbage" * 100)
    else:
        path.unlink()
    again = StudentService(db, path)
    assert_consistent(again)
    assert a in again.index and len(again.index) == db.count_students()


def test_index_failure_after_commit_recovers_from_the_database(service, monkeypatch):
    real = FaceIndex.upsert
    calls = {"n": 0}

    def flaky(self, *a, **k):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("simulated failure mid-update")
        return real(self, *a, **k)

    monkeypatch.setattr(FaceIndex, "upsert", flaky)
    with pytest.raises(RuntimeError):
        service.register("Ana", ID1, samples(1), PHOTO)
    monkeypatch.setattr(FaceIndex, "upsert", real)
    assert service.db.count_students() == 1
    assert_consistent(service)               # the index was rebuilt from SQLite, not left half-updated


def test_school_id_is_normalised_and_dashless_duplicates_are_caught(service):
    a = service.register("Ana", "250001111", samples(1), PHOTO)          # typed without dashes
    assert service.db.get_student(a).school_id == ID1                    # stored in the standard format
    with pytest.raises(DuplicateSchoolIdError):
        service.register("Ben", "25-0001-111", samples(2), PHOTO)
    b = service.register("Ben", ID2, samples(2), PHOTO)
    with pytest.raises(DuplicateSchoolIdError):
        service.update(b, "Ben", "250001111")                            # same ID, other spelling
    assert service.db.get_student(b).school_id == ID2


def test_a_legacy_unformatted_id_is_found_and_duplicates_of_it_are_refused(db):
    legacy = db.add_student("Old Record", "283274741", [("front", unit(1))], PHOTO)   # v1-style ID
    assert [r.id for r in db.search_students("283274741")] == [legacy]
    assert [r.id for r in db.search_students("28-3274")] == [legacy]
    assert db.school_id_exists("28-3274-741") and not db.school_id_exists("28-3274-741", exclude_id=legacy)
    with pytest.raises(DuplicateSchoolIdError):
        db.add_student("Another", "28-3274-741", [("front", unit(2))], PHOTO)


def test_closest_reports_the_most_similar_registered_student(service):
    a = service.register("Ana", ID1, samples(1), PHOTO)
    assert service.closest(samples(1))[0] == a and service.closest(samples(1))[1] > 0.99
    assert service.closest(samples(2))[1] < config.LOOKALIKE_RUNNER_UP
    assert StudentService.closest(service, []) is None
