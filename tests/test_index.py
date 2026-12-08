import threading
import time

import numpy as np
import pytest

import config
from database.database import Database
from recognition.index import FaceIndex
from recognition.matching import normalize, templates_from_samples

DIM = config.EMBEDDING_DIM


def unit(seed):
    return normalize(np.random.default_rng(seed).standard_normal(DIM))


def blend(base, other, cos):
    """Unit vector whose cosine with `base` is exactly `cos`."""
    o = other - (other @ base) * base
    o /= np.linalg.norm(o)
    return cos * base + np.sqrt(1 - cos ** 2) * o


def test_normalize_and_templates():
    assert np.linalg.norm(normalize([3, 4])) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        normalize(np.zeros(4))
    t = templates_from_samples([("front", unit(1)), ("front", unit(2)), ("left", unit(3))])
    assert set(t) == {"front", "left"} and all(np.linalg.norm(v) == pytest.approx(1.0) for v in t.values())


def test_classification_match_unknown_uncertain():
    a, b = unit(1), unit(2)
    idx = FaceIndex()
    idx.upsert("A", "front", a)
    idx.upsert("B", "front", b)
    assert idx.search(a).student_id == "A" and idx.search(a).kind == "match"
    assert idx.search(blend(a, unit(9), 0.60)).student_id == "A"
    assert idx.search(unit(99)).kind == "unknown"
    mid = idx.search(blend(a, unit(9), 0.40))          # between UNKNOWN_BELOW and MATCH_THRESHOLD
    assert mid.kind == "uncertain" and mid.student_id is None


def test_ambiguous_match_between_two_students_is_uncertain_not_a_guess():
    a = unit(1)
    idx = FaceIndex()
    idx.upsert("A", "front", a)
    idx.upsert("B", "front", blend(a, unit(2), 0.97))      # near-duplicate registered as someone else
    assert idx.search(a).kind == "uncertain"


def test_side_templates_let_a_turned_face_match():
    a_front, a_left = unit(1), unit(2)                      # two poses of student A, far apart
    idx = FaceIndex()
    idx.upsert("A", "front", a_front)
    idx.upsert("A", "left", a_left)
    idx.upsert("B", "front", unit(3))
    assert idx.search(blend(a_left, unit(8), 0.8)).student_id == "A"   # close only to A's LEFT template


def test_empty_index():
    idx = FaceIndex()
    assert idx.search(unit(1)).kind == "unknown" and idx.score_student("x", unit(1)) == -1.0


def test_matches_brute_force_after_many_random_changes():
    """Invariants after random upserts/removals: rows, maps and results equal a naive model."""
    rng = np.random.default_rng(0)
    idx, model = FaceIndex(capacity=4), {}                  # tiny capacity forces several growths
    for step in range(600):
        sid = f"S{rng.integers(0, 60)}"
        if rng.random() < 0.3 and sid in model:
            idx.remove_student(sid)
            model.pop(sid)
        else:
            pose = config.POSES[rng.integers(0, 3)]
            v = normalize(rng.standard_normal(DIM))
            idx.upsert(sid, pose, v)
            model.setdefault(sid, {})[pose] = v
    assert len(idx) == len(model) and idx.template_count == sum(len(p) for p in model.values())
    assert set(idx._rows_of) == set(model)
    for r in range(idx.template_count):                     # row <-> map consistency
        assert idx._row[(idx._owner[r], idx._pose[r])] == r and r in idx._rows_of[idx._owner[r]]
    for _ in range(40):
        q = normalize(rng.standard_normal(DIM))
        scores = {s: max(float(v @ q) for v in poses.values()) for s, poses in model.items()}
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        b = idx.best(q)
        assert b.student_id == ranked[0][0] and b.score == pytest.approx(ranked[0][1], abs=1e-5)
        assert b.runner_up == pytest.approx(ranked[1][1], abs=1e-5)
    for s, poses in list(model.items())[:5]:
        assert idx.score_student(s, next(iter(poses.values()))) == pytest.approx(1.0, abs=1e-5)


def test_upsert_replaces_a_template_and_remove_returns_count():
    idx = FaceIndex()
    idx.upsert("A", "front", unit(1))
    idx.upsert("A", "front", unit(2))
    assert idx.template_count == 1 and idx.search(unit(2)).student_id == "A"
    idx.upsert("A", "left", unit(3))
    assert idx.remove_student("A") == 2 and idx.remove_student("A") == 0 and idx.template_count == 0


def test_bad_embedding_size_rejected():
    with pytest.raises(ValueError):
        FaceIndex().upsert("A", "front", np.ones(10))


def test_persistence_roundtrip_and_tamper_detection(db, tmp_path):
    idx = FaceIndex()
    for i in range(20):
        idx.upsert(f"S{i}", "front", unit(i))
    idx.generation = 7
    path = tmp_path / "i.bin"
    idx.save(path, db)
    assert not idx.dirty
    again = FaceIndex.load(path, db)
    assert again.generation == 7 and len(again) == 20 and again.search(unit(5)).student_id == "S5"
    assert unit(5).tobytes()[:64] not in path.read_bytes()                  # encrypted at rest
    raw = bytearray(path.read_bytes())
    raw[100] ^= 0xFF
    path.write_bytes(bytes(raw))
    assert FaceIndex.load(path, db) is None                                 # tampered
    assert FaceIndex.load(tmp_path / "missing.bin", db) is None             # missing
    idx.save(path, db)
    other = Database(tmp_path / "o.db", tmp_path / "o.key")                 # different key
    assert FaceIndex.load(path, other) is None


def test_concurrent_search_and_updates_do_not_corrupt_or_crash():
    idx = FaceIndex()
    for i in range(200):
        idx.upsert(f"S{i}", "front", unit(i))
    errors, stop = [], threading.Event()

    def searcher():
        try:
            while not stop.is_set():
                idx.search(unit(3))
        except Exception as e:                                              # pragma: no cover
            errors.append(e)

    ts = [threading.Thread(target=searcher) for _ in range(3)]
    [t.start() for t in ts]
    for i in range(200, 400):
        idx.upsert(f"S{i}", "left", unit(i))
        idx.remove_student(f"S{i - 150}")
    stop.set()
    [t.join() for t in ts]
    assert not errors and idx.search(unit(399)).student_id == "S399"


def test_search_stays_fast_as_the_database_grows():
    """Not a benchmark: a regression guard that a 10,000-student index searches in well under
    the time one face-model inference takes (~100+ ms on CPU)."""
    rng = np.random.default_rng(1)
    idx = FaceIndex(capacity=30_000)
    mat = rng.standard_normal((30_000, DIM)).astype(np.float32)
    mat /= np.linalg.norm(mat, axis=1, keepdims=True)
    for i, v in enumerate(mat):
        idx._mat[i] = v
    idx._n = 30_000
    idx._owner = [f"S{i // 3}" for i in range(30_000)]
    idx._pose = [config.POSES[i % 3] for i in range(30_000)]
    idx._row = {(o, p): r for r, (o, p) in enumerate(zip(idx._owner, idx._pose))}
    for r, o in enumerate(idx._owner):
        idx._rows_of.setdefault(o, set()).add(r)
    q = mat[12345]
    idx.best(q)
    t0 = time.perf_counter()
    for _ in range(10):
        b = idx.best(q)
    per = (time.perf_counter() - t0) / 10 * 1000
    print(f"\nsearch over 10,000 students (30,000 templates): {per:.1f} ms")
    assert b.student_id == "S4115" and per < 100


def basis(n=4, seed=3):
    q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((DIM, n)))
    return [q[:, i].astype(np.float32) for i in range(n)]


def face_with(e1, e2, e3, sim_a, sim_b):
    """A unit vector with cosine sim_a to A (= e1) and sim_b to B (= 0.6*e1 + 0.8*e2)."""
    beta = (sim_b - 0.6 * sim_a) / 0.8
    return sim_a * e1 + beta * e2 + np.sqrt(1 - sim_a ** 2 - beta ** 2) * e3


def test_a_face_that_resembles_two_students_needs_stronger_evidence():
    e1, e2, e3, _ = basis()
    A, B = e1, 0.6 * e1 + 0.8 * e2                      # two registered look-alikes, cos(A,B) = 0.6
    alone = FaceIndex()
    alone.upsert("A", "front", A)
    both = FaceIndex()
    both.upsert("A", "front", A)
    both.upsert("B", "front", B)

    ambiguous = face_with(e1, e2, e3, 0.52, 0.33)       # resembles A, but B is not far behind
    assert alone.search(ambiguous).student_id == "A"    # with no look-alike registered it would match
    assert both.best(ambiguous).runner_up >= config.LOOKALIKE_RUNNER_UP
    assert both.search(ambiguous).kind == "uncertain"   # ...with one registered, it is not enough

    clear = face_with(e1, e2, e3, 0.62, 0.36)           # strong, clearly-A evidence
    assert both.search(clear).student_id == "A" and both.search(clear).kind == "match"

    distant_runner_up = face_with(e1, e2, e3, 0.52, 0.20)
    assert both.search(distant_runner_up).student_id == "A"     # B is not close: normal rule applies


def test_near_identical_students_are_never_told_apart_by_a_coin_flip():
    a = unit(1)
    twin = blend(a, unit(2), 0.93)
    idx = FaceIndex()
    idx.upsert("A", "front", a)
    idx.upsert("B", "front", twin)
    for probe in (a, twin, normalize(a + twin)):
        assert idx.search(probe).kind == "uncertain"            # best-vs-runner-up margin is too small
