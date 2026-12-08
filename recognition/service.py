"""Keeps SQLite (the source of truth) and the search index consistent, in one place."""
import config
from database.database import Database
from recognition.index import FaceIndex
from recognition.matching import templates_from_samples
from validation import clean_name, clean_school_id


class StudentService:
    def __init__(self, db: Database, index_path=config.INDEX_PATH):
        self.db, self._index_path = db, index_path
        self.index = self._open_index()

    # ---- index lifecycle ----
    def _open_index(self) -> FaceIndex:
        """Load the saved index if it provably matches the database; otherwise rebuild it."""
        idx = FaceIndex.load(self._index_path, self.db)
        if (idx is not None and idx.generation == self.db.generation()
                and len(idx) == self.db.count_students()):
            return idx
        return self.rebuild_index()

    def rebuild_index(self) -> FaceIndex:
        by_student: dict[str, list] = {}
        for sid, pose, emb in self.db.load_samples():
            by_student.setdefault(sid, []).append((pose, emb))
        idx = FaceIndex(max(256, 3 * len(by_student)))
        for sid, samples in by_student.items():
            for pose, tmpl in templates_from_samples(samples).items():
                idx.upsert(sid, pose, tmpl)
        idx.generation = self.db.generation()
        idx.save(self._index_path, self.db)
        self.index = idx
        return idx

    def flush(self) -> None:
        """Persist the index if it changed (called when leaving screens and on exit)."""
        if self.index.dirty:
            self.index.save(self._index_path, self.db)

    # ---- operations ----
    def find_duplicate(self, samples):
        """(student_id, score) if these samples already belong to a registered student."""
        best = None
        for tmpl in templates_from_samples(samples).values():
            b = self.index.best(tmpl)
            if b.student_id and b.score >= config.MATCH_THRESHOLD and (best is None or b.score > best[1]):
                best = (b.student_id, b.score)
        return best

    def closest(self, samples):
        """(student_id, score) of the registered student these samples resemble most, or None."""
        best = None
        for tmpl in templates_from_samples(samples).values():
            b = self.index.best(tmpl)
            if b.student_id and (best is None or b.score > best[1]):
                best = (b.student_id, b.score)
        return best

    def register(self, full_name, school_id, samples, photo_jpeg) -> str:
        name, sid_text = clean_name(full_name), clean_school_id(school_id)
        student_id = self.db.add_student(name, sid_text, samples, photo_jpeg)     # transaction
        try:
            for pose, tmpl in templates_from_samples(samples).items():
                self.index.upsert(student_id, pose, tmpl)
            self.index.generation = self.db.generation()
        except Exception:                                    # DB is committed: recover from it
            self.rebuild_index()
            raise
        return student_id

    def update(self, student_id, full_name, school_id) -> None:
        """Edit name / School ID. Biometrics are untouched, so the index needs no change."""
        self.db.update_student(student_id, clean_name(full_name), clean_school_id(school_id))

    def delete(self, student_id) -> None:
        """Delete the student, photo and embeddings (one transaction), then the index entries."""
        self.db.delete_student(student_id)
        try:
            self.index.remove_student(student_id)
            self.index.generation = self.db.generation()
        except Exception:
            self.rebuild_index()
            raise
