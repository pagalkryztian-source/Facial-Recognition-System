"""In-memory face-template search index.

Data structure: one contiguous float32 matrix (rows = unit-length templates, at most one per
student per pose) plus two hash maps. Everything is O(1) per student except the search itself.

    search            O(T * d)  one BLAS matrix-vector product, T = templates (<= 3 per student),
                                then an O(T) argpartition for the top rows
    add / replace     O(d) amortised (capacity doubles when full)
    remove student    O(d) per template: the last row is swapped into the freed slot
    memory            T * d * 4 bytes  (~6 KB per student; 10,000 students ~ 61 MB)

The search is exact: no approximation can hide a closer student or distort the runner-up margin
that protects against false identification. Persistence is an encrypted file stamped with the
database's biometric generation, so a stale file is detected and rebuilt, never trusted.
"""
import io
import os
import threading
from dataclasses import dataclass

import numpy as np
from cryptography.fernet import InvalidToken

import config
from recognition.matching import MatchResult, normalize

DIM = config.EMBEDDING_DIM


@dataclass(frozen=True)
class Best:
    student_id: str | None
    score: float
    runner_up: float          # best score of any OTHER student (-1.0 if there is none)


class FaceIndex:
    def __init__(self, capacity: int = 256):
        self._mat = np.zeros((capacity, DIM), np.float32)
        self._n = 0
        self._owner: list[str] = []                 # row -> student id
        self._pose: list[str] = []                  # row -> pose
        self._row: dict[tuple[str, str], int] = {}  # (student, pose) -> row
        self._rows_of: dict[str, set[int]] = {}     # student -> rows
        self._lock = threading.RLock()
        self.generation = 0
        self.dirty = False

    # ---- size ----
    def __len__(self) -> int:
        return len(self._rows_of)

    @property
    def template_count(self) -> int:
        return self._n

    def __contains__(self, student_id) -> bool:
        return student_id in self._rows_of

    # ---- mutation ----
    def upsert(self, student_id: str, pose: str, vec) -> None:
        v = normalize(vec)
        if v.shape[0] != DIM:
            raise ValueError(f"embedding must have {DIM} values")
        with self._lock:
            row = self._row.get((student_id, pose))
            if row is None:
                if self._n == len(self._mat):
                    grown = np.zeros((len(self._mat) * 2, DIM), np.float32)
                    grown[:self._n] = self._mat[:self._n]
                    self._mat = grown
                row = self._n
                self._n += 1
                self._owner.append(student_id)
                self._pose.append(pose)
                self._row[(student_id, pose)] = row
                self._rows_of.setdefault(student_id, set()).add(row)
            self._mat[row] = v
            self.dirty = True

    def remove_student(self, student_id: str) -> int:
        """Drop all of a student's templates; returns how many were removed."""
        with self._lock:
            rows = sorted(self._rows_of.pop(student_id, ()), reverse=True)
            for row in rows:
                self._remove_row(row)
            if rows:
                self.dirty = True
            return len(rows)

    def _remove_row(self, row: int) -> None:
        last = self._n - 1
        del self._row[(self._owner[row], self._pose[row])]
        if row != last:                                      # move the last row into the hole
            self._mat[row] = self._mat[last]
            moved_owner, moved_pose = self._owner[last], self._pose[last]
            self._owner[row], self._pose[row] = moved_owner, moved_pose
            self._row[(moved_owner, moved_pose)] = row
            rows = self._rows_of[moved_owner]
            rows.discard(last)
            rows.add(row)
        self._owner.pop()
        self._pose.pop()
        self._n -= 1

    # ---- queries ----
    def best(self, query) -> Best:
        q = normalize(query)
        with self._lock:
            if self._n == 0:
                return Best(None, 0.0, -1.0)
            sims = self._mat[:self._n] @ q
            k = min(self._n, config.SEARCH_TOP_K)
            top = np.argpartition(sims, -k)[-k:]
            top = top[np.argsort(sims[top])[::-1]]
            best_id, best_score, runner = self._owner[top[0]], float(sims[top[0]]), -1.0
            for r in top[1:]:
                if self._owner[r] != best_id:
                    runner = float(sims[r])
                    break
            return Best(best_id, best_score, runner)

    def search(self, query) -> MatchResult:
        """Classify a face: a confirmed match, an uncertain score, or a clear unknown."""
        b = self.best(query)
        if b.student_id is None:
            return MatchResult("unknown", None, 0.0)
        if b.runner_up >= config.LOOKALIKE_RUNNER_UP:          # it resembles someone else too
            need_score, need_margin = config.STRICT_MATCH_THRESHOLD, config.STRICT_MATCH_MARGIN
        else:
            need_score, need_margin = config.MATCH_THRESHOLD, config.MATCH_MARGIN
        if b.score >= need_score and b.score - b.runner_up >= need_margin:
            return MatchResult("match", b.student_id, b.score)
        if b.score < config.UNKNOWN_BELOW:
            return MatchResult("unknown", None, b.score)
        return MatchResult("uncertain", None, b.score)

    def score_student(self, student_id: str, query) -> float:
        """Best similarity to one student's own templates: O(3 * d), independent of index size."""
        q = normalize(query)
        with self._lock:
            rows = self._rows_of.get(student_id)
            if not rows:
                return -1.0
            return float(max(self._mat[r] @ q for r in rows))

    # ---- persistence ----
    def save(self, path, db) -> None:
        with self._lock:
            buf = io.BytesIO()
            np.savez(buf, mat=self._mat[:self._n], owner=np.array(self._owner, dtype="U40"),
                     pose=np.array(self._pose, dtype="U8"), generation=np.int64(self.generation))
            token = db.encrypt_blob(buf.getvalue())
            self.dirty = False
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(token)
        os.replace(tmp, path)                                # atomic: never a half-written index

    @classmethod
    def load(cls, path, db) -> "FaceIndex | None":
        """The saved index, or None if it is missing, unreadable or tampered with."""
        try:
            raw = db.decrypt_blob(path.read_bytes())
            data = np.load(io.BytesIO(raw), allow_pickle=False)
            mat, owner, pose = data["mat"], data["owner"], data["pose"]
            if mat.ndim != 2 or mat.shape[1] != DIM or not (len(mat) == len(owner) == len(pose)):
                return None
            idx = cls(max(256, len(mat)))
            idx._mat[:len(mat)] = mat
            idx._n = len(mat)
            idx._owner, idx._pose = [str(s) for s in owner], [str(p) for p in pose]
            for r, (s, p) in enumerate(zip(idx._owner, idx._pose)):
                idx._row[(s, p)] = r
                idx._rows_of.setdefault(s, set()).add(r)
            idx.generation = int(data["generation"])
            idx.dirty = False
            return idx
        except (OSError, ValueError, KeyError, InvalidToken, EOFError):
            return None
