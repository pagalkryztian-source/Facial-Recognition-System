"""Frame-by-frame decision logic for identification and enrolment (no Qt, no camera)."""
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

import config
from recognition.engine import reference_photo
from recognition.index import FaceIndex
from recognition.matching import normalize
from recognition.quality import enroll_issue, identify_issue


# ============================ identification ============================

@dataclass(frozen=True)
class Decision:
    kind: str                   # "verified" | "unknown"
    student_id: str | None = None
    score: float = 0.0


@dataclass(frozen=True)
class Outcome:
    """What the identify screen should do for one analysed frame."""
    status: str = "SCANNING"            # short text for the scanning indicator
    level: str = "scan"                 # "scan" | "ok" | "warn"
    voice: str | None = None            # voice event to request
    decision: Decision | None = None


def _significant(faces):
    return [f for f in faces if f.size >= config.MIN_FACE_PX]


class Identifier:
    """Turns the camera's per-frame faces into rare, reliable decisions.

    * Verified only when the last VERIFY_FRAMES usable frames all matched the same student.
    * Unknown only when all of them were clearly unknown; uncertain frames block both.
    * Presence tracking: once a student is announced, that face is followed by comparing it to
      the student's own templates only (O(1), no index search). The student is announced again
      only after the face has been gone for ABSENCE_RESET_S, or a different person takes over.
    * An announced unknown face is followed the same way, so a stranger standing there is
      neither re-searched against the whole index nor re-announced.
    * More than one real face in view: nobody is identified.
    Runs on the analysis thread; it owns all of its state.
    """

    def __init__(self, index: FaceIndex, clock=time.monotonic):
        self._index, self._clock = index, clock
        self._window: deque = deque(maxlen=config.VERIFY_FRAMES)
        self._last_face_at = clock()
        self._announced: str | None = None        # student currently "present"
        self._unknown_ref: np.ndarray | None = None
        self._paused_until = 0.0

    def process(self, faces) -> Outcome:
        now = self._clock()
        if not faces:
            gap = now - self._last_face_at
            if gap >= 0.5:
                self._window.clear()
            if gap >= config.ABSENCE_RESET_S:
                self._announced, self._unknown_ref = None, None
            return Outcome()
        self._last_face_at = now

        if len(_significant(faces)) > 1:
            self._window.clear()
            return Outcome("ONE PERSON AT A TIME", "warn", voice="multiple_faces")
        face = faces[0]
        issue = identify_issue(face)
        if issue:
            return Outcome(issue.upper(), "warn")

        # ---- same student still in front of the camera: O(1) follow-up, no announcement ----
        if self._announced is not None:
            if self._index.score_student(self._announced, face.embedding) >= config.KEEP_THRESHOLD:
                self._window.clear()
                return Outcome("IDENTIFIED", "ok")
        # ---- same unknown face as before: don't search or announce again ----
        elif self._unknown_ref is not None and float(face.embedding @ self._unknown_ref) >= config.UNKNOWN_SAME_FACE:
            return Outcome("UNKNOWN FACE", "warn")

        if now < self._paused_until:                  # a result is on screen: keep tracking only
            return Outcome("IDENTIFIED", "ok")

        m = self._index.search(face.embedding)        # the one O(N) step, for new faces only
        self._window.append(m.student_id if m.kind == "match" else m.kind)
        if len(self._window) < config.VERIFY_FRAMES:
            return Outcome("VERIFYING")
        first = self._window[0]
        if any(x != first for x in self._window):
            return Outcome("VERIFYING")
        if first == "uncertain":
            return Outcome("HOLD STILL", "warn")
        if first == "unknown":
            self._window.clear()
            if self._unknown_ref is None or float(face.embedding @ self._unknown_ref) < config.UNKNOWN_SAME_FACE:
                self._unknown_ref, self._announced = face.embedding.copy(), None
                return Outcome("UNKNOWN FACE", "warn", voice="unknown",
                               decision=Decision("unknown", None, m.score))
            return Outcome("UNKNOWN FACE", "warn")
        # a confirmed student
        self._window.clear()
        self._unknown_ref = None
        if first == self._announced:
            return Outcome("IDENTIFIED", "ok")
        self._announced = first
        self._paused_until = now + config.RESULT_DISPLAY_MS / 1000
        return Outcome("IDENTIFIED", "ok", voice="verified", decision=Decision("verified", first, m.score))


# ============================== enrolment ==============================

@dataclass(frozen=True)
class Sample:
    pose: str
    embedding: np.ndarray
    photo: bytes | None
    det_score: float


@dataclass(frozen=True)
class ScanFeedback:
    """What the registration screen should show for one analysed frame."""
    text: str
    level: str = "info"                 # "info" | "ok" | "warn"
    voice: str | None = None
    pose: str | None = None             # pose being captured now (None when finished)
    counts: tuple = (0, 0, 0)           # samples captured for front / left / right
    done: bool = False
    sample_taken: bool = False


@dataclass
class _Track:
    cx: float
    cy: float
    h: float
    yaw: float


class Enroller:
    """Guides the student through front -> left -> right and collects steady, valid samples."""

    PROMPT = {"front": "Look directly at the camera and keep still",
              "left": "Slowly turn your head to the left",
              "right": "Slowly turn your head to the right"}

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self.samples: dict[str, list[Sample]] = {p: [] for p in config.POSES}
        self._track: deque = deque(maxlen=config.STABLE_FRAMES)
        self._last_at = -1e9
        self._swaps = 0
        self.restarted = False                    # set when a person swap forced a restart

    # ---- state ----
    @property
    def pose(self) -> str | None:
        for p in config.POSES:
            if len(self.samples[p]) < config.POSE_SAMPLES:
                return p
        return None

    @property
    def done(self) -> bool:
        return self.pose is None

    @property
    def counts(self) -> tuple:
        return tuple(len(self.samples[p]) for p in config.POSES)

    def all_samples(self):
        """[(pose, embedding)] in the form the database and index expect."""
        return [(s.pose, s.embedding) for p in config.POSES for s in self.samples[p]]

    @property
    def best_photo(self) -> bytes:
        front = [s for s in self.samples["front"] if s.photo]
        return max(front, key=lambda s: s.det_score).photo

    def _centroid(self, pose):
        return normalize(np.mean([s.embedding for s in self.samples[pose]], axis=0))

    def _fb(self, text, level="info", voice=None, sample_taken=False):
        return ScanFeedback(text, level, voice, self.pose, self.counts, self.done, sample_taken)

    # ---- per frame ----
    def process(self, frame, faces) -> ScanFeedback:
        if self.done:
            return self._fb("Facial scan complete", "ok")
        pose = self.pose
        if not faces:
            self._track.clear()
            return self._fb("No face detected - move into the circle", "warn")
        if len(_significant(faces)) > 1:
            self._track.clear()
            return self._fb("Only one person may be in the frame", "warn", voice="multiple_faces")
        face = faces[0]
        issue = enroll_issue(face, pose)
        if issue:
            self._track.clear()
            return self._fb(issue, "warn")

        # steady for STABLE_FRAMES consecutive valid frames?
        x1, y1, x2, y2 = face.bbox
        cur = _Track((x1 + x2) / 2, (y1 + y2) / 2, y2 - y1, face.m.yaw_deg)
        if self._track:
            prev = self._track[-1]
            moved = max(abs(cur.cx - prev.cx), abs(cur.cy - prev.cy)) / cur.h
            if (moved > config.STABLE_SHIFT or abs(cur.h - prev.h) / cur.h > config.STABLE_SIZE
                    or abs(cur.yaw - prev.yaw) > config.STABLE_YAW_DEG):
                self._track.clear()
                self._track.append(cur)
                return self._fb("Keep your head and body still", "warn", voice="hold_still")
        self._track.append(cur)
        if len(self._track) < config.STABLE_FRAMES:
            return self._fb("Hold still...", "info")
        now = self._clock()
        if now - self._last_at < config.SAMPLE_INTERVAL_S:
            return self._fb("Hold still...", "info")

        # same person throughout?
        if pose == "front" and self.samples["front"]:
            ok = float(face.embedding @ self._centroid("front")) >= config.SAME_PERSON_WITHIN_POSE
        elif pose != "front" and self.samples[pose]:
            ok = float(face.embedding @ self._centroid(pose)) >= config.SAME_PERSON_WITHIN_POSE
        elif pose != "front":
            ok = float(face.embedding @ self._centroid("front")) >= config.SAME_PERSON_ACROSS_POSE
        else:
            ok = True
        if not ok:
            self._swaps += 1
            if self._swaps >= config.SWAP_RESET_AFTER:
                self.__init__(self._clock)
                self.restarted = True
                return self._fb("A different person was detected - starting again", "warn", voice="try_again")
            return self._fb("Keep the same person in front of the camera", "warn")
        self._swaps = 0

        self.samples[pose].append(Sample(
            pose, face.embedding, reference_photo(frame, face.bbox) if pose == "front" else None,
            face.det_score))
        self._last_at = now
        self._track.clear()
        if self.done:
            return self._fb("Facial scan complete", "ok", sample_taken=True)
        nxt = self.pose
        text = self.PROMPT[nxt] if nxt != pose else "Captured - hold still"
        return self._fb(text, "ok", sample_taken=True)
