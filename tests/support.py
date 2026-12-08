"""Test helpers: webcam-like frames built from InsightFace's bundled sample photo, a fake webcam,
and a wrapper that scripts the head-turn angle (a still photo can't show one person turning)."""
import math
import time
from dataclasses import replace

import cv2
import numpy as np
from insightface.data import get_image

from recognition.quality import identify_issue

FACE_HEIGHT_PX = 330
W, H = 1280, 720


def _webcam_frame(photo, bbox):
    """Place one person from the group photo at webcam size, centred, face ~330 px tall."""
    x1, y1, x2, y2 = bbox
    bh = y2 - y1
    pad = 400
    padded = cv2.copyMakeBorder(photo, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    cx, cy, r = (x1 + x2) // 2 + pad, (y1 + y2) // 2 + pad, int(0.75 * bh)
    crop = padded[cy - r:cy + r, cx - r:cx + r]
    side = int(2 * r * FACE_HEIGHT_PX / bh)
    crop = cv2.resize(crop, (side, side), interpolation=cv2.INTER_CUBIC)
    frame = cv2.GaussianBlur(cv2.resize(photo, (W, H)), (0, 0), 25)
    frame[H // 2 - side // 2:H // 2 - side // 2 + side,
          W // 2 - side // 2:W // 2 - side // 2 + side] = crop
    return frame


def _level_head(engine, frame):
    """Rotate so the eyes are level (the sample photo's people have tilted heads)."""
    k = engine._app.get(frame)[0].kps
    roll = math.degrees(math.atan2(k[1][1] - k[0][1], k[1][0] - k[0][0]))
    m = cv2.getRotationMatrix2D((W / 2, H / 2), roll, 1.0)
    return cv2.warpAffine(frame, m, (W, H), borderMode=cv2.BORDER_REPLICATE)


def _jitter(frame, rng):
    """A different 'capture' of the same scene: shift, scale, tilt, brightness and noise."""
    m = cv2.getRotationMatrix2D((W / 2, H / 2), rng.uniform(-3, 3), rng.uniform(0.95, 1.05))
    m[:, 2] += rng.uniform(-10, 10, 2)
    out = cv2.warpAffine(frame, m, (W, H), borderMode=cv2.BORDER_REPLICATE)
    out = out.astype(np.float32) * rng.uniform(0.9, 1.1) + rng.uniform(-6, 6)
    out += rng.normal(0, 2, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def _noise(frame, rng):
    out = frame.astype(np.float32) + rng.normal(0, 1.0, frame.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def sample_people(engine, variants=10, seed=7):
    """{person_index: {"base": frame, "jitter": [...], "steady": [...]}} for the people in the
    sample photo that pass the REAL identification quality gate once placed at webcam size."""
    photo = get_image("t1")
    rng = np.random.default_rng(seed)
    pools = {}
    for i, f in enumerate(sorted(engine.analyze(photo), key=lambda f: f.bbox[0])):
        if f.size < 100:
            continue
        base = _level_head(engine, _webcam_frame(photo, f.bbox))
        faces = engine.analyze(base)
        if len(faces) != 1 or identify_issue(faces[0]) is not None:
            continue
        pools[i] = {"base": base, "jitter": [_jitter(base, rng) for _ in range(variants)],
                    "steady": [_noise(base, rng) for _ in range(3)]}
    return pools


class Scene:
    """What the fake webcam currently sees."""

    def __init__(self, pools):
        self.pools = pools
        self.person = None            # person index, "group" (many faces) or None (empty room)
        self.mode = "jitter"          # "steady" = a person holding perfectly still
        self.yaw = None               # scripted head-turn (degrees) or None for the real one
        self._n = 0
        photo = get_image("t1")
        self.group = photo
        self.blank = cv2.GaussianBlur(cv2.resize(photo, (W, H)), (0, 0), 25)
        self.captures = []

    def next_frame(self):
        self._n += 1
        if self.person is None:
            return self.blank
        if self.person == "group":
            return self.group
        pool = self.pools[self.person][self.mode]
        return pool[self._n % len(pool)]

    def factory(self):
        cap = FakeCapture(self)
        self.captures.append(cap)
        return cap


class FakeCapture:
    def __init__(self, scene, opened=True):
        self._scene, self._opened, self.released = scene, opened, False

    def isOpened(self):
        return self._opened

    def read(self):
        time.sleep(1 / 30)
        return True, self._scene.next_frame()

    def release(self):
        self.released = True


class NoCamera:
    released = False

    def isOpened(self):
        return False

    def release(self):
        NoCamera.released = True


class ScriptedPoseEngine:
    """The real engine (real detection and real embeddings), but for registration tests the
    head-turn angle is whatever the test says, and detector confidence / pitch are set to
    webcam-quality values: the sample photos are 100 px faces enlarged 3x, which can't satisfy the
    strict enrolment rules (those rules are unit-tested separately in test_quality.py)."""

    def __init__(self, engine, scene):
        self._engine, self._scene = engine, scene
        self.calls = 0

    def analyze(self, frame):
        self.calls += 1
        faces = self._engine.analyze(frame)
        if self._scene.yaw is None:
            return faces
        return [replace(f, det_score=max(f.det_score, 0.9),
                        m=replace(f.m, yaw_deg=self._scene.yaw, pitch_ratio=0.6)) for f in faces]


class FakePlayer:
    """Stands in for the Qt audio player: records what was played. With auto_ms each clip
    'finishes' by itself after that long; otherwise the test calls finish()."""

    def __init__(self, auto_ms=None):
        from PySide6.QtCore import QObject, Signal

        class _Sig(QObject):
            finished = Signal()
        self._sig = _Sig()
        self.finished = self._sig.finished
        self.auto_ms = auto_ms
        self.played, self.stops = [], 0

    def play_file(self, path):
        from PySide6.QtCore import QTimer
        self.played.append(path.name)
        if self.auto_ms:
            QTimer.singleShot(self.auto_ms, self.finished.emit)

    def stop(self):
        self.stops += 1
        self.finished.emit()

    def finish(self):
        self.finished.emit()
