"""Local face detection, measurement and embedding with InsightFace (ONNX Runtime)."""
import math
from dataclasses import dataclass

import cv2
import numpy as np

import config
from recognition.matching import normalize
from recognition.quality import Measurements


class ModelNotFoundError(RuntimeError):
    pass


@dataclass(frozen=True)
class Face:
    bbox: tuple[int, int, int, int]
    det_score: float
    embedding: np.ndarray            # L2-normalised, float32
    m: Measurements

    @property
    def size(self) -> int:
        x1, y1, x2, y2 = self.bbox
        return min(x2 - x1, y2 - y1)

    @property
    def area(self) -> int:
        x1, y1, x2, y2 = self.bbox
        return (x2 - x1) * (y2 - y1)


def _crop(frame, bbox, margin=0.0):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    mx, my = int((x2 - x1) * margin), int((y2 - y1) * margin)
    return frame[max(0, y1 - my):min(h, y2 + my), max(0, x1 - mx):min(w, x2 + mx)]


def _patch_mean(gray, centre, half):
    h, w = gray.shape
    x, y, half = int(centre[0]), int(centre[1]), max(2, int(half))
    p = gray[max(0, y - half):min(h, y + half), max(0, x - half):min(w, x + half)]
    return float(p.mean()) if p.size else 0.0


def measure(frame, bbox, kps) -> Measurements:
    """Pose, sharpness, lighting and landmark sanity for one detected face."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    left_eye, right_eye, nose, mouth_l, mouth_r = (np.asarray(p, np.float32) for p in kps)
    eye_dist = float(np.linalg.norm(right_eye - left_eye)) or 1.0
    eye_mid, mouth_mid = (left_eye + right_eye) / 2, (mouth_l + mouth_r) / 2

    # Work in the face's own axes so a tilted head is not mistaken for a turned one:
    # u runs along the eye line, v points down the face.
    u = (right_eye - left_eye) / eye_dist
    v = np.array([-u[1], u[0]], np.float32)
    # The nose tip sits ~POSE_NOSE_K eye-distances in front of the eye line, so its sideways
    # offset is k * tan(yaw). Positive offset (image right) = person turned to their own left.
    yaw = math.degrees(math.atan((float((nose - eye_mid) @ u) / eye_dist) / config.POSE_NOSE_K))
    roll = math.degrees(math.atan2(right_eye[1] - left_eye[1], right_eye[0] - left_eye[0]))
    span = float((mouth_mid - eye_mid) @ v)
    pitch = float((nose - eye_mid) @ v / span) if span > 1 else 0.0

    bw, bh = x2 - x1, y2 - y1
    pad_x, pad_y = 0.1 * bw, 0.1 * bh
    inside = all(x1 - pad_x <= p[0] <= x2 + pad_x and y1 - pad_y <= p[1] <= y2 + pad_y
                 for p in (left_eye, right_eye, nose, mouth_l, mouth_r))
    landmarks_ok = bool(inside and eye_mid[1] < nose[1] < mouth_mid[1]
                        and min(mouth_l[0], mouth_r[0]) < nose[0] < max(mouth_l[0], mouth_r[0])
                        and 0.25 <= eye_dist / max(bw, 1) <= 0.70)

    gray = cv2.cvtColor(cv2.resize(_crop(frame, bbox), (112, 112)), cv2.COLOR_BGR2GRAY)
    full_gray = cv2.cvtColor(_crop(frame, bbox, 0.1), cv2.COLOR_BGR2GRAY) if bw > 0 and bh > 0 else gray
    # eye band vs cheeks, in the crop's own coordinates
    ox, oy = max(0, x1 - int(0.1 * bw)), max(0, y1 - int(0.1 * bh))
    sh = full_gray.shape[0]
    eyes = np.mean([_patch_mean(full_gray, (p[0] - ox, p[1] - oy), 0.22 * eye_dist)
                    for p in (left_eye, right_eye)])
    cheeks = np.mean([_patch_mean(full_gray, (p[0] * 0.8 + nose[0] * 0.2 - ox, p[1] + 0.75 * eye_dist - oy),
                                  0.2 * eye_dist) for p in (left_eye, right_eye)])
    eye_ratio = float(eyes / cheeks) if cheeks > 1 and sh > 0 else 1.0

    return Measurements(
        frame_w=w, frame_h=h, yaw_deg=yaw, roll_deg=roll, pitch_ratio=pitch,
        sharpness=float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        brightness=float(gray.mean()), contrast=float(gray.std()),
        eye_band_ratio=eye_ratio, landmarks_ok=landmarks_ok)


def reference_photo(frame, bbox) -> bytes:
    """JPEG of the face with some context, for the student record."""
    crop = _crop(frame, bbox, margin=0.45)
    scale = 480 / max(crop.shape[:2])
    if scale < 1:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("could not encode reference photo")
    return buf.tobytes()


class FaceEngine:
    """One shared instance (the models are large). Use from one thread at a time."""

    def __init__(self):
        model_dir = config.MODEL_ROOT / "models" / config.MODEL_NAME
        missing = [f for f in config.MODEL_FILES if not (model_dir / f).is_file()]
        if missing:
            raise ModelNotFoundError(
                f"Missing recognition model file(s) {', '.join(missing)} in:\n{model_dir}\n"
                "See 'Model files' in README.md for the download instructions.")
        from insightface.app import FaceAnalysis   # imported late: slow, and needs the model dir
        self._app = FaceAnalysis(name=config.MODEL_NAME, root=str(config.MODEL_ROOT),
                                 allowed_modules=["detection", "recognition"],
                                 providers=["CPUExecutionProvider"])
        self._app.prepare(ctx_id=-1, det_size=config.DET_SIZE)

    def analyze(self, frame) -> list[Face]:
        """All faces in a BGR frame, largest first, each with its measurements."""
        faces = []
        for f in self._app.get(frame):
            bbox = tuple(int(v) for v in f.bbox)
            faces.append(Face(bbox, float(f.det_score), normalize(f.embedding),
                              measure(frame, bbox, f.kps)))
        faces.sort(key=lambda f: f.area, reverse=True)
        return faces
