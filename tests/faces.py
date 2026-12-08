"""Synthetic Face objects for rule/workflow tests (no model, no images)."""
from dataclasses import replace

import numpy as np

import config
from recognition.engine import Face
from recognition.matching import normalize
from recognition.quality import Measurements

W, H = 1280, 720
GOOD = dict(frame_w=W, frame_h=H, yaw_deg=0.0, roll_deg=0.0, pitch_ratio=0.6, sharpness=200.0,
            brightness=120.0, contrast=45.0, eye_band_ratio=0.8, landmarks_ok=True)


def unit(seed):
    return normalize(np.random.default_rng(seed).standard_normal(config.EMBEDDING_DIM))


def blend(base, other, cos):
    """Unit vector whose cosine with `base` is exactly `cos`."""
    o = other - (other @ base) * base
    o /= np.linalg.norm(o)
    return cos * base + np.sqrt(1 - cos ** 2) * o


def face(emb=None, *, height=330, cx=W / 2, cy=H / 2, det=0.9, **m):
    w = int(height * 0.75)
    bbox = (int(cx - w / 2), int(cy - height / 2), int(cx + w / 2), int(cy + height / 2))
    return Face(bbox, det, unit(1) if emb is None else emb, Measurements(**{**GOOD, **m}))


def moved(f, **m):
    return replace(f, m=replace(f.m, **m))
