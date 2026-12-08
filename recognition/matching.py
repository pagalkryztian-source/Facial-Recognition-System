"""Embedding maths shared by the index and the workflow."""
from dataclasses import dataclass

import numpy as np


def normalize(vec) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).ravel()
    n = float(np.linalg.norm(v))
    if n == 0.0:
        raise ValueError("cannot normalise a zero vector")
    return v / n


@dataclass(frozen=True)
class MatchResult:
    kind: str                 # "match" | "uncertain" | "unknown"
    student_id: str | None
    score: float


def templates_from_samples(samples) -> dict[str, np.ndarray]:
    """One unit-length centroid per pose from (pose, embedding) samples.

    Averaging several captures of one pose suppresses per-frame noise, and it is what keeps the
    index at <= 3 vectors per student no matter how many samples were captured.
    """
    by_pose: dict[str, list[np.ndarray]] = {}
    for pose, emb in samples:
        by_pose.setdefault(pose, []).append(normalize(emb))
    return {pose: normalize(np.mean(vs, axis=0)) for pose, vs in by_pose.items()}
