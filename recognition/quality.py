"""Pure rules that decide whether a face is good enough to enrol or to identify.

They work on measurements only (no images, no model), so they are cheap and unit-testable.
"""
from dataclasses import dataclass

import config
from recognition.guide import corners_inside_guide, face_height_frac


@dataclass(frozen=True)
class Measurements:
    frame_w: int
    frame_h: int
    yaw_deg: float            # + = the person turned to THEIR left, - = to their right
    roll_deg: float
    pitch_ratio: float        # nose position between eye line (0) and mouth line (1)
    sharpness: float
    brightness: float
    contrast: float
    eye_band_ratio: float     # eye-region brightness / cheek brightness
    landmarks_ok: bool


def _placement_issue(face, frac_range, tol):
    m = face.m
    if face.size < config.MIN_FACE_PX:
        return "Move closer to the camera"
    frac = face_height_frac(face.bbox, m.frame_h)
    if frac < frac_range[0]:
        return "Move closer to the camera"
    if frac > frac_range[1]:
        return "Move back a little"
    if not corners_inside_guide(face.bbox, m.frame_w, m.frame_h, tol):
        return "Keep your entire face inside the circle"
    return None


def _image_issue(face, min_det):
    m = face.m
    if face.det_score < min_det or not m.landmarks_ok:
        return "Face not clearly visible - remove anything covering it"
    lo, hi = config.BRIGHTNESS_RANGE
    if not lo <= m.brightness <= hi or m.contrast < config.MIN_CONTRAST:
        return "Improve the lighting on your face"
    if config.MIN_EYE_BAND_RATIO and m.eye_band_ratio < config.MIN_EYE_BAND_RATIO:
        return "Remove glasses or sunglasses"
    if m.sharpness < config.MIN_SHARPNESS:
        return "Hold still - image is blurry"
    return None


def identify_issue(face) -> str | None:
    """Why this face can't be matched reliably right now, or None."""
    m = face.m
    return (_placement_issue(face, config.FACE_H_FRAC, config.INSIDE_TOL_IDENTIFY)
            or (_image_issue(face, config.MIN_DET_SCORE))
            or ("Look toward the camera" if abs(m.yaw_deg) > config.MAX_YAW_IDENTIFY else None)
            or ("Keep your head level" if abs(m.roll_deg) > config.MAX_ROLL_DEG else None))


def pose_issue(pose: str, yaw_deg: float) -> str | None:
    """Instruction to correct the head turn for the requested pose, or None when it is right."""
    if pose == "front":
        return None if abs(yaw_deg) <= config.FRONT_YAW_MAX else "Look directly at the camera"
    lo, hi = config.SIDE_YAW_RANGE
    turn = yaw_deg if pose == "left" else -yaw_deg          # positive = toward the requested side
    if turn < 0:
        return f"Slowly turn your head to the {pose}"
    if turn < lo:
        return f"Turn a little more to the {pose}"
    if turn > hi:
        return "Turn back slightly - not that far"
    return None


def enroll_issue(face, pose: str) -> str | None:
    """Why this face can't be used as a registration sample for `pose`, or None."""
    m = face.m
    placement = _placement_issue(face, config.ENROLL_FACE_H_FRAC, config.INSIDE_TOL_ENROLL)
    if placement:
        return placement
    image = _image_issue(face, config.ENROLL_MIN_DET_SCORE)
    if image:
        return image
    if abs(m.roll_deg) > config.ENROLL_MAX_ROLL:
        return "Keep your head level"
    if pose == "front" and not config.FRONT_PITCH_RANGE[0] <= m.pitch_ratio <= config.FRONT_PITCH_RANGE[1]:
        return "Look directly at the camera"
    return pose_issue(pose, m.yaw_deg)
