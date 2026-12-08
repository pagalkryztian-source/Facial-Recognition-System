import pytest

from recognition.quality import enroll_issue, identify_issue, pose_issue
from tests.faces import H, W, face


def test_a_good_face_passes_both_gates():
    f = face()
    assert identify_issue(f) is None and enroll_issue(f, "front") is None


@pytest.mark.parametrize("kw, text", [
    (dict(height=120), "closer"),                        # too small
    (dict(height=620), "back"),                          # too big for the circle
    (dict(cx=W * 0.78), "inside the circle"),            # off to the side
    (dict(cy=H * 0.82), "inside the circle"),
    (dict(det=0.5), "not clearly visible"),
    (dict(landmarks_ok=False), "not clearly visible"),
    (dict(brightness=20), "lighting"),
    (dict(brightness=240), "lighting"),
    (dict(contrast=5), "lighting"),
    (dict(sharpness=5), "blurry"),
    (dict(eye_band_ratio=0.2), "glasses"),
    (dict(roll_deg=40), "level"),
])
def test_identification_rejects_unusable_faces_with_a_clear_instruction(kw, text):
    assert text in identify_issue(face(**kw))


def test_identification_tolerates_head_turns_up_to_the_limit_only():
    assert identify_issue(face(yaw_deg=35)) is None and identify_issue(face(yaw_deg=-35)) is None
    assert "camera" in identify_issue(face(yaw_deg=60))


def test_enrolment_is_stricter_than_identification():
    f = face(det=0.74)                               # fine to identify, not good enough to register
    assert identify_issue(f) is None and "not clearly visible" in enroll_issue(f, "front")
    f = face(height=250)                             # 0.43 of the guide: identifiable, too small to enrol
    assert identify_issue(f) is None and "closer" in enroll_issue(f, "front")
    f = face(pitch_ratio=0.95)                       # looking far up/down
    assert "directly" in enroll_issue(f, "front")


@pytest.mark.parametrize("pose, yaw, expected", [
    ("front", 0, None), ("front", 8, None), ("front", 25, "directly"),
    ("left", 32, None), ("left", 10, "more to the left"), ("left", -5, "turn your head to the left"),
    ("left", 70, "Turn back"),
    ("right", -32, None), ("right", -10, "more to the right"), ("right", 5, "turn your head to the right"),
    ("right", -70, "Turn back"),
])
def test_pose_instructions(pose, yaw, expected):
    got = pose_issue(pose, yaw)
    assert (got is None) if expected is None else (expected.lower() in got.lower())


def test_a_face_turned_the_wrong_way_is_not_accepted_for_left_or_right():
    assert enroll_issue(face(yaw_deg=32), "left") is None
    assert enroll_issue(face(yaw_deg=32), "right") is not None
    assert enroll_issue(face(yaw_deg=-32), "right") is None
    assert enroll_issue(face(yaw_deg=-32), "left") is not None
