import numpy as np
import pytest

import config
from recognition.index import FaceIndex
from recognition.workflow import Enroller, Identifier
from tests.faces import blend, face, moved, unit


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


class SpyIndex(FaceIndex):
    searches = 0

    def search(self, q):
        SpyIndex.searches += 1
        return super().search(q)


def make(*students):
    idx = SpyIndex()
    SpyIndex.searches = 0
    for sid, emb in students:
        idx.upsert(sid, "front", emb)
    return idx


def feed(ident, clock, faces_list, n=1, dt=0.15):
    outs = []
    for _ in range(n):
        clock.t += dt
        outs.append(ident.process(faces_list))
    return outs


def events(outs):
    return [o for o in outs if o.decision]


# ------------------------------- Identifier -------------------------------

def test_verification_needs_consecutive_agreeing_frames():
    a, c = unit(1), Clock()
    ident = Identifier(make(("A", a)), c)
    assert not events(feed(ident, c, [face(a)], config.VERIFY_FRAMES - 1))
    out = feed(ident, c, [face(a)], 1)[0]
    assert out.decision.kind == "verified" and out.decision.student_id == "A" and out.voice == "verified"


def test_a_student_who_stays_is_announced_once_and_never_searched_again():
    a, c = unit(1), Clock()
    idx = make(("A", a))
    ident = Identifier(idx, c)
    outs = feed(ident, c, [face(a)], 60)
    assert len(events(outs)) == 1 and sum(bool(o.voice) for o in outs) == 1
    searches_at_announce = SpyIndex.searches
    feed(ident, c, [face(blend(a, unit(5), 0.7))], 40)         # still there, slightly different frames
    assert SpyIndex.searches == searches_at_announce           # O(1) tracking, no index search
    assert feed(ident, c, [face(a)], 1)[0].status == "IDENTIFIED"


def test_the_student_is_announced_again_only_after_leaving_and_returning():
    a, c = unit(1), Clock()
    ident = Identifier(make(("A", a)), c)
    assert len(events(feed(ident, c, [face(a)], 15))) == 1
    feed(ident, c, [], 5, dt=0.1)                              # 0.5 s away: still the same visit
    assert not events(feed(ident, c, [face(a)], 15))
    feed(ident, c, [], 12, dt=0.15)                            # 1.8 s away: really left
    assert len(events(feed(ident, c, [face(a)], 15))) == 1


def test_unusable_frames_while_present_do_not_count_as_leaving():
    a, c = unit(1), Clock()
    ident = Identifier(make(("A", a)), c)
    feed(ident, c, [face(a)], 15)
    feed(ident, c, [face(a, sharpness=1)], 30)                 # blurry for 4.5 s, still in view
    assert not events(feed(ident, c, [face(a)], 15))


def test_a_different_student_is_identified_immediately_after_the_first():
    a, b, c = unit(1), unit(2), Clock()
    ident = Identifier(make(("A", a), ("B", b)), c)
    assert events(feed(ident, c, [face(a)], 12))[0].decision.student_id == "A"
    assert events(feed(ident, c, [face(b)], 40))[0].decision.student_id == "B"   # after A's 3 s display
    assert not events(feed(ident, c, [face(b)], 30))           # and B is not repeated either


def test_nothing_is_searched_while_the_result_is_on_screen_then_new_person_is_verified():
    a, b, c = unit(1), unit(2), Clock()
    ident = Identifier(make(("A", a), ("B", b)), c)
    feed(ident, c, [face(a)], 12)                              # A verified, pause starts
    mid = feed(ident, c, [face(b)], 10, dt=0.1)                # B steps in during the 3 s display
    assert not events(mid)
    assert events(feed(ident, c, [face(b)], 20, dt=0.15))[0].decision.student_id == "B"


def test_unknown_face_is_announced_once_and_never_names_anyone():
    c = Clock()
    idx = make(("A", unit(1)))
    ident = Identifier(idx, c)
    stranger = unit(77)
    outs = feed(ident, c, [face(stranger)], 60)
    ev = events(outs)
    assert len(ev) == 1 and ev[0].decision.kind == "unknown" and ev[0].decision.student_id is None
    assert sum(o.voice == "unknown" for o in outs) == 1
    after = SpyIndex.searches
    feed(ident, c, [face(blend(stranger, unit(3), 0.9))], 30)
    assert SpyIndex.searches == after                          # same stranger: no repeated searching
    feed(ident, c, [], 12)
    assert len(events(feed(ident, c, [face(stranger)], 15))) == 1   # leaves and returns: new visit


def test_a_second_unknown_person_is_announced_too():
    c = Clock()
    ident = Identifier(make(("A", unit(1))), c)
    assert len(events(feed(ident, c, [face(unit(77))], 15))) == 1
    assert len(events(feed(ident, c, [face(unit(88))], 15))) == 1


def test_uncertain_scores_never_identify_anyone():
    a, c = unit(1), Clock()
    ident = Identifier(make(("A", a)), c)
    outs = feed(ident, c, [face(blend(a, unit(9), 0.40))], 40)
    assert not events(outs) and outs[-1].status == "HOLD STILL"


def test_one_disagreeing_frame_resets_the_verification():
    a, c = unit(1), Clock()
    ident = Identifier(make(("A", a)), c)
    feed(ident, c, [face(a)], config.VERIFY_FRAMES - 1)
    feed(ident, c, [face(unit(77))], 1)
    assert not events(feed(ident, c, [face(a)], config.VERIFY_FRAMES - 1))
    assert events(feed(ident, c, [face(a)], 1))


def test_two_people_in_view_means_nobody_is_identified_and_the_voice_asks_one_to_step_aside():
    a, b, c = unit(1), unit(2), Clock()
    ident = Identifier(make(("A", a), ("B", b)), c)
    outs = feed(ident, c, [face(a), face(b, height=300)], 20)
    assert not events(outs) and outs[0].voice == "multiple_faces" and outs[0].status == "ONE PERSON AT A TIME"
    small_background_face = face(b, height=60)                 # too small to be a real second person
    assert events(feed(ident, c, [face(a), small_background_face], 12))[0].decision.student_id == "A"


def test_quality_problems_are_reported_not_matched():
    a, c = unit(1), Clock()
    ident = Identifier(make(("A", a)), c)
    out = feed(ident, c, [face(a, height=120)], 1)[0]
    assert out.level == "warn" and "CLOSER" in out.status
    assert SpyIndex.searches == 0


def test_empty_index_reports_unknown_not_a_crash():
    c = Clock()
    ident = Identifier(make(), c)
    assert events(feed(ident, c, [face(unit(1))], 12))[0].decision.kind == "unknown"


# --------------------------------- Enroller ---------------------------------

FRAME = np.zeros((720, 1280, 3), np.uint8)
YAW = {"front": 0.0, "left": 32.0, "right": -32.0}


def run_pose(en, clock, pose, emb, frames=40, **kw):
    out = None
    for _ in range(frames):
        clock.t += 0.1
        out = en.process(FRAME, [moved(face(emb), yaw_deg=YAW[pose], **kw)])
        if en.pose != pose:
            break
    return out


def test_registration_walks_front_then_left_then_right_and_collects_12_samples():
    c, person = Clock(), unit(1)
    en = Enroller(c)
    assert en.pose == "front"
    for pose in config.POSES:
        assert en.pose == pose
        run_pose(en, c, pose, blend(person, unit(10 + len(pose)), 0.95))
    assert en.done and en.counts == (config.POSE_SAMPLES,) * 3
    assert [p for p, _ in en.all_samples()].count("left") == config.POSE_SAMPLES
    assert en.best_photo[:2] == b"\xff\xd8"


def test_a_sample_needs_consecutive_steady_frames():
    c, person = Clock(), unit(1)
    en = Enroller(c)
    for i in range(config.STABLE_FRAMES - 1):
        c.t += 0.1
        en.process(FRAME, [face(person)])
    assert en.counts[0] == 0
    c.t += 0.1
    assert en.process(FRAME, [face(person)]).sample_taken and en.counts[0] == 1


def test_moving_resets_the_steady_count_and_asks_the_student_to_keep_still():
    c, person = Clock(), unit(1)
    en = Enroller(c)
    outs = []
    for i in range(12):
        c.t += 0.1
        outs.append(en.process(FRAME, [face(person, cx=640 + (30 if i % 2 else -30))]))   # shaking
    assert en.counts[0] == 0 and any(o.voice == "hold_still" for o in outs)
    assert any("still" in o.text.lower() for o in outs)


def test_nothing_is_captured_when_the_head_is_turned_the_wrong_way_or_not_enough():
    c, person = Clock(), unit(1)
    en = Enroller(c)
    for _ in range(10):                                       # front stage, but head turned 30 degrees
        c.t += 0.1
        out = en.process(FRAME, [moved(face(person), yaw_deg=30)])
    assert en.counts == (0, 0, 0) and "directly" in out.text.lower()
    run_pose(en, c, "front", person)
    for _ in range(10):                                       # left stage, but turned RIGHT
        c.t += 0.1
        out = en.process(FRAME, [moved(face(person), yaw_deg=-30)])
    assert en.counts[1] == 0 and "left" in out.text.lower()


@pytest.mark.parametrize("faces_kw, expect", [
    ("none", "No face"), ("two", "Only one person"), ("small", "closer"), ("dark", "lighting"),
    ("blur", "blurry"), ("glasses", "glasses"), ("off", "circle"),
])
def test_poor_samples_are_rejected_with_an_instruction(faces_kw, expect):
    c, person = Clock(), unit(1)
    en = Enroller(c)
    for _ in range(8):
        c.t += 0.1
        fs = {"none": [], "two": [face(person), face(unit(2), height=300)],
              "small": [face(person, height=150)], "dark": [face(person, brightness=20)],
              "blur": [face(person, sharpness=3)], "glasses": [face(person, eye_band_ratio=0.1)],
              "off": [face(person, cx=1000)]}[faces_kw]
        out = en.process(FRAME, fs)
    assert en.counts == (0, 0, 0) and expect.lower() in out.text.lower()
    if faces_kw == "two":
        assert out.voice == "multiple_faces"


def test_a_different_person_mid_scan_is_rejected_and_repeated_swaps_restart_the_scan():
    c, person, other = Clock(), unit(1), unit(2)
    en = Enroller(c)
    run_pose(en, c, "front", person)
    assert en.counts[0] == config.POSE_SAMPLES
    run_pose(en, c, "left", blend(person, unit(7), 0.6))      # same person, turned: lower similarity is OK
    assert en.counts[1] == config.POSE_SAMPLES
    texts, restarted = set(), False
    for _ in range(40):
        c.t += 0.1
        out = en.process(FRAME, [moved(face(other), yaw_deg=-32)])
        texts.add(out.text)
        restarted |= en.restarted
    assert restarted and en.counts == (0, 0, 0) and en.pose == "front"
    assert any("same person" in t for t in texts) and any("starting again" in t for t in texts)


def test_samples_are_spaced_in_time():
    c, person = Clock(), unit(1)
    en = Enroller(c)
    for _ in range(config.STABLE_FRAMES):
        c.t += 0.01
        en.process(FRAME, [face(person)])
    assert en.counts[0] == 1
    for _ in range(config.STABLE_FRAMES + 1):                 # steady again, but < SAMPLE_INTERVAL_S later
        c.t += 0.01
        en.process(FRAME, [face(person)])
    assert en.counts[0] == 1
