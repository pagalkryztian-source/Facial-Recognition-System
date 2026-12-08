"""Runs the real InsightFace model on the sample photo bundled with the insightface package."""
import cv2
import numpy as np
import pytest
from insightface.data import get_image

import config
from recognition.engine import FaceEngine, ModelNotFoundError
from recognition.quality import identify_issue
from tests.support import sample_people


@pytest.fixture(scope="module")
def people(engine):
    return sample_people(engine, variants=4)


def test_model_files_are_loaded_from_the_local_models_folder(engine):
    assert (config.MODEL_ROOT / "models" / config.MODEL_NAME / "w600k_r50.onnx").is_file()
    assert engine.analyze(get_image("t1"))


def test_missing_model_is_reported_clearly(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODEL_ROOT", tmp_path)
    with pytest.raises(ModelNotFoundError, match="README"):
        FaceEngine()


def test_embeddings_are_512d_unit_length_and_measurements_are_filled(engine, people):
    pid = next(iter(people))
    faces = engine.analyze(people[pid]["base"])
    assert len(faces) == 1
    f = faces[0]
    assert f.embedding.shape == (512,) and f.embedding.dtype == np.float32
    assert np.linalg.norm(f.embedding) == pytest.approx(1.0, abs=1e-5)
    assert f.m.landmarks_ok and f.m.sharpness > 25 and 45 < f.m.brightness < 215
    assert identify_issue(f) is None, identify_issue(f)


def test_head_pose_estimate_is_sensible_on_real_faces(engine):
    """In the group photo two people face the camera, and one is clearly turned toward
    image-left (= to THEIR right, so negative yaw)."""
    faces = sorted(engine.analyze(get_image("t1")), key=lambda f: f.bbox[0])
    yaws = [f.m.yaw_deg for f in faces]
    print("\nyaw (deg) of the 6 faces, left to right in the photo:", [round(y) for y in yaws])
    assert sum(abs(y) < 10 for y in yaws) >= 2
    assert min(yaws) < -30
    assert all(-90 < y < 90 for y in yaws)


def test_tilting_the_head_does_not_change_the_turn_angle(engine, people):
    """Regression: measuring the nose offset along the image x-axis made a tilted head look turned."""
    base = people[next(iter(people))]["base"]
    ref = engine.analyze(base)[0].m
    h, w = base.shape[:2]
    for angle in (-25, 25):
        rot = cv2.warpAffine(base, cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0), (w, h),
                             borderMode=cv2.BORDER_REPLICATE)
        m = engine.analyze(rot)[0].m
        assert abs(m.roll_deg - ref.roll_deg) > 15                      # it really is tilted
        assert abs(m.yaw_deg - ref.yaw_deg) < 8, (angle, m.yaw_deg, ref.yaw_deg)
        assert abs(m.pitch_ratio - ref.pitch_ratio) < 0.12


def test_same_person_scores_high_and_different_people_score_low(engine, people):
    emb = {i: [engine.analyze(f)[0].embedding for f in p["jitter"]] for i, p in people.items()}
    assert len(emb) >= 3
    same = [float(a @ b) for v in emb.values() for a in v for b in v if a is not b]
    diff = [float(a @ b) for i in emb for j in emb if i < j for a in emb[i] for b in emb[j]]
    print(f"\nsame-person min/mean: {min(same):.3f}/{np.mean(same):.3f}; "
          f"different-person max/mean: {max(diff):.3f}/{np.mean(diff):.3f}")
    assert min(same) > config.MATCH_THRESHOLD + 0.1
    assert max(diff) < config.UNKNOWN_BELOW - 0.1


def test_quality_rules_reject_poor_real_frames(engine, people):
    good = people[next(iter(people))]["base"]
    far = cv2.copyMakeBorder(cv2.resize(good, None, fx=0.2, fy=0.2), 200, 200, 400, 400, cv2.BORDER_REPLICATE)
    shifted = np.roll(good, 450, axis=1)
    dark = (good * 0.12).astype(np.uint8)
    blurred = cv2.GaussianBlur(good, (0, 0), 9)
    for name, frame in {"far": far, "shifted": shifted, "dark": dark, "blurred": blurred}.items():
        faces = engine.analyze(frame)
        assert not any(identify_issue(f) is None for f in faces), name


def test_dark_sunglasses_are_detected_but_a_clean_face_is_not(engine, people):
    base = people[next(iter(people))]["base"]
    clean = engine.analyze(base)[0]
    assert "glasses" not in (identify_issue(clean) or "")
    # paint a dark band across the eyes, like sunglasses
    kps = engine._app.get(base)[0].kps
    cy, ed = int((kps[0][1] + kps[1][1]) / 2), np.linalg.norm(kps[1] - kps[0])
    shaded = base.copy()
    cv2.rectangle(shaded, (int(kps[0][0] - 0.45 * ed), int(cy - 0.18 * ed)),
                  (int(kps[1][0] + 0.45 * ed), int(cy + 0.18 * ed)), (15, 15, 15), -1)
    faces = engine.analyze(shaded)
    assert faces and "glasses" in identify_issue(faces[0])
