"""CPU / memory / thread behaviour of the camera pipeline."""
import sys
import threading
import time

import pytest

import config
from recognition.camera import CameraSession
from recognition.workflow import Outcome
from tests.conftest import pump, wait_until
from tests.faces import face
from tests.support import Scene, sample_people


def rss_mb() -> float:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS"):
                return int(line.split()[1]) / 1024
    raise RuntimeError("no VmRSS")


linux_only = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")


class CountingEngine:
    """A cheap stand-in for the model so the pipeline itself can be measured."""

    def __init__(self, faces):
        self.faces, self.calls = faces, 0

    def analyze(self, frame):
        self.calls += 1
        return list(self.faces)


@pytest.fixture(scope="module")
def scene(engine):
    return Scene(sample_people(engine, variants=4))


def run(engine, scene, seconds, handler=lambda f, faces: Outcome()):
    frames, results = [], []
    session = CameraSession(engine, scene.factory, handler)
    session.frame_ready.connect(frames.append)
    session.analysis_ready.connect(results.append)
    session.start()
    pump(seconds)
    session.stop()
    return session, frames, results


def test_an_empty_unchanged_scene_is_not_re_analysed(qapp, scene):
    scene.person = None
    eng = CountingEngine([])
    _, frames, _ = run(eng, scene, 4)
    captured = scene.captures[-1]
    assert captured.released
    print(f"\nempty room, 4 s: {eng.calls} model runs for ~120 camera frames")
    assert eng.calls <= 3


def test_analysis_is_capped_at_a_controlled_rate_while_a_face_is_present(qapp, scene):
    scene.person = sorted(scene.pools)[0]
    eng = CountingEngine([face()])
    _, frames, _ = run(eng, scene, 4)
    cap = 4 / config.ANALYSIS_INTERVAL_ACTIVE_S
    print(f"\nface present, 4 s: {eng.calls} analyses (cap ~{cap:.0f}), {len(frames)} preview frames (~120 captured)")
    assert 20 <= eng.calls <= cap + 3                      # busy enough to be responsive, never every frame
    assert len(frames) <= config.UI_FPS * 4 + 6            # preview refresh capped


def test_identical_outcomes_are_not_pushed_to_the_ui_again(qapp, scene):
    scene.person = sorted(scene.pools)[0]
    _, _, results = run(CountingEngine([face()]), scene, 3)
    assert len(results) == 1                                # one change, not one per analysis


def test_the_preview_does_not_copy_frames(qapp, scene):
    """The preview wraps the camera buffer; the very same array object reaches the widget."""
    scene.person = sorted(scene.pools)[0]
    _, frames, _ = run(CountingEngine([]), scene, 1)
    assert frames and any(f is p for f in frames for p in scene.pools[scene.person]["jitter"])


def test_threads_and_the_camera_are_released_on_stop(qapp, scene):
    before = threading.active_count()
    for _ in range(5):                                      # repeated start/stop must not leak threads
        session, _, _ = run(CountingEngine([]), scene, 0.3)
    assert all(c.released for c in scene.captures[-5:])
    pump(0.2)
    assert threading.active_count() <= before
    assert CameraSession._in_use.acquire(blocking=False)
    CameraSession._in_use.release()


def test_only_one_camera_session_at_a_time(qapp, scene):
    a = CameraSession(CountingEngine([]), scene.factory, lambda f, fs: Outcome())
    b = CameraSession(CountingEngine([]), scene.factory, lambda f, fs: Outcome())
    a.start()
    try:
        with pytest.raises(RuntimeError, match="already in use"):
            b.start()
    finally:
        a.stop()
    b.start()
    b.stop()


def test_a_stopped_session_emits_nothing_more(qapp, scene):
    scene.person = sorted(scene.pools)[0]
    session = CameraSession(CountingEngine([face()]), scene.factory, lambda f, fs: Outcome(status=str(time.monotonic())))
    frames, results = [], []
    session.frame_ready.connect(frames.append)
    session.analysis_ready.connect(results.append)
    session.start()
    wait_until(lambda: len(results) >= 2 and frames, 10, "two results")
    session.stop()
    n = (len(frames), len(results))
    pump(0.5)
    assert (len(frames), len(results)) == n


@linux_only
def test_memory_stays_flat_over_a_long_scan_of_the_pipeline(qapp, scene):
    """~25 s of full-rate camera + analysis + UI delivery with a cheap engine: any per-frame leak
    (queues, QImage/array references, threads) would show as steady growth."""
    scene.person = sorted(scene.pools)[0]
    eng = CountingEngine([face()])
    session = CameraSession(eng, scene.factory, lambda f, fs: Outcome(status="SCANNING"))
    frames = []
    session.frame_ready.connect(lambda f: frames.append(1))
    session.start()
    pump(6)                                                 # warm-up
    base = rss_mb()
    samples = []
    for _ in range(5):
        pump(4)
        samples.append(rss_mb())
    session.stop()
    growth = max(samples) - base
    print(f"\nRSS after warm-up {base:.0f} MB; later samples {[round(s) for s in samples]} MB; "
          f"{len(frames)} preview frames, {eng.calls} analyses")
    assert growth < 25


@linux_only
def test_memory_stays_flat_over_prolonged_real_model_inference(qapp, engine, scene):
    frames = scene.pools[sorted(scene.pools)[0]]["jitter"]
    for i in range(15):                                     # warm-up: allocator and ORT arenas settle
        engine.analyze(frames[i % len(frames)])
    base = rss_mb()
    for i in range(120):
        engine.analyze(frames[i % len(frames)])
    growth = rss_mb() - base
    print(f"\nreal model: RSS {base:.0f} MB -> {base + growth:.0f} MB over 120 more analyses")
    assert growth < 40
