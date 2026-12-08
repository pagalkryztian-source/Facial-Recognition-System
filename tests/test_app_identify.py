"""Continuous identification through the real UI, real model, real database, fake webcam."""
import time

import pytest
from PySide6.QtCore import QPoint

import config
from audio.voice import VoiceLines
from database.database import Database
from recognition.camera import CameraSession
from recognition.engine import reference_photo
from recognition.service import StudentService
from tests.conftest import pump, wait_until
from tests.support import FakePlayer, NoCamera, Scene, ScriptedPoseEngine, sample_people
from ui.main_window import MainWindow


@pytest.fixture(scope="module")
def scene(engine):
    return Scene(sample_people(engine))


@pytest.fixture(scope="module")
def paths(tmp_path_factory):
    d = tmp_path_factory.mktemp("campus")
    return d / "campus_id.db", d / "campus_id.key", d / "face_index.bin"


def seed(service, engine, scene, person, name, school_id):
    """Register a student from real embeddings of that person (3 poses x 3 frames)."""
    frames = scene.pools[person]["jitter"]
    samples = []
    for k, pose in enumerate(config.POSES):
        for frame in frames[k * 3:k * 3 + 3]:
            samples.append((pose, engine.analyze(frame)[0].embedding))
    face = engine.analyze(scene.pools[person]["base"])[0]
    return service.register(name, school_id, samples, reference_photo(scene.pools[person]["base"], face.bbox))


@pytest.fixture(scope="module")
def win(qapp, engine, scene, paths):
    service = StudentService(Database(paths[0], paths[1]), paths[2])
    alice, bob, _ = sorted(scene.pools)[:3]
    seed(service, engine, scene, alice, "Alice Santos", "25-0001-001")
    seed(service, engine, scene, bob, "Bob Cruz", "25-0002-002")
    service.flush()
    player = FakePlayer(auto_ms=50)
    w = MainWindow(service, scene.factory, ScriptedPoseEngine(engine, scene), VoiceLines(player=player))
    w.player = player
    w.engine_spy = w.ctx.engine
    w.show()
    yield w
    w.close()


def cast(scene):
    alice, bob, carol = sorted(scene.pools)[:3]
    return alice, bob, carol


def shown(win):
    return not win.identify_screen.overlay.isHidden()


def card_is_on_top(win):
    pump(0.1)
    card = win.identify_screen.card
    pos = card.mapTo(win, card.rect().topLeft()) + QPoint(14, 14)
    c = win.grab().toImage().pixelColor(pos)
    return (c.red(), c.green(), c.blue()) == (255, 255, 255)


def count(win, clip):
    return win.player.played.count(clip)


def test_01_identify_a_registered_student_for_exactly_three_seconds(win, scene):
    alice, _, _ = cast(scene)
    scene.person, scene.mode = alice, "jitter"
    win.home.identify_card.click()
    card = win.identify_screen.card
    wait_until(lambda: shown(win), 90, "identification of Alice")
    t0 = time.monotonic()
    assert card.name.text() == "Alice Santos" and card.school_id.text() == "25-0001-001"
    assert card.badge_text.text() == "IDENTITY VERIFIED"
    assert card.photo.pixmap() is not None and not card.photo.pixmap().isNull()
    assert card_is_on_top(win)
    assert count(win, "Welcome Back.mp3") == 1
    wait_until(lambda: not shown(win), 10, "the result to disappear")
    held = time.monotonic() - t0
    print(f"\nverified result visible for {held:.3f}s")
    assert 2.9 <= held <= 3.1


def test_02_a_student_who_stays_is_not_announced_again_and_scanning_continues(win, scene):
    idx = win.ctx.service.index
    searches, real = [0], idx.search
    idx.search = lambda q: (searches.__setitem__(0, searches[0] + 1), real(q))[1]
    try:
        calls_before, searched_before = win.engine_spy.calls, searches[0]
        pump(10)                                              # Alice still standing there
        assert not shown(win), "same student must not be shown again"
        assert count(win, "Welcome Back.mp3") == 1, "and the voice must not repeat"
        assert win.engine_spy.calls - calls_before >= 8, "scanning must keep going"
        assert searches[0] == searched_before, "tracking must not search the whole index"
        assert win.identify_screen.view._status == "IDENTIFIED"
    finally:
        idx.search = real


def test_03_leaving_and_returning_identifies_again(win, scene):
    alice, _, _ = cast(scene)
    scene.person = None
    pump(2.5)
    assert win.identify_screen.view._status == "SCANNING"
    scene.person = alice
    wait_until(lambda: shown(win), 60, "Alice returning")
    assert win.identify_screen.card.name.text() == "Alice Santos"
    assert count(win, "Welcome Back.mp3") == 2
    wait_until(lambda: not shown(win), 10, "the result to disappear")


def test_04_a_different_student_is_identified_right_after(win, scene):
    _, bob, _ = cast(scene)
    scene.person = bob                                        # Bob steps in with no empty gap
    wait_until(lambda: shown(win), 60, "Bob")
    assert win.identify_screen.card.name.text() == "Bob Cruz" and win.identify_screen.card.school_id.text() == "25-0002-002"
    assert count(win, "Welcome Back.mp3") == 3
    wait_until(lambda: not shown(win), 10, "the result to disappear")


def test_05_an_unregistered_face_is_rejected_once_with_no_student_data(win, scene):
    _, _, carol = cast(scene)
    scene.person = None
    pump(2.5)
    scene.person = carol
    wait_until(lambda: shown(win), 60, "UNKNOWN FACE")
    card = win.identify_screen.card
    assert card.badge_text.text() == "UNKNOWN FACE" and card_is_on_top(win)
    assert card.photo.isHidden() and card.school_id.isHidden()
    assert "Santos" not in card.name.text() and "Cruz" not in card.name.text()
    assert count(win, "Please Try Again.mp3") == 1
    wait_until(lambda: not shown(win), 10, "the notice to disappear")
    pump(8)
    assert not shown(win) and count(win, "Please Try Again.mp3") == 1, "same stranger: no repeats"


def test_06_two_people_in_frame_identify_nobody_and_ask_one_to_step_aside(win, scene):
    scene.person = "group"
    wait_until(lambda: win.identify_screen.view._status == "ONE PERSON AT A TIME", 60, "multi-face status")
    wait_until(lambda: count(win, "Please Step Aside.mp3") >= 1, 10, "step-aside voice")
    pump(4)
    assert not shown(win) and count(win, "Please Step Aside.mp3") <= 2
    scene.person = None
    pump(2.5)


def test_07_after_all_that_scanning_still_works(win, scene):
    alice, _, _ = cast(scene)
    scene.person = alice
    wait_until(lambda: shown(win), 60, "Alice once more")
    assert win.identify_screen.card.name.text() == "Alice Santos"
    wait_until(lambda: not shown(win), 10, "the result to disappear")
    scene.person = None


def test_08_back_releases_the_camera_and_frees_the_single_camera_slot(win, scene):
    cam = scene.captures[-1]
    assert not cam.released
    win.identify_screen.back.click()
    assert cam.released and win.pages.currentWidget() is win.home
    assert CameraSession._in_use.acquire(blocking=False)
    CameraSession._in_use.release()


def test_09_a_deleted_student_is_no_longer_recognised(win, scene):
    _, bob, _ = cast(scene)
    sid = win.ctx.db.search_students("Bob")[0].id
    win.ctx.service.delete(sid)
    assert win.ctx.db.count_embeddings(sid) == 0 and sid not in win.ctx.service.index
    scene.person = None
    win.home.identify_card.click()
    pump(2.5)
    scene.person = bob
    wait_until(lambda: shown(win), 60, "UNKNOWN FACE for the deleted student")
    assert win.identify_screen.card.badge_text.text() == "UNKNOWN FACE"
    win.identify_screen.back.click()
    scene.person = None


def test_10_registered_data_and_the_saved_index_survive_a_restart(qapp, engine, scene, paths):
    alice, _, _ = cast(scene)
    first = StudentService(Database(paths[0], paths[1]), paths[2])
    first.flush()
    service = StudentService(Database(paths[0], paths[1]), paths[2])           # a fresh start
    assert service.db.count_students() == 1 and len(service.index) == 1
    assert service.index.generation == service.db.generation()
    w = MainWindow(service, scene.factory, ScriptedPoseEngine(engine, scene), VoiceLines(player=FakePlayer(auto_ms=50)))
    w.show()
    scene.person = alice
    w.home.identify_card.click()
    wait_until(lambda: not w.identify_screen.overlay.isHidden(), 90, "identification after restart")
    assert w.identify_screen.card.name.text() == "Alice Santos"
    cam = scene.captures[-1]
    w.close()
    assert cam.released
    scene.person = None


def test_11_a_missing_camera_is_reported_not_a_crash(qapp, engine, scene, paths):
    service = StudentService(Database(paths[0], paths[1]), paths[2])
    w = MainWindow(service, lambda: NoCamera(), engine, VoiceLines(player=FakePlayer()))
    w.show()
    for card, screen in ((w.home.add_card, w.add_screen), (w.home.identify_card, w.identify_screen)):
        card.click()
        wait_until(lambda: screen.view._message != "", 10, "camera error message")
        assert "No camera available" in screen.view._message
        screen.back.click()
        assert w.pages.currentWidget() is w.home
    assert CameraSession._in_use.acquire(blocking=False)
    CameraSession._in_use.release()
    w.close()
