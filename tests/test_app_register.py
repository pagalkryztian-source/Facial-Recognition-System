"""End-to-end through the real UI (offscreen Qt), real model, real database, fake webcam.

Registration uses ScriptedPoseEngine: the head-turn angle is scripted because a still photo cannot
turn its head. Everything else (detection, embeddings, quality gates, stability, SQLite, index,
voice requests) is the real code path."""
import pytest
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMessageBox

import config
from audio.voice import VoiceLines
from database.database import Database
from recognition.service import StudentService
from tests.conftest import pump, wait_until
from tests.support import FakePlayer, Scene, ScriptedPoseEngine, sample_people
from ui.main_window import MainWindow

YAW = {"front": 0.0, "left": 32.0, "right": -32.0}


@pytest.fixture(scope="module")
def scene(engine):
    return Scene(sample_people(engine))


@pytest.fixture(scope="module")
def paths(tmp_path_factory):
    d = tmp_path_factory.mktemp("campus")
    return d / "campus_id.db", d / "campus_id.key", d / "face_index.bin"


@pytest.fixture(scope="module")
def win(qapp, engine, scene, paths):
    service = StudentService(Database(paths[0], paths[1]), paths[2])
    player = FakePlayer(auto_ms=50)
    w = MainWindow(service, scene.factory, ScriptedPoseEngine(engine, scene),
                   VoiceLines(player=player))
    w.player = player
    w.show()
    yield w
    w.close()


def people(scene):
    ids = sorted(scene.pools)
    assert len(ids) >= 3
    return ids[:3]


def scan(win, scene, person):
    """Open Add New Face and 'perform' front, left, right for a student standing still."""
    scene.person, scene.mode = person, "steady"
    win.home.add_card.click()
    add = win.add_screen

    def drive():
        pose = add._enroller.pose
        if pose:
            scene.yaw = YAW[pose]
        return add.pages.currentIndex() == 1
    wait_until(drive, 150, "the three-angle scan")
    scene.yaw, scene.person = None, None


def fill(add, name, school_id):
    """Type into the form like a person would (so the letters-only / auto-dash inputs do their work)."""
    add.name_edit.clear()
    add.id_edit.clear()
    QTest.keyClicks(add.name_edit, name)
    QTest.keyClicks(add.id_edit, school_id)


def register(win, scene, person, name, school_id):
    scan(win, scene, person)
    fill(win.add_screen, name, school_id)
    win.add_screen.save_button.click()


def test_01_launch_and_the_three_menu_options(win):
    assert win.pages.currentWidget() is win.home
    assert win.home.add_card.isEnabled() and win.home.identify_card.isEnabled()
    assert win.home.manage_card.isEnabled()
    assert win.ctx.db.path.is_file() and win.ctx.db.count_students() == 0


def test_02_registration_captures_front_left_and_right(win, scene):
    alice = people(scene)[0]
    seen_counts = []
    scene.person, scene.mode = alice, "steady"
    win.home.add_card.click()
    add = win.add_screen
    assert "Look directly" in add.hint.text()

    def drive():
        pose = add._enroller.pose
        if pose:
            scene.yaw = YAW[pose]
        seen_counts.append(add._enroller.counts)
        return add.pages.currentIndex() == 1
    wait_until(drive, 150, "the three-angle scan")
    scene.yaw, scene.person = None, None

    assert win.player.played[:2] == ["Please Remove Your Glasses.mp3", "Please Remove Your Hat.mp3"]
    assert scene.captures[-1].released, "webcam must be released as soon as the scan completes"
    first = next(c for c in seen_counts if c[0] == config.POSE_SAMPLES)
    assert first[1] == 0 and first[2] == 0, "front must be finished before left starts"
    assert max(c[1] for c in seen_counts if c[2] == 0) == config.POSE_SAMPLES, "left before right"
    assert add._enroller.counts == (config.POSE_SAMPLES,) * 3
    assert all("\u2713" in add.chips[p].text() for p in config.POSES)

    fill(add, "Alice Santos", "250001001")                      # typed without dashes
    assert add.id_edit.text() == "25-0001-001"                  # ...they appeared by themselves
    add.save_button.click()
    assert add.pages.currentIndex() == 2, add.error.text()
    assert "25-0001-001" in add.done_text.text()
    svc = win.ctx.service
    assert win.ctx.db.count_students() == 1 and win.ctx.db.count_embeddings() == 3 * config.POSE_SAMPLES
    assert sorted({p for _, p, _ in win.ctx.db.load_samples()}) == ["front", "left", "right"]
    assert svc.index.template_count == 3 and len(svc.index) == 1
    add.back_requested.emit()
    assert win.pages.currentWidget() is win.home


def test_03_a_second_student_registers(win, scene):
    register(win, scene, people(scene)[1], "Bob Cruz", "250002002")
    assert win.add_screen.pages.currentIndex() == 2, win.add_screen.error.text()
    win.add_screen.back_requested.emit()
    assert win.ctx.db.count_students() == 2 and len(win.ctx.service.index) == 2


def test_04_duplicate_school_id_is_refused(win, scene):
    register(win, scene, people(scene)[2], "Carol Diaz", "250001001")
    assert win.add_screen.pages.currentIndex() == 1
    assert "already registered" in win.add_screen.error.text()
    assert win.ctx.db.count_students() == 2
    win.add_screen.back.click()


def test_05_duplicate_face_is_refused(win, scene):
    register(win, scene, people(scene)[0], "Alice Again", "259999999")
    assert win.add_screen.pages.currentIndex() == 1
    assert "already registered as Alice Santos (25-0001-001)" in win.add_screen.error.text()
    assert win.ctx.db.count_students() == 2 and len(win.ctx.service.index) == 2
    win.add_screen.back.click()


def test_06_input_validation_on_the_registration_form(win, scene):
    scan(win, scene, people(scene)[2])
    add = win.add_screen
    # the fields themselves refuse the wrong kind of character
    fill(add, "Carol 123 Diaz_!", "ab25-04x48-8100")
    assert add.name_edit.text() == "Carol  Diaz" and add.id_edit.text() == "25-0448-810"
    # and the form refuses what the fields cannot catch
    for name, sid in [("", "25-0003-003"), ("Carol Diaz", ""), ("Carol Diaz", "25-0003"), ("C", "25-0003-003")]:
        fill(add, name, sid)
        add.save_button.click()
        assert add.error.text() and add.pages.currentIndex() == 1, (name, sid)
    assert win.ctx.db.count_students() == 2
    add.back.click()


def test_07_a_second_person_in_frame_pauses_registration_and_asks_them_to_step_aside(win, scene):
    scene.person = "group"
    win.home.add_card.click()
    before = len(win.player.played)
    wait_until(lambda: "Only one person" in win.add_screen.hint.text(), 60, "multiple-face warning")
    wait_until(lambda: "Please Step Aside.mp3" in win.player.played[before:], 10, "step-aside voice")
    assert win.add_screen._enroller.counts == (0, 0, 0)
    pump(3)
    assert win.player.played.count("Please Step Aside.mp3") <= 2       # cooled down, not every frame
    win.add_screen.back.click()
    scene.person = None


def test_08_a_poor_scan_is_not_captured_and_tells_the_student_what_to_fix(win, scene):
    scene.person, scene.mode = people(scene)[0], "steady"
    win.home.add_card.click()
    scene.yaw = 35.0                                      # front is requested, head turned
    wait_until(lambda: "directly at the camera" in win.add_screen.hint.text(), 60, "pose instruction")
    pump(2)
    assert win.add_screen._enroller.counts == (0, 0, 0)
    win.add_screen.back.click()
    scene.yaw = scene.person = None


# ------------------------------- Manage Students -------------------------------

def test_09_manage_lists_searches_and_shows_the_photo(win):
    win.home.manage_card.click()
    m = win.manage_screen
    assert m.list.count() == 2 and "2 shown of 2" in m.count.text()
    m.search.setText("bob")
    wait_until(lambda: m.list.count() == 1, 5, "search debounce")
    assert "Bob Cruz" in m.list.item(0).text()
    m.search.setText("25-0001-001")
    wait_until(lambda: m.list.count() == 1 and "Alice" in m.list.item(0).text(), 5, "id search")
    m.list.setCurrentRow(0)
    assert m.editor.isVisible() and m.photo.pixmap() is not None and not m.photo.pixmap().isNull()
    assert m.name_edit.text() == "Alice Santos" and m.id_edit.text() == "25-0001-001"
    m.search.setText("0002002")                            # digits only, no dashes
    wait_until(lambda: m.list.count() == 1 and "Bob" in m.list.item(0).text(), 5, "digit search")
    m.search.setText("nobody-like-this")
    wait_until(lambda: m.list.count() == 0, 5, "empty search")
    assert not m.editor.isVisible()
    m.search.clear()
    wait_until(lambda: m.list.count() == 2, 5, "clear search")


def select(m, name):
    wait_until(lambda: m.list.count() >= 1, 5, "list")
    for i in range(m.list.count()):
        if m.list.item(i).text().startswith(name):
            m.list.setCurrentRow(i)
            return
    raise AssertionError(f"{name} not in the list")


def test_10_edit_name_and_id_validate_and_never_create_another_student(win):
    m, db = win.manage_screen, win.ctx.db
    select(m, "Bob Cruz")
    sid = m._student.id
    for name, school_id in [("", "25-0002-002"), ("Bob Cruz", ""), ("Bob Cruz", "25-0002"),
                            ("Bob Cruz", "25-0001-001"), ("Bob Cruz", "250001001")]:
        m.name_edit.setText(name)                                         # bypass the key filter on purpose
        m.id_edit.setText(school_id)
        m.save_button.click()
        assert m.message.text() and db.get_student(sid).school_id == "25-0002-002", (name, school_id)
    assert "already registered" in m.message.text()                       # the duplicate-ID case
    m.name_edit.clear()
    m.id_edit.clear()
    QTest.keyClicks(m.name_edit, "  Roberto   Cruz ")
    QTest.keyClicks(m.id_edit, "250002222")
    m.save_button.click()
    assert "saved" in m.message.text().lower()
    s = db.get_student(sid)
    assert (s.full_name, s.school_id) == ("Roberto Cruz", "25-0002-222")
    assert db.count_students() == 2 and db.count_embeddings() == 2 * 3 * config.POSE_SAMPLES
    assert "Roberto Cruz" in m.list.item(m.list.currentRow()).text()


def test_11_delete_asks_first_and_removes_every_trace(win, monkeypatch):
    m, db, svc = win.manage_screen, win.ctx.db, win.ctx.service
    select(m, "Roberto Cruz")
    sid = m._student.id
    monkeypatch.setattr(m, "_confirm_delete", lambda student: False)          # user says No
    m.delete_button.click()
    assert db.count_students() == 2 and sid in svc.index
    asked = []
    monkeypatch.setattr(m, "_confirm_delete", lambda student: asked.append(student.full_name) or True)
    m.delete_button.click()
    assert asked == ["Roberto Cruz"]
    assert db.count_students() == 1 and db.count_embeddings() == 3 * config.POSE_SAMPLES
    assert sid not in svc.index and len(svc.index) == 1 and svc.index.template_count == 3
    assert not any(r[0] == sid for r in db.load_samples())
    assert m.list.count() == 1 and not m.editor.isVisible()
    win.go_home()
    assert not svc.index.dirty, "leaving Manage Students persists the index"


def test_12_the_confirmation_dialog_is_a_real_yes_no_default_no(win):
    from PySide6.QtCore import QTimer
    m = win.manage_screen
    select_ok = win.ctx.db.search_students("")[0]
    student = win.ctx.db.get_student(select_ok.id)
    seen = {}

    def peek():
        box = next(w for w in __import__("PySide6.QtWidgets", fromlist=["QApplication"]).QApplication.topLevelWidgets()
                   if isinstance(w, QMessageBox) and w.isVisible())
        seen["default"] = box.defaultButton().text()
        seen["text"] = box.text()
        box.button(QMessageBox.No).click()
    QTimer.singleShot(300, peek)
    assert m._confirm_delete(student) is False
    assert "Alice Santos" in seen["text"] and "No" in seen["default"].replace("&", "")
