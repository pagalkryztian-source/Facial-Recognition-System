import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from database.database import Database
from recognition.engine import FaceEngine
from recognition.service import StudentService


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="session")
def engine():
    return FaceEngine()


@pytest.fixture
def db(tmp_path):
    return Database(tmp_path / "campus_id.db", tmp_path / "campus_id.key")


@pytest.fixture
def service(db, tmp_path):
    return StudentService(db, tmp_path / "face_index.bin")


def wait_until(condition, timeout=30.0, what="condition"):
    """Pump the Qt event loop until condition() is true."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        QApplication.processEvents()
        if condition():
            return
        time.sleep(0.005)
    raise AssertionError(f"timed out waiting for {what}")


def pump(seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        QApplication.processEvents()
        time.sleep(0.005)


@pytest.fixture(autouse=True)
def _accept_admin_pin(monkeypatch):
    """The PIN prompt is modal; UI tests pass straight through it."""
    try:
        import ui.main_window
    except ImportError:
        return
    monkeypatch.setattr(ui.main_window, "ask_pin", lambda parent: True)
