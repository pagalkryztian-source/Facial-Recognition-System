from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import QMainWindow, QStackedWidget

import config
from audio.voice import VoiceLines
from recognition.camera import open_default_camera
from recognition.service import StudentService
from ui.add_face import AddFaceScreen
from ui.context import AppContext
from ui.home import HomeScreen
from ui.identify import IdentifyScreen
from ui.manage import ManageScreen
from ui.pin import ask_pin
from ui.styles import QSS, app_icon


class _ModelLoader(QThread):
    loaded = Signal(object)
    failed = Signal(str)

    def run(self):
        try:
            from recognition.engine import FaceEngine
            self.loaded.emit(FaceEngine())
        except Exception as e:           # surfaced to the user on the home screen
            self.failed.emit(f"Facial recognition model unavailable:\n{e}")


class MainWindow(QMainWindow):
    def __init__(self, service: StudentService, capture_factory=open_default_camera,
                 engine=None, voice: VoiceLines | None = None):
        super().__init__()
        self.setWindowTitle(config.APP_NAME)
        self.setMinimumSize(1000, 700)
        self.resize(1140, 780)
        self.setStyleSheet(QSS)
        self.setWindowIcon(app_icon())
        self.ctx = AppContext(service, capture_factory, voice or VoiceLines(parent=self), engine)

        self.home = HomeScreen()
        self.add_screen = AddFaceScreen(self.ctx)
        self.identify_screen = IdentifyScreen(self.ctx)
        self.manage_screen = ManageScreen(self.ctx)
        self.pages = QStackedWidget()
        for page in (self.home, self.add_screen, self.identify_screen, self.manage_screen):
            self.pages.addWidget(page)
        self.setCentralWidget(self.pages)

        self.home.add_clicked.connect(lambda: self._open(self.add_screen))
        self.home.identify_clicked.connect(lambda: self._open(self.identify_screen))
        self.home.manage_clicked.connect(self._open_manage)
        for screen in (self.add_screen, self.identify_screen, self.manage_screen):
            screen.back_requested.connect(self.go_home)

        self._loader = None
        if engine is not None:
            self.home.set_ready()
        else:
            self._loader = _ModelLoader()
            self._loader.loaded.connect(self._engine_loaded)
            self._loader.failed.connect(self.home.set_error)
            self._loader.start()

    def _open_manage(self):
        if ask_pin(self):
            self._open(self.manage_screen)

    def _engine_loaded(self, engine):
        self.ctx.engine = engine
        self.home.set_ready()

    def _stop_all(self):
        self.add_screen.stop()
        self.identify_screen.stop()
        self.manage_screen.stop()          # flushes the search index to disk if it changed

    def _open(self, screen):
        self._stop_all()
        self.pages.setCurrentWidget(screen)
        screen.start()

    def go_home(self):
        self._stop_all()
        self.pages.setCurrentWidget(self.home)

    def closeEvent(self, event):
        self._stop_all()
        if self._loader is not None:
            self._loader.wait()
        super().closeEvent(event)
