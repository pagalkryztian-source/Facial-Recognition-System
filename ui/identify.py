from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QHBoxLayout, QStackedLayout, QVBoxLayout, QWidget

import config
from database.database import DatabaseError
from recognition.camera import CameraSession
from recognition.workflow import Identifier
from ui.context import AppContext
from ui.widgets import BackButton, CameraView, ResultCard


class IdentifyScreen(QWidget):
    """Back button, live camera, guide and a scanning indicator. Scanning never stops."""

    back_requested = Signal()

    def __init__(self, ctx: AppContext, parent=None):
        super().__init__(parent)
        self.setObjectName("page")
        self.ctx = ctx
        self._session: CameraSession | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 16)
        top = QHBoxLayout()
        self.back = BackButton()
        self.back.clicked.connect(self.back_requested)
        top.addWidget(self.back)
        top.addStretch()
        root.addLayout(top)

        stage = QWidget()
        stack = QStackedLayout(stage)
        stack.setStackingMode(QStackedLayout.StackAll)
        self.view = CameraView()
        self.overlay = QWidget()
        overlay_layout = QVBoxLayout(self.overlay)
        self.card = ResultCard()
        overlay_layout.addWidget(self.card, alignment=Qt.AlignCenter)
        self.overlay.hide()
        stack.addWidget(self.view)
        stack.addWidget(self.overlay)
        stack.setCurrentWidget(self.overlay)      # StackAll raises the current widget: overlay on top
        root.addWidget(stage, 1)

        self._result_timer = QTimer(self, singleShot=True)
        self._result_timer.setTimerType(Qt.PreciseTimer)
        self._result_timer.timeout.connect(self.overlay.hide)

    def start(self):
        self.stop()
        self.overlay.hide()
        self.view.clear()
        index = self.ctx.service.index
        self.view.set_status("SCANNING" if len(index) else "NO REGISTERED FACES")
        identifier = Identifier(index)                   # owned by the analysis thread
        session = CameraSession(self.ctx.engine, self.ctx.capture_factory,
                                lambda _frame, faces: identifier.process(faces), self)
        session.frame_ready.connect(self.view.set_frame)
        session.analysis_ready.connect(self._on_outcome)
        session.failed.connect(self._on_failed)
        try:
            session.start()
        except RuntimeError as e:
            session.deleteLater()
            self.view.set_message(str(e))
            return
        self._session = session

    def stop(self):
        """Release the webcam. Safe to call at any time."""
        session, self._session = self._session, None
        if session is not None:
            session.stop()
            session.deleteLater()
        self._result_timer.stop()
        self.ctx.voice.stop()

    def _on_failed(self, message: str):
        if self._session is None:
            return
        self.stop()
        self.view.set_status("")
        self.view.set_message(message)

    def _on_outcome(self, out):
        if self._session is None:
            return
        self.view.set_status(out.status, out.level)
        if out.voice:
            self.ctx.voice.play(out.voice)
        d = out.decision
        if d is None:
            return
        if d.kind == "verified":
            try:
                student = self.ctx.db.get_student(d.student_id)
            except DatabaseError as e:
                self.stop()
                self.view.set_message(f"Database error: {e}")
                return
            self.card.show_verified(student.full_name, student.school_id, student.photo)
            self._result_timer.start(config.RESULT_DISPLAY_MS)
        else:
            self.card.show_unknown()
            self._result_timer.start(config.UNKNOWN_DISPLAY_MS)
        self.overlay.show()
