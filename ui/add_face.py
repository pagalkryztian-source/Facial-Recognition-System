from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (QHBoxLayout, QLabel, QProgressBar, QPushButton, QStackedWidget,
                               QVBoxLayout, QWidget)

import config
from database.database import DatabaseError
from recognition.camera import CameraSession
from recognition.workflow import Enroller
from ui import styles
from ui.context import AppContext
from ui.styles import icon_pixmap
from ui.widgets import BackButton, CameraView, NameEdit, SchoolIdEdit
from validation import ValidationError, clean_name, clean_school_id

CHECKLIST = ("Keep your <b>entire face inside the circle</b>.",
             "Remove <b>glasses, sunglasses, hats, caps and masks</b>.",
             "Make sure your face is <b>evenly lit</b>.",
             "Keep your <b>head and body still</b> while each sample is captured.",
             "Do not let <b>anyone else</b> enter the frame.")
POSE_LABEL = {"front": "FRONT", "left": "LEFT", "right": "RIGHT"}


class AddFaceScreen(QWidget):
    back_requested = Signal()

    def __init__(self, ctx: AppContext, parent=None):
        super().__init__(parent)
        self.setObjectName("page")
        self.ctx = ctx
        self._session: CameraSession | None = None
        self._enroller = Enroller()

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 16, 24, 24)
        top = QHBoxLayout()
        self.back = BackButton()
        self.back.clicked.connect(self.back_requested)
        title = QLabel("ADD NEW FACE")
        title.setStyleSheet("font-size: 18px; font-weight: 800; letter-spacing: 2px;")
        top.addWidget(self.back)
        top.addSpacing(12)
        top.addWidget(title)
        top.addStretch()
        root.addLayout(top)
        self.pages = QStackedWidget()
        root.addWidget(self.pages, 1)
        self.pages.addWidget(self._build_scan_page())
        self.pages.addWidget(self._build_form_page())
        self.pages.addWidget(self._build_done_page())

    # ---- pages ----
    def _build_scan_page(self):
        page = QWidget()
        outer = QHBoxLayout(page)
        outer.setSpacing(20)
        left = QVBoxLayout()
        self.view = CameraView()
        self.hint = QLabel("Look directly at the camera", alignment=Qt.AlignCenter)
        self.hint.setWordWrap(True)
        self.hint.setMinimumHeight(30)
        self.progress = QProgressBar(maximum=len(config.POSES) * config.POSE_SAMPLES, textVisible=False)
        self.progress.setFixedHeight(10)
        left.addWidget(self.view, 1)
        left.addWidget(self.hint)
        left.addWidget(self.progress)
        outer.addLayout(left, 1)

        side = QWidget(objectName="panel")
        side.setFixedWidth(270)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(20, 20, 20, 20)
        head = QLabel("CAPTURE PROGRESS")
        head.setObjectName("fieldLabel")
        sl.addWidget(head)
        self.chips = {}
        for pose in config.POSES:
            chip = QLabel(alignment=Qt.AlignCenter)
            chip.setFixedHeight(38)
            self.chips[pose] = chip
            sl.addWidget(chip)
        sl.addSpacing(14)
        head2 = QLabel("BEFORE YOU START")
        head2.setObjectName("fieldLabel")
        sl.addWidget(head2)
        for line in CHECKLIST:
            lab = QLabel("\u2022 " + line)
            lab.setWordWrap(True)
            lab.setStyleSheet("font-size: 13px;")
            sl.addWidget(lab)
        sl.addStretch()
        outer.addWidget(side)
        return page

    def _build_form_page(self):
        page = QWidget()
        outer = QHBoxLayout(page)
        panel = QWidget(objectName="panel")
        panel.setFixedWidth(760)
        row = QHBoxLayout(panel)
        row.setContentsMargins(32, 32, 32, 32)
        row.setSpacing(32)
        self.photo = QLabel(alignment=Qt.AlignTop)
        self.photo.setFixedSize(240, 240)
        form = QVBoxLayout()
        head = QHBoxLayout()
        tick = QLabel()
        tick.setPixmap(icon_pixmap("check", 32))
        done = QLabel("FACIAL SCAN COMPLETE")
        done.setStyleSheet(f"font-size: 20px; font-weight: 800; color: {styles.GREEN};")
        head.addWidget(tick)
        head.addWidget(done)
        head.addStretch()
        form.addLayout(head)
        form.addSpacing(8)
        self.name_edit = NameEdit()
        self.id_edit = SchoolIdEdit()
        for label, edit in (("Full Name", self.name_edit), ("School ID Number", self.id_edit)):
            lab = QLabel(label.upper())
            lab.setObjectName("fieldLabel")
            form.addWidget(lab)
            form.addWidget(edit)
        self.error = QLabel(wordWrap=True)
        self.error.setStyleSheet(f"color: {styles.RED}; font-weight: 600;")
        form.addWidget(self.error)
        buttons = QHBoxLayout()
        self.save_button = QPushButton("Save Student", objectName="primary")
        self.rescan_button = QPushButton("Rescan", objectName="secondary")
        self.save_button.clicked.connect(self._save)
        self.rescan_button.clicked.connect(self.start)
        self.id_edit.returnPressed.connect(self._save)
        buttons.addWidget(self.save_button)
        buttons.addWidget(self.rescan_button)
        form.addLayout(buttons)
        form.addStretch()
        row.addWidget(self.photo)
        row.addLayout(form, 1)
        outer.addWidget(panel, alignment=Qt.AlignCenter)
        return page

    def _build_done_page(self):
        page = QWidget()
        outer = QHBoxLayout(page)
        panel = QWidget(objectName="panel")
        panel.setFixedWidth(520)
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(40, 40, 40, 40)
        lay.setAlignment(Qt.AlignCenter)
        tick = QLabel(alignment=Qt.AlignCenter)
        tick.setPixmap(icon_pixmap("check", 72))
        head = QLabel("REGISTRATION SUCCESSFUL", alignment=Qt.AlignCenter)
        head.setStyleSheet("font-size: 22px; font-weight: 800;")
        self.done_text = QLabel(alignment=Qt.AlignCenter, wordWrap=True)
        self.done_text.setStyleSheet("font-size: 16px;")
        self.notice = QLabel(alignment=Qt.AlignCenter, wordWrap=True)
        self.notice.setStyleSheet(f"font-size: 13px; color: {styles.TEXT_MUTED};")
        button = QPushButton("Done", objectName="primary")
        button.clicked.connect(self.back_requested)
        for w in (tick, head, self.done_text, self.notice, button):
            lay.addWidget(w)
            lay.addSpacing(10)
        outer.addWidget(panel, alignment=Qt.AlignCenter)
        return page

    # ---- lifecycle ----
    def start(self):
        """(Re)start scanning from the beginning."""
        self.stop()
        self._enroller = Enroller()
        enroller = self._enroller
        self.view.clear()
        self._show_progress("front", enroller.counts)
        self.hint.setStyleSheet("font-size: 17px; font-weight: 700;")
        self.hint.setText(Enroller.PROMPT["front"])
        self.name_edit.clear()
        self.id_edit.clear()
        self.error.clear()
        self.pages.setCurrentIndex(0)
        session = CameraSession(self.ctx.engine, self.ctx.capture_factory,
                                lambda frame, faces: enroller.process(frame, faces), self)
        session.frame_ready.connect(self.view.set_frame)
        session.analysis_ready.connect(self._on_feedback)
        session.failed.connect(self._on_failed)
        try:
            session.start()
        except RuntimeError as e:
            session.deleteLater()
            self.view.set_message(str(e))
            return
        self._session = session
        self.ctx.voice.play_sequence(["remove_glasses", "remove_hat"])

    def stop(self):
        """Release the webcam. Safe to call at any time."""
        session, self._session = self._session, None
        if session is not None:
            session.stop()
            session.deleteLater()
        self.ctx.voice.stop()

    # ---- scanning ----
    def _show_progress(self, current, counts):
        for pose, n in zip(config.POSES, counts):
            full = n >= config.POSE_SAMPLES
            if full:
                style = f"background: {styles.GREEN}; color: white;"
            elif pose == current:
                style = f"background: {styles.ROYAL}; color: white;"
            else:
                style = f"background: {styles.LIGHT_BLUE}; color: {styles.TEXT_MUTED};"
            chip = self.chips[pose]
            chip.setStyleSheet(f"{style} border-radius: 8px; font-weight: 800; letter-spacing: 1px;")
            chip.setText(f"{POSE_LABEL[pose]}   {'\u2713' if full else f'{n}/{config.POSE_SAMPLES}'}")
        self.progress.setValue(sum(counts))

    def _on_feedback(self, fb):
        if self._session is None:
            return
        self._show_progress(fb.pose, fb.counts)
        color = {"ok": styles.GREEN, "warn": styles.RED}.get(fb.level, styles.NAVY)
        self.hint.setStyleSheet(f"font-size: 17px; font-weight: 700; color: {color};")
        self.hint.setText(fb.text)
        self.view.set_direction(fb.pose if fb.pose in ("left", "right") and fb.level != "ok" else None)
        pose = POSE_LABEL.get(fb.pose, "")
        done = fb.counts[config.POSES.index(fb.pose)] if fb.pose else 0
        self.view.set_status(f"{pose} VIEW  {done}/{config.POSE_SAMPLES}" if fb.pose else "COMPLETE", fb.level)
        if fb.voice:
            self.ctx.voice.play(fb.voice)
        if fb.done:
            self._finish_scan()

    def _on_failed(self, message: str):
        if self._session is None:
            return
        self.stop()
        self.view.set_status("")
        self.view.set_message(message)

    def _finish_scan(self):
        self.stop()                      # joins both threads: the enroller is no longer in use
        pm = QPixmap()
        pm.loadFromData(self._enroller.best_photo)
        self.photo.setPixmap(pm.scaled(240, 240, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self.pages.setCurrentIndex(1)
        self.name_edit.setFocus()

    # ---- saving ----
    def _save(self):
        try:
            name, school_id = clean_name(self.name_edit.text()), clean_school_id(self.id_edit.text())
            self.id_edit.set_school_id(school_id)
            svc = self.ctx.service
            if self.ctx.db.school_id_exists(school_id):
                return self._fail(f"School ID {school_id} is already registered.")
            samples = self._enroller.all_samples()
            owner = svc.find_duplicate(samples)
            if owner is not None:
                existing = self.ctx.db.get_student(owner[0])
                return self._fail("This face is already registered as "
                                  f"{existing.full_name} ({existing.school_id}).")
            near = svc.closest(samples)
            svc.register(name, school_id, samples, self._enroller.best_photo)
        except (ValidationError, DatabaseError) as e:
            return self._fail(str(e))
        self.done_text.setText(f"{name}\nSchool ID: {school_id}")
        look = (self.ctx.db.get_student(near[0]) if near and near[1] >= config.LOOKALIKE_RUNNER_UP else None)
        self.notice.setText(f"Note: this face resembles {look.full_name} ({look.school_id}). "
                            "Stricter matching is applied to both students." if look else "")
        self.pages.setCurrentIndex(2)

    def _fail(self, message: str):
        self.error.setText(message)
