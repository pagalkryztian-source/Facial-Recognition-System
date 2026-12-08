"""Manage Students: search, view, edit and delete registered students."""
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (QCheckBox, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem,
                               QMessageBox, QPushButton, QVBoxLayout, QWidget)

import config
from database.database import DatabaseError
from ui import styles
from ui.context import AppContext
from ui.transfer import UsbBar
from ui.widgets import BackButton, NameEdit, SchoolIdEdit
from validation import ValidationError


class ManageScreen(QWidget):
    back_requested = Signal()

    def __init__(self, ctx: AppContext, parent=None):
        super().__init__(parent)
        self.setObjectName("page")
        self.ctx = ctx
        self._student = None                       # the Student loaded in the editor (with photo)

        root = QVBoxLayout(self)
        root.setContentsMargins(32, 20, 32, 28)
        top = QHBoxLayout()
        self.back = BackButton()
        self.back.clicked.connect(self.back_requested)
        title = QLabel("MANAGE STUDENTS")
        title.setStyleSheet("font-size: 18px; font-weight: 800; letter-spacing: 1px;")
        top.addWidget(self.back)
        top.addSpacing(12)
        top.addWidget(title)
        top.addStretch()
        root.addLayout(top)
        self._checked: set[str] = set()            # students ticked for export
        bar = QHBoxLayout()
        bar.setSpacing(16)
        self.select_all = QCheckBox("Select all")
        self.usb = UsbBar(ctx, lambda: self._checked, self.refresh)
        bar.addWidget(self.select_all)
        bar.addWidget(self.usb, 1)
        root.addLayout(bar)
        root.setSpacing(16)

        body = QHBoxLayout()
        body.setSpacing(20)
        root.addLayout(body, 1)

        left = QVBoxLayout()
        left.setContentsMargins(0, 0, 0, 0)
        left.setSpacing(8)
        self.search = QLineEdit(placeholderText="Search by full name or School ID", clearButtonEnabled=True)
        self.list = QListWidget()
        self.count = QLabel()
        self.count.setObjectName("muted")
        left.addWidget(self.search)
        left.addWidget(self.list, 1)
        left.addWidget(self.count)
        leftw = QWidget()
        leftw.setLayout(left)
        leftw.setFixedWidth(400)
        body.addWidget(leftw)

        panel = QWidget(objectName="panel")
        form = QVBoxLayout(panel)
        form.setContentsMargins(28, 28, 28, 28)
        self.empty = QLabel("Select a student to view or edit their record.", alignment=Qt.AlignCenter)
        self.empty.setObjectName("muted")
        form.addWidget(self.empty)
        self.editor = QWidget()
        ed = QVBoxLayout(self.editor)
        ed.setContentsMargins(0, 0, 0, 0)
        self.photo = QLabel(alignment=Qt.AlignCenter)
        self.photo.setFixedSize(220, 220)
        self.registered = QLabel()
        self.registered.setObjectName("muted")
        self.name_edit = NameEdit()
        self.id_edit = SchoolIdEdit()
        ed.addWidget(self.photo, alignment=Qt.AlignHCenter)
        ed.addWidget(self.registered, alignment=Qt.AlignHCenter)
        for label, edit in (("Full Name", self.name_edit), ("School ID Number", self.id_edit)):
            lab = QLabel(label.upper())
            lab.setObjectName("fieldLabel")
            ed.addWidget(lab)
            ed.addWidget(edit)
        self.message = QLabel(wordWrap=True)
        ed.addWidget(self.message)
        row = QHBoxLayout()
        self.save_button = QPushButton("Save Changes", objectName="primary")
        self.delete_button = QPushButton("Delete Student", objectName="danger")
        row.addWidget(self.save_button)
        row.addWidget(self.delete_button)
        ed.addLayout(row)
        ed.addStretch()
        form.addWidget(self.editor)
        self.editor.hide()
        body.addWidget(panel, 1)

        self._debounce = QTimer(self, singleShot=True, interval=config.SEARCH_DEBOUNCE_MS)
        self._debounce.timeout.connect(self.refresh)
        self.search.textChanged.connect(lambda _: self._debounce.start())
        self.list.currentItemChanged.connect(self._selected)
        self.save_button.clicked.connect(self._save)
        self.select_all.clicked.connect(self._select_all)
        self.list.itemChanged.connect(self._ticked)
        self.delete_button.clicked.connect(self._delete)
        self.id_edit.returnPressed.connect(self._save)

    # ---- lifecycle ----
    def start(self):
        self.search.clear()
        self.refresh()

    def stop(self):
        self.ctx.service.flush()

    # ---- list ----
    def refresh(self, keep_id: str | None = None):
        keep_id = keep_id or (self._student.id if self._student else None)
        try:
            rows = self.ctx.db.search_students(self.search.text(), config.MANAGE_LIST_LIMIT + 1)
            total = self.ctx.db.count_students()
        except DatabaseError as e:
            return self._info(f"Database error: {e}", error=True)
        self.list.blockSignals(True)
        self.list.clear()
        for r in rows[:config.MANAGE_LIST_LIMIT]:
            item = QListWidgetItem(f"{r.full_name}\n{r.school_id}")
            item.setData(Qt.UserRole, r.id)
            item.setCheckState(Qt.Checked if r.id in self._checked else Qt.Unchecked)
            self.list.addItem(item)
            if r.id == keep_id:
                self.list.setCurrentItem(item)
        self.list.blockSignals(False)
        self._checked &= {r.id for r in self.ctx.db.search_students("", -1)}
        self._sync_selection()
        shown = min(len(rows), config.MANAGE_LIST_LIMIT)
        more = " - refine your search to see the rest" if len(rows) > config.MANAGE_LIST_LIMIT else ""
        self.count.setText(f"{shown} shown of {total} student{'s' if total != 1 else ''}{more}")
        if self.list.currentItem() is None:
            self._show(None)

    # ---- ticking for export ----
    def _select_all(self, on: bool):
        # every match in the database, not only the rows on screen
        ids = {r.id for r in self.ctx.db.search_students(self.search.text(), -1)}
        self._checked = self._checked | ids if on else self._checked - ids
        self.refresh()

    def _ticked(self, item):
        sid = item.data(Qt.UserRole)
        if item.checkState() == Qt.Checked:
            self._checked.add(sid)
        else:
            self._checked.discard(sid)
        self._sync_selection()

    def _sync_selection(self):
        ids = {r.id for r in self.ctx.db.search_students(self.search.text(), -1)}
        self.select_all.setChecked(bool(ids) and ids <= self._checked)
        self.usb.update_state()

    def _selected(self, item, _prev=None):
        if item is None:
            return self._show(None)
        try:
            self._show(self.ctx.db.get_student(item.data(Qt.UserRole)))
        except DatabaseError as e:
            self._show(None)
            self._info(f"Database error: {e}", error=True)

    # ---- editor ----
    def _show(self, student):
        self._student = student
        self.editor.setVisible(student is not None)
        self.empty.setVisible(student is None)
        if student is None:
            return
        pm = QPixmap()
        pm.loadFromData(student.photo)
        self.photo.setPixmap(pm.scaled(220, 220, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self.name_edit.setText(student.full_name)
        self.id_edit.set_school_id(student.school_id)
        self.registered.setText(f"Registered {student.registered_at[:10]}")
        self.message.clear()

    def _info(self, text, error=False):
        self.message.setStyleSheet(f"color: {styles.RED if error else styles.GREEN}; font-weight: 600;")
        self.message.setText(text)

    def _save(self):
        if self._student is None:
            return
        try:
            self.ctx.service.update(self._student.id, self.name_edit.text(), self.id_edit.text())
        except (ValidationError, DatabaseError) as e:
            return self._info(str(e), error=True)
        keep = self._student.id
        self.refresh(keep_id=keep)
        self._show(self.ctx.db.get_student(keep))
        self._info("Changes saved.")

    def _confirm_delete(self, student) -> bool:
        box = QMessageBox(QMessageBox.Warning, "Delete student",
                          f"Permanently delete {student.full_name} ({student.school_id})?",
                          QMessageBox.Yes | QMessageBox.No, self)
        box.setInformativeText("This removes the student, their reference photo and all stored face "
                               "data. It cannot be undone.")
        box.setDefaultButton(QMessageBox.No)
        return box.exec() == QMessageBox.Yes

    def _delete(self):
        student = self._student
        if student is None or not self._confirm_delete(student):
            return
        try:
            self.ctx.service.delete(student.id)
        except DatabaseError as e:
            return self._info(str(e), error=True)
        self._student = None
        self.refresh()
        self._info(f"Deleted {student.full_name}.")
