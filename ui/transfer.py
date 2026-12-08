"""Export / import controls shown in Manage Students."""
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QStorageInfo, Qt, QTimer
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import (QApplication, QFileDialog, QHBoxLayout, QLabel, QMessageBox,
                               QPushButton, QWidget)

from database.database import DatabaseError
from database.transfer import BundleError, export_bundle, import_bundle

FILTER = "CAMPUS ID bundle (*.cid)"


def find_usb() -> Path | None:
    for v in QStorageInfo.mountedVolumes():
        root = v.rootPath()
        if root.startswith(("/media/", "/run/media/")) and v.isReady():
            return Path(root)
    return None


def _busy(work):
    QApplication.setOverrideCursor(QCursor(Qt.WaitCursor))
    try:
        return work()
    finally:
        QApplication.restoreOverrideCursor()


class UsbBar(QWidget):
    def __init__(self, ctx, selected, on_imported, parent=None):
        super().__init__(parent)
        self.ctx, self._selected, self._on_imported = ctx, selected, on_imported
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        self.label = QLabel(alignment=Qt.AlignRight | Qt.AlignVCenter)
        self.label.setObjectName("muted")
        self.export_button = QPushButton("Export Selected", objectName="primary")
        self.import_button = QPushButton("Import")
        row.addWidget(self.label, 1)
        row.addWidget(self.export_button)
        row.addWidget(self.import_button)
        self.export_button.clicked.connect(self._export)
        self.import_button.clicked.connect(self._import)
        QTimer(self, interval=2000, timeout=self.update_state).start()
        self.update_state()

    def update_state(self):
        usb, n = find_usb(), len(self._selected())
        self.label.setText(f"USB drive: {usb.name}" if usb else "No USB drive detected")
        self.export_button.setText(f"Export Selected ({n})" if n else "Export Selected")
        self.export_button.setEnabled(n > 0)

    def _export(self):
        start = (find_usb() or Path.home()) / f"campus_id_{datetime.now():%Y%m%d_%H%M%S}.cid"
        name, _ = QFileDialog.getSaveFileName(self, "Export Students", str(start), FILTER,
                                              options=QFileDialog.DontUseNativeDialog)
        if not name:
            return
        path = Path(name if name.endswith(".cid") else name + ".cid")
        try:
            n = _busy(lambda: export_bundle(self.ctx.db, self._selected(), path))
        except (OSError, DatabaseError) as e:
            QMessageBox.warning(self, "Export Failed", str(e))
            return
        QMessageBox.information(self, "Export Complete", f"{n} student record(s) saved to {path.name}.\n"
                                "Eject the drive before removing it.")

    def _import(self):
        name, _ = QFileDialog.getOpenFileName(self, "Import Students", str(find_usb() or Path.home()),
                                              FILTER, options=QFileDialog.DontUseNativeDialog)
        if not name:
            return
        try:
            r = _busy(lambda: import_bundle(self.ctx.service, name))
        except (BundleError, OSError, DatabaseError) as e:
            QMessageBox.warning(self, "Import Failed", f"{e}\n\nNo records were changed.")
            return
        self._on_imported()
        text = (f"Imported: {r.imported}\nSkipped (already registered): {r.skipped}\n"
                f"Failed: {len(r.failed)}")
        details = [f"Failed - {x}" for x in r.failed]
        details += [f"Check for duplicate face - {x}" for x in r.lookalikes]
        box = QMessageBox(QMessageBox.Information, "Import Summary", text, QMessageBox.Ok, self)
        if details:
            box.setInformativeText("Select Show Details for reasons and warnings.")
            box.setDetailedText("\n".join(details))
        box.exec()
