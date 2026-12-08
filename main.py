"""CAMPUS ID - local facial recognition for student identification. Run: python main.py"""
import sys

from PySide6.QtWidgets import QApplication, QMessageBox

import config
from database.database import Database, DatabaseError
from recognition.service import StudentService
from ui.main_window import MainWindow
from ui.styles import app_icon


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName(config.APP_NAME)
    app.setWindowIcon(app_icon())
    try:
        service = StudentService(Database())
    except DatabaseError as e:
        QMessageBox.critical(None, config.APP_NAME, f"The database could not be opened:\n\n{e}")
        return 1
    window = MainWindow(service)
    window.show()
    code = app.exec()
    service.flush()
    return code


if __name__ == "__main__":
    sys.exit(main())
