"""6-digit admin PIN prompt, shown as ******."""
from PySide6.QtCore import QRegularExpression
from PySide6.QtGui import QRegularExpressionValidator
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QLabel, QLineEdit, QMessageBox, QVBoxLayout

import config


def ask_pin(parent) -> bool:
    dialog = QDialog(parent)
    dialog.setWindowTitle("Admin")
    dialog.setMinimumWidth(320)
    layout = QVBoxLayout(dialog)
    layout.setContentsMargins(24, 24, 24, 24)
    layout.setSpacing(14)
    layout.addWidget(QLabel("Enter the 6-digit PIN:"))
    edit = QLineEdit(echoMode=QLineEdit.Password, maxLength=6)
    edit.setValidator(QRegularExpressionValidator(QRegularExpression(r"\d{0,6}"), edit))
    edit.setStyleSheet("lineedit-password-character: 42;")      # 42 = '*'
    layout.addWidget(edit)
    buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)
    ok = dialog.exec() == QDialog.Accepted
    pin = edit.text()
    dialog.deleteLater()
    if ok and pin != config.ADMIN_PIN:
        QMessageBox.warning(parent, "Admin", "Wrong PIN.")
    return ok and pin == config.ADMIN_PIN
