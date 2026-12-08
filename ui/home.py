from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

import config
from ui import styles
from ui.styles import logo_pixmap
from ui.widgets import ActionCard


class HomeScreen(QWidget):
    add_clicked = Signal()
    identify_clicked = Signal()
    manage_clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("page")
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        header = QWidget(objectName="header")
        header.setFixedHeight(112)
        hrow = QHBoxLayout(header)
        hrow.setContentsMargins(48, 0, 48, 0)
        logo = QLabel()
        logo.setPixmap(logo_pixmap(76))
        titles = QVBoxLayout()
        titles.setSpacing(0)
        titles.addStretch()
        title = QLabel(config.APP_NAME)
        title.setStyleSheet("font-size: 26px; font-weight: 800; letter-spacing: 1px;")
        subtitle = QLabel("Universidad de Dagupan  \u2022  Facial Recognition System")
        subtitle.setStyleSheet("font-size: 13px; color: #C9D6FF;")
        titles.addWidget(title)
        titles.addWidget(subtitle)
        titles.addStretch()
        hrow.addWidget(logo)
        hrow.addSpacing(16)
        hrow.addLayout(titles)
        hrow.addStretch()
        root.addWidget(header)

        heading = QLabel("What would you like to do?")
        heading.setStyleSheet("font-size: 22px; font-weight: 700;")
        body = QHBoxLayout()
        body.setSpacing(24)
        self.add_card = ActionCard("add_face", "ADD NEW FACE", "Register a student from three angles.")
        self.identify_card = ActionCard("identify", "IDENTIFY FACE", "Identify a registered student by face.")
        self.manage_card = ActionCard("manage", "MANAGE STUDENTS", "Search, edit or transfer student records.")
        for card in (self.add_card, self.identify_card, self.manage_card):
            body.addWidget(card)
        middle = QVBoxLayout()
        middle.setContentsMargins(48, 0, 48, 0)
        middle.setSpacing(20)
        middle.addStretch()
        middle.addWidget(heading)
        middle.addLayout(body)
        middle.addStretch()
        root.addLayout(middle, 1)

        self.status = QLabel(alignment=Qt.AlignCenter)
        self.status.setObjectName("muted")
        self.status.setContentsMargins(20, 0, 20, 22)
        self.status.setWordWrap(True)
        root.addWidget(self.status)

        self.add_card.clicked.connect(self.add_clicked)
        self.identify_card.clicked.connect(self.identify_clicked)
        self.manage_card.clicked.connect(self.manage_clicked)
        self.set_loading()

    def set_loading(self):
        for c in (self.add_card, self.identify_card):      # need the model; Manage does not
            c.setEnabled(False)
        self.status.setStyleSheet(f"color: {styles.TEXT_MUTED};")
        self.status.setText("Loading the facial recognition model...")

    def set_ready(self):
        for c in (self.add_card, self.identify_card):
            c.setEnabled(True)
        self.status.setStyleSheet(f"color: {styles.TEXT_MUTED};")
        self.status.setText("All data stays on this computer.")

    def set_error(self, text: str):
        self.status.setStyleSheet(f"color: {styles.RED}; font-weight: 600;")
        self.status.setText(text)
