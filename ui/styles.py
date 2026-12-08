from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

import config

NAVY, ROYAL, WHITE = "#10147F", "#2864E8", "#FFFFFF"
LIGHT_GRAY, LIGHT_BLUE = "#F7F8FC", "#EEF3FF"
BORDER, TEXT_MUTED = "#D9DFF2", "#5B6385"
GREEN, RED, AMBER = "#1E9E5A", "#D64545", "#F2A900"

# Every box, button, field and list is square (border-radius 0). Only the face guide is an oval.
QSS = f"""
* {{ font-family: "Inter", "Segoe UI", "Cantarell", "Noto Sans", Arial, sans-serif; color: {NAVY}; }}
QMainWindow, #page {{ background: {LIGHT_GRAY}; }}
#header {{ background: {NAVY}; }}
#header QLabel {{ color: {WHITE}; }}
#card {{ background: {WHITE}; border: 1px solid {BORDER}; border-radius: 0; text-align: left; }}
#card:hover {{ background: {LIGHT_BLUE}; border: 1px solid {ROYAL}; border-bottom: 3px solid {ROYAL}; }}
#card:disabled {{ background: {LIGHT_GRAY}; }}
#panel {{ background: {WHITE}; border: 1px solid {BORDER}; border-radius: 0; }}
#backButton {{ background: transparent; border: none; border-radius: 0; color: {NAVY}; font-size: 15px;
              font-weight: 600; padding: 8px 12px; }}
#backButton:hover {{ background: {LIGHT_BLUE}; }}
QLabel#muted {{ color: {TEXT_MUTED}; }}
QLabel#fieldLabel {{ font-size: 12px; font-weight: 700; color: {TEXT_MUTED}; }}
QLineEdit {{ background: {WHITE}; border: 1px solid {BORDER}; border-radius: 0; padding: 10px 12px; font-size: 15px;
            selection-background-color: {ROYAL}; selection-color: {WHITE}; }}
QLineEdit:focus {{ border: 1px solid {ROYAL}; border-bottom: 2px solid {ROYAL}; }}
QDialog, QMessageBox {{ background: {WHITE}; }}
QDialog QLabel {{ font-size: 14px; }}
QPushButton {{ background: {WHITE}; color: {NAVY}; border: 1px solid {BORDER}; border-radius: 0;
              min-height: 22px; min-width: 72px; padding: 8px 18px; font-size: 14px; font-weight: 600; }}
QPushButton:hover {{ background: {LIGHT_BLUE}; border-color: {ROYAL}; }}
QPushButton:focus {{ border-color: {ROYAL}; outline: 0; }}
QPushButton:disabled {{ background: {LIGHT_GRAY}; color: #9AA1BF; border-color: {BORDER}; }}
QPushButton#primary {{ background: {NAVY}; color: {WHITE}; border-color: {NAVY}; }}
QPushButton#primary:hover {{ background: {ROYAL}; border-color: {ROYAL}; }}
QPushButton#primary:disabled {{ background: {BORDER}; color: {WHITE}; border-color: {BORDER}; }}
QPushButton#danger {{ color: {RED}; border-color: {RED}; }}
QPushButton#danger:hover {{ background: {RED}; color: {WHITE}; }}
QPushButton#backButton {{ min-width: 0; padding: 8px 12px 8px 0; }}
QPushButton#card {{ min-height: 260px; max-height: 260px; padding: 0; text-align: left;
                   border-top: 3px solid {NAVY}; }}
QPushButton#card:hover {{ background: {WHITE}; border: 1px solid {ROYAL}; border-top: 3px solid {ROYAL}; }}
QPushButton#card:disabled {{ background: {LIGHT_GRAY}; border-top: 3px solid {BORDER}; }}
QCheckBox {{ spacing: 10px; font-size: 14px; font-weight: 600; }}
QCheckBox::indicator, QListWidget::indicator {{ width: 16px; height: 16px; border: 1px solid #AEB6D6;
                                              border-radius: 0; background: {WHITE}; }}
QCheckBox::indicator:checked, QListWidget::indicator:checked {{ background: {NAVY}; border-color: {NAVY};
    image: url("{(config.ASSETS_DIR / 'tick.svg').as_posix()}"); }}
QProgressBar {{ background: {LIGHT_BLUE}; border: none; border-radius: 0; height: 10px; }}
QProgressBar::chunk {{ background: {ROYAL}; border-radius: 0; }}
QListWidget {{ background: {WHITE}; border: 1px solid {BORDER}; border-radius: 0; padding: 0; outline: 0; font-size: 14px; }}
QListWidget::item {{ padding: 10px 12px; border: none; border-left: 3px solid transparent;
                    border-bottom: 1px solid {BORDER}; }}
QListWidget::item:hover {{ background: {LIGHT_GRAY}; }}
QListWidget::item:selected {{ background: {LIGHT_BLUE}; color: {NAVY}; border-left: 3px solid {ROYAL}; }}
QScrollBar:vertical {{ background: {LIGHT_GRAY}; width: 10px; margin: 0; }}
QScrollBar::handle:vertical {{ background: {BORDER}; min-height: 30px; border-radius: 0; }}
QScrollBar::handle:vertical:hover {{ background: {ROYAL}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
"""


def icon_pixmap(name: str, size: int) -> QPixmap:
    pm = QPixmap(size, size)
    pm.fill(Qt.transparent)
    painter = QPainter(pm)
    QSvgRenderer(str(config.ASSETS_DIR / f"{name}.svg")).render(painter)
    painter.end()
    return pm


def logo_pixmap(size: int) -> QPixmap:
    """The Universidad de Dagupan seal, smoothly scaled."""
    return QPixmap(str(config.ASSETS_DIR / "logo.png")).scaled(
        size, size, Qt.KeepAspectRatio, Qt.SmoothTransformation)


def app_icon() -> QIcon:
    return QIcon(str(config.ASSETS_DIR / "app_icon.png"))
