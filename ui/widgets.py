import re

from PySide6.QtCore import QPointF, QRectF, QRegularExpression, Qt
from PySide6.QtGui import (QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPixmap, QPolygonF,
                           QRegularExpressionValidator)
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QLineEdit, QPushButton, QVBoxLayout, QWidget)

import config
from ui import styles
from ui.styles import icon_pixmap
from validation import SCHOOL_ID_EXAMPLE, format_school_id

LEVEL_COLOR = {"scan": styles.WHITE, "info": styles.WHITE, "ok": "#4CD08A", "warn": "#FFC53D"}


class NameEdit(QLineEdit):
    """Letters (any language) and spaces only: other keys are simply not accepted."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMaxLength(100)
        self.setPlaceholderText("Letters only, e.g. Juan Dela Cruz")
        self.setValidator(QRegularExpressionValidator(QRegularExpression(r"[\p{L} ]*"), self))


class SchoolIdEdit(QLineEdit):
    """Numbers only, formatted as you type: 25-0448-810 (the dashes appear by themselves)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMaxLength(len(SCHOOL_ID_EXAMPLE))
        self.setPlaceholderText(f"Numbers only, e.g. {SCHOOL_ID_EXAMPLE}")
        self.setInputMethodHints(Qt.ImhDigitsOnly)
        self._last = ""
        self.textEdited.connect(self._reformat)

    def setText(self, text):
        super().setText(text)
        self._last = self.text()

    def set_school_id(self, raw: str):
        """Show a stored ID in the standard format (an ID with other characters is shown as it is)."""
        self.setText(format_school_id(raw) if re.fullmatch(r"[0-9-]*", raw) else raw)

    def keyPressEvent(self, event):
        # Backspace right after an automatic dash removes the dash AND the digit before it.
        if (event.key() == Qt.Key_Backspace and not self.hasSelectedText()
                and self.cursorPosition() == len(self.text()) and self.text().endswith("-")):
            self.setText(format_school_id(re.sub(r"\D", "", self.text())[:-1]))
            return
        super().keyPressEvent(event)

    def _reformat(self, text: str):
        digits = re.sub(r"\D", "", text)
        if digits == re.sub(r"\D", "", self._last):        # a letter, symbol or lone dash was typed
            out = self._last
            n = sum(c.isdigit() for c in text[:self.cursorPosition()])
        else:
            out = format_school_id(text)
            n = sum(c.isdigit() for c in text[:self.cursorPosition()])
        pos = len(out)
        if n < len(re.sub(r"\D", "", out)):                # editing in the middle: keep the cursor in place
            pos, seen = 0, 0
            for i, ch in enumerate(out):
                if ch.isdigit():
                    seen += 1
                    if seen == n:
                        pos = i + 1
                        break
        if out != text:
            super().setText(out)
        self._last = out
        self.setCursorPosition(pos)


class BackButton(QPushButton):
    def __init__(self, parent=None):
        super().__init__("  Back", parent)
        self.setObjectName("backButton")
        self.setCursor(Qt.PointingHandCursor)
        self.setIcon(icon_pixmap("back", 20))


class ActionCard(QPushButton):
    """Large clickable home-screen option."""

    def __init__(self, icon: str, title: str, description: str, parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumSize(250, 250)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 28, 28, 28)
        layout.setSpacing(12)
        pic = QLabel()
        pic.setPixmap(icon_pixmap(icon, 64))
        heading = QLabel(title)
        heading.setStyleSheet("font-size: 17px; font-weight: 700;")
        text = QLabel(description)
        text.setObjectName("muted")
        text.setWordWrap(True)
        text.setStyleSheet("font-size: 14px;")
        for w in (pic, heading, text):
            w.setAttribute(Qt.WA_TransparentForMouseEvents)
        layout.addWidget(pic)
        layout.addStretch()
        layout.addWidget(heading)
        layout.addWidget(text)


class CameraView(QWidget):
    """Live mirrored feed, the oval face guide and a scanning indicator.

    The frame is shown letterboxed (never cropped) so the guide, which is defined in frame
    coordinates, is exactly the area the recognition rules check. The preview wraps the camera's
    own numpy buffer: no copy is made per frame.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(480, 300)
        self._bgr = None
        self._image: QImage | None = None
        self._status, self._level, self._message, self._direction = "", "scan", "", None

    def set_frame(self, bgr):
        h, w = bgr.shape[:2]
        self._bgr = bgr                                    # keep the buffer alive for the QImage
        self._image = QImage(bgr.data, w, h, 3 * w, QImage.Format_BGR888)
        self.update()

    def set_status(self, text: str, level: str = "scan"):
        if (text, level) != (self._status, self._level):
            self._status, self._level = text, level
            self.update()

    def set_direction(self, direction):
        """'left' / 'right' (the student's own left/right) draws a turn-this-way arrow."""
        if direction != self._direction:
            self._direction = direction
            self.update()

    def set_message(self, text: str):
        """Full-view notice (e.g. camera unavailable); empty string clears it."""
        self._message = text
        self.update()

    def clear(self):
        self._bgr = self._image = None
        self._status, self._level, self._message, self._direction = "", "scan", "", None
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor("#0A0D4F"))
        iw, ih = (self._image.width(), self._image.height()) if self._image else (16, 9)
        scale = min(w / iw, h / ih)
        dw, dh = iw * scale, ih * scale
        dest = QRectF((w - dw) / 2, (h - dh) / 2, dw, dh)
        if self._image is not None:                        # mirrored, like a selfie preview
            p.save()
            p.translate(dest.right(), dest.top())
            p.scale(-1, 1)
            p.drawImage(QRectF(0, 0, dw, dh), self._image)
            p.restore()

        accent = QColor(LEVEL_COLOR.get(self._level, styles.WHITE))
        guide = QRectF(dest.center().x() - config.GUIDE_RX * ih * scale,
                       dest.center().y() - config.GUIDE_RY * ih * scale,
                       2 * config.GUIDE_RX * ih * scale, 2 * config.GUIDE_RY * ih * scale)
        mask, hole = QPainterPath(), QPainterPath()
        mask.addRect(dest)
        hole.addEllipse(guide)
        p.fillPath(mask.subtracted(hole), QColor(16, 20, 127, 120))
        p.setPen(QPen(accent, 3))
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(guide)

        if self._direction:                                # arrow beside the guide, on that side
            sign = -1 if self._direction == "left" else 1
            x, y, s = guide.center().x() + sign * (guide.width() / 2 + 46), guide.center().y(), 26
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#4CD08A"))
            for dx in (0, sign * 22):
                p.drawPolygon(QPolygonF([QPointF(x + dx + sign * s, y), QPointF(x + dx - sign * 6, y - s),
                                         QPointF(x + dx - sign * 6, y + s)]))

        if self._message:
            p.setPen(QColor(styles.WHITE))
            p.setFont(QFont(self.font().family(), 14))
            p.drawText(self.rect().adjusted(40, 0, -40, 0), Qt.AlignCenter | Qt.TextWordWrap, self._message)
        if self._status:
            p.setFont(QFont(self.font().family(), 11, QFont.Bold))
            tw = p.fontMetrics().horizontalAdvance(self._status)
            pill = QRectF(dest.center().x() - (tw + 56) / 2, dest.bottom() - 52, tw + 56, 34)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(10, 13, 79, 210))
            p.drawRect(pill)
            p.setBrush(accent)
            p.drawEllipse(QPointF(pill.left() + 20, pill.center().y()), 5, 5)
            p.setPen(QColor(styles.WHITE))
            p.drawText(pill.adjusted(34, 0, -10, 0), Qt.AlignVCenter | Qt.AlignLeft, self._status)


class ResultCard(QFrame):
    """Identification outcome: verified student, or UNKNOWN FACE with no personal data."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("panel")
        self.setFixedWidth(420)
        self.setStyleSheet(f"#panel {{ background: {styles.WHITE}; border: 1px solid {styles.BORDER}; "
                           f"border-top: 4px solid {styles.ROYAL}; border-radius: 0; }}")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 28, 28, 28)
        layout.setSpacing(8)
        layout.setAlignment(Qt.AlignHCenter)
        self.photo = QLabel(alignment=Qt.AlignCenter)
        self.photo.setFixedSize(190, 190)
        self.name = QLabel(alignment=Qt.AlignCenter)
        self.name.setWordWrap(True)
        self.caption = QLabel("SCHOOL ID", alignment=Qt.AlignCenter)
        self.caption.setObjectName("fieldLabel")
        self.school_id = QLabel(alignment=Qt.AlignCenter)
        self.school_id.setStyleSheet("font-size: 20px; font-weight: 600;")
        badge = QWidget()
        row = QHBoxLayout(badge)
        row.setContentsMargins(0, 8, 0, 0)
        row.setAlignment(Qt.AlignCenter)
        self.badge_icon, self.badge_text = QLabel(), QLabel()
        row.addWidget(self.badge_icon)
        row.addWidget(self.badge_text)
        for w in (self.photo, self.name, self.caption, self.school_id, badge):
            layout.addWidget(w, alignment=Qt.AlignHCenter)

    def _badge(self, icon: str, text: str, color: str):
        self.badge_icon.setPixmap(icon_pixmap(icon, 28))
        self.badge_text.setText(text)
        self.badge_text.setStyleSheet(f"font-size: 17px; font-weight: 800; color: {color};")

    def show_verified(self, full_name: str, school_id: str, photo_jpeg: bytes):
        pm = QPixmap()
        pm.loadFromData(photo_jpeg)
        self.photo.setPixmap(pm.scaled(190, 190, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self.name.setText(full_name)
        self.name.setStyleSheet("font-size: 24px; font-weight: 800;")
        self.school_id.setText(school_id)
        for w in (self.photo, self.caption, self.school_id):
            w.show()
        self._badge("check", "IDENTITY VERIFIED", styles.GREEN)

    def show_unknown(self):
        for w in (self.photo, self.caption, self.school_id):
            w.hide()
        self.name.setText("No reliable match found")
        self.name.setStyleSheet(f"font-size: 16px; color: {styles.TEXT_MUTED};")
        self._badge("unknown", "UNKNOWN FACE", styles.RED)
