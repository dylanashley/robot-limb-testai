"""Drawn F710 gamepad with the button mapping (from teleop.BINDINGS) and live highlighting."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPalette, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from .gamepad import PadState
from .teleop import BINDINGS, CONTROL_NAMES

W, H = 1000.0, 470.0          # design coordinates; scaled to the widget
BODY = QColor("#3a3d42")
PART = QColor("#5b5f66")
LIT = QColor("#ff9800")
FACE = {"a": "#43a047", "b": "#e53935", "x": "#1e88e5", "y": "#fdd835"}

# control -> (anchor point on the pad, label side "L"/"R", label y)
LEFT_X, RIGHT_X = 20.0, 760.0
ANCHORS = {
    "lt": ((355, 52), "L", 40), "lb": ((355, 86), "L", 78),
    "ls": ((360, 200), "L", 150), "l3": ((360, 222), "L", 190),
    "up": ((430, 272), "L", 245), "down": ((430, 318), "L", 280), "left": ((407, 295), "L", 315),
    "right": ((453, 295), "L", 350),
    "back": ((455, 195), "L", 395), "mode": ((500, 245), "L", 430),
    "rt": ((645, 52), "R", 40), "rb": ((645, 86), "R", 78),
    "y": ((640, 168), "R", 130), "b": ((672, 200), "R", 165), "a": ((640, 232), "R", 200),
    "x": ((608, 200), "R", 235),
    "rs": ((570, 295), "R", 290), "r3": ((570, 317), "R", 325),
    "start": ((545, 195), "R", 395), "guide": ((500, 160), "R", 430),
}


class PadWidget(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.pad = PadState()
        self.armed = False
        self.connected = False
        self.setMinimumSize(420, 200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_state(self, pad: PadState, armed: bool, connected: bool) -> None:
        self.pad, self.armed, self.connected = pad, armed, connected
        self.update()

    def heightForWidth(self, w: int) -> int:
        return int(w * H / W)

    def hasHeightForWidth(self) -> bool:
        return True

    # ------------------------------------------------------------ drawing
    def _on(self, c: str) -> bool:
        p = self.pad
        if c in ("lt", "rt"):
            return getattr(p, c) > 0.1 or p.pressed(c)
        if c == "ls":
            return abs(p.lx) > 0.15 or abs(p.ly) > 0.15
        if c == "rs":
            return abs(p.rx) > 0.15 or abs(p.ry) > 0.15
        return p.pressed(c)

    def paintEvent(self, _e) -> None:
        qp = QPainter(self)
        qp.setRenderHint(QPainter.Antialiasing)
        s = min(self.width() / W, self.height() / H)
        qp.translate((self.width() - W * s) / 2, (self.height() - H * s) / 2)
        qp.scale(s, s)
        self._draw_pad(qp)
        self._draw_labels(qp)
        qp.end()

    def _draw_pad(self, qp: QPainter) -> None:
        # triggers and bumpers
        for c, rect in (("lt", (310, 30, 95, 34)), ("rt", (595, 30, 95, 34))):
            r = QRectF(*rect)
            qp.setPen(QPen(Qt.black, 1.5))
            qp.setBrush(PART)
            qp.drawRoundedRect(r, 8, 8)
            level = max(getattr(self.pad, c), 1.0 if self.pad.pressed(c) else 0.0)
            if level > 0.02:
                qp.setBrush(LIT)
                qp.drawRoundedRect(QRectF(r.x(), r.y(), r.width() * level, r.height()), 8, 8)
            self._text(qp, r, c.upper(), Qt.white)
        for c, rect in (("lb", (305, 72, 105, 26)), ("rb", (590, 72, 105, 26))):
            r = QRectF(*rect)
            qp.setPen(QPen(Qt.black, 1.5))
            qp.setBrush(LIT if self._on(c) else PART)
            qp.drawRoundedRect(r, 10, 10)
            self._text(qp, r, c.upper(), Qt.white)
        # body
        body = QPainterPath()
        body.moveTo(330, 110)
        body.cubicTo(400, 95, 600, 95, 670, 110)
        body.cubicTo(740, 125, 775, 300, 745, 375)
        body.cubicTo(720, 430, 650, 420, 620, 365)
        body.cubicTo(600, 335, 400, 335, 380, 365)
        body.cubicTo(350, 420, 280, 430, 255, 375)
        body.cubicTo(225, 300, 260, 125, 330, 110)
        qp.setPen(QPen(Qt.black, 2))
        qp.setBrush(BODY)
        qp.drawPath(body)
        # sticks
        for c, (cx, cy), (vx, vy) in (("ls", (360, 200), (self.pad.lx, self.pad.ly)),
                                       ("rs", (570, 295), (self.pad.rx, self.pad.ry))):
            click = "l3" if c == "ls" else "r3"
            qp.setBrush(PART)
            qp.setPen(QPen(LIT if self._on(c) else Qt.black, 3 if self._on(c) else 1.5))
            qp.drawEllipse(QPointF(cx, cy), 36, 36)
            qp.setBrush(LIT if self.pad.pressed(click) else QColor("#2b2d31"))
            qp.setPen(QPen(Qt.black, 1))
            qp.drawEllipse(QPointF(cx + 22 * vx, cy - 22 * vy), 15, 15)
        # D-pad
        cx, cy = 430, 295
        for c, (dx, dy) in (("up", (0, -1)), ("down", (0, 1)), ("left", (-1, 0)), ("right", (1, 0))):
            r = QRectF(cx + dx * 22 - 11, cy + dy * 22 - 11, 22, 22)
            qp.setBrush(LIT if self._on(c) else PART)
            qp.setPen(QPen(Qt.black, 1))
            qp.drawRect(r)
        qp.setBrush(PART)
        qp.drawRect(QRectF(cx - 11, cy - 11, 22, 22))
        # face buttons
        for c, (bx, by) in (("y", (640, 168)), ("b", (672, 200)), ("a", (640, 232)), ("x", (608, 200))):
            qp.setBrush(LIT if self._on(c) else QColor(FACE[c]))
            qp.setPen(QPen(Qt.white if self._on(c) else Qt.black, 3 if self._on(c) else 1))
            qp.drawEllipse(QPointF(bx, by), 15, 15)
            self._text(qp, QRectF(bx - 15, by - 15, 30, 30), c.upper(), Qt.black)
        # small buttons
        for c, (bx, by) in (("back", (455, 195)), ("start", (545, 195))):
            qp.setBrush(LIT if self._on(c) else PART)
            qp.setPen(QPen(Qt.black, 1))
            qp.drawRoundedRect(QRectF(bx - 16, by - 8, 32, 16), 7, 7)
        qp.setBrush(LIT if self._on("guide") else QColor("#1a1a1a"))
        qp.drawEllipse(QPointF(500, 160), 16, 16)
        qp.setBrush(PART)
        qp.drawEllipse(QPointF(500, 245), 9, 9)
        # armed lamp (the app's indicator; the real Mode LED cannot be seen by the PC)
        lamp = QColor("#43a047") if self.armed else (QColor("#9e9e9e") if self.connected else QColor("#e53935"))
        qp.setBrush(lamp)
        qp.drawEllipse(QPointF(500, 290), 12, 12)
        state = "ARMED" if self.armed else ("disarmed" if self.connected else "not connected")
        self._text(qp, QRectF(440, 304, 120, 20), state, Qt.white, bold=True)

    def _draw_labels(self, qp: QPainter) -> None:
        f = QFont()
        f.setPixelSize(15)
        # gray labels that stay readable on dark and light themes; used controls stand out more
        dark = self.palette().color(QPalette.Window).lightness() < 128
        used_col = QColor("#c4c4c4" if dark else "#4a4a4a")
        unused_col = QColor("#6e6e6e" if dark else "#a8a8a8")
        for c, ((ax, ay), side, ly) in ANCHORS.items():
            action, text, _ = BINDINGS.get(c, ("", "", ""))
            name = CONTROL_NAMES.get(c, c)
            used = bool(action) or c == "mode"
            color = LIT if self._on(c) else (used_col if used else unused_col)
            x = LEFT_X if side == "L" else RIGHT_X
            r = QRectF(x, ly - 17, 220, 34)
            end = QPointF(x + 222 if side == "L" else x - 2, ly)
            qp.setPen(QPen(QColor("#9e9e9e"), 1))
            qp.drawLine(end, QPointF(ax, ay))
            qp.setPen(color)
            f.setBold(self._on(c))
            qp.setFont(f)
            align = (Qt.AlignRight if side == "L" else Qt.AlignLeft) | Qt.AlignVCenter | Qt.TextWordWrap
            qp.drawText(r, align, f"{name}: {text}")

    @staticmethod
    def _text(qp: QPainter, r: QRectF, text: str, color, bold: bool = False) -> None:
        f = QFont()
        f.setPixelSize(13)
        f.setBold(True)
        qp.setFont(f)
        qp.setPen(color)
        qp.drawText(r, Qt.AlignCenter, text)
