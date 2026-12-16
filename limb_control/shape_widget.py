"""Drawn limb shape: two side views (up/down and left/right plane) with bends coloured by the bend limit."""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPainterPath, QPalette, QPen, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QWidget

from .config import GUIDE_PAIRS, GUIDES
from .shape import Geometry, LimbShape, limb_shape

OK_COL = QColor("#43a047")
MID_COL = QColor("#fb8c00")
BAD_COL = QColor("#e53935")
PLATE_COL = QColor("#5b5f66")
SEG_COL = {"bottom": QColor("#1e88e5"), "top": QColor("#8e24aa")}


def use_color(use: float | None) -> QColor:
    if use is None:
        return QColor("#9e9e9e")
    if use < 0.5:
        return OK_COL
    if use < 0.9:
        return MID_COL
    return BAD_COL


def _straight_guides(geom: Geometry, gap: dict) -> dict:
    """A straight, evenly spread limb: used to keep the drawing scale steady."""
    c = max(gap.values()) if gap else 110.0
    return {g: {"s1": c / 3, "s2": c / 3, "s3": c / 3, "B": c / 3, "T": -c / 3} for g in GUIDES}


class LimbView(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.geom = Geometry()
        self.shape: LimbShape | None = None
        self.target: LimbShape | None = None
        self.use: dict[tuple[str, str], float] = {}     # (section, pair) -> fraction of the bend limit
        self.bend_stop = False
        self._scale_ref = limb_shape(_straight_guides(self.geom, {}), self.geom)
        self.setMinimumSize(360, 300)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_data(self, guides: dict, bend: list, geom: Geometry, gap: dict,
                 target_guides: dict | None = None, bend_stop: bool = False) -> None:
        self.geom = geom
        self.shape = limb_shape(guides, geom)
        self.target = limb_shape(target_guides, geom) if target_guides else None
        self.use = {(b.section, b.pair): b.use for b in bend}
        self.bend_stop = bend_stop
        self._scale_ref = limb_shape(_straight_guides(geom, gap), geom)
        self.update()

    # ------------------------------------------------------------ drawing
    def paintEvent(self, _e) -> None:
        qp = QPainter(self)
        qp.setRenderHint(QPainter.Antialiasing)
        dark = self.palette().color(QPalette.Window).lightness() < 128
        self._fg = QColor("#d0d0d0" if dark else "#303030")
        self._dim = QColor("#808080")
        w = self.width() / 2.0
        for i, (ga, gb) in enumerate(GUIDE_PAIRS):
            self._draw_plane(qp, QRectF(i * w + 4, 4, w - 8, self.height() - 8), f"{ga}/{gb}", ga, gb)
        qp.end()

    def _bounds(self) -> tuple[float, float, float, float]:
        """Same scale for both planes, so their bends can be compared."""
        pts = []
        for sh in (self._scale_ref, self.shape, self.target):
            if sh is None:
                continue
            for pl in sh.planes.values():
                for p in pl.pieces:
                    pts += p.center + p.guide_a + p.guide_b + p.outline
        xs = [p[0] for p in pts] or [0.0]
        ys = [p[1] for p in pts] or [0.0]
        return min(xs), max(xs), min(ys), max(ys)

    def _draw_plane(self, qp: QPainter, box: QRectF, plane: str, ga: str, gb: str) -> None:
        f = QFont()
        f.setPixelSize(13)
        f.setBold(True)
        qp.setFont(f)
        qp.setPen(self._fg)
        title = QRectF(box.x(), box.y(), box.width(), 18)
        qp.drawText(title, Qt.AlignCenter, f"{ga} ↔ {gb} plane")
        f.setBold(False)
        f.setPixelSize(12)
        qp.setFont(f)
        qp.setPen(self._dim)
        qp.drawText(title.translated(0, 18), Qt.AlignLeft | Qt.AlignVCenter, f"◀ {ga}")
        qp.drawText(title.translated(0, 18), Qt.AlignRight | Qt.AlignVCenter, f"{gb} ▶")

        area = QRectF(box.x() + 6, box.y() + 62, box.width() - 12, box.height() - 68)  # room for the tip label
        x0, x1, y0, y1 = self._bounds()
        # keep the limb centred: symmetric sideways range
        half = max(abs(x0), abs(x1)) + 10
        y0, y1 = y0 - 8, y1 + 8
        s = min(area.width() / (2 * half), area.height() / (y1 - y0))
        cx = area.center().x()
        base_y = area.bottom() - (area.height() - (y1 - y0) * s) / 2

        def P(p) -> QPointF:   # world (x, y up) -> widget
            return QPointF(cx + p[0] * s, base_y - (p[1] - y0) * s)

        if self.target is not None:
            self._draw_shape(qp, self.target.planes[plane], P, s, box, ghost=True)
        if self.shape is not None:
            self._draw_shape(qp, self.shape.planes[plane], P, s, box, ghost=False)
            if not self.shape.complete:
                qp.setPen(BAD_COL)
                qp.drawText(QRectF(area.x(), area.y(), area.width(), 20), Qt.AlignCenter, self.shape.reason)

    def _draw_shape(self, qp: QPainter, plane, P, s: float, box: QRectF, ghost: bool) -> None:
        f = QFont()
        f.setPixelSize(12)
        qp.setFont(f)
        for piece in plane.pieces:
            if piece.kind == "section":
                use = self.use.get((piece.name, plane.name))
                col = QColor(self._dim) if ghost else use_color(use)
                for line, width in ((piece.guide_a, 3), (piece.guide_b, 3), (piece.center, 1)):
                    path = QPainterPath(P(line[0]))
                    for p in line[1:]:
                        path.lineTo(P(p))
                    pen = QPen(col, width if not ghost else 1.5, Qt.DashLine if (ghost or width == 1) else Qt.SolidLine)
                    qp.setPen(pen)
                    qp.setBrush(Qt.NoBrush)
                    qp.drawPath(path)
                if not ghost and piece.length_mm > 0 and abs(piece.angle_deg) >= 0.05:
                    mid = piece.center[len(piece.center) // 2]
                    txt = f"{piece.angle_deg:+.1f}°"
                    if use is not None:
                        txt += f" {use * 100:.0f}%"
                    qp.setPen(col)
                    pt = P(mid)
                    tw = QFontMetrics(f).horizontalAdvance(txt) + 4
                    x = pt.x() + self._label_dx(s)          # right of the guides...
                    if x + tw > box.right():
                        x = pt.x() - self._label_dx(s) - tw  # ...or left of them when there is no room
                    qp.drawText(QRectF(max(box.left(), x), pt.y() - 9, tw, 18), Qt.AlignLeft | Qt.AlignVCenter, txt)
            else:
                poly = QPolygonF([P(p) for p in piece.outline])
                if ghost:
                    qp.setPen(QPen(self._dim, 1.2, Qt.DashLine))
                    qp.setBrush(Qt.NoBrush)
                else:
                    fill = QColor(SEG_COL.get(piece.name, PLATE_COL))
                    fill.setAlpha(200)
                    qp.setPen(QPen(Qt.black, 1))
                    qp.setBrush(fill)
                qp.drawPolygon(poly)
                if not ghost and piece.kind == "segment":
                    c = piece.center
                    mid = ((c[0][0] + c[1][0]) / 2, (c[0][1] + c[1][1]) / 2)
                    pos = self.shape.segment_pos.get(piece.name) if self.shape else None
                    txt = piece.name + (f" {pos:+.1f}" if pos is not None else "")
                    if abs(piece.heading_deg) >= 0.05:
                        txt += f"\ntilt {piece.heading_deg:+.1f}°"
                    qp.setPen(Qt.white)
                    pt = P(mid)
                    qp.drawText(QRectF(pt.x() - 60, pt.y() - 18, 120, 36), Qt.AlignCenter, txt)
        if not ghost and plane.tip is not None:
            x, _y, head = plane.tip
            qp.setPen(self._fg)
            pt = P((plane.tip[0], plane.tip[1]))
            qp.drawText(QRectF(pt.x() - 80, pt.y() - 20, 160, 18), Qt.AlignCenter,
                        f"tip {x:+.0f} mm, {head:+.1f}°")

    def _label_dx(self, s: float) -> float:
        """Section labels start just right of the right guide."""
        return (self.geom.guide_spacing_mm / 2 + 6) * s
