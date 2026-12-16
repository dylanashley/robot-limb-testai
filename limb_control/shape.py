"""Shape of the limb from the guide section lengths (pure functions, no I/O).

Each section (base-bottom, bottom-top, top-tip) is drawn as a constant-curvature arc; the plates and
the two moving segments are rigid pieces in between. The shape is computed separately in the two
planes of the opposite guide pairs (up/down and left/right), which is a good approximation for
moderate bends.

In a plane with guides (a, b): x is sideways, + toward guide b; y runs along the limb from the base
(y = 0 at the base plate's face). Guide a sits at x = -spacing/2, guide b at +spacing/2.
A section with guide lengths s_a, s_b (encoder units) has
    length  L = (s_a + s_b) / 2 * mm_per_unit
    angle   theta = (s_a - s_b) * mm_per_unit / spacing      (rad, + = turns toward b: b is shorter)

Lengths are guide material (encoder units x mm_per_unit). The guides compress, so the real plate
distances can be shorter: the drawing shows the bends and displacements, not exact distances.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .config import GUIDE_PAIRS, GUIDES
from .limits import SECTIONS

ARC_STEPS = 24


@dataclass(frozen=True)
class Geometry:
    guide_spacing_mm: float = 60.0
    segment_mm: float = 60.0
    plate_radius_mm: float = 43.0
    base_plate_mm: float = 25.0
    tip_plate_mm: float = 33.0
    mm_per_unit: float = 1.0

    @classmethod
    def from_settings(cls, settings: dict) -> "Geometry":
        g = settings.get("geometry") or {}
        return cls(**{k: float(v) for k, v in g.items() if k in cls.__dataclass_fields__})


Point = tuple[float, float]


@dataclass
class Piece:
    kind: str                       # "plate", "segment" (rigid) or "section" (arc)
    name: str                       # "base", "bottom", "top", "tip" or a section name
    center: list[Point]             # centre line
    guide_a: list[Point] = field(default_factory=list)   # sections: the two guides
    guide_b: list[Point] = field(default_factory=list)
    outline: list[Point] = field(default_factory=list)   # rigid pieces: 4 corners
    heading_deg: float = 0.0        # heading at the end of the piece (0 = straight up, + toward b)
    angle_deg: float = 0.0          # sections: bend angle
    length_mm: float = 0.0


@dataclass
class PlaneShape:
    pair: tuple[str, str]
    pieces: list[Piece]
    tip: tuple[float, float, float] | None = None   # x, y, heading_deg at the tip plate's outer face

    @property
    def name(self) -> str:
        return f"{self.pair[0]}/{self.pair[1]}"


@dataclass
class LimbShape:
    planes: dict[str, PlaneShape]
    complete: bool
    reason: str = ""                # why the shape stops early
    segment_pos: dict[str, float] = field(default_factory=dict)   # mean B (bottom) / mean T (top)
    sections: dict[str, dict] = field(default_factory=dict)       # name -> length_mm, angle_deg, radius_mm


def _tangent(phi: float) -> Point:
    return math.sin(phi), math.cos(phi)


def _normal(phi: float) -> Point:
    """Unit vector toward guide b (+x when straight)."""
    return math.cos(phi), -math.sin(phi)


class _Chain:
    def __init__(self, geom: Geometry) -> None:
        self.g = geom
        self.x, self.y, self.phi = 0.0, 0.0, 0.0
        self.pieces: list[Piece] = []

    def rigid(self, kind: str, name: str, length: float) -> None:
        r = self.g.plate_radius_mm
        tx, ty = _tangent(self.phi)
        nx, ny = _normal(self.phi)
        x0, y0 = self.x, self.y
        x1, y1 = x0 + length * tx, y0 + length * ty
        outline = [(x0 - r * nx, y0 - r * ny), (x0 + r * nx, y0 + r * ny),
                   (x1 + r * nx, y1 + r * ny), (x1 - r * nx, y1 - r * ny)]
        self.pieces.append(Piece(kind, name, [(x0, y0), (x1, y1)], outline=outline,
                                 heading_deg=math.degrees(self.phi), length_mm=length))
        self.x, self.y = x1, y1

    def arc(self, name: str, s_a: float, s_b: float) -> None:
        g = self.g
        u, d = g.mm_per_unit, g.guide_spacing_mm
        length = max(0.0, (s_a + s_b) / 2.0 * u)
        theta = (s_a - s_b) * u / d
        x0, y0, phi0 = self.x, self.y, self.phi
        center, ga, gb = [], [], []
        for i in range(ARC_STEPS + 1):
            t = i / ARC_STEPS
            if abs(theta) < 1e-9:
                tx, ty = _tangent(phi0)
                x, y = x0 + length * t * tx, y0 + length * t * ty
            else:
                rad = length / theta
                # integrate the heading phi0 -> phi0 + theta * t along the arc
                x = x0 + rad * (math.cos(phi0) - math.cos(phi0 + theta * t))
                y = y0 + rad * (math.sin(phi0 + theta * t) - math.sin(phi0))
            phi = phi0 + theta * t
            nx, ny = _normal(phi)
            center.append((x, y))
            ga.append((x - d / 2 * nx, y - d / 2 * ny))
            gb.append((x + d / 2 * nx, y + d / 2 * ny))
        self.x, self.y = center[-1]
        self.phi = phi0 + theta
        self.pieces.append(Piece("section", name, center, ga, gb, heading_deg=math.degrees(self.phi),
                                 angle_deg=math.degrees(theta), length_mm=length))


def _segment_positions(guides: dict) -> dict[str, float]:
    out = {}
    bs = [guides[g]["B"] for g in GUIDES if (guides.get(g) or {}).get("B") is not None]
    ts = [guides[g]["T"] for g in GUIDES if (guides.get(g) or {}).get("T") is not None]
    if len(bs) == len(GUIDES):
        out["bottom"] = sum(bs) / len(bs)
    if len(ts) == len(GUIDES):
        out["top"] = sum(ts) / len(ts)
    return out


def limb_shape(guides: dict, geom: Geometry) -> LimbShape:
    """Shape from guide_table() output (per guide: B, T, C, s1, s2, s3; None = unknown).
    Built from the base up to the first section whose length is unknown."""
    def known(sec: str) -> bool:
        return all((guides.get(g) or {}).get(sec) is not None for g in GUIDES)

    reason = ""
    if not known("s1"):
        reason = "bottom segment not based"
    elif not known("s2"):
        top_based = all((guides.get(g) or {}).get("T") is not None for g in GUIDES)
        reason = "top segment not based" if not top_based else "gap unknown (Mark touching)"
    planes = {}
    order = [("section", "s1"), ("segment", "bottom"), ("section", "s2"), ("segment", "top"), ("section", "s3")]
    for ga, gb in GUIDE_PAIRS:
        ch = _Chain(geom)
        ch.y = -geom.base_plate_mm
        ch.rigid("plate", "base", geom.base_plate_mm)
        done = True
        for kind, name in order:
            if kind == "section":
                if not known(name):
                    done = False
                    break
                ch.arc(dict(SECTIONS)[name], guides[ga][name], guides[gb][name])
            else:
                ch.rigid("segment", name, geom.segment_mm)
        tip = None
        if done:
            ch.rigid("plate", "tip", geom.tip_plate_mm)
            tip = (ch.x, ch.y, math.degrees(ch.phi))
        planes[f"{ga}/{gb}"] = PlaneShape((ga, gb), ch.pieces, tip)

    sections = {}
    for sec, sec_name in SECTIONS:
        if not known(sec):
            continue
        vals = [guides[g][sec] for g in GUIDES]
        length = max(0.0, sum(vals) / len(vals) * geom.mm_per_unit)
        angles = {}
        for ga, gb in GUIDE_PAIRS:
            angles[f"{ga}/{gb}"] = math.degrees((guides[ga][sec] - guides[gb][sec]) * geom.mm_per_unit
                                                / geom.guide_spacing_mm)
        total = math.radians(math.hypot(*angles.values()))
        sections[sec_name] = {"length_mm": length, "angle_deg": angles,
                              "radius_mm": math.inf if total < 1e-9 else length / total}
    return LimbShape(planes, complete=not reason, reason=reason,
                     segment_pos=_segment_positions(guides), sections=sections)
