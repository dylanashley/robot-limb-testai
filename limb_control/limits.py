"""Software position limits for the v4 limb (pure functions, no I/O).

Coordinates, per guide g, in encoder units, positive toward the tip:
    B_g  bottom motor position, 0 with the bottom segment at the very bottom (>= 0)
    T_g  top motor position,    0 with the top segment at the very top      (<= 0)
    C_g  gap constant measured once with the segments touching (C_g = B_g - T_g then)
    gap_g = C_g - B_g + T_g     free space between the segments on guide g

Section lengths per guide (encoder units along the guide):
    s1 = B_g + L_bot (base -> bottom), s2 = gap_g (bottom -> top), s3 = -T_g + L_top (top -> tip)
L_bot / L_top: guide still left in the end sections with the segment on its stop (geometry.bottom_stop_mm,
top_stop_mm). They only matter for the bend limit and the shape; the end-stop limits use B and T.

Every limit is a linear constraint  sum(coeff[label] * pos[label]) <= bound.
A motor may always move in the direction that does not increase a constraint,
so it can back away from any limit it is at.

Bend limit (a minimum bend radius R): for each section k and opposite guide pair (a, b),
    |s_a - s_b| <= kappa * (s_a + s_b) / 2 + slack,     kappa = guide spacing / R
i.e. (1 - kappa/2) s_a - (1 + kappa/2) s_b <= slack and the same with a, b swapped. The section
lengths are affine in the positions, so these are linear too. The bend angle of a section is
(s_a - s_b) * mm_per_unit / spacing (rad), its radius mean length / angle. With bend_stop off the
bend constraints are not enforced: bend_info() reports how far each section is, for a warning.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

from .config import GUIDE_PAIRS, GUIDES, motor_label

logger = logging.getLogger("limb_control.limits")

SECTIONS = (("s1", "base-bottom"), ("s2", "bottom-top"), ("s3", "top-tip"))


@dataclass(frozen=True)
class LimitParams:
    margin: float = 1.0
    slowdown_zone: float = 5.0
    min_speed_fraction: float = 0.15
    bend_radius_mm: float = 150.0
    bend_slack: float = 1.0
    bend_stop: bool = True
    guide_spacing_mm: float = 60.0
    mm_per_unit: float = 1.0
    bottom_stop: float = 0.0   # guide in the base-bottom section with the bottom segment on its stop (units)
    top_stop: float = 0.0      # guide in the top-tip section with the top segment on its stop (units)

    @property
    def kappa(self) -> float:
        """Allowed length difference per unit of mean section length (< 2, else the rule is void)."""
        return min(1.9, self.guide_spacing_mm / max(1e-6, self.bend_radius_mm))

    @classmethod
    def from_settings(cls, settings: dict) -> "LimitParams":
        lim = settings["limits"]
        geo = settings.get("geometry") or {}
        if "bend_limit" in lim or "bend_enabled" in lim:
            logger.info("limb.yml: bend_limit / bend_enabled are no longer used (see bend_radius_mm, bend_stop)")
        return cls(
            margin=float(lim["margin"]),
            slowdown_zone=float(lim["slowdown_zone"]),
            min_speed_fraction=float(lim["min_speed_fraction"]),
            bend_radius_mm=float(lim.get("bend_radius_mm", 150.0)),
            bend_slack=float(lim.get("bend_slack", 1.0)),
            bend_stop=bool(lim.get("bend_stop", False)),
            guide_spacing_mm=float(geo.get("guide_spacing_mm", 60.0)),
            mm_per_unit=float(geo.get("mm_per_unit", 1.0)),
            bottom_stop=float(geo.get("bottom_stop_mm", 0.0)) / float(geo.get("mm_per_unit", 1.0) or 1.0),
            top_stop=float(geo.get("top_stop_mm", 0.0)) / float(geo.get("mm_per_unit", 1.0) or 1.0),
        )


@dataclass(frozen=True)
class Constraint:
    name: str
    coeffs: dict[str, float]
    bound: float

    def value(self, pos: dict[str, float]) -> float:
        return sum(c * pos[label] for label, c in self.coeffs.items())

    def slack(self, pos: dict[str, float]) -> float:
        """Distance to the bound (negative = violated)."""
        return self.bound - self.value(pos)


def _b(g: str) -> str:
    return motor_label("bottom", g)


def _t(g: str) -> str:
    return motor_label("top", g)


def build_constraints(
    pos: dict[str, float | None],
    gap: dict[str, float],
    params: LimitParams,
    bend: bool | None = None,
) -> list[Constraint]:
    """Active constraints given which motors are based (pos not None) and which
    gap constants are known. Unknown quantities simply have no constraint.
    `bend`: include the bend constraints (default: params.bend_stop)."""
    m = params.margin
    known = {k for k, v in pos.items() if v is not None}
    out: list[Constraint] = []

    for g in GUIDES:
        b, t = _b(g), _t(g)
        if b in known:  # bottom lower limit: B >= m
            out.append(Constraint(f"{b} at base", {b: -1.0}, -m))
        if t in known:  # top upper limit: T <= -m
            out.append(Constraint(f"{t} at tip", {t: 1.0}, -m))
        if b in known and t in known and g in gap:  # coupled: B - T <= C - m
            out.append(Constraint(f"segments touching on {g}", {b: 1.0, t: -1.0}, gap[g] - m))

    if params.bend_stop if bend is None else bend:
        out.extend(bend_constraints(pos, gap, params))
    return out


def _section(sec: str, g: str, known: set, gap: dict, params: LimitParams) -> tuple[dict[str, float], float] | None:
    """Section length on guide g as (coeffs, const): s1 = B + L_bot, s2 = C - B + T, s3 = -T + L_top.
    None if unknown."""
    b, t = _b(g), _t(g)
    if sec == "s1":
        return ({b: 1.0}, params.bottom_stop) if b in known else None
    if sec == "s3":
        return ({t: -1.0}, params.top_stop) if t in known else None
    if b in known and t in known and g in gap:
        return {b: -1.0, t: 1.0}, float(gap[g])
    return None


def bend_constraints(pos: dict[str, float | None], gap: dict[str, float], params: LimitParams) -> list[Constraint]:
    known = {k for k, v in pos.items() if v is not None}
    k = params.kappa
    out = []
    for sec, sec_name in SECTIONS:
        for ga, gb in GUIDE_PAIRS:
            ea, eb = _section(sec, ga, known, gap, params), _section(sec, gb, known, gap, params)
            if ea is None or eb is None:
                continue
            for (ca, ka), (cb, kb) in ((ea, eb), (eb, ea)):
                # (1 - k/2) s_a - (1 + k/2) s_b <= slack
                fa, fb = 1.0 - k / 2.0, 1.0 + k / 2.0
                coeffs: dict[str, float] = {}
                for label, c in ca.items():
                    coeffs[label] = coeffs.get(label, 0.0) + fa * c
                for label, c in cb.items():
                    coeffs[label] = coeffs.get(label, 0.0) - fb * c
                bound = params.bend_slack - fa * ka + fb * kb
                out.append(Constraint(f"bend {sec_name} {ga}/{gb}", coeffs, bound))
    return out


@dataclass(frozen=True)
class BendInfo:
    section: str        # "base-bottom", "bottom-top", "top-tip"
    pair: str           # "up/down", "left/right"
    diff: float         # s_a - s_b (encoder units); > 0: guide a longer, bends toward b
    mean: float         # mean section length (encoder units)
    allowed: float      # largest allowed |diff| at this length
    angle_deg: float    # signed like diff
    radius_mm: float    # math.inf when straight
    use: float          # |diff| / allowed (1.0 = at the limit)
    toward: str         # guide the section bends toward ("" when straight)

    @property
    def name(self) -> str:
        return f"{self.section} {self.pair}"


def bend_info(guides: dict, params: LimitParams) -> list[BendInfo]:
    """Bend of every section and guide pair whose lengths are known, from guide_table() output."""
    out = []
    k = params.kappa
    for sec, sec_name in SECTIONS:
        for ga, gb in GUIDE_PAIRS:
            sa, sb = (guides.get(ga) or {}).get(sec), (guides.get(gb) or {}).get(sec)
            if sa is None or sb is None:
                continue
            diff = sa - sb
            mean = (sa + sb) / 2.0
            allowed = k * max(0.0, mean) + params.bend_slack
            theta = diff * params.mm_per_unit / params.guide_spacing_mm
            radius = math.inf if abs(theta) < 1e-9 else max(0.0, mean) * params.mm_per_unit / abs(theta)
            out.append(BendInfo(sec_name, f"{ga}/{gb}", diff, mean, allowed, math.degrees(theta), radius,
                                abs(diff) / allowed if allowed > 0 else math.inf,
                                gb if diff > 1e-9 else (ga if diff < -1e-9 else "")))
    return out


def headroom(label: str, direction: float, pos: dict, constraints: list[Constraint]) -> tuple[float | None, str | None]:
    """How far `label` can move in `direction` (sign) before hitting a limit,
    with the name of that limit. None when nothing limits that direction."""
    if direction == 0:
        return None, None
    best: float | None = None
    best_name: str | None = None
    for c in constraints:
        a = c.coeffs.get(label, 0.0)
        if a * direction <= 0:
            continue  # this move does not push toward the bound
        room = c.slack(pos) / abs(a)
        if best is None or room < best:
            best, best_name = room, c.name
    return best, best_name


def speed_factor(room: float | None, params: LimitParams) -> float:
    """Fraction of the commanded speed allowed with `room` left before a limit."""
    if room is None:
        return 1.0
    if room <= 0:
        return 0.0
    if room >= params.slowdown_zone or params.slowdown_zone <= 0:
        return 1.0
    return max(params.min_speed_fraction, room / params.slowdown_zone)


def limit_speeds(
    wanted: dict[str, float],
    pos: dict[str, float | None],
    gap: dict[str, float],
    params: LimitParams,
    coordinated: bool = True,
) -> tuple[dict[str, float], dict[str, str]]:
    """Applies the limits to the wanted speeds.

    Returns (allowed speeds, reason per motor that was slowed or stopped).
    With `coordinated`, all moving motors share the smallest speed factor so a
    multi-motor move keeps its shape instead of bending as one motor slows.
    Motors stopped completely (factor 0) do not drag the others to 0 unless
    coordinated scaling applies to them too.
    """
    constraints = build_constraints(pos, gap, params)
    known_pos = {k: v for k, v in pos.items() if v is not None}
    factors: dict[str, float] = {}
    reasons: dict[str, str] = {}
    for label, speed in wanted.items():
        if speed == 0 or pos.get(label) is None:
            # unbased motors are not position-limited (constraints never reference them)
            factors[label] = 1.0
            continue
        room, name = headroom(label, 1.0 if speed > 0 else -1.0, known_pos, constraints)
        f = speed_factor(room, params)
        factors[label] = f
        if f < 1.0 and name:
            reasons[label] = ("blocked: " if f == 0 else "slowing: ") + name

    allowed = {}
    moving = [k for k, v in wanted.items() if v != 0]
    if coordinated and len(moving) > 1:
        common = min(factors[k] for k in moving)
        for k, v in wanted.items():
            allowed[k] = v * common
            if v != 0 and common < 1.0 and k not in reasons:
                reasons[k] = "slowed with group"
    else:
        for k, v in wanted.items():
            allowed[k] = v * factors[k]
    return allowed, reasons


def guide_table(pos: dict[str, float | None], gap: dict[str, float],
                params: LimitParams | None = None) -> dict[str, dict[str, float | None]]:
    """Per-guide B, T, C, gap and section lengths (None = unknown). With `params`, the end sections
    include the guide left at the stops (bottom_stop / top_stop)."""
    l_bot = params.bottom_stop if params else 0.0
    l_top = params.top_stop if params else 0.0
    out = {}
    for g in GUIDES:
        b, t, c = pos.get(_b(g)), pos.get(_t(g)), gap.get(g)
        g_free = c - b + t if None not in (b, t, c) else None
        out[g] = {
            "B": b,
            "T": t,
            "C": c,
            "gap": g_free,
            "s1": b + l_bot if b is not None else None,
            "s2": g_free,
            "s3": -t + l_top if t is not None else None,
        }
    return out
