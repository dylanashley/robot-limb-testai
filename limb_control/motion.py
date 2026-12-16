"""Position commands for the v4 limb (pure functions, no I/O).

Positions are the based motor positions used by limits.py (encoder units, + toward the tip):
B_g >= 0 for bottom motors, T_g <= 0 for top motors, C_g the gap constant per guide.

A position move drives every involved motor along the straight line from its start to its
target, all arriving together. The limits are linear inequalities, so the allowed positions form
a convex set: if the start and the target are both allowed, every point of that line is too.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import GUIDE_PAIRS, GUIDES, SEGMENTS, motor_label
from .limits import LimitParams, bend_info, build_constraints, guide_table

AXES = {"up/down": GUIDE_PAIRS[0], "left/right": GUIDE_PAIRS[1]}


@dataclass(frozen=True)
class MoveParams:
    tolerance: float = 0.05   # a motor this close to its target counts as there
    slow_zone: float = 0.5    # start slowing down this far (largest remaining distance) from the target
    min_frac: float = 0.2     # slowest overall speed inside slow_zone (fraction of the move speed)
    min_drive: float = 0.3    # smallest |drive| sent to a motor that still has to move (speed.min in limb.yml)
    stall_s: float = 2.0      # abort if the largest remaining distance does not shrink for this long

    @classmethod
    def from_settings(cls, settings: dict) -> "MoveParams":
        p = dict(settings.get("position") or {})
        p["min_drive"] = (settings.get("speed") or {}).get("min", cls.min_drive)
        return cls(**{k: float(v) for k, v in p.items() if k in cls.__dataclass_fields__})


def segments_of(segment: str) -> tuple[str, ...]:
    if segment == "both":
        return SEGMENTS
    if segment not in SEGMENTS:
        raise ValueError(f"unknown segment '{segment}'")
    return (segment,)


def _need(pos: dict, labels) -> None:
    missing = [m for m in labels if pos.get(m) is None]
    if missing:
        raise ValueError("no based position for " + ", ".join(missing))


def check_targets(
    targets: dict[str, float], pos: dict[str, float | None], gap: dict[str, float], params: LimitParams
) -> tuple[bool, list[str]]:
    """Checks the pose reached by moving `targets` (others stay where they are) against every limit.

    Like the live limits, a move may not go (further) past a limit, but it may start past one and
    move back toward the allowed side: right after basing, the segments sit at their stops, inside the
    margin. Returns (ok, descriptions of the limits the move would violate)."""
    now = dict(pos)
    full = dict(pos)
    full.update(targets)
    _need(full, list(targets))
    problems = []
    seen = set()
    for c in build_constraints(full, gap, params):
        s_target = c.slack(full)
        if s_target >= -1e-9 or c.name in seen:
            continue
        if all(now.get(k) is not None for k in c.coeffs) and s_target >= c.slack(now) - 1e-9:
            continue  # already past this limit and not getting worse
        seen.add(c.name)
        problems.append(f"{c.name} (over by {-s_target:.3f})")
    return not problems, problems


def bend_overruns(
    targets: dict[str, float], pos: dict[str, float | None], gap: dict[str, float], params: LimitParams
) -> list[str]:
    """Sections the pose reached by `targets` puts past the bend limit, and further than now:
    for the warning when the bend limit does not stop the motors."""
    full = dict(pos)
    full.update(targets)
    now = {b.name: b.use for b in bend_info(guide_table(pos, gap, params), params)}
    out = []
    for b in bend_info(guide_table(full, gap, params), params):
        if b.use > 1.0 and b.use > now.get(b.name, 0.0) + 1e-9:
            out.append(f"{b.name} {b.use * 100:.0f}% of the bend limit")
    return out


def straighten(pos: dict, segment: str) -> dict[str, float]:
    """Each segment's 4 motors to their mean position: no tilt, same place along the limb."""
    out = {}
    for seg in segments_of(segment):
        labels = [motor_label(seg, g) for g in GUIDES]
        _need(pos, labels)
        mean = sum(pos[m] for m in labels) / len(labels)
        out.update({m: mean for m in labels})
    return out


def spread_evenly(gap: dict[str, float]) -> dict[str, float]:
    """Both segments placed so the three sections of every guide are equal (s1 = s2 = s3 = C/3)."""
    missing = [g for g in GUIDES if g not in gap]
    if missing:
        raise ValueError("gap unknown for " + ", ".join(missing) + " (Mark touching first)")
    out = {}
    for g in GUIDES:
        out[motor_label("bottom", g)] = gap[g] / 3.0
        out[motor_label("top", g)] = -gap[g] / 3.0
    return out


def bend(pos: dict, segment: str, axis: str, amount: float) -> dict[str, float]:
    """Tilts the segment(s): the first guide of the axis pair +amount, the opposite one -amount.
    E.g. axis 'up/down', amount +0.2: up +0.2, down -0.2. The other pair stays, so the segment
    stays a rigid plane (up + down = left + right is kept)."""
    if axis not in AXES:
        raise ValueError(f"axis must be one of {list(AXES)}")
    ga, gb = AXES[axis]
    out = {}
    for seg in segments_of(segment):
        a, b = motor_label(seg, ga), motor_label(seg, gb)
        _need(pos, (a, b))
        out[a] = pos[a] + amount
        out[b] = pos[b] - amount
    return out


def slide(pos: dict, segment: str, amount: float) -> dict[str, float]:
    """Moves the segment(s) along the limb, keeping their shape (all 4 motors +amount)."""
    out = {}
    for seg in segments_of(segment):
        labels = [motor_label(seg, g) for g in GUIDES]
        _need(pos, labels)
        out.update({m: pos[m] + amount for m in labels})
    return out


def step(pos: dict, label: str, amount: float) -> dict[str, float]:
    _need(pos, (label,))
    return {label: pos[label] + amount}


def move_speeds(remaining: dict[str, float], vmax: float, p: MoveParams) -> dict[str, float]:
    """Drive values for a coordinated move. `remaining` = target - position per motor.

    Every motor gets a speed proportional to its remaining distance, so all arrive together and the
    pose follows the straight line. Near the end the whole move slows down (slow_zone), and no motor
    that still has to move gets less than min_drive (else it would not move at all)."""
    active = {m: r for m, r in remaining.items() if abs(r) > p.tolerance}
    out = {m: 0.0 for m in remaining}
    if not active or vmax <= 0:
        return out
    rmax = max(abs(r) for r in active.values())
    scale = 1.0 if p.slow_zone <= 0 else min(1.0, max(p.min_frac, rmax / p.slow_zone))
    for m, r in active.items():
        v = vmax * scale * r / rmax
        if abs(v) < p.min_drive:
            v = p.min_drive if r > 0 else -p.min_drive
        out[m] = max(-1.0, min(1.0, v))
    return out
