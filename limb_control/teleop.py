"""Gamepad -> motor speeds and commands (pure logic, no I/O).

BINDINGS is the single definition of the mapping: Teleop reads it, and the GUI's Controller tab
builds its guide from it, so the guide always shows what the buttons really do.

Bend convention per segment, with stick x (+ = right) and y (+ = up) and slide s (+ = toward the tip):
    left = s + x, right = s - x, up = s - y, down = s + y
Stick left (x < 0): right motor +, left motor -: the right guide's section gets longer, so the
limb curves (and the tip shifts) toward the left. Stick up: down motor +, up motor -: toward "up".
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import GUIDES, motor_label
from .gamepad import PadState

# control -> (action id, short label for the drawn guide, full text for the table)
BINDINGS: dict[str, tuple[str, str, str]] = {
    "ls": ("bend bottom", "Bottom bend (A held: both)", "Bottom segment bend (with A held: both segments)"),
    "rs": ("bend top", "Top bend", "Top segment bend"),
    "lb": ("slide bottom tip", "Bottom slide → tip", "Bottom segment slide toward the tip"),
    "lt": ("slide bottom base", "Bottom slide → base", "Bottom segment slide toward the base"),
    "rb": ("slide top tip", "Top slide → tip", "Top segment slide toward the tip"),
    "rt": ("slide top base", "Top slide → base", "Top segment slide toward the base"),
    "a": ("both", "Hold: left stick bends both", "Hold: the left stick bends both segments the same way"),
    "b": ("estop", "STOP", "STOP (latched; works even when disarmed)"),
    "x": ("", "—", "(not used)"),
    "y": ("spread", "Hold 1 s: spread evenly", "Hold 1 s: spread evenly (both segments to the middle)"),
    "l3": ("straighten bottom", "Straighten bottom", "Click: straighten the bottom segment"),
    "r3": ("straighten top", "Straighten top", "Click: straighten the top segment"),
    "up": ("speed+", "Speed +10%", "Speed slider +10%"),
    "down": ("speed-", "Speed −10%", "Speed slider −10%"),
    "left": ("", "—", "(not used)"),
    "right": ("", "—", "(not used)"),
    "start": ("arm", "Arm / Resume", "Arm the controller (and Resume after a STOP)"),
    "back": ("disarm", "Disarm", "Disarm the controller"),
    "guide": ("", "—", "(not used)"),
    "mode": ("", "Keep the LED OFF", "Keep the LED off: it swaps the left stick and the D-pad"),
}
CONTROL_NAMES = {
    "ls": "Left stick", "rs": "Right stick", "lb": "LB", "lt": "LT", "rb": "RB", "rt": "RT",
    "a": "A", "b": "B", "x": "X", "y": "Y", "l3": "Left stick click", "r3": "Right stick click",
    "up": "D-pad up", "down": "D-pad down", "left": "D-pad left", "right": "D-pad right",
    "start": "Start", "back": "Back", "guide": "Logitech", "mode": "Mode",
}


def control_for(action: str) -> str:
    for c, (a, _, _) in BINDINGS.items():
        if a == action:
            return c
    raise KeyError(action)


def guide_rows() -> list[tuple[str, str]]:
    return [(CONTROL_NAMES[c], text) for c, (_, _, text) in BINDINGS.items()]


@dataclass
class TeleopParams:
    deadzone: float = 0.15
    hold_s: float = 1.0
    speed_step: int = 10
    invert: dict = field(default_factory=dict)   # left_x, left_y, right_x, right_y -> bool

    @classmethod
    def from_settings(cls, settings: dict) -> "TeleopParams":
        g = settings.get("gamepad") or {}
        return cls(deadzone=float(g.get("deadzone", 0.15)), hold_s=float(g.get("hold_s", 1.0)),
                   speed_step=int(g.get("speed_step", 10)), invert=dict(g.get("invert") or {}))


def _dz(v: float, dz: float) -> float:
    """Deadzone, then rescaled so just outside it is ~0 and full deflection is 1."""
    a = abs(v)
    if a <= dz:
        return 0.0
    return (1.0 if v > 0 else -1.0) * min(1.0, (a - dz) / (1.0 - dz))


class Teleop:
    def __init__(self, params: TeleopParams | None = None) -> None:
        self.p = params or TeleopParams()
        self.armed = False
        self.message = ""
        self.mode_swap = False
        self._y_since: float | None = None
        self._y_fired = False

    def disarm(self, reason: str = "") -> bool:
        was = self.armed
        self.armed = False
        self._y_since = None
        if reason:
            self.message = reason
        return was

    def _ctrl(self, pad: PadState, control: str) -> float:
        """Value of a trigger/bumper control 0..1."""
        if control in ("lt", "rt"):
            return max(getattr(pad, control), 1.0 if pad.pressed(control) else 0.0)
        return 1.0 if pad.pressed(control) else 0.0

    def _centred(self, pad: PadState) -> bool:
        sticks = (pad.lx, pad.ly, pad.rx, pad.ry)
        slides = [self._ctrl(pad, control_for(a)) for a in
                  ("slide bottom tip", "slide bottom base", "slide top tip", "slide top base")]
        return all(abs(v) <= self.p.deadzone for v in sticks) and all(v < 0.1 for v in slides)

    def update(self, pad: PadState, edges, now: float, speed: float, min_speed: float,
               connected: bool = True) -> tuple[dict[str, float], list[str]]:
        """Returns (motor speeds as fractions of the max drive, actions for the GUI).
        `speed` is the slider value (0..1), `min_speed` the stall floor as a fraction of the max drive.
        Actions: estop, arm, disarm, refused, straighten bottom, straighten top, spread, speed+, speed-."""
        actions: list[str] = []
        c = {a: ctl for ctl, (a, _, _) in BINDINGS.items() if a}
        for name, pressed in edges:
            if name in ("connected", "disconnected"):
                if self.disarm(f"controller {name}: disarmed"):
                    actions.append("disarm")
                continue
            if name == "mode_swap":
                self.mode_swap = True
                if self.disarm("Mode LED is ON (left stick and D-pad swapped): disarmed. Press Mode, then Start"):
                    actions.append("disarm")
                continue
            if not pressed:
                if name == c["spread"]:
                    self._y_since = None
                continue
            if name == c["estop"]:
                self.disarm("STOP from the controller")
                actions.append("estop")
            elif name == c["arm"]:
                if not connected:
                    continue
                if self._centred(pad):
                    self.armed, self.mode_swap = True, False
                    self.message = "armed"
                    actions.append("arm")
                else:
                    self.message = "not armed: centre the sticks and release the bumpers/triggers first"
                    actions.append("refused")
            elif name == c["disarm"]:
                if self.disarm("disarmed"):
                    actions.append("disarm")
            elif self.armed:
                if name == c["straighten bottom"]:
                    actions.append("straighten bottom")
                elif name == c["straighten top"]:
                    actions.append("straighten top")
                elif name == c["speed+"]:
                    actions.append("speed+")
                elif name == c["speed-"]:
                    actions.append("speed-")
                elif name == c["spread"]:
                    self._y_since, self._y_fired = now, False

        if not connected and self.armed:
            self.disarm("controller disconnected: disarmed")
            actions.append("disarm")
        if not self.armed:
            return {}, actions

        if (self._y_since is not None and not self._y_fired and pad.pressed(c["spread"])
                and now - self._y_since >= self.p.hold_s):
            self._y_fired = True
            actions.append("spread")

        inv = self.p.invert
        sgn = {k: (-1.0 if inv.get(k) else 1.0) for k in ("left_x", "left_y", "right_x", "right_y")}
        lx, ly = sgn["left_x"] * _dz(pad.lx, self.p.deadzone), sgn["left_y"] * _dz(pad.ly, self.p.deadzone)
        rx, ry = sgn["right_x"] * _dz(pad.rx, self.p.deadzone), sgn["right_y"] * _dz(pad.ry, self.p.deadzone)
        both = pad.pressed(c["both"])
        bend = {"bottom": (lx, ly), "top": (lx, ly) if both else (rx, ry)}
        out: dict[str, float] = {}
        for seg in ("bottom", "top"):
            s = (_dz(self._ctrl(pad, c[f"slide {seg} tip"]), 0.1)
                 - _dz(self._ctrl(pad, c[f"slide {seg} base"]), 0.1))
            x, y = bend[seg]
            mix = {"left": s + x, "right": s - x, "up": s - y, "down": s + y}
            peak = max(abs(v) for v in mix.values())
            if peak > 1.0:
                mix = {g: v / peak for g, v in mix.items()}
            lo = min(min_speed, speed)
            for g in GUIDES:
                v = mix[g]
                if abs(v) < 0.05:  # opposing inputs cancelling: do not creep at the minimum speed
                    continue
                out[motor_label(seg, g)] = (1.0 if v > 0 else -1.0) * (lo + (speed - lo) * abs(v))
        return out, actions
