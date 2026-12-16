"""Reads a Logitech F710 (or similar) gamepad through the Linux joystick API (/dev/input/jsN).

No extra packages: the device sends 8-byte js_event records (u32 time ms, s16 value, u8 type, u8 number).
Measured on the F710 (2026-12-13):
- switch on X: "Logitech Gamepad F710" (xpad driver), 8 axes / 11 buttons, analog triggers;
- switch on D: "Logitech Cordless RumblePad 2", 6 axes / 12 buttons, triggers are buttons;
- moving the switch re-enumerates the USB device: reads fail with ENODEV, then a new js device appears;
- the Mode button is not reported; it swaps the left stick and the D-pad inside the controller
  (LED on). The D-pad then shows up as full-scale left-stick values with nothing in between.
"""

from __future__ import annotations

import array
import errno
import fcntl
import glob
import logging
import os
import select
import struct
import threading
import time
from dataclasses import dataclass, field

logger = logging.getLogger("limb_control.gamepad")

JS_EVENT_BUTTON = 0x01
JS_EVENT_AXIS = 0x02
JS_EVENT_INIT = 0x80
JSIOCGAXES = 0x80016A11
JSIOCGBUTTONS = 0x80016A12
NAME_LEN = 128
JSIOCGNAME = 0x80006A13 + (NAME_LEN << 16)

AXIS_MAX = 32767
DPAD_BUTTONS = ("up", "down", "left", "right")


@dataclass(frozen=True)
class Layout:
    name: str
    axes: dict      # axis number -> (control, kind): kind "stick" (sign) / "trigger" / "dpad" (sign)
    buttons: dict   # button number -> control name
    analog_triggers: bool


# Stick axes: + = right / up after the sign (the js API reports up as negative).
XINPUT = Layout(
    "X (XInput)",
    axes={0: ("lx", 1), 1: ("ly", -1), 2: ("lt", "trigger"), 3: ("rx", 1), 4: ("ry", -1), 5: ("rt", "trigger"),
          6: ("dx", 1), 7: ("dy", -1)},
    buttons={0: "a", 1: "b", 2: "x", 3: "y", 4: "lb", 5: "rb", 6: "back", 7: "start", 8: "guide", 9: "l3", 10: "r3"},
    analog_triggers=True,
)
DINPUT = Layout(
    "D (DirectInput)",
    axes={0: ("lx", 1), 1: ("ly", -1), 2: ("rx", 1), 3: ("ry", -1), 4: ("dx", 1), 5: ("dy", -1)},
    buttons={0: "x", 1: "a", 2: "b", 3: "y", 4: "lb", 5: "rb", 6: "lt", 7: "rt", 8: "back", 9: "start",
             10: "l3", 11: "r3"},
    analog_triggers=False,
)
BUTTON_NAMES = ("a", "b", "x", "y", "lb", "rb", "lt", "rt", "back", "start", "guide", "l3", "r3") + DPAD_BUTTONS


def pick_layout(name: str, n_axes: int, n_buttons: int) -> Layout:
    if "RumblePad" in name or "Dual Action" in name or (n_axes == 6 and n_buttons == 12):
        return DINPUT
    return XINPUT


@dataclass
class PadState:
    """Normalized controls: lx/rx + = right, ly/ry + = up (-1..1); lt/rt 0..1; buttons by name
    (the D-pad also as buttons up/down/left/right)."""

    lx: float = 0.0
    ly: float = 0.0
    rx: float = 0.0
    ry: float = 0.0
    lt: float = 0.0
    rt: float = 0.0
    buttons: dict = field(default_factory=dict)

    def pressed(self, name: str) -> bool:
        return bool(self.buttons.get(name, False))

    def copy(self) -> "PadState":
        return PadState(self.lx, self.ly, self.rx, self.ry, self.lt, self.rt, dict(self.buttons))


class PadDecoder:
    """Turns js_event records into a PadState and edge events [(name, pressed)].
    Special edges: ("mode_swap", True) when the left stick jumps straight between 0 and full scale
    (the D-pad pretending to be the stick: Mode LED on)."""

    def __init__(self, layout: Layout) -> None:
        self.layout = layout
        self.state = PadState()
        self._raw: dict[int, int] = {}

    def feed(self, data: bytes) -> list[tuple[str, bool]]:
        edges = []
        for i in range(0, len(data) - 7, 8):
            _t, value, typ, number = struct.unpack("IhBB", data[i:i + 8])
            init = bool(typ & JS_EVENT_INIT)
            typ &= ~JS_EVENT_INIT
            if typ == JS_EVENT_BUTTON:
                name = self.layout.buttons.get(number)
                if name is None:
                    continue
                pressed = bool(value)
                if name in ("lt", "rt"):  # digital triggers (D mode)
                    setattr(self.state, name, 1.0 if pressed else 0.0)
                if self.state.buttons.get(name, False) != pressed:
                    self.state.buttons[name] = pressed
                    if not init:
                        edges.append((name, pressed))
            elif typ == JS_EVENT_AXIS:
                spec = self.layout.axes.get(number)
                if spec is None:
                    continue
                name, kind = spec
                prev = self._raw.get(number)
                self._raw[number] = value
                if kind == "trigger":
                    setattr(self.state, name, max(0.0, min(1.0, (value + AXIS_MAX) / (2 * AXIS_MAX))))
                elif name in ("dx", "dy"):
                    v = kind * value
                    pos, neg = ("right", "left") if name == "dx" else ("up", "down")
                    for b, on in ((pos, v > AXIS_MAX // 2), (neg, v < -AXIS_MAX // 2)):
                        if self.state.buttons.get(b, False) != on:
                            self.state.buttons[b] = on
                            if not init:
                                edges.append((b, on))
                else:
                    setattr(self.state, name, max(-1.0, min(1.0, kind * value / AXIS_MAX)))
                    # a thumb needs tens of ms to push a stick fully, so several events; a single
                    # jump 0 -> full scale is a D-pad press (only on pressing: a released stick may snap back)
                    if not init and name in ("lx", "ly") and prev == 0 and abs(value) == AXIS_MAX:
                        edges.append(("mode_swap", True))
        return edges


class GamepadReader:
    """Background thread: keeps the latest PadState and the edge events, reconnects on its own."""

    def __init__(self, device: str = "/dev/input/js0") -> None:
        self.device = device
        self._lock = threading.Lock()
        self._state = PadState()
        self._edges: list[tuple[str, bool]] = []
        self.connected = False
        self.name = ""
        self.layout: Layout | None = None
        self._run = False
        self._thread: threading.Thread | None = None
        self._ff_fd: int | None = None
        self._ff_id = -1

    # ---------------------------------------------------------------- public
    def start(self) -> None:
        self._run = True
        self._thread = threading.Thread(target=self._loop, name="gamepad", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._run = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._close_ff()

    def poll(self) -> tuple[bool, PadState, list[tuple[str, bool]]]:
        """(connected, state, edges since the last poll)."""
        with self._lock:
            edges, self._edges = self._edges, []
            return self.connected, self._state.copy(), edges

    def rumble(self, ms: int = 150, strength: float = 0.6, repeat: int = 1) -> None:
        """Best effort; does nothing if force feedback is not available."""
        threading.Thread(target=self._rumble, args=(ms, strength, repeat), daemon=True).start()

    # ---------------------------------------------------------------- thread
    def _loop(self) -> None:
        while self._run:
            fd = self._open()
            if fd is None:
                time.sleep(0.5)
                continue
            decoder = PadDecoder(self.layout)
            try:
                while self._run:
                    r, _, _ = select.select([fd], [], [], 0.2)
                    if not r:
                        continue
                    data = os.read(fd, 8 * 64)
                    if not data:
                        raise OSError(errno.ENODEV, "end of file")
                    edges = decoder.feed(data)
                    with self._lock:
                        self._state = decoder.state.copy()
                        self._edges.extend(edges)
            except OSError as e:
                logger.warning("gamepad disconnected (%s)", e.strerror or e)
            finally:
                os.close(fd)
                self._close_ff()
                with self._lock:
                    self.connected = False
                    self._state = PadState()
                    self._edges.append(("disconnected", True))
            time.sleep(0.5)  # a re-enumerating controller takes ~1 s to come back

    def _open(self) -> int | None:
        try:
            fd = os.open(self.device, os.O_RDONLY | os.O_NONBLOCK)
        except OSError:
            return None
        try:
            buf = array.array("B", [0])
            fcntl.ioctl(fd, JSIOCGAXES, buf)
            n_axes = buf[0]
            fcntl.ioctl(fd, JSIOCGBUTTONS, buf)
            n_buttons = buf[0]
            nm = array.array("B", [0] * NAME_LEN)
            fcntl.ioctl(fd, JSIOCGNAME, nm)
            name = nm.tobytes().split(b"\0")[0].decode(errors="replace")
        except OSError:
            name, n_axes, n_buttons = "unknown", 8, 11
        layout = pick_layout(name, n_axes, n_buttons)
        with self._lock:
            self.name, self.layout, self.connected = name, layout, True
            self._edges.append(("connected", True))
        logger.info("gamepad: %s, %d axes / %d buttons, mode %s", name, n_axes, n_buttons, layout.name)
        return fd

    # ---------------------------------------------------------------- rumble (EV_FF)
    def _event_device(self) -> str | None:
        js = os.path.basename(os.path.realpath(self.device))
        found = sorted(glob.glob(f"/sys/class/input/{js}/device/event*"))
        return f"/dev/input/{os.path.basename(found[0])}" if found else None

    def _close_ff(self) -> None:
        if self._ff_fd is not None:
            try:
                os.close(self._ff_fd)
            except OSError:
                pass
        self._ff_fd, self._ff_id = None, -1

    def _rumble(self, ms: int, strength: float, repeat: int) -> None:
        try:
            if self._ff_fd is None:
                path = self._event_device()
                if path is None:
                    return
                self._ff_fd = os.open(path, os.O_RDWR)
            mag = int(max(0.0, min(1.0, strength)) * 0xFFFF)
            # struct ff_effect (48 bytes on 64-bit): type, id, direction, trigger{button, interval},
            # replay{length, delay}, pad, union{rumble{strong, weak}, ...}
            effect = bytearray(struct.pack("HhHHHHH2x", 0x50, self._ff_id, 0, 0, 0, int(ms), 0)
                               + struct.pack("HH", mag, mag) + bytes(28))
            fcntl.ioctl(self._ff_fd, 0x40304580, effect)  # EVIOCSFF
            self._ff_id = struct.unpack_from("h", effect, 2)[0]
            for i in range(repeat):
                os.write(self._ff_fd, struct.pack("llHHi", 0, 0, 0x15, self._ff_id, 1))  # EV_FF play
                time.sleep(ms / 1000.0 + 0.12)
        except OSError as e:
            logger.debug("rumble not available: %s", e)
            self._close_ff()
