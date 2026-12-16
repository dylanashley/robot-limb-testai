"""Simulated v4 limb with the same API as RobotLink (for testing without hardware).

Each guide has a true travel length. The bottom segment's true distance from the
base is xb in [0, L - xt_from_tip - thickness], etc. Encoders report true
position plus a random power-up offset (like the real ESPs, which zero on start).
Hitting a mechanical stop stalls the motor and the current jumps.
"""

from __future__ import annotations

import io
import logging
import random
import threading
import time

from .config import GUIDES, motor_label, role_of
from .link import LinkBase

logger = logging.getLogger("limb_control.fake")

GUIDE_LENGTH = 60.0       # encoder units of travel per guide (base to tip) - unknown on the real limb
SEGMENT_SPACE = 4.0       # how much of the guide the two segments use up when touching
SPEED_AT_FULL = 2.7       # encoder units per second at drive 1.0 (measured)
# Scale matched to the real limb (2026-12-03): ~2.7 encoder units/s at drive 1.0,
# current sensors idle at ~14 A (uncalibrated offset). Travel length is a guess.
RUN_CURRENT = 0.1
STALL_CURRENT = 2.5
IDLE_CURRENT = 0.0
IDLE_OFFSET = 14.2


class FakeInterface:
    """Stands in for BrainInterface utility methods; logs and returns success."""

    def __init__(self, link: "FakeLink") -> None:
        self._link = link
        self._id = 0

    def _ok(self, name: str, *args, **kwargs):
        self._id += 1
        logger.info("[sim] %s %s %s", name, args if args else "", kwargs if kwargs else "")
        return (True, self._id)

    def set_rates(self, *a, **k):
        return self._ok("set_rates", *a, **k)

    def get_rates(self, *a, **k):
        return self._ok("get_rates", *a, **k)

    def configure(self, *a, **k):
        return self._ok("configure", *a, **k)

    def safety(self, *a, **k):
        return self._ok("safety", *a, **k)

    def calibrate(self, *a, **k):
        return self._ok("calibrate", *a, **k)

    def reboot(self, label=None):
        targets = [label] if label else list(self._link.sim_raw_offsets)
        for lbl in targets:  # a reboot zeroes the encoder, like the real ESP
            self._link.sim_reboot(lbl)
        return self._ok("reboot", label)

    def ota(self, *a, **k):
        return self._ok("ota", *a, **k)

    def set_encoder(self, label, value=0.0):
        self._link.sim_set_encoder(label, value)
        return self._ok("set_encoder", label, value)

    def list_macs(self, short_version=False):
        return [n.label for n in self._link.snapshot().values()]


class FakeLink(LinkBase):
    kind = "simulation"

    def __init__(self, brain_config: dict, sensors=None, realtime: bool = True, cameras: bool = True,
                 clock=None) -> None:
        super().__init__(brain_config, sensors)
        self.clock = clock or time.monotonic   # injectable for tests (simulated time)
        self.realtime = realtime
        self.cameras = cameras
        self._iface = FakeInterface(self)
        self._run = False
        self._thread: threading.Thread | None = None
        self._cam_thread: threading.Thread | None = None
        self._cmd: dict[str, float] = {}
        rng = random.Random(4)
        # true distances: bottom from base, top from tip (both >= 0)
        self.sim_xb = {g: rng.uniform(15, 25) for g in GUIDES}
        self.sim_xt = {g: rng.uniform(15, 25) for g in GUIDES}
        self.sim_raw_offsets = {}
        self.sim_stalled: dict[str, bool] = {}
        self.sim_current_override: dict[str, float] = {}
        self.sim_encoder_frozen: set[str] = set()
        # motors whose encoder has lost its direction signal (seen on top_left / bottom_right):
        # the reading only ever decreases, by the distance travelled, whichever way the motor turns
        self.sim_direction_fault: set[str] = set()
        self._odometer: dict[str, float] = {}
        for mac, label in self.labels.items():
            if role_of(label):
                self.sim_raw_offsets[label] = rng.uniform(-5, 5)
                with self._lock:
                    n = self._node(label, mac)
                    n.version = 8
                    n.addressable = True
                    n.capabilities = {"camera": True, "current": True, "encoder": True, "actuator": True}

    def interface(self):
        return self._iface

    # --- simulation helpers (also used by tests) ----------------------
    def true_position(self, label: str) -> float:
        """True position along the guide, positive toward the tip, from the base."""
        seg, g = role_of(label)
        return self.sim_xb[g] if seg == "bottom" else GUIDE_LENGTH - self.sim_xt[g]

    def sim_reboot(self, label: str) -> None:
        if label in self.sim_raw_offsets:
            self.sim_raw_offsets[label] = -self.true_position(label)

    def sim_set_encoder(self, label: str, value: float) -> None:
        if label in self.sim_raw_offsets:
            self.sim_raw_offsets[label] = value - self.true_position(label)

    def raw_encoder(self, label: str) -> float:
        if label in self.sim_direction_fault:
            return self.sim_raw_offsets[label] - self._odometer.get(label, 0.0)
        return self.true_position(label) + self.sim_raw_offsets[label]

    def step(self, dt: float) -> None:
        """Advances the physics by dt seconds and publishes encoder/current."""
        for label in list(self.sim_raw_offsets):
            seg, g = role_of(label)
            v = self._cmd.get(label, 0.0) * SPEED_AT_FULL * dt  # + = toward tip
            before = self.true_position(label)
            stalled = False
            if seg == "bottom":
                new = self.sim_xb[g] + v
                hi = GUIDE_LENGTH - self.sim_xt[g] - SEGMENT_SPACE
                if new < 0:
                    new, stalled = 0.0, True
                elif new > hi:
                    new, stalled = hi, True
                self.sim_xb[g] = new
            else:
                new = self.sim_xt[g] - v
                hi = GUIDE_LENGTH - self.sim_xb[g] - SEGMENT_SPACE
                if new < 0:
                    new, stalled = 0.0, True
                elif new > hi:
                    new, stalled = hi, True
                self.sim_xt[g] = new
            self._odometer[label] = self._odometer.get(label, 0.0) + abs(self.true_position(label) - before)
            moving = abs(self._cmd.get(label, 0.0)) > 1e-6
            self.sim_stalled[label] = stalled and moving
            current = STALL_CURRENT if (stalled and moving) else (RUN_CURRENT if moving else IDLE_CURRENT)
            current = self.sim_current_override.get(label, current)
            now = self.clock()
            with self._lock:
                n = self._nodes[label]
                if label not in self.sim_encoder_frozen:
                    self._ingest_encoder(n, self.raw_encoder(label), now, warmup=False)
                self._ingest_current(n, current + IDLE_OFFSET, now, warmup=False)

    # --- LinkBase -----------------------------------------------------
    def start(self) -> bool:
        self.step(0.0)
        if self.realtime:
            self._run = True
            self._thread = threading.Thread(target=self._loop, name="fake-physics", daemon=True)
            self._thread.start()
            if self.cameras:
                self._cam_thread = threading.Thread(target=self._cam_loop, name="fake-cams", daemon=True)
                self._cam_thread.start()
        logger.info("Simulation started (%d motors)", len(self.sim_raw_offsets))
        return True

    def stop(self) -> None:
        self._run = False
        for t in (self._thread, self._cam_thread):
            if t is not None:
                t.join(timeout=2.0)
        logger.info("Simulation stopped")

    def drive(self, label: str, value: float) -> bool:
        if label not in self.sim_raw_offsets:
            return False
        self._cmd[label] = max(-1.0, min(1.0, float(value)))
        self.note_command(label, value)
        return True

    def _loop(self) -> None:
        last = time.monotonic()
        while self._run:
            time.sleep(0.01)
            now = time.monotonic()
            self.step(now - last)
            last = now

    def _cam_loop(self) -> None:
        try:
            from PIL import Image, ImageDraw
        except ImportError:
            return
        colors = {"up": (200, 80, 80), "down": (80, 160, 80), "left": (80, 110, 200), "right": (200, 170, 60)}
        frame = 0
        while self._run:
            frame += 1
            for label in list(self.sim_raw_offsets):
                seg, g = role_of(label)
                pos = self.true_position(label)
                img = Image.new("RGB", (240, 176), (25, 25, 30))
                d = ImageDraw.Draw(img)
                # a "scene" that scrolls with the segment position
                shift = int(pos * 8) % 176
                for y in range(-176, 176 * 2, 44):
                    yy = y + shift
                    d.rectangle([0, yy, 240, yy + 18], fill=tuple(c // 2 for c in colors[g]))
                d.rectangle([4, 4, 236, 26], fill=(0, 0, 0))
                d.text((8, 9), f"SIM {label}  true={pos:6.1f}", fill=(240, 240, 240))
                if self.sim_stalled.get(label):
                    d.text((8, 150), "STALLED", fill=(255, 60, 60))
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=70)
                with self._lock:
                    n = self._nodes[label]
                    n.jpeg = buf.getvalue()
                    n.image_seq += 1
                    n.image_times.append(time.monotonic())
            time.sleep(0.2)


def fake_labels() -> dict[str, str]:
    """A labels dict for the simulator when no limb file is available."""
    out = {}
    for i, (s, g) in enumerate((s, g) for s in ("top", "bottom") for g in GUIDES):
        out[f"FA:KE:00:00:00:{i:02X}"] = motor_label(s, g)
    return out
