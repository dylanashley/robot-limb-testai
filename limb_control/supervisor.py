"""Safety supervisor: the only place that sends drive commands.

Each step:
  wanted speeds (single motors + motor groups, refreshed by the GUI)
  -> deadman (commands not refreshed for deadman_s go to 0)
  -> STOP (latched)
  -> stale encoder check (always on when require_encoder)
  -> current trip (current rising above the motor's own idle level blocks that direction)
  -> encoder direction check (encoder moving against the command blocks the motor; off in unsafe mode)
  -> software position / bending limits (off in unsafe mode, and only for based motors)
  -> drive() when a value changed or every resend_s

A position move (start_move) replaces the manual speeds while it runs: every step it turns the
remaining distances into coordinated speeds (motion.move_speeds), which then go through the same
pipeline. Any manual command, STOP, un-basing, a fault, a stall or the GUI not refreshing it ends it.
"""

from __future__ import annotations

import logging
import statistics
import threading
import time
from collections import deque
from dataclasses import dataclass, field

from .config import GUIDES, SEGMENTS, LimbSetup, motor_label, role_of
from .groups import GroupMixer
from .limits import LimitParams, bend_info, build_constraints, guide_table, headroom, limit_speeds
from . import motion
from .motion import MoveParams

logger = logging.getLogger("limb_control.supervisor")

TRIP_HOLD_S = 0.1          # current must stay above the threshold this long to trip
IDLE_SETTLE_S = 0.5        # a motor counts as idle this long after its last non-zero command
BASELINE_ALPHA = 0.05      # smoothing of the idle current baseline
DIR_SKIP_S = 0.25          # ignore the start of a move (spin-up, coasting from the previous move)
DIR_WINDOW_S = 0.3         # then compare the encoder over this window


@dataclass
class MotorStatus:
    label: str
    connected: bool = False
    raw: float | None = None
    pos: float | None = None          # based position, None if not based
    wanted: float = 0.0
    sent: float = 0.0
    reason: str = ""
    current: float | None = None
    encoder_age: float | None = None
    trip_dir: float = 0.0
    baseline: float | None = None     # idle current of this motor (the sensor's zero)
    current_net: float | None = None  # current - baseline
    current_noise: float | None = None  # std of the recent raw readings
    current_stuck: bool = False
    dir_fault: str = ""
    unsigned: bool = False            # encoder direction taken from the command
    room_up: float | None = None      # headroom toward the tip
    room_down: float | None = None    # headroom toward the base


@dataclass
class SupervisorStatus:
    motors: dict[str, MotorStatus] = field(default_factory=dict)
    estopped: bool = False
    unsafe: bool = False
    current_trip: bool = True
    based: dict[str, bool] = field(default_factory=dict)
    gap: dict[str, float] = field(default_factory=dict)
    guides: dict = field(default_factory=dict)
    alarms: list[str] = field(default_factory=list)
    move: dict = field(default_factory=dict)  # active, label, remaining, result
    bend: list = field(default_factory=list)  # BendInfo per section and guide pair (known ones)
    bend_over: list = field(default_factory=list)  # BendInfo past the bend limit (use > 1)
    bend_stop: bool = False                   # bend limit enforced (else warning only)


class Supervisor:
    def __init__(self, link, setup: LimbSetup, clock=None) -> None:
        self.clock = clock or time.monotonic   # injectable for tests (simulated time)
        self.link = link
        self.setup = setup
        self.motors = setup.motors
        self.mixer = GroupMixer(setup.commands)
        self._lock = threading.RLock()
        self._motor_cmds: dict[str, tuple[float, float]] = {}            # label -> (value, refreshed)
        self._group_cmds: dict[tuple[str, str, str], float] = {}         # key -> refreshed
        self._teleop: tuple[dict[str, float], float] | None = None       # gamepad speeds, refreshed
        self._offsets: dict[str, float | None] = {m: None for m in self.motors}
        self._last_raw: dict[str, float] = {}
        self._trip_dir: dict[str, float] = {m: 0.0 for m in self.motors}
        self._over_since: dict[str, float | None] = {m: None for m in self.motors}
        self._baseline: dict[str, float | None] = {m: None for m in self.motors}
        self._last_moving_t: dict[str, float] = {m: -1e9 for m in self.motors}
        self._seen_resets: dict[str, int] = {}
        self._dir_fault: dict[str, str] = {}
        self._move: dict[str, dict] = {}
        self._last_sent: dict[str, float] = {}
        self._last_send_t: dict[str, float] = {}
        self._reasons: dict[str, str] = {}
        self._wanted: dict[str, float] = {}
        self.estopped = False
        self.unsafe = False
        self.alarms: deque[str] = deque(maxlen=50)
        self._mv: dict | None = None      # active position move
        self.move_result = ""
        self.last_targets: dict[str, float] = {}  # targets of the last position command (for the GUI)
        self._active_alarms: set[str] = set()
        self._bend_over: set[str] = set()     # sections past the bend limit (warned once, re-armed below 90%)
        self._run = False
        self._thread: threading.Thread | None = None
        self.apply_settings(setup.settings)

    # ------------------------------------------------------------ settings
    def apply_settings(self, settings: dict) -> None:
        with self._lock:
            self.settings = settings
            self.params = LimitParams.from_settings(settings)
            s = settings["safety"]
            self.loop_hz = float(s["loop_hz"])
            self.resend_s = float(s["resend_s"])
            self.deadman_s = float(s["deadman_s"])
            self.require_encoder = bool(s["require_encoder"])
            self.stale_timeout_s = float(s["stale_timeout_s"])
            self.current_trip = bool(s["current_trip_enabled"])
            self.current_trip_rise_a = float(s["current_trip_rise_a"])
            self.direction_check = bool(s["direction_check"])
            self.direction_min_move = float(s["direction_min_move"])
            self.max_speed = float(settings["speed"]["max"])
            # slower than this and the motors stall (no motion, encoder errors): every non-zero drive is raised to it
            self.min_drive = min(self.max_speed, float(settings["speed"].get("min", 0.0)))
            self.coordinated = bool(settings["limits"].get("coordinated_scaling", True))
            self.move_params = MoveParams.from_settings(settings)
            inv = settings.get("invert") or {}
            self.sign = {m: (-1.0 if inv.get(m) else 1.0) for m in self.motors}

    # ------------------------------------------------------------ thread
    def start(self) -> None:
        self._run = True
        self._thread = threading.Thread(target=self._loop, name="limb-supervisor", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stops the loop and sends 0 to every motor."""
        self._run = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        snap = self.link.snapshot()
        for m in self.motors:
            if m in snap and snap[m].addressable:
                self.link.drive(m, 0.0)

    def _loop(self) -> None:
        period = 1.0 / max(1.0, self.loop_hz)
        while self._run:
            t0 = time.monotonic()
            try:
                self.step()
            except Exception:
                logger.exception("supervisor step failed; stopping all motors")
                for m in self.motors:
                    self.link.drive(m, 0.0)
            time.sleep(max(0.0, period - (time.monotonic() - t0)))

    # ------------------------------------------------------------ commands from the GUI
    def set_motor(self, label: str, speed: float) -> None:
        """Wanted speed for one motor in [-1, 1]; call again (refresh) at least
        every deadman_s while the motor should keep moving."""
        with self._lock:
            if speed == 0:
                self._motor_cmds.pop(label, None)
            else:
                self.abort_move("manual command")
                self._motor_cmds[label] = (max(-1.0, min(1.0, speed)), self.clock())

    def set_group(self, group: str, subgroup: str, command: str, value: float) -> None:
        with self._lock:
            if value != 0:
                self.abort_move("manual command")
            self.mixer.set(group, subgroup, command, value)
            key = (group, subgroup, command)
            if value == 0:
                self._group_cmds.pop(key, None)
            else:
                self._group_cmds[key] = self.clock()

    def set_teleop(self, speeds: dict[str, float]) -> None:
        """Motor speeds from the gamepad (fractions of the max drive), refreshed every GUI tick.
        Added to the other manual commands; stopped by the deadman like them."""
        with self._lock:
            nz = {m: max(-1.0, min(1.0, float(v))) for m, v in speeds.items() if v and m in self.motors}
            if nz:
                self.abort_move("manual command")
                self._teleop = (nz, self.clock())
            else:
                self._teleop = None

    def release_all(self) -> None:
        with self._lock:
            self.abort_move("released")
            self._teleop = None
            self._motor_cmds.clear()
            self._group_cmds.clear()
            self.mixer.stop_all()

    def estop(self) -> None:
        with self._lock:
            self.abort_move("STOP pressed")
            self.estopped = True
            self.release_all()
        snap = self.link.snapshot()
        for m in self.motors:  # immediately, not waiting for the next step
            if m in snap and snap[m].addressable:
                self.link.drive(m, 0.0)
            self._last_sent[m] = 0.0
        self._alarm("STOP pressed")

    def resume(self) -> None:
        with self._lock:
            self.release_all()
            self.estopped = False
        logger.info("Resumed after STOP")

    def set_unsafe(self, on: bool) -> None:
        with self._lock:
            self.unsafe = bool(on)
        if on:
            logger.warning("UNSAFE MODE ON: position and bending limits are disabled")
        else:
            logger.info("Unsafe mode off: limits active")

    def set_current_trip(self, on: bool) -> None:
        with self._lock:
            self.current_trip = bool(on)
            if not on:
                self._trip_dir = {m: 0.0 for m in self.motors}
        logger.info("Current trip %s", "enabled" if on else "disabled")

    def reset_trips(self) -> None:
        with self._lock:
            self._trip_dir = {m: 0.0 for m in self.motors}
            self._over_since = {m: None for m in self.motors}
        logger.info("Current trips reset")

    def clear_faults(self) -> None:
        """Forgets encoder direction faults (e.g. after fixing wiring or setting invert)."""
        with self._lock:
            self._dir_fault.clear()
            self._move.clear()
        logger.info("Encoder direction faults cleared")

    # ------------------------------------------------------------ position moves
    def position_ready(self) -> tuple[bool, str]:
        """Position commands need both segments based and the gap constants (Mark touching)."""
        with self._lock:
            not_based = [s for s in SEGMENTS if not self.is_based(s)]
            if not_based:
                return False, "base the " + " and ".join(not_based) + " segment first"
            missing = [g for g in GUIDES if g not in self.setup.calibration.gap]
            if missing:
                return False, "gap unknown for " + ", ".join(missing) + " (Mark touching first)"
            return True, "ready"

    def check_move(self, targets: dict[str, float]) -> tuple[bool, str]:
        """Everything start_move checks, without moving."""
        snap = self.link.snapshot()
        now = self.clock()
        with self._lock:
            return self._check_move(targets, snap, now)

    def _check_move(self, targets, snap, now) -> tuple[bool, str]:
        ok, msg = self.position_ready()
        if not ok:
            return False, msg
        if self.estopped:
            return False, "STOP is latched (Resume first)"
        unknown = [m for m in targets if m not in self.motors]
        if unknown:
            return False, "not a motor of this limb: " + ", ".join(unknown)
        if not targets:
            return False, "no targets"
        stale = [m for m in targets
                 if m not in snap or snap[m].encoder is None or now - snap[m].encoder_ts > self.stale_timeout_s]
        if stale:
            return False, "no fresh encoder reading from " + ", ".join(stale)
        faulty = [m for m in targets if m in self._dir_fault]
        if faulty:
            return False, "encoder direction fault on " + ", ".join(faulty) + " (Clear encoder faults first)"
        pos = self._positions(snap)
        ok, problems = motion.check_targets(targets, pos, dict(self.setup.calibration.gap), self.params)
        if not ok:
            return False, "target outside the limits: " + "; ".join(problems)
        return True, "ok"

    def start_move(self, targets: dict[str, float], label: str = "move", speed: float = 0.3) -> tuple[bool, str]:
        """Moves the given motors to their target positions (based units), all arriving together.
        `speed` is the drive of the motor with the longest way to go. The GUI must call
        keepalive_move() at least every deadman_s while the move should continue."""
        snap = self.link.snapshot()
        now = self.clock()
        with self._lock:
            ok, msg = self._check_move(targets, snap, now)
            if not ok:
                logger.warning("%s refused: %s", label, msg)
                return False, msg
            pos = self._positions(snap)
            dist = max(abs(t - pos[m]) for m, t in targets.items())
            self.last_targets = dict(targets)
            self.abort_move("replaced by " + label)
            self._motor_cmds.clear()
            self._group_cmds.clear()
            self.mixer.stop_all()
            if dist <= self.move_params.tolerance:
                self.move_result = f"{label}: already there"
                return True, self.move_result
            self._mv = {
                "label": label, "targets": {m: float(t) for m, t in targets.items()},
                "speed": max(0.0, min(1.0, float(speed))), "refreshed": now,
                "best": dist, "progress_t": now, "remaining": dist,
            }
            self.move_result = ""
        msg = f"{label}: moving {len(targets)} motor(s), longest way {dist:.3f}"
        warn = self.bend_warnings(targets)
        if warn:
            msg += "; past the bend limit (warning only): " + ", ".join(warn)
            logger.warning(msg)
        else:
            logger.info(msg)
        return True, msg

    def keepalive_move(self) -> None:
        with self._lock:
            if self._mv is not None:
                self._mv["refreshed"] = self.clock()

    def abort_move(self, reason: str) -> None:
        with self._lock:
            if self._mv is None:
                return
            self.move_result = f"{self._mv['label']} stopped: {reason}"
            self._mv = None
        logger.warning(self.move_result)

    def moving(self) -> bool:
        return self._mv is not None

    def _move_speeds(self, snap, now) -> dict[str, float] | None:
        """Speeds for the active move this step, or None when it has ended. Call with the lock held."""
        mv = self._mv
        if now - mv["refreshed"] > self.deadman_s:
            self.abort_move("not refreshed by the GUI (deadman)")
            return None
        pos = self._positions(snap)
        if any(pos.get(m) is None for m in mv["targets"]):
            self.abort_move("segment no longer based")
            return None
        faulty = [m for m in mv["targets"] if m in self._dir_fault]
        if faulty:
            self.abort_move("encoder direction fault on " + ", ".join(faulty))
            return None
        p = self.move_params
        remaining = {m: t - pos[m] for m, t in mv["targets"].items()}
        # a motor stops for good once it is within tolerance: driving it again at the minimum speed
        # would only coast past the target again
        arrived = mv.setdefault("arrived", set())
        arrived.update(m for m, r in remaining.items() if abs(r) <= p.tolerance)
        rmax = max(abs(r) for m, r in remaining.items() if m not in arrived) if len(arrived) < len(remaining) else 0.0
        mv["remaining"] = rmax
        if rmax <= p.tolerance:
            rmax = max(abs(r) for r in remaining.values())
            self.move_result = f"{mv['label']} done (largest error {rmax:.3f})"
            self._mv = None
            logger.info(self.move_result)
            return None
        if rmax < mv["best"] - 0.01:
            mv["best"], mv["progress_t"] = rmax, now
        elif now - mv["progress_t"] > p.stall_s:
            blocked = {m: self._reasons[m] for m in remaining if self._reasons.get(m)}
            why = "; ".join(f"{m}: {r}" for m, r in blocked.items()) or "motors not moving"
            self.abort_move(f"no progress for {p.stall_s:g} s ({why})")
            return None
        return motion.move_speeds({m: (0.0 if m in arrived else r) for m, r in remaining.items()}, mv["speed"], p)

    def _targets_or_fail(self, label, build) -> tuple[bool, str]:
        try:
            targets = build(self.positions())
        except ValueError as e:
            return False, f"{label}: {e}"
        return True, targets

    def straighten(self, segment: str, speed: float) -> tuple[bool, str]:
        return self.run_command(f"straighten {segment}", lambda pos: motion.straighten(pos, segment), speed)

    def spread_evenly(self, speed: float) -> tuple[bool, str]:
        gap = dict(self.setup.calibration.gap)
        return self.run_command("spread evenly", lambda pos: motion.spread_evenly(gap), speed)

    def bend(self, segment: str, axis: str, amount: float, speed: float) -> tuple[bool, str]:
        return self.run_command(f"bend {segment} {axis} {amount:+g}",
                                lambda pos: motion.bend(pos, segment, axis, amount), speed)

    def slide(self, segment: str, amount: float, speed: float) -> tuple[bool, str]:
        return self.run_command(f"slide {segment} {amount:+g}", lambda pos: motion.slide(pos, segment, amount), speed)

    def step_motor(self, label: str, amount: float, speed: float) -> tuple[bool, str]:
        return self.run_command(f"step {label} {amount:+g}", lambda pos: motion.step(pos, label, amount), speed)

    def run_command(self, label: str, build, speed: float) -> tuple[bool, str]:
        """Builds targets from the current positions with `build(pos)` and starts the move."""
        ok, msg = self.position_ready()
        if not ok:
            return False, f"{label}: {msg}"
        ok, targets = self._targets_or_fail(label, build)
        if not ok:
            return False, targets
        ok, msg = self.start_move(targets, label, speed)
        return ok, msg if msg.startswith(label) else f"{label}: {msg}"

    # ------------------------------------------------------------ current sensors
    def zero_currents(self) -> tuple[bool, str]:
        """Takes the mean of each idle motor's recent current readings as that sensor's zero.
        (Idle zeros are also tracked automatically while a motor is not driven.)"""
        snap = self.link.snapshot()
        now = self.clock()
        with self._lock:
            busy = [m for m in self.motors
                    if self._last_sent.get(m, 0.0) != 0 or now - self._last_moving_t[m] < IDLE_SETTLE_S]
            if busy:
                return False, "motors still moving: " + ", ".join(busy)
            done = []
            for m in self.motors:
                n = snap.get(m)
                if n is not None and n.current_hist and not n.current_stuck:
                    self._baseline[m] = statistics.fmean(n.current_hist)
                    done.append(m)
        msg = f"current zero set for {len(done)} motor(s)"
        logger.info(msg)
        return bool(done), msg

    # ------------------------------------------------------------ calibration
    def segment_motors(self, segment: str) -> list[str]:
        return [m for m in self.motors if role_of(m)[0] == segment]

    def base_segment(self, segment: str) -> tuple[bool, str]:
        """Sets the current encoder readings of the segment's motors as 0
        (bottom: at the very bottom; top: at the very top)."""
        snap = self.link.snapshot()
        now = self.clock()
        motors = self.segment_motors(segment)
        if not motors:
            return False, f"no {segment} motors in the labels file"
        missing = [
            m for m in motors
            if m not in snap or snap[m].encoder is None or now - snap[m].encoder_ts > self.stale_timeout_s
        ]
        if missing:
            return False, "no fresh encoder reading from " + ", ".join(missing)
        with self._lock:
            for m in motors:
                raw = snap[m].encoder * self.sign[m]
                self._offsets[m] = raw
                self._last_raw[m] = raw
        where = "very bottom" if segment == "bottom" else "very top"
        msg = f"{segment} segment based at the {where}"
        logger.info(msg)
        return True, msg

    def unbase_segment(self, segment: str) -> None:
        with self._lock:
            for m in self.segment_motors(segment):
                self._offsets[m] = None
        logger.info("%s segment un-based", segment)

    def is_based(self, segment: str) -> bool:
        motors = self.segment_motors(segment)
        return bool(motors) and all(self._offsets.get(m) is not None for m in motors)

    def positions(self) -> dict[str, float | None]:
        snap = self.link.snapshot()
        with self._lock:
            return self._positions(snap)

    def _positions(self, snap) -> dict[str, float | None]:
        out: dict[str, float | None] = {}
        for m in self.motors:
            off = self._offsets.get(m)
            n = snap.get(m)
            if off is None or n is None or n.encoder is None:
                out[m] = None
            else:
                out[m] = n.encoder * self.sign[m] - off
        return out

    def mark_touching(self) -> tuple[bool, str]:
        """With the top segment resting on the bottom one, store C_g = B_g - T_g."""
        pos = self.positions()
        gap = {}
        for g in GUIDES:
            b, t = pos.get(motor_label("bottom", g)), pos.get(motor_label("top", g))
            if b is not None and t is not None:
                gap[g] = b - t
        if not gap:
            return False, "base both segments first"
        with self._lock:
            self.setup.calibration.gap.update(gap)
            self.setup.calibration.save(self.setup.files.calibration)
        msg = "gap saved: " + ", ".join(f"{g}={v:.1f}" for g, v in gap.items())
        logger.info(msg)
        return True, msg

    def clear_gap(self) -> None:
        with self._lock:
            self.setup.calibration.gap.clear()
            self.setup.calibration.save(self.setup.files.calibration)
        logger.info("gap constants cleared")

    # ------------------------------------------------------------ main step
    def _alarm(self, msg: str) -> None:
        self.alarms.append(f"{time.strftime('%H:%M:%S')} {msg}")
        logger.warning(msg)

    def _set_alarm(self, key: str, active: bool, msg: str) -> None:
        if active and key not in self._active_alarms:
            self._active_alarms.add(key)
            self._alarm(msg)
        elif not active:
            self._active_alarms.discard(key)

    def step(self, now: float | None = None) -> dict[str, float]:
        """One supervisor iteration. Returns the speeds sent this step."""
        now = self.clock() if now is None else now
        snap = self.link.snapshot()
        with self._lock:
            # deadman
            for label, (_, t) in list(self._motor_cmds.items()):
                if now - t > self.deadman_s:
                    del self._motor_cmds[label]
                    self._set_alarm(f"deadman:{label}", True, f"{label}: command not refreshed, stopped (deadman)")
            for key, t in list(self._group_cmds.items()):
                if now - t > self.deadman_s:
                    del self._group_cmds[key]
                    self.mixer.set(*key, 0.0)
                    self._set_alarm(f"deadman:{key}", True, f"group {'/'.join(key)}: not refreshed, stopped (deadman)")
            if self._teleop is not None:
                if now - self._teleop[1] > self.deadman_s:
                    self._teleop = None
                    self._set_alarm("deadman:teleop", True, "gamepad: not refreshed, stopped (deadman)")
                else:
                    self._active_alarms.discard("deadman:teleop")
            for label in self._motor_cmds:
                self._active_alarms.discard(f"deadman:{label}")
            for key in self._group_cmds:
                self._active_alarms.discard(f"deadman:{key}")

            # encoder resets confirmed by the link (ESP reboot / set_encoder) un-base the segment
            for m in self.motors:
                n = snap.get(m)
                if n is None:
                    continue
                seen = self._seen_resets.get(m)
                self._seen_resets[m] = n.encoder_resets
                if seen is not None and n.encoder_resets > seen:
                    seg = role_of(m)[0]
                    if any(self._offsets.get(mm) is not None for mm in self.segment_motors(seg)):
                        for mm in self.segment_motors(seg):
                            self._offsets[mm] = None
                        self._alarm(f"{m}: encoder reset (ESP reboot?) - {seg} segment un-based")
                    self._move.pop(m, None)

            mixed = self.mixer.mix()
            move = self._move_speeds(snap, now) if self._mv is not None else None
            wanted: dict[str, float] = {}
            reasons: dict[str, str] = {}
            for m in self.motors:
                if move is not None:
                    w = move.get(m, 0.0)
                else:
                    w = mixed.get(m, 0.0)
                    if m in self._motor_cmds:
                        w += self._motor_cmds[m][0]
                    if self._teleop is not None:
                        w += self._teleop[0].get(m, 0.0)
                w = max(-1.0, min(1.0, w)) * self.max_speed
                if self.estopped:
                    w = 0.0
                n = snap.get(m)
                if w != 0 and (n is None or not n.addressable):
                    reasons[m] = "not connected"
                    w = 0.0
                if w != 0 and self.require_encoder:
                    if n.encoder is None or now - n.encoder_ts > self.stale_timeout_s:
                        reasons[m] = "encoder stale"
                        w = 0.0
                # current trip, relative to this motor's idle current (sensors have a large offset)
                sent = self._last_sent.get(m, 0.0)
                if sent != 0:
                    self._last_moving_t[m] = now
                fresh_current = n is not None and n.current is not None and now - n.current_ts < 1.0
                if fresh_current and sent == 0 and now - self._last_moving_t[m] > IDLE_SETTLE_S:
                    b = self._baseline[m]
                    self._baseline[m] = n.current if b is None else b + BASELINE_ALPHA * (n.current - b)
                if self.current_trip and fresh_current and self._baseline[m] is not None:
                    rise = abs(n.current - self._baseline[m])
                    if rise > self.current_trip_rise_a and sent != 0:
                        if self._over_since[m] is None:
                            self._over_since[m] = now
                        elif now - self._over_since[m] >= TRIP_HOLD_S and self._trip_dir[m] == 0:
                            self._trip_dir[m] = 1.0 if sent > 0 else -1.0
                            self._alarm(
                                f"{m}: current {n.current:.2f} A is {rise:.2f} A above idle "
                                f"(trip at {self.current_trip_rise_a:.2f}) - stopped "
                                f"{'toward tip' if sent > 0 else 'toward base'}"
                            )
                    else:
                        self._over_since[m] = None
                td = self._trip_dir[m]
                if td != 0:
                    if w * td > 0:
                        reasons[m] = "current trip (move the other way or reset)"
                        w = 0.0
                    elif w * td < 0:
                        self._trip_dir[m] = 0.0  # backing off clears the trip
                if m in self._dir_fault and w != 0 and not self.unsafe:
                    reasons[m] = "encoder direction fault (unsafe mode to override)"
                    w = 0.0
                wanted[m] = w

            if self.direction_check:
                self._check_directions(snap, now)

            pos = self._positions(snap)
            self._watch_bend(pos)
            if not self.unsafe:
                allowed, lim_reasons = limit_speeds(wanted, pos, dict(self.setup.calibration.gap), self.params,
                                                    self.coordinated)
                for k, v in lim_reasons.items():
                    reasons.setdefault(k, v)
            else:
                allowed = dict(wanted)
            # never send a drive the motors stall at (slider, position moves, slow-down near limits);
            # a motor at a limit gets exactly 0, which is not raised
            floor = self.min_drive
            for m, v in allowed.items():
                if v != 0 and abs(v) < floor:
                    allowed[m] = floor if v > 0 else -floor
            self._reasons = reasons
            self._wanted = wanted

            sent_now = {}
            for m in self.motors:
                v = allowed.get(m, 0.0)
                n = snap.get(m)
                if n is None or not n.addressable:
                    continue  # avoid brain warnings for ESPs that are not online
                last = self._last_sent.get(m)
                if last is None or abs(v - last) > 1e-3 or now - self._last_send_t.get(m, -1e9) >= self.resend_s:
                    if self.link.drive(m, v * self.sign[m]):
                        self._last_sent[m] = v
                        self._last_send_t[m] = now
                sent_now[m] = v
            return sent_now

    def bend_enforced(self) -> bool:
        return self.params.bend_stop and not self.unsafe

    def set_bend_stop(self, on: bool) -> None:
        """Bend limit: True = stops the motors like the other limits, False = warning only."""
        with self._lock:
            self.settings["limits"]["bend_stop"] = bool(on)
            self.params = LimitParams.from_settings(self.settings)
            logger.warning("bend limit: %s", "STOPS the motors" if on else "warning only (does not stop the motors)")

    def _watch_bend(self, pos: dict) -> None:
        """Logs once when a section goes past the bend limit; re-armed when it is back below 90%."""
        for b in bend_info(guide_table(pos, dict(self.setup.calibration.gap), self.params), self.params):
            if b.use > 1.0 and b.name not in self._bend_over:
                self._bend_over.add(b.name)
                how = "blocked" if self.bend_enforced() else "warning only, motors not stopped"
                self._alarm(f"bend limit exceeded: {b.name} at {b.use * 100:.0f}% "
                            f"({b.angle_deg:+.1f} deg, radius {b.radius_mm:.0f} mm) - {how}")
            elif b.use < 0.9:
                self._bend_over.discard(b.name)

    def bend_warnings(self, targets: dict[str, float]) -> list[str]:
        """Sections a move to `targets` would take (further) past the bend limit while the limit is
        not enforced (enforced: check_move refuses them instead)."""
        with self._lock:
            if self.bend_enforced():
                return []
            pos = self._positions(self.link.snapshot())
            return motion.bend_overruns(targets, pos, dict(self.setup.calibration.gap), self.params)

    def _check_directions(self, snap, now: float) -> None:
        """The encoder must move the way the motor is driven. Seen on the real limb:
        top_left / bottom_right encoders decreased for both + and - commands."""
        for m in self.motors:
            sent = self._last_sent.get(m, 0.0)
            n = snap.get(m)
            if sent == 0 or n is None or n.encoder is None:
                self._move.pop(m, None)
                continue
            sign = 1.0 if sent > 0 else -1.0
            raw = n.encoder * self.sign[m]
            mv = self._move.get(m)
            if mv is None or mv["sign"] != sign:
                self._move[m] = {"sign": sign, "t0": now, "raw0": None}
                continue
            if mv["raw0"] is None:
                if now - mv["t0"] >= DIR_SKIP_S:
                    mv["raw0"], mv["t1"] = raw, now
                continue
            if now - mv["t1"] < DIR_WINDOW_S:
                continue
            d = raw - mv["raw0"]
            if d * sign < -self.direction_min_move and m not in self._dir_fault:
                self._dir_fault[m] = (f"encoder moved {d:+.3f} while driving {'+' if sign > 0 else '-'}: "
                                      "encoder direction signal or motor direction is faulty (or invert is wrong)")
                self._alarm(f"{m}: {self._dir_fault[m]} - motor blocked")
            # start the next window
            mv["raw0"], mv["t1"] = raw, now

    # ------------------------------------------------------------ status for the GUI
    def status(self) -> SupervisorStatus:
        snap = self.link.snapshot()
        now = self.clock()
        with self._lock:
            pos = self._positions(snap)
            gap = dict(self.setup.calibration.gap)
            constraints = [] if self.unsafe else build_constraints(pos, gap, self.params)
            known = {k: v for k, v in pos.items() if v is not None}
            st = SupervisorStatus(
                estopped=self.estopped,
                unsafe=self.unsafe,
                current_trip=self.current_trip,
                based={s: self.is_based(s) for s in SEGMENTS},
                gap=gap,
                guides=guide_table(pos, gap, self.params),
                bend_stop=self.bend_enforced(),
                alarms=list(self.alarms),
                move={
                    "active": self._mv is not None,
                    "label": self._mv["label"] if self._mv else "",
                    "remaining": self._mv["remaining"] if self._mv else None,
                    "targets": dict(self._mv["targets"]) if self._mv else {},
                    "result": self.move_result,
                },
            )
            for m in self.motors:
                n = snap.get(m)
                ms = MotorStatus(label=m)
                if n is not None:
                    ms.connected = n.addressable
                    ms.raw = n.encoder
                    ms.current = n.current
                    ms.encoder_age = (now - n.encoder_ts) if n.encoder_ts > 0 else None
                ms.pos = pos.get(m)
                ms.wanted = self._wanted.get(m, 0.0)
                ms.sent = self._last_sent.get(m, 0.0)
                ms.reason = self._reasons.get(m, "")
                ms.trip_dir = self._trip_dir.get(m, 0.0)
                ms.baseline = self._baseline.get(m)
                if ms.current is not None and ms.baseline is not None:
                    ms.current_net = ms.current - ms.baseline
                if n is not None and len(n.current_hist) >= 5:
                    ms.current_noise = statistics.pstdev(n.current_hist)
                ms.current_stuck = bool(n.current_stuck) if n is not None else False
                ms.dir_fault = self._dir_fault.get(m, "")
                ms.unsigned = bool(n.encoder_unsigned) if n is not None else False
                if ms.pos is not None:
                    ms.room_up, _ = headroom(m, 1.0, known, constraints)
                    ms.room_down, _ = headroom(m, -1.0, known, constraints)
                st.motors[m] = ms
            st.bend = bend_info(st.guides, self.params)
            st.bend_over = [b for b in st.bend if b.use > 1.0]
            return st
