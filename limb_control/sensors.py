"""Filtering of raw encoder / current readings from the ESPs (pure logic).

Observed on the real v4 limb (2026-12-03):
- For ~0.6 s after connecting, ESPs send garbage (encoder 100253717.0, current
  ~1.1e6) and then clean values. Handled by a warm-up period and plausibility bounds.
- Current sensors idle at ~14 A (offset; not calibrated) with ~0.1 A noise, and
  one sensor (top_right) was stuck at a constant 19.572. Handled by a median
  filter, idle-baseline-relative tripping (in the supervisor) and stuck detection.
- A real encoder reset (ESP reboot) is a jump that persists; a glitch is not.
  Jumps are accepted only after `confirm` consistent readings.
"""

from __future__ import annotations

import math
import statistics
from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class SensorParams:
    warmup_s: float = 1.0            # ignore encoder/current for this long after an ESP is first heard
    encoder_max_abs: float = 1e6     # readings beyond this are garbage
    encoder_jump: float = 5.0        # a change bigger than this between readings is suspicious
    encoder_confirm: int = 5         # ...and only accepted (as a reset) after this many consistent readings
    encoder_confirm_tol: float = 0.5 # consistency tolerance for those readings
    current_max_abs: float = 1000.0  # current readings beyond this are garbage
    current_median: int = 5          # median filter length
    current_stuck_samples: int = 40  # this many identical readings in a row = stuck sensor

    @classmethod
    def from_settings(cls, settings: dict | None) -> "SensorParams":
        s = (settings or {}).get("sensors") or {}
        kw = {k: type(getattr(cls, k))(v) for k, v in s.items() if k in cls.__dataclass_fields__}
        return cls(**kw)


class EncoderFilter:
    def __init__(self, p: SensorParams) -> None:
        self.p = p
        self.last: float | None = None
        self.candidates: list[float] = []
        self.rejected = 0
        self.resets = 0

    def feed(self, value) -> tuple[bool, bool]:
        """Returns (accepted, was_reset). When accepted, self.last is the new value."""
        try:
            v = float(value)
        except (TypeError, ValueError):
            self.rejected += 1
            return False, False
        if not math.isfinite(v) or abs(v) > self.p.encoder_max_abs:
            self.rejected += 1
            return False, False
        if self.last is None or abs(v - self.last) <= self.p.encoder_jump:
            self.last = v
            self.candidates.clear()
            return True, False
        # suspicious jump: wait for it to persist
        if self.candidates and abs(v - self.candidates[0]) > self.p.encoder_confirm_tol:
            self.rejected += len(self.candidates)
            self.candidates = []
        self.candidates.append(v)
        if len(self.candidates) >= self.p.encoder_confirm:
            self.last = v
            self.candidates.clear()
            self.resets += 1
            return True, True
        return False, False


class CurrentFilter:
    def __init__(self, p: SensorParams) -> None:
        self.p = p
        self.window: deque[float] = deque(maxlen=max(1, p.current_median))
        self.same_count = 0
        self.prev: float | None = None
        self.rejected = 0

    def feed(self, value) -> float | None:
        """Returns the filtered (median) current, or None if the reading was rejected."""
        try:
            v = float(value)
        except (TypeError, ValueError):
            self.rejected += 1
            return None
        if not math.isfinite(v) or abs(v) > self.p.current_max_abs:
            self.rejected += 1
            return None
        self.same_count = self.same_count + 1 if v == self.prev else 0
        self.prev = v
        self.window.append(v)
        return statistics.median(self.window)

    @property
    def stuck(self) -> bool:
        return self.same_count >= self.p.current_stuck_samples
