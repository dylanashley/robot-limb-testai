"""Connection to the robot through the brain package.

RobotLink owns a BrainInterface + BrainBuffer (same wiring as run.py's Brain)
and a pump thread that empties every ESP's data queue into a latest-value store.
FakeLink (fake_link.py) offers the same API for running without hardware.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from queue import Empty

from .sensors import CurrentFilter, EncoderFilter, SensorParams

logger = logging.getLogger("limb_control.link")

CURRENT_HIST = 40  # raw current readings kept per ESP (~2 s at the 50 ms current rate)


@dataclass
class NodeState:
    label: str
    mac: str
    jpeg: bytes | None = None
    image_seq: int = 0
    image_times: deque = field(default_factory=lambda: deque(maxlen=20))
    encoder: float | None = None
    encoder_ts: float = -1.0       # time.monotonic() of last encoder reading
    current: float | None = None
    current_ts: float = -1.0
    version: int | None = None
    capabilities: dict = field(default_factory=dict)
    addressable: bool = False
    first_seen: float = -1.0       # time.monotonic() the ESP was first heard
    encoder_resets: int = 0        # confirmed encoder jumps (ESP reboot / set_encoder)
    encoder_rejected: int = 0      # garbage / unconfirmed readings dropped
    encoder_unsigned: bool = False # direction taken from the drive command (faulty encoder direction channel)
    encoder_hw: float | None = None  # raw reading from the ESP (differs from `encoder` in unsigned mode)
    current_raw: float | None = None
    current_hist: deque = field(default_factory=lambda: deque(maxlen=CURRENT_HIST))  # recent raw readings
    current_stuck: bool = False    # sensor sends a constant value
    current_rejected: int = 0

    @property
    def fps(self) -> float:
        t = list(self.image_times)
        if len(t) < 2 or t[-1] == t[0]:
            return 0.0
        if time.monotonic() - t[-1] > 3.0:
            return 0.0
        return (len(t) - 1) / (t[-1] - t[0])

    def copy(self) -> "NodeState":
        n = NodeState(self.label, self.mac)
        n.__dict__.update(self.__dict__)
        n.image_times = deque(self.image_times, maxlen=20)
        n.current_hist = deque(self.current_hist, maxlen=CURRENT_HIST)
        n.capabilities = dict(self.capabilities)
        return n


class LinkBase:
    """Common API used by the supervisor and GUI."""

    kind = "base"

    def __init__(self, brain_config: dict, sensors: SensorParams | None = None) -> None:
        self.brain_config = brain_config
        self.sensors = sensors or SensorParams()
        self.labels: dict[str, str] = dict(brain_config.get("labels_dict", {}))  # MAC -> label
        self._nodes: dict[str, NodeState] = {}  # label -> state
        self._enc_filters: dict[str, EncoderFilter] = {}
        # Motors whose encoder lost its direction signal (seen on top_left / bottom_right, where the
        # cameras showed the motor reversing but the encoder counting down both ways): their position
        # is integrated as |change of the encoder reading| x direction of the last non-zero command.
        self.unsigned_encoders: set[str] = set()
        self._last_dir: dict[str, float] = {}
        self._unsigned_prev: dict[str, float] = {}
        self._unsigned_pos: dict[str, float] = {}
        self._cur_filters: dict[str, CurrentFilter] = {}
        self._lock = threading.Lock()

    def label_for(self, mac: str) -> str:
        return self.labels.get(mac.upper(), mac.upper())

    def snapshot(self) -> dict[str, NodeState]:
        with self._lock:
            return {k: v.copy() for k, v in self._nodes.items()}

    def _node(self, label: str, mac: str) -> NodeState:
        n = self._nodes.get(label)
        if n is None:
            n = NodeState(label, mac, first_seen=getattr(self, "clock", time.monotonic)())
            self._nodes[label] = n
        return n

    def _warming_up(self, n: NodeState, now: float) -> bool:
        return now - n.first_seen < self.sensors.warmup_s

    def _ingest_encoder(self, n: NodeState, value, now: float, warmup: bool = True) -> None:
        """Call with self._lock held."""
        if warmup and self._warming_up(n, now):
            n.encoder_rejected += 1
            return
        f = self._enc_filters.setdefault(n.label, EncoderFilter(self.sensors))
        accepted, reset = f.feed(value)
        n.encoder_rejected = f.rejected
        if accepted:
            n.encoder_hw = f.last
            n.encoder_unsigned = n.label in self.unsigned_encoders
            if n.encoder_unsigned:
                prev = self._unsigned_prev.get(n.label)
                if prev is None or reset or n.label not in self._unsigned_pos:
                    self._unsigned_pos[n.label] = f.last
                else:
                    step = abs(f.last - prev) * self._last_dir.get(n.label, 0.0)
                    self._unsigned_pos[n.label] += step
                self._unsigned_prev[n.label] = f.last
                n.encoder = self._unsigned_pos[n.label]
            else:
                self._unsigned_prev.pop(n.label, None)
                self._unsigned_pos.pop(n.label, None)
                n.encoder = f.last
            n.encoder_ts = now
            if reset:
                n.encoder_resets += 1
                logger.warning("%s: encoder jumped and stayed at %.3f (ESP reboot or set_encoder?)", n.label, f.last)

    def note_command(self, label: str, value: float) -> None:
        """Remembers the direction of the last non-zero command (used by unsigned encoders;
        kept through a stop so coasting is counted in the right direction)."""
        if value > 0:
            self._last_dir[label] = 1.0
        elif value < 0:
            self._last_dir[label] = -1.0

    def set_unsigned_encoders(self, labels) -> None:
        with self._lock:
            new = set(labels or [])
            if new != self.unsigned_encoders:
                for lbl in new ^ self.unsigned_encoders:
                    self._unsigned_prev.pop(lbl, None)
                    self._unsigned_pos.pop(lbl, None)
                    n = self._nodes.get(lbl)
                    if n is not None:
                        n.encoder_resets += 1  # the position scale changed: un-base that segment
                self.unsigned_encoders = new
                if new:
                    logger.warning("direction from command (faulty encoder direction signal): %s",
                                   ", ".join(sorted(new)))

    def _ingest_current(self, n: NodeState, value, now: float, warmup: bool = True) -> None:
        """Call with self._lock held."""
        if warmup and self._warming_up(n, now):
            n.current_rejected += 1
            return
        f = self._cur_filters.setdefault(n.label, CurrentFilter(self.sensors))
        filtered = f.feed(value)
        n.current_rejected = f.rejected
        if filtered is not None:
            n.current_raw = float(value)
            n.current_hist.append(n.current_raw)
            n.current = filtered
            n.current_ts = now
            if f.stuck and not n.current_stuck:
                logger.warning("%s: current sensor stuck at %.3f; the current trip cannot work for it",
                               n.label, n.current_raw)
            n.current_stuck = f.stuck

    # --- to implement -------------------------------------------------
    def start(self) -> bool:
        raise NotImplementedError

    def stop(self) -> None:
        raise NotImplementedError

    def drive(self, label: str, value: float) -> bool:
        raise NotImplementedError

    def interface(self):
        """Object with the BrainInterface utility methods (set_rates, configure, ...)."""
        raise NotImplementedError


class RobotLink(LinkBase):
    kind = "hardware"

    def __init__(self, brain_config: dict, sensors: SensorParams | None = None) -> None:
        super().__init__(brain_config, sensors)
        self._bi = None
        self._buffer = None
        self._macs: dict[bytes, str] = {}  # MAC bytes -> MAC str
        self._run = False
        self._pump: threading.Thread | None = None
        self._info: threading.Thread | None = None

    def interface(self):
        return self._bi

    def start(self) -> bool:
        from brain import mac2str
        from brain.brain_buffer import BrainBuffer
        from brain.brain_interface import BrainInterface

        self._mac2str = mac2str
        self._buffer = BrainBuffer()
        self._buffer.queue_size = self.brain_config.get("queue_size", 100)
        self._buffer.external_new_mac_callback = self._new_mac
        self._bi = BrainInterface()
        self._bi.config["queue_size"] = self._buffer.queue_size
        self._bi.new_mac_callback = self._buffer.new_mac_callback
        ok = self._bi.initialize(config=self.brain_config)
        if not ok:
            logger.error("BrainInterface failed to initialize (check the port name in brain.yml)")
            self._bi = None
            return False
        self._run = True
        self._pump = threading.Thread(target=self._pump_loop, name="limb-pump", daemon=True)
        self._pump.start()
        self._info = threading.Thread(target=self._info_loop, name="limb-info", daemon=True)
        self._info.start()
        logger.info("Connected on %s port '%s'", self.brain_config["port"]["type"], self.brain_config["port"]["name"])
        return True

    def stop(self) -> None:
        self._run = False
        for t in (self._pump, self._info):
            if t is not None:
                t.join(timeout=2.0)
        if self._bi is not None:
            # brain's stop() signals and joins the per-ESP receiver processes one by one
            # (~1 s each); signalling them all first lets them exit in parallel
            try:
                with self._bi._node_lock:
                    events = [d["event"] for d in self._bi.rcvd_macs.values() if d.get("event") is not None]
                for ev in events:
                    ev.set()
            except Exception as e:
                logger.debug("pre-signalling receivers failed: %s", e)
            try:
                self._bi.stop()
            except Exception as e:  # brain may not shut down cleanly; report and carry on
                logger.warning("Brain interface stop raised: %s", e)
        self._bi = None
        logger.info("Disconnected")

    def _new_mac(self, mac: bytes, queue) -> None:
        mac_str = self._mac2str(mac)
        self._macs[mac] = mac_str
        label = self.label_for(mac_str)
        with self._lock:
            self._node(label, mac_str)
        logger.info("Found ESP %s (%s)", mac_str, label)

    def _pump_loop(self) -> None:
        while self._run:
            got = False
            for mac, queue in list(self._buffer.received_data.items()):
                mac_str = self._macs.get(mac) or self._mac2str(mac)
                label = self.label_for(mac_str)
                while True:
                    try:
                        item = queue.get(block=False)
                    except Empty:
                        break
                    except (OSError, ValueError):
                        break  # queue closed during shutdown
                    got = True
                    self._store(label, mac_str, item)
            # tx results are not used; keep the queue from filling
            try:
                while self._bi is not None and self._bi.tx_result_queue.qsize() > 0:
                    self._bi.tx_result_queue.get(block=False)
            except (Empty, OSError, ValueError, NotImplementedError):
                pass
            if not got:
                time.sleep(0.005)

    def _store(self, label: str, mac: str, item: dict) -> None:
        kind = item.get("label")
        data = item.get("data")
        now = time.monotonic()
        with self._lock:
            n = self._node(label, mac)
            if kind == "IMAGE" and isinstance(data, (bytes, bytearray)):
                n.jpeg = bytes(data)
                n.image_seq += 1
                n.image_times.append(now)
            elif kind == "ENCODER" and data is not None:
                self._ingest_encoder(n, data, now)
            elif kind == "CURRENT" and data is not None:
                self._ingest_current(n, data, now)
            elif kind == "CONFIRMATION":
                logger.debug("%s confirmed command %s", label, data)

    def _info_loop(self) -> None:
        """Copies version/capabilities from the brain's node table once a second."""
        while self._run:
            bi = self._bi
            if bi is not None:
                try:
                    with bi._node_lock:
                        rows = [
                            (lbl, mac, dict(bi.rcvd_macs[mac]["received_data"]))
                            for lbl, mac in bi.label_to_mac.items()
                            if mac in bi.rcvd_macs
                        ]
                    with self._lock:
                        for lbl, mac, rd in rows:
                            n = self._node(lbl, self._mac2str(mac))
                            n.version = rd.get("version")
                            n.capabilities = dict(rd.get("capabilities", {}))
                            n.addressable = bool(rd.get("is_addressable", False))
                except Exception as e:
                    logger.debug("info loop: %s", e)
            time.sleep(1.0)

    def drive(self, label: str, value: float) -> bool:
        if self._bi is None:
            return False
        self.note_command(label, value)
        try:
            ok, _ = self._bi.drive(label, float(value))
        except Exception as e:
            logger.warning("drive %s failed: %s", label, e)
            return False
        return bool(ok)
