"""PySide6 control app for one v4 limb at a time."""

from __future__ import annotations

import logging
import time
from functools import partial

# Load Python's expat (and brain, which needs it via prompt_toolkit) BEFORE Qt:
# PySide6 bundles its own libexpat, and if Qt loads first pyexpat fails with
# "undefined symbol: XML_SetAllocTrackerActivationThreshold".
import pyexpat  # noqa: F401
import brain.definitions  # noqa: F401

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QFont, QImage, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QFrame, QGridLayout, QGroupBox,
    QHBoxLayout, QHeaderView, QInputDialog, QLabel, QListWidget, QMainWindow, QMessageBox, QPlainTextEdit, QPushButton,
    QScrollArea, QSizePolicy, QSlider, QSpinBox, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget,
    QToolBar, QVBoxLayout, QWidget,
)

from . import config as cfg
from .config import ALL_MOTORS, GUIDES, SEGMENTS, motor_label, role_of
from .fake_link import FakeLink
from .gamepad import GamepadReader
from .limits import guide_table
from .shape import Geometry
from .shape_widget import LimbView
from .pad_widget import PadWidget
from .teleop import Teleop, TeleopParams, guide_rows
from .link import RobotLink
from .sensors import SensorParams
from .supervisor import Supervisor

logger = logging.getLogger("limb_control.gui")

RED = "#c62828"
ORANGE = "#ef6c00"
GREEN = "#2e7d32"


def fmt(v, nd=1, none="—"):
    return none if v is None else f"{v:.{nd}f}"


# ---------------------------------------------------------------- logging into the GUI
class LogBridge(QObject):
    message = Signal(str, int)


class QtLogHandler(logging.Handler):
    def __init__(self, bridge: LogBridge) -> None:
        super().__init__()
        self.bridge = bridge
        self.setFormatter(logging.Formatter("%(asctime)s %(name)s: %(message)s", "%H:%M:%S"))

    def emit(self, record):
        try:
            self.bridge.message.emit(self.format(record), record.levelno)
        except RuntimeError:
            pass  # window already closed


# ---------------------------------------------------------------- widgets
class CameraTile(QFrame):
    def __init__(self, label: str) -> None:
        super().__init__()
        self.label = label
        self.seq = -1
        self.setFrameShape(QFrame.StyledPanel)
        self.setLineWidth(2)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(2)
        self.title = QLabel(f"<b>{label}</b>")
        self.image = QLabel("no image")
        self.image.setAlignment(Qt.AlignCenter)
        self.image.setMinimumSize(160, 120)
        self.image.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.image.setStyleSheet("background:#111;color:#777")
        self.info1 = QLabel()
        self.info2 = QLabel()
        self.reason = QLabel()
        self.reason.setStyleSheet(f"color:{RED}")
        self.reason.setWordWrap(True)
        for w in (self.info1, self.info2, self.reason):
            w.setFont(QFont("monospace", 8))
        lay.addWidget(self.title)
        lay.addWidget(self.image, 1)
        lay.addWidget(self.info1)
        lay.addWidget(self.info2)
        lay.addWidget(self.reason)
        self._pixmap: QPixmap | None = None

    def set_image(self, jpeg: bytes | None, seq: int) -> None:
        if jpeg is None or seq == self.seq:
            return
        self.seq = seq
        img = QImage.fromData(jpeg)
        if img.isNull():
            return
        self._pixmap = QPixmap.fromImage(img)
        self._rescale()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._rescale()

    def _rescale(self):
        if self._pixmap is not None:
            self.image.setPixmap(self._pixmap.scaled(self.image.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def set_status(self, ms, fps: float) -> None:
        if ms is None:
            self.info1.setText("not in limb")
            return
        conn = ("  dir←cmd" if ms.unsigned else "") + ("" if ms.connected else "  OFFLINE")
        pos = f"pos {fmt(ms.pos):>7}" if ms.pos is not None else "pos  (not based)"
        self.info1.setText(f"{pos}  raw {fmt(ms.raw)}{conn}")
        if ms.current is None:
            cur = "—A"
        elif ms.current_stuck:
            cur = f"{ms.current:.2f}A(STUCK)"
        elif ms.current_net is not None:
            cur = f"{ms.current_net:+.2f}A (raw {ms.current:.1f})"
        else:
            cur = f"raw {ms.current:.2f}A"
        room = ""
        if ms.pos is not None:
            room = f"  ↑{fmt(ms.room_up, 0, '∞')} ↓{fmt(ms.room_down, 0, '∞')}"
        self.info2.setText(f"{cur}  {fps:4.1f}fps  cmd {ms.sent:+.2f}{room}")
        self.reason.setText(ms.dir_fault or ms.reason)
        bad = bool(ms.reason) and not ms.reason.startswith("slow")
        color = RED if (bad or ms.trip_dir or ms.dir_fault) else (GREEN if ms.sent else "#555")
        self.setStyleSheet(f"CameraTile {{ border: 2px solid {color}; }}")


class HoldButton(QPushButton):
    """Moves while held; in latch mode a click toggles it on/off."""

    def __init__(self, text: str, on_start, on_stop, latch_getter) -> None:
        super().__init__(text)
        self.on_start, self.on_stop, self.latch_getter = on_start, on_stop, latch_getter
        self.setAutoRepeat(False)
        self.pressed.connect(self._pressed)
        self.released.connect(self._released)
        self.active = False
        self.setMinimumWidth(70)

    def _pressed(self):
        if self.latch_getter():
            if self.active:
                self.deactivate()
            else:
                self._activate()
        else:
            self._activate()

    def _released(self):
        if not self.latch_getter():
            self.deactivate()

    def _activate(self):
        self.active = True
        self.setStyleSheet(f"background:{GREEN};color:white")
        self.on_start()

    def deactivate(self):
        if self.active:
            self.active = False
            self.setStyleSheet("")
            self.on_stop()


# ---------------------------------------------------------------- main window
class MainWindow(QMainWindow):
    def __init__(self, limb: str | None, simulate: bool) -> None:
        super().__init__()
        self.setWindowTitle("Limb control")
        self.resize(1500, 950)
        self.link = None
        self.sup: Supervisor | None = None
        self.setup: cfg.LimbSetup | None = None
        self.active: dict[str, callable] = {}       # refreshed by the timer (deadman feed)
        self.buttons: list[HoldButton] = []
        self.tiles: dict[str, CameraTile] = {}
        self.drive_labels: dict[str, QLabel] = {}
        self._rates_sent: set[str] = set()
        self._targets_filled = False
        settings = cfg.load_settings()
        self.teleop = Teleop(TeleopParams.from_settings(settings))
        self.pad_reader: GamepadReader | None = None
        self._pad_connected = False
        self._teleop_msg = ""

        self._build_toolbar(simulate)
        self._build_body()
        self._build_shortcuts()

        self.bridge = LogBridge()
        self.bridge.message.connect(self._append_log)
        self._log_handler = QtLogHandler(self.bridge)
        for name in ("limb_control", "brain"):
            lg = logging.getLogger(name)
            lg.addHandler(self._log_handler)
            if lg.level == logging.NOTSET or lg.level > logging.INFO:
                lg.setLevel(logging.INFO)

        if settings["gamepad"].get("enabled", True):
            self.pad_reader = GamepadReader(settings["gamepad"].get("device", "/dev/input/js0"))
            self.pad_reader.start()
        else:
            self.pad_check.setChecked(False)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(100)
        self.slow_timer = QTimer(self)
        self.slow_timer.timeout.connect(self._slow_tick)
        self.slow_timer.start(1000)

        limbs = cfg.list_limbs()
        if limb is None and limbs:
            limb = limbs[0]
        if limb is not None:
            idx = self.limb_combo.findText(limb)
            if idx >= 0:
                self.limb_combo.setCurrentIndex(idx)
            self.connect_limb(limb)

    # ------------------------------------------------------------ layout
    def _build_toolbar(self, simulate: bool) -> None:
        tb = QToolBar("main")
        tb.setMovable(False)
        self.addToolBar(tb)
        tb.addWidget(QLabel(" Limb: "))
        self.limb_combo = QComboBox()
        self.limb_combo.addItems(cfg.list_limbs())
        tb.addWidget(self.limb_combo)
        self.sim_check = QCheckBox("Simulate")
        self.sim_check.setChecked(simulate)
        tb.addWidget(self.sim_check)
        btn = QPushButton("Connect / reconnect")
        btn.clicked.connect(lambda: self.connect_limb(self.limb_combo.currentText()))
        tb.addWidget(btn)
        tb.addSeparator()
        tb.addWidget(QLabel(" Speed: "))
        self.speed = QSlider(Qt.Horizontal)
        self.speed.setRange(1, 100)
        self.speed.setFixedWidth(160)
        self.speed_label = QLabel()
        self.speed.valueChanged.connect(lambda v: self.speed_label.setText(f"{v:3d}% "))
        self.speed.setValue(30)
        tb.addWidget(self.speed)
        tb.addWidget(self.speed_label)
        self.latch = QCheckBox("Latch buttons")
        self.latch.setToolTip("Off: motors move while a button is held.\nOn: click to start, click again to stop.")
        self.latch.toggled.connect(lambda _: self.release_all())
        tb.addWidget(self.latch)
        tb.addSeparator()
        self.trip_check = QCheckBox("Current trip")
        self.trip_check.setChecked(True)
        self.trip_check.toggled.connect(lambda on: self.sup and self.sup.set_current_trip(on))
        tb.addWidget(self.trip_check)
        self.unsafe_btn = QPushButton("Unsafe mode (no limits)")
        self.unsafe_btn.setCheckable(True)
        self.unsafe_btn.clicked.connect(self._toggle_unsafe)
        tb.addWidget(self.unsafe_btn)
        self.bend_btn = QPushButton("Bend limit: WARN")
        self.bend_btn.setCheckable(True)
        self.bend_btn.setToolTip("WARN: a bend past the bend limit only warns (banner, log, Shape tab).\n"
                                 "STOP: the bend limit stops the motors like the other limits.")
        self.bend_btn.clicked.connect(lambda on: self._set_bend_stop(on))
        tb.addWidget(self.bend_btn)
        tb.addSeparator()
        self.pad_check = QCheckBox("Controller")
        self.pad_check.setChecked(True)
        self.pad_check.setToolTip("Use the gamepad (Start = arm, Back = disarm, B = STOP)")
        self.pad_check.toggled.connect(self._toggle_pad)
        tb.addWidget(self.pad_check)
        self.pad_btn = QPushButton("not connected")
        self.pad_btn.setFlat(True)
        self.pad_btn.setToolTip("Show the controller button guide")
        self.pad_btn.clicked.connect(lambda: self.tabs.setCurrentWidget(self.controller_scroll))
        tb.addWidget(self.pad_btn)
        tb.addSeparator()
        self.stop_btn = QPushButton("STOP  (Esc / Space)")
        self.stop_btn.setStyleSheet(f"background:{RED};color:white;font-weight:bold;padding:6px 18px")
        self.stop_btn.clicked.connect(self.estop)
        tb.addWidget(self.stop_btn)
        self.resume_btn = QPushButton("Resume")
        self.resume_btn.clicked.connect(self.resume)
        self.resume_btn.setEnabled(False)
        tb.addWidget(self.resume_btn)

    def _build_body(self) -> None:
        central = QWidget()
        outer = QVBoxLayout(central)
        outer.setContentsMargins(4, 4, 4, 4)
        self.banner = QLabel()
        self.banner.setWordWrap(True)
        self.banner.setStyleSheet("padding:4px;font-weight:bold")
        outer.addWidget(self.banner)

        split = QSplitter(Qt.Horizontal)
        cams = QWidget()
        self.cam_grid = QGridLayout(cams)
        self.cam_grid.setSpacing(4)
        split.addWidget(cams)

        self.tabs = QTabWidget()
        self.drive_tab = QWidget()
        self.groups_tab = QWidget()
        self.tabs.addTab(self._scroll(self.drive_tab), "Drive")
        self.tabs.addTab(self._scroll(self.groups_tab), "Groups")
        self.tabs.addTab(self._scroll(self._build_position_tab()), "Position")
        self.shape_scroll = self._scroll(self._build_shape_tab())
        self.tabs.addTab(self.shape_scroll, "Shape")
        self.controller_scroll = self._scroll(self._build_controller_tab())
        self.tabs.addTab(self.controller_scroll, "Controller")
        self.tabs.addTab(self._scroll(self._build_calibrate_tab()), "Calibrate")
        self.tabs.addTab(self._scroll(self._build_utilities_tab()), "Utilities")
        self.tabs.addTab(self._build_files_tab(), "Files")
        split.addWidget(self.tabs)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)

        vsplit = QSplitter(Qt.Vertical)
        vsplit.addWidget(split)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(2000)
        self.log_view.setFont(QFont("monospace", 8))
        vsplit.addWidget(self.log_view)
        vsplit.setStretchFactor(0, 5)
        vsplit.setStretchFactor(1, 1)
        outer.addWidget(vsplit, 1)
        self.setCentralWidget(central)

    @staticmethod
    def _scroll(w: QWidget) -> QScrollArea:
        sa = QScrollArea()
        sa.setWidget(w)
        sa.setWidgetResizable(True)
        return sa

    def _build_shortcuts(self) -> None:
        for key in (Qt.Key_Escape, Qt.Key_Space):
            sc = QShortcut(QKeySequence(key), self)
            sc.setContext(Qt.WindowShortcut)  # text editors keep Space for typing
            sc.activated.connect(self.estop)

    # ------------------------------------------------------------ per-limb widgets
    def _clear_layout(self, layout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)  # detach now; deleteLater alone leaves it drawn until the event loop runs
                w.deleteLater()
            elif item.layout():
                self._clear_layout(item.layout())

    def _build_limb_widgets(self) -> None:
        self.buttons.clear()
        self.active.clear()
        self._clear_layout(self.cam_grid)
        self.tiles.clear()
        for r, seg in enumerate(("top", "bottom")):
            for c, g in enumerate(GUIDES):
                lbl = motor_label(seg, g)
                if lbl in self.setup.motors:
                    tile = CameraTile(lbl)
                    self.tiles[lbl] = tile
                    self.cam_grid.addWidget(tile, r, c)
        # other labels in the labels file (cameras without a motor role)
        extra = self.setup.unknown_labels
        for i, lbl in enumerate(extra):
            tile = CameraTile(lbl)
            self.tiles[lbl] = tile
            self.cam_grid.addWidget(tile, 2 + i // 4, i % 4)

        # drive tab
        if self.drive_tab.layout() is None:
            QVBoxLayout(self.drive_tab)
        self._clear_layout(self.drive_tab.layout())
        dl = self.drive_tab.layout()
        hint = QLabel("Hold a button to move one motor. <b>+</b> = toward the tip, <b>−</b> = toward the base.")
        hint.setWordWrap(True)
        dl.addWidget(hint)
        self.drive_labels.clear()
        for seg in ("top", "bottom"):
            box = QGroupBox(f"{seg} segment")
            grid = QGridLayout(box)
            for r, g in enumerate(GUIDES):
                lbl = motor_label(seg, g)
                if lbl not in self.setup.motors:
                    continue
                grid.addWidget(QLabel(lbl), r, 0)
                grid.addWidget(self._motor_button(lbl, -1, "− base"), r, 1)
                grid.addWidget(self._motor_button(lbl, +1, "+ tip"), r, 2)
                st = QLabel()
                st.setFont(QFont("monospace", 8))
                self.drive_labels[lbl] = st
                grid.addWidget(st, r, 3)
            grid.setColumnStretch(3, 1)
            dl.addWidget(box)
        dl.addStretch(1)

        # groups tab
        if self.groups_tab.layout() is None:
            QVBoxLayout(self.groups_tab)
        self._clear_layout(self.groups_tab.layout())
        gl = self.groups_tab.layout()
        hint = QLabel(
            "Groups from this limb's <i>commands.yml</i> (same as <tt>group …</tt> in the brain CLI). "
            "Motors under '+' get the speed, motors under '−' get the opposite. Edit them in the Files tab."
        )
        hint.setWordWrap(True)
        gl.addWidget(hint)
        entries = self.sup.mixer.entries()
        if not entries:
            gl.addWidget(QLabel("No groups defined."))
        grid = QGridLayout()
        for r, (g, s, c) in enumerate(entries):
            motors = self.sup.mixer.motors_in(g, s, c)
            desc = ", ".join(("" if v > 0 else "−") + k for k, v in motors.items())
            grid.addWidget(QLabel(f"<b>{g} / {s} / {c}</b>"), r, 0)
            grid.addWidget(self._group_button(g, s, c, -1, "−"), r, 1)
            grid.addWidget(self._group_button(g, s, c, +1, "+"), r, 2)
            d = QLabel(desc)
            d.setWordWrap(True)
            grid.addWidget(d, r, 3)
        grid.setColumnStretch(3, 1)
        gl.addLayout(grid)
        gl.addStretch(1)

        # utilities target list
        self.target_combo.clear()
        self.target_combo.addItem("(all)")
        self.target_combo.addItems(sorted(set(self.setup.labels.values())))
        self._load_file_into_editor()

    def _speed(self) -> float:
        return self.speed.value() / 100.0

    def _motor_button(self, label: str, sign: int, text: str) -> HoldButton:
        key = f"m:{label}:{sign}"

        def start():
            for b in self.buttons:  # the opposite button of the same motor
                if b is not btn and getattr(b, "motor", None) == label:
                    b.deactivate()
            self.active[key] = lambda: self.sup.set_motor(label, sign * self._speed())
            self.active[key]()

        def stop():
            self.active.pop(key, None)
            if self.sup:
                self.sup.set_motor(label, 0.0)

        btn = HoldButton(text, start, stop, self.latch.isChecked)
        btn.motor = label
        self.buttons.append(btn)
        return btn

    def _group_button(self, g, s, c, sign, text) -> HoldButton:
        key = f"g:{g}:{s}:{c}:{sign}"

        def start():
            for b in self.buttons:
                if b is not btn and getattr(b, "group", None) == (g, s, c):
                    b.deactivate()
            self.active[key] = lambda: self.sup.set_group(g, s, c, sign * self._speed())
            self.active[key]()

        def stop():
            self.active.pop(key, None)
            if self.sup:
                self.sup.set_group(g, s, c, 0.0)

        btn = HoldButton(text, start, stop, self.latch.isChecked)
        btn.group = (g, s, c)
        self.buttons.append(btn)
        return btn

    # ------------------------------------------------------------ controller tab
    def _build_controller_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        self.pad_status = _wrapped("")
        lay.addWidget(self.pad_status)
        self.pad_widget = PadWidget()
        lay.addWidget(self.pad_widget, 1)
        b = QPushButton("Open large guide…")
        b.setToolTip("The same drawing in its own window (keep it open next to the app)")
        b.clicked.connect(self._open_pad_window)
        lay.addWidget(b, 0, Qt.AlignLeft)
        lay.addWidget(_wrapped(
            "<b>Start</b> = arm (also Resumes after a STOP), <b>Back</b> = disarm, <b>B</b> = STOP (works even "
            "when disarmed). Arming needs the sticks centred and the bumpers/triggers released. The controller is "
            "disarmed at start-up, after STOP, and whenever it disconnects. <b>Keep the Mode LED off</b>: Mode "
            "swaps the left stick and the D-pad inside the controller and the PC cannot see it (the app disarms if "
            "it notices). Moving the X/D switch on the back reconnects the controller; on D the triggers are "
            "on/off, on X they are analog. Bends and slides go through all limits and the 30% minimum speed; "
            "stick deflection scales between the minimum and the speed slider."))
        tbl = QTableWidget(0, 2)
        tbl.setHorizontalHeaderLabels(["control", "action"])
        tbl.verticalHeader().setVisible(False)
        tbl.setEditTriggers(QTableWidget.NoEditTriggers)
        rows = guide_rows()
        tbl.setRowCount(len(rows))
        for r, (ctl, text) in enumerate(rows):
            tbl.setItem(r, 0, QTableWidgetItem(ctl))
            tbl.setItem(r, 1, QTableWidgetItem(text))
        tbl.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        tbl.horizontalHeader().setStretchLastSection(True)
        tbl.setMinimumHeight(330)
        lay.addWidget(tbl)
        self.pad_invert_label = _wrapped("")
        lay.addWidget(self.pad_invert_label)
        return w

    # ------------------------------------------------------------ shape tab
    def _build_shape_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        self.shape_status = _wrapped("")
        lay.addWidget(self.shape_status)
        self.limb_view = LimbView()
        self.limb_view.setMinimumHeight(420)
        lay.addWidget(self.limb_view, 1)
        row = QHBoxLayout()
        self.bend_check2 = QCheckBox("Bend limit stops the motors (off: warning only)")
        self.bend_check2.toggled.connect(self._set_bend_stop)
        row.addWidget(self.bend_check2)
        b = QPushButton("Open in window…")
        b.setToolTip("The same drawing in its own window (keep it next to the cameras)")
        b.clicked.connect(self._open_shape_window)
        row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        self.shape_table = QTableWidget(6, 4)
        self.shape_table.setHorizontalHeaderLabels(["length / pos.", "up/down", "left/right", "radius"])
        self.shape_table.setVerticalHeaderLabels(
            ["top-tip", "top segment", "bottom-top", "bottom segment", "base-bottom", "tip"])
        self.shape_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.shape_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.shape_table.setMinimumHeight(220)
        lay.addWidget(self.shape_table)
        lay.addWidget(_wrapped(
            "Side views of the two guide planes, base at the bottom. Each section between the plates is drawn as an "
            "arc from its guide lengths; its colour shows how much of the bend limit it uses (green under 50%, "
            "orange under 90%, red above). A dashed outline shows the target of a running position move. "
            "Lengths are guide material (encoder units): the guides compress, so real plate distances can be "
            "shorter. Bending a section needs length: slide a segment off its stop before bending next to it."))
        return w

    def _open_shape_window(self):
        if getattr(self, "shape_window", None) is None:
            self.shape_window = LimbView()
            self.shape_window.setWindowTitle("Limb shape")
            self.shape_window.setParent(self, Qt.Window)
            self.shape_window.resize(800, 620)
        self.shape_window.show()
        self.shape_window.raise_()

    def _set_bend_stop(self, on: bool):
        on = bool(on)
        if self.sup is not None:
            self.sup.set_bend_stop(on)
        elif self.setup is not None:
            self.setup.settings["limits"]["bend_stop"] = on
        self._sync_bend_ui()

    def _sync_bend_ui(self):
        on = bool(self.setup.settings["limits"].get("bend_stop", False)) if self.setup else False
        for cb in (self.bend_check, self.bend_check2, self.bend_btn):
            cb.blockSignals(True)
            cb.setChecked(on)
            cb.blockSignals(False)
        self.bend_btn.setText("Bend limit: STOP" if on else "Bend limit: WARN")
        self.bend_btn.setStyleSheet("" if on else f"color:{ORANGE};font-weight:bold")

    def _update_shape(self, st):
        visible = [v for v in (self.limb_view, getattr(self, "shape_window", None)) if v is not None and v.isVisible()]
        if not visible:
            return
        geom = Geometry.from_settings(self.setup.settings)
        target = None
        if st.move.get("active") and st.move.get("targets"):
            pos = {m: ms.pos for m, ms in st.motors.items()}
            pos.update(st.move["targets"])
            target = guide_table(pos, st.gap, self.sup.params)
        for v in visible:
            v.set_data(st.guides, st.bend, geom, st.gap, target, st.bend_stop)
        if not any(v is self.limb_view for v in visible):
            return
        sh = self.limb_view.shape
        over = ", ".join(f"{b.name} {b.use * 100:.0f}%" for b in st.bend_over)
        if over:
            how = "the motors are stopped there" if st.bend_stop else "warning only, the motors are NOT stopped"
            self.shape_status.setText(f"<span style='color:{RED}'><b>Past the bend limit:</b> {_html(over)} "
                                      f"({how})</span>")
        elif sh is not None and not sh.complete:
            self.shape_status.setText(f"<span style='color:{ORANGE}'>Shape incomplete: {_html(sh.reason)}</span>")
        else:
            lim = self.setup.settings["limits"]
            self.shape_status.setText(f"Bend limit: radius ≥ {float(lim['bend_radius_mm']):g} mm "
                                      f"({'stops the motors' if st.bend_stop else 'warning only'}).")
        use = {(b.section, b.pair): b for b in st.bend}
        rows = {}
        for sec in ("base-bottom", "bottom-top", "top-tip"):
            info = sh.sections.get(sec) if sh else None
            if info is None:
                rows[sec] = ["—", "", "", ""]
                continue
            cells = [f"{info['length_mm']:.1f} mm"]
            for pair in ("up/down", "left/right"):
                b = use.get((sec, pair))
                cells.append("" if b is None else f"{b.angle_deg:+.1f}°  ({b.use * 100:.0f}%)")
            r = info["radius_mm"]
            cells.append("straight" if r == float("inf") else f"{r:.0f} mm")
            rows[sec] = cells
        for seg in ("bottom", "top"):
            p = sh.segment_pos.get(seg) if sh else None
            tilts = []
            for pl in ("up/down", "left/right"):
                pieces = [x for x in sh.planes[pl].pieces if x.name == seg] if sh else []
                tilts.append(f"tilt {pieces[0].heading_deg:+.1f}°" if pieces else "")
            rows[f"{seg} segment"] = [("—" if p is None else f"at {p:+.1f}"), *tilts, ""]
        tips = [sh.planes[pl].tip if sh else None for pl in ("up/down", "left/right")]
        rows["tip"] = ["", *[("" if t is None else f"{t[0]:+.0f} mm, {t[2]:+.1f}°") for t in tips], ""]
        for r, key in enumerate(["top-tip", "top segment", "bottom-top", "bottom segment", "base-bottom", "tip"]):
            for c, text in enumerate(rows[key]):
                item = self.shape_table.item(r, c)
                if item is None:
                    item = QTableWidgetItem()
                    self.shape_table.setItem(r, c, item)
                item.setText(text)

    def _open_pad_window(self):
        if getattr(self, "pad_window", None) is None:
            self.pad_window = PadWidget()
            self.pad_window.setWindowTitle("Controller guide")
            self.pad_window.setWindowFlag(Qt.Window, True)
            self.pad_window.setParent(self, Qt.Window)
            self.pad_window.resize(1100, 520)
        self.pad_window.show()
        self.pad_window.raise_()

    def _toggle_pad(self, on: bool):
        if not on:
            if self.teleop.disarm("controller switched off in the app"):
                self._pad_action("disarm")
            if self.sup:
                self.sup.set_teleop({})
        elif self.pad_reader is None:
            settings = self.setup.settings if self.setup else cfg.load_settings()
            self.pad_reader = GamepadReader(settings["gamepad"].get("device", "/dev/input/js0"))
            self.pad_reader.start()

    def _pad_action(self, action: str):
        r = self.pad_reader
        if action == "estop":
            self.estop()
            if r:
                r.rumble(450, 1.0)
        elif action == "arm":
            if self.sup and self.sup.estopped:
                self.resume()
            logger.info("controller armed")
            if r:
                r.rumble(250, 1.0)
        elif action == "disarm":
            logger.info("controller disarmed")
            if r:
                r.rumble(160, 1.0, repeat=2)
        elif action == "refused":
            if r:
                r.rumble(110, 1.0, repeat=3)
        elif action in ("straighten bottom", "straighten top") and self.sup:
            self._pos_cmd(self.sup.straighten, action.split()[1])
        elif action == "spread" and self.sup:
            self._pos_cmd(self.sup.spread_evenly)
        elif action in ("speed+", "speed-"):
            step = self.teleop.p.speed_step
            self.speed.setValue(self.speed.value() + (step if action == "speed+" else -step))

    def _tick_pad(self):
        if self.pad_reader is None:
            self.pad_btn.setText("Controller: off")
            return
        connected, pad, edges = self.pad_reader.poll()
        if not self.pad_check.isChecked():
            self.pad_widget.set_state(pad, False, connected)
            self.pad_btn.setText("Controller: off")
            return
        mx = float(self.setup.settings["speed"]["max"]) if self.setup else 1.0
        mn = float(self.setup.settings["speed"].get("min", 0.0)) / (mx or 1.0) if self.setup else 0.0
        speeds, actions = self.teleop.update(pad, edges, time.monotonic(), self._speed(), mn, connected)
        for a in actions:
            self._pad_action(a)
        if self.sup:
            self.sup.set_teleop(speeds)
        if self.teleop.message != self._teleop_msg:
            self._teleop_msg = self.teleop.message
            if self._teleop_msg:
                (logger.warning if "Mode LED" in self._teleop_msg or "not armed" in self._teleop_msg
                 else logger.info)("controller: %s", self._teleop_msg)
        armed = self.teleop.armed
        self.pad_widget.set_state(pad, armed, connected)
        if getattr(self, "pad_window", None) is not None and self.pad_window.isVisible():
            self.pad_window.set_state(pad, armed, connected)
        mode = self.pad_reader.layout.name if (connected and self.pad_reader.layout) else ""
        if not connected:
            text, color = "Controller: not connected", "#9e9e9e"
        elif armed:
            text, color = "Controller: ARMED", GREEN
        else:
            text, color = "Controller: disarmed (Start)", ORANGE
        self.pad_btn.setText(text)
        self.pad_btn.setStyleSheet(f"color:{color};font-weight:bold")
        status = (f"<b>{_html(self.pad_reader.name)}</b>, mode {mode}" if connected else
                  f"No controller at {self.pad_reader.device} (plug in the receiver; it reconnects by itself)")
        if self.teleop.mode_swap:
            status += f"<br><span style='color:{RED}'><b>Mode LED seems ON</b>: press Mode to turn it off, then Start</span>"
        if self._teleop_msg:
            status += f"<br>last: {_html(self._teleop_msg)}"
        self.pad_status.setText(status)
        inv = [k for k, v in self.teleop.p.invert.items() if v]
        self.pad_invert_label.setText("Inverted stick axes (limb.yml gamepad.invert): " + (", ".join(inv) or "none"))

    # ------------------------------------------------------------ position tab
    def _build_position_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        self.pos_ready_label = _wrapped("")
        lay.addWidget(self.pos_ready_label)
        row = QHBoxLayout()
        self.move_label = _wrapped("")
        self.move_label.setFont(QFont("monospace", 9))
        row.addWidget(self.move_label, 1)
        b = QPushButton("Abort move")
        b.setStyleSheet(f"background:{ORANGE};color:white")
        b.clicked.connect(lambda: self.sup and self.sup.abort_move("aborted by user"))
        row.addWidget(b)
        lay.addLayout(row)

        box = QGroupBox("Commands (toolbar speed; refused if a target is outside the limits)")
        g = QGridLayout(box)
        g.addWidget(QLabel("Segment"), 0, 0)
        self.seg_combo = QComboBox()
        self.seg_combo.addItems(["bottom", "top", "both"])
        g.addWidget(self.seg_combo, 0, 1)
        g.addWidget(QLabel("Step"), 0, 2)
        self.step_combo = QComboBox()
        self.step_combo.addItems(["0.05", "0.1", "0.25", "0.5", "1.0", "2.0"])
        self.step_combo.setCurrentText("0.1")
        g.addWidget(self.step_combo, 0, 3)

        def btn(text, fn, tip=""):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(fn)
            return b

        g.addWidget(btn("Straighten", lambda: self._pos_cmd(self.sup.straighten, self._seg()),
                        "All 4 motors of the segment to their average position (no tilt, same place)."), 1, 0, 1, 2)
        g.addWidget(btn("Spread evenly (middle)…", self._spread_evenly,
                        "Both segments straight, with base-bottom, bottom-top and top-tip sections equal."), 1, 2, 1, 2)
        for r, (axis, a, b_) in enumerate((("up/down", "up", "down"), ("left/right", "left", "right")), start=2):
            g.addWidget(QLabel(f"Bend {axis}"), r, 0)
            g.addWidget(btn(f"{a} −  {b_} +", partial(self._bend, axis, -1),
                            f"{a} motor − step, {b_} motor + step"), r, 1)
            g.addWidget(btn(f"{a} +  {b_} −", partial(self._bend, axis, +1),
                            f"{a} motor + step, {b_} motor − step"), r, 2)
        g.addWidget(QLabel("Slide"), 4, 0)
        g.addWidget(btn("− toward base", partial(self._slide, -1)), 4, 1)
        g.addWidget(btn("+ toward tip", partial(self._slide, +1)), 4, 2)
        lay.addWidget(box)

        box = QGroupBox("Target positions (based units, + toward the tip)")
        v = QVBoxLayout(box)
        self.pos_table = QTableWidget(len(ALL_MOTORS), 6)
        self.pos_table.setHorizontalHeaderLabels(["motor", "now", "target", "Δ", "step", ""])
        self.pos_table.verticalHeader().setVisible(False)
        self.pos_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.target_spins: dict[str, QDoubleSpinBox] = {}
        for r, m in enumerate(ALL_MOTORS):
            self.pos_table.setItem(r, 0, QTableWidgetItem(m))
            self.pos_table.setItem(r, 1, QTableWidgetItem("—"))
            sb = QDoubleSpinBox()
            sb.setRange(-1000.0, 1000.0)
            sb.setDecimals(3)
            sb.setSingleStep(0.05)
            sb.setKeyboardTracking(False)
            self.target_spins[m] = sb
            self.pos_table.setCellWidget(r, 2, sb)
            self.pos_table.setItem(r, 3, QTableWidgetItem(""))
            self.pos_table.setCellWidget(r, 4, btn("−", partial(self._step, m, -1)))
            self.pos_table.setCellWidget(r, 5, btn("+", partial(self._step, m, +1)))
        self.pos_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.pos_table.setMinimumHeight(290)
        v.addWidget(self.pos_table)
        row = QHBoxLayout()
        row.addWidget(btn("Fill from current", self._fill_targets_from_current))
        row.addWidget(btn("Check", self._check_targets))
        b = btn("Go…", self._go_targets)
        b.setStyleSheet(f"background:{GREEN};color:white;font-weight:bold")
        row.addWidget(b)
        row.addStretch(1)
        v.addLayout(row)
        lay.addWidget(box)

        box = QGroupBox("Saved poses (poses.yml of this limb)")
        h = QHBoxLayout(box)
        self.pose_list = QListWidget()
        self.pose_list.setMaximumHeight(130)
        h.addWidget(self.pose_list, 1)
        col = QVBoxLayout()
        col.addWidget(btn("Save current as…", self._save_pose))
        col.addWidget(btn("Load into targets", self._load_pose))
        col.addWidget(btn("Go to…", self._goto_pose))
        col.addWidget(btn("Delete", self._delete_pose))
        col.addStretch(1)
        h.addLayout(col)
        lay.addWidget(box)
        lay.addStretch(1)
        return w

    def _seg(self) -> str:
        return self.seg_combo.currentText()

    def _step_size(self) -> float:
        return float(self.step_combo.currentText())

    def _pos_cmd(self, fn, *args) -> bool:
        """Runs a supervisor position command (fn(*args, speed)) and shows the result."""
        if self.sup is None:
            return False
        ok, msg = fn(*args, self._speed())
        if ok:
            self._set_targets(self.sup.last_targets)
        else:
            logger.warning(msg)
            self.move_label.setText(f"<span style='color:{RED}'>{_html(msg)}</span>")
            # keep the refusal visible until the next move (the tick would show the last move's result)
            self._refused_at = self.sup.move_result
        return ok

    def _bend(self, axis: str, sign: int):
        self._pos_cmd(self.sup.bend, self._seg(), axis, sign * self._step_size())

    def _slide(self, sign: int):
        self._pos_cmd(self.sup.slide, self._seg(), sign * self._step_size())

    def _step(self, label: str, sign: int):
        if self.sup is None or label not in self.sup.motors:
            return
        self._pos_cmd(self.sup.step_motor, label, sign * self._step_size())

    def _spread_evenly(self):
        if self.sup is None:
            return
        ok, msg = self.sup.position_ready()
        if not ok:
            self._pos_cmd(lambda speed: (False, f"spread evenly: {msg}"))
            return
        from .motion import spread_evenly
        if self._confirm_move("Spread evenly", spread_evenly(dict(self.sup.setup.calibration.gap))):
            self._pos_cmd(self.sup.spread_evenly)

    def _set_targets(self, targets: dict):
        pos = self.sup.positions() if self.sup else {}
        for m, sb in self.target_spins.items():
            v = targets.get(m, pos.get(m))
            if v is not None:
                sb.blockSignals(True)
                sb.setValue(float(v))
                sb.blockSignals(False)
        self._targets_filled = True

    def _fill_targets_from_current(self):
        if self.sup is None:
            return
        pos = self.sup.positions()
        if any(pos.get(m) is None for m in self.sup.motors):
            QMessageBox.information(self, "Targets", "Base both segments first.")
            return
        self._set_targets(pos)

    def _table_targets(self) -> dict | None:
        if self.sup is None:
            return None
        if not self._targets_filled:
            QMessageBox.information(self, "Targets", "Fill the targets first (Fill from current, a pose or a command).")
            return None
        return {m: self.target_spins[m].value() for m in self.sup.motors}

    def _check_targets(self):
        t = self._table_targets()
        if t is None:
            return
        ok, msg = self.sup.check_move(t)
        (QMessageBox.information if ok else QMessageBox.warning)(
            self, "Check", "Targets are inside all limits." if ok else msg)

    def _confirm_move(self, title: str, targets: dict) -> bool:
        pos = self.sup.positions()
        lines = []
        for m, t in targets.items():
            p = pos.get(m)
            d = "?" if p is None else f"{t - p:+.3f}"
            if p is None or abs(t - p) > 1e-3:
                lines.append(f"{m:<13} {fmt(p, 3):>9} → {t:9.3f}   ({d})")
        if not lines:
            lines = ["(already there)"]
        warn = self.sup.bend_warnings(targets)
        box = QMessageBox(self)
        box.setWindowTitle(title)
        box.setText(f"Move at {self.speed.value()}% speed?")
        extra = ""
        if warn:
            box.setIcon(QMessageBox.Warning)
            extra = (f"<p style='color:{RED}'><b>Past the bend limit (warning only, the move is not stopped):</b><br>"
                     + "<br>".join(_html(x) for x in warn) + "</p>")
        box.setInformativeText("<pre>" + _html("\n".join(lines)) + "</pre>" + extra)
        box.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
        box.setDefaultButton(QMessageBox.No)
        return box.exec() == QMessageBox.Yes

    def _go_targets(self):
        t = self._table_targets()
        if t is None:
            return
        ok, msg = self.sup.check_move(t)
        if not ok:
            QMessageBox.warning(self, "Go", msg)
            return
        if self._confirm_move("Go to targets", t):
            self._pos_cmd(lambda speed: self.sup.start_move(t, "go to targets", speed))

    def _poses(self) -> dict:
        return cfg.load_poses(self.setup.files.poses) if self.setup else {}

    def _refresh_poses(self):
        self.pose_list.clear()
        self.pose_list.addItems(list(self._poses()))

    def _selected_pose(self):
        item = self.pose_list.currentItem()
        if item is None:
            QMessageBox.information(self, "Poses", "Select a pose first.")
            return None, None
        return item.text(), self._poses().get(item.text())

    def _save_pose(self):
        if self.sup is None:
            return
        pos = self.sup.positions()
        if any(pos.get(m) is None for m in self.sup.motors):
            QMessageBox.information(self, "Poses", "Base both segments first.")
            return
        name, ok = QInputDialog.getText(self, "Save pose", "Name:")
        if not ok or not name.strip():
            return
        poses = self._poses()
        if name in poses and QMessageBox.question(self, "Save pose", f"Replace '{name}'?") != QMessageBox.Yes:
            return
        poses[name.strip()] = {m: pos[m] for m in self.sup.motors}
        cfg.save_poses(self.setup.files.poses, poses)
        self._refresh_poses()
        logger.info("pose '%s' saved", name.strip())

    def _load_pose(self):
        name, pose = self._selected_pose()
        if pose is not None:
            self._set_targets(pose)

    def _goto_pose(self):
        name, pose = self._selected_pose()
        if pose is None or self.sup is None:
            return
        pose = {m: v for m, v in pose.items() if m in self.sup.motors}
        ok, msg = self.sup.check_move(pose)
        if not ok:
            QMessageBox.warning(self, "Go to pose", msg)
            return
        if self._confirm_move(f"Go to pose '{name}'", pose):
            self._set_targets(pose)
            self._pos_cmd(lambda speed: self.sup.start_move(pose, f"pose {name}", speed))

    def _delete_pose(self):
        name, pose = self._selected_pose()
        if pose is None:
            return
        if QMessageBox.question(self, "Delete pose", f"Delete '{name}'?") == QMessageBox.Yes:
            poses = self._poses()
            poses.pop(name, None)
            cfg.save_poses(self.setup.files.poses, poses)
            self._refresh_poses()

    def _update_position(self, st):
        ok, msg = self.sup.position_ready()
        self.pos_ready_label.setText(
            "<span style='color:green'>Position commands ready.</span>" if ok else
            f"<span style='color:{ORANGE}'><b>Position commands need both segments based and Mark touching:</b> "
            f"{_html(msg)}</span>")
        mv = st.move
        refused = getattr(self, "_refused_at", None)
        if mv["active"]:
            self._refused_at = None
            self.move_label.setText(f"<b>moving:</b> {_html(mv['label'])}, {mv['remaining']:.3f} to go")
        elif refused is not None and mv["result"] == refused:
            pass  # a refused command's message stays until something new happens
        elif mv["result"]:
            color = GREEN if ("done" in mv["result"] or "already" in mv["result"]) else RED
            self.move_label.setText(f"<span style='color:{color}'>{_html(mv['result'])}</span>")
        for r, m in enumerate(ALL_MOTORS):
            ms = st.motors.get(m)
            p = ms.pos if ms else None
            self.pos_table.item(r, 1).setText(fmt(p, 3))
            d = None if p is None or not self._targets_filled else self.target_spins[m].value() - p
            self.pos_table.item(r, 3).setText(fmt(d, 3))

    # ------------------------------------------------------------ calibrate tab
    def _build_calibrate_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)

        base = QGroupBox("1. Base the segments (every power-up)")
        bl = QGridLayout(base)
        bl.addWidget(_wrapped(
            "Drive a segment against its end stop (allowed while it is not based), then set it as base. "
            "Bottom = segment at the very bottom, top = segment at the very top."), 0, 0, 1, 3)
        self.based_labels = {}
        for r, seg in enumerate(SEGMENTS, start=1):
            st = QLabel()
            self.based_labels[seg] = st
            b1 = QPushButton(f"Set {seg.upper()} = base (very {'bottom' if seg == 'bottom' else 'top'})")
            b1.clicked.connect(partial(self._base, seg))
            b2 = QPushButton("Un-base")
            b2.clicked.connect(partial(self._unbase, seg))
            bl.addWidget(st, r, 0)
            bl.addWidget(b1, r, 1)
            bl.addWidget(b2, r, 2)
        lay.addWidget(base)

        gapbox = QGroupBox("2. Gap between segments (once per limb)")
        gl = QVBoxLayout(gapbox)
        gl.addWidget(_wrapped(
            "With both segments based, jog the top segment slowly down until it rests on the bottom segment, "
            "then click 'Mark touching'. This sets the upper limit of the bottom segment and the lower limit "
            "of the top segment, which then follow each other live."))
        row = QHBoxLayout()
        b = QPushButton("Mark touching (save gap)")
        b.clicked.connect(self._mark_touching)
        row.addWidget(b)
        b = QPushButton("Clear gap")
        b.clicked.connect(self._clear_gap)
        row.addWidget(b)
        row.addStretch(1)
        gl.addLayout(row)
        lay.addWidget(gapbox)

        tbl = QGroupBox("Live positions per guide (encoder units, + toward tip)")
        tl = QVBoxLayout(tbl)
        self.guide_table = QTableWidget(len(GUIDES), 7)
        self.guide_table.setHorizontalHeaderLabels(
            ["B (bottom)", "T (top)", "C (gap const)", "free gap", "s1 base-bot", "s2 bot-top", "s3 top-tip"])
        self.guide_table.setVerticalHeaderLabels(list(GUIDES))
        self.guide_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.guide_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.guide_table.setMaximumHeight(170)
        tl.addWidget(self.guide_table)
        self.bend_label = QLabel()
        self.bend_label.setFont(QFont("monospace", 9))
        tl.addWidget(self.bend_label)
        lay.addWidget(tbl)

        lim = QGroupBox("Limits (this session; edit limb.yml in Files to keep them)")
        fl = QFormLayout(lim)
        self.spin = {}
        for key, section, name, rng in (
            ("margin", "limits", "Margin to every limit", (0, 1e4)),
            ("slowdown_zone", "limits", "Slow-down zone", (0, 1e4)),
            ("bend_radius_mm", "limits", "Min bend radius [mm]", (31, 1e5)),
            ("bend_slack", "limits", "Bend slack [units]", (0, 100)),
            ("bottom_stop_mm", "geometry", "Guide left at bottom stop [mm]", (0, 500)),
            ("top_stop_mm", "geometry", "Guide left at top stop [mm]", (0, 500)),
            ("current_trip_rise_a", "safety", "Current trip: rise above idle [A]", (0, 50)),
            ("max", "speed", "Max drive command", (0, 1)),
            ("min", "speed", "Min drive command (motors stall below)", (0, 1)),
        ):
            sb = QDoubleSpinBox()
            sb.setRange(*rng)
            sb.setDecimals(2)
            sb.setSingleStep(0.1 if rng[1] <= 20 else 1.0)
            self.spin[(section, key)] = sb
            fl.addRow(name, sb)
        self.bend_check = QCheckBox("Bend limit stops the motors (off: warning only)")
        self.bend_check.setToolTip("Off: a bend past the limit only warns; the end-stop and segment-to-segment "
                                   "limits always stop the motors")
        self.bend_check.toggled.connect(self._set_bend_stop)
        fl.addRow("", self.bend_check)
        row = QHBoxLayout()
        b = QPushButton("Apply")
        b.clicked.connect(self._apply_limits)
        row.addWidget(b)
        b = QPushButton("Reset current trips")
        b.clicked.connect(lambda: self.sup and self.sup.reset_trips())
        row.addWidget(b)
        b = QPushButton("Clear encoder faults")
        b.setToolTip("Forget 'encoder moves against the command' faults (after fixing wiring or setting invert)")
        b.clicked.connect(lambda: self.sup and self.sup.clear_faults())
        row.addWidget(b)
        row.addStretch(1)
        fl.addRow(row)
        lay.addWidget(lim)
        lay.addStretch(1)
        return w

    def _base(self, seg):
        if not self.sup:
            return
        ok, msg = self.sup.base_segment(seg)
        if not ok:
            QMessageBox.warning(self, "Base", msg)

    def _unbase(self, seg):
        if self.sup:
            self.sup.unbase_segment(seg)

    def _mark_touching(self):
        if not self.sup:
            return
        if QMessageBox.question(self, "Mark touching",
                                "Is the top segment resting on the bottom segment on all guides?") != QMessageBox.Yes:
            return
        ok, msg = self.sup.mark_touching()
        (QMessageBox.information if ok else QMessageBox.warning)(self, "Mark touching", msg)

    def _clear_gap(self):
        if self.sup and QMessageBox.question(self, "Clear gap", "Delete the saved gap constants?") == QMessageBox.Yes:
            self.sup.clear_gap()

    def _fill_limit_spins(self):
        s = self.setup.settings
        for (section, key), sb in self.spin.items():
            sb.setValue(float(s[section][key]))
        self._sync_bend_ui()
        self._set_speed_floor()

    def _set_speed_floor(self):
        """The speed slider cannot go below speed.min (slower drives are raised to it anyway)."""
        sp = self.setup.settings["speed"]
        mx = float(sp["max"]) or 1.0
        self.speed.setMinimum(max(1, min(100, round(100 * float(sp.get("min", 0.0)) / mx))))

    def _apply_limits(self):
        if not self.sup:
            return
        s = self.setup.settings
        for (section, key), sb in self.spin.items():
            s[section][key] = sb.value()
        self.sup.apply_settings(s)
        self._set_speed_floor()
        logger.info("limits applied for this session")

    # ------------------------------------------------------------ utilities tab
    def _build_utilities_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        self.node_table = QTableWidget(0, 9)
        self.node_table.setHorizontalHeaderLabels(
            ["label", "MAC", "role", "fw", "capabilities", "online", "encoder", "current", "notes"])
        self.node_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.node_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.node_table.setMinimumHeight(220)
        lay.addWidget(QLabel("<b>ESPs seen on the network</b>"))
        lay.addWidget(self.node_table)

        row = QHBoxLayout()
        row.addWidget(QLabel("Target:"))
        self.target_combo = QComboBox()
        self.target_combo.setMinimumWidth(160)
        row.addWidget(self.target_combo)
        row.addStretch(1)
        lay.addLayout(row)

        # currents
        box = QGroupBox("Motor currents")
        v = QVBoxLayout(box)
        v.addWidget(_wrapped(
            "<i>raw</i> = what the ESP sends (filtered). <i>zero</i> = that sensor's idle reading, tracked "
            "while the motor is not driven. <i>net</i> = raw − zero. <i>noise</i> = std of the last ~2 s. "
            "Compare Σ net while motors run with the power-supply increase over idle "
            "(the PSU idle also includes the ESPs and cameras, which these sensors do not measure)."))
        self.cur_table = QTableWidget(len(ALL_MOTORS) + 1, 5)
        self.cur_table.setHorizontalHeaderLabels(["motor", "raw A", "zero A", "net A", "noise A"])
        self.cur_table.verticalHeader().setVisible(False)
        self.cur_table.setEditTriggers(QTableWidget.NoEditTriggers)
        for r in range(len(ALL_MOTORS) + 1):
            for c in range(5):
                self.cur_table.setItem(r, c, QTableWidgetItem(""))
            self.cur_table.item(r, 0).setText(ALL_MOTORS[r] if r < len(ALL_MOTORS) else "Σ total")
        f = self.cur_table.item(len(ALL_MOTORS), 0).font()
        f.setBold(True)
        for c in range(5):
            self.cur_table.item(len(ALL_MOTORS), c).setFont(f)
        self.cur_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.cur_table.setMinimumHeight(300)
        v.addWidget(self.cur_table)
        b = QPushButton("Zero current sensors now (motors idle)")
        b.clicked.connect(self._zero_currents)
        v.addWidget(b)
        lay.addWidget(box)

        # rates
        box = QGroupBox("Stream rates (ms between messages, 0 = off)")
        g = QHBoxLayout(box)
        self.rate_spins = {}
        for k in ("camera", "current", "temp", "encoder", "switch"):
            sb = QSpinBox()
            sb.setRange(0, 60000)
            self.rate_spins[k] = sb
            g.addWidget(QLabel(k))
            g.addWidget(sb)
        b = QPushButton("Set rates")
        b.clicked.connect(self._set_rates)
        g.addWidget(b)
        b = QPushButton("Get rates")
        b.clicked.connect(lambda: self._call("get_rates", TARGET))
        g.addWidget(b)
        lay.addWidget(box)

        # configure
        box = QGroupBox("Configure")
        g = QHBoxLayout(box)
        from brain.definitions import IMAGE_RESOLUTION, NODE_LOG_LEVEL
        self.cfg_log = QComboBox()
        self.cfg_log.addItems(list(NODE_LOG_LEVEL))
        self.cfg_log.setCurrentText("INFO")
        self.cfg_res = QComboBox()
        self.cfg_res.addItems(list(IMAGE_RESOLUTION))
        self.cfg_res.setCurrentText("NO_CHANGE")
        self.cfg_slew = QDoubleSpinBox()
        self.cfg_slew.setRange(0, 100)
        self.cfg_slew.setDecimals(2)
        self.cfg_mac = QCheckBox("new MAC")
        for lbl, wdg in (("log", self.cfg_log), ("resolution", self.cfg_res), ("slew", self.cfg_slew)):
            g.addWidget(QLabel(lbl))
            g.addWidget(wdg)
        g.addWidget(self.cfg_mac)
        b = QPushButton("Send")
        b.clicked.connect(self._configure)
        g.addWidget(b)
        lay.addWidget(box)

        # firmware safety limiter
        box = QGroupBox("Firmware limiter (safety command, fw ≥ 4)")
        g = QHBoxLayout(box)
        self.saf_type = QComboBox()
        self.saf_type.addItems(["CURRENT", "ENCODER"])
        self.saf_pos = QDoubleSpinBox()
        self.saf_neg = QDoubleSpinBox()
        for sb in (self.saf_pos, self.saf_neg):
            sb.setRange(-1e6, 1e6)
            sb.setDecimals(3)
        self.saf_abs = QCheckBox("abs")
        self.saf_lp = QSpinBox()
        self.saf_lp.setRange(1, 10)
        self.saf_back = QCheckBox("back-off required")
        self.saf_back.setChecked(True)
        for lbl, wdg in (("type", self.saf_type), ("+limit", self.saf_pos), ("−limit", self.saf_neg),
                         ("low-pass", self.saf_lp)):
            g.addWidget(QLabel(lbl))
            g.addWidget(wdg)
        g.addWidget(self.saf_abs)
        g.addWidget(self.saf_back)
        b = QPushButton("Add")
        b.clicked.connect(self._safety_add)
        g.addWidget(b)
        b = QPushButton("Clear")
        b.clicked.connect(lambda: self._call("safety", TARGET, clear_limiters=True))
        g.addWidget(b)
        lay.addWidget(box)

        # misc
        box = QGroupBox("Other")
        g = QHBoxLayout(box)
        self.cal_val = QDoubleSpinBox()
        self.cal_val.setRange(-1, 100)
        self.cal_val.setDecimals(3)
        g.addWidget(QLabel("current sensor calib. value"))
        g.addWidget(self.cal_val)
        b = QPushButton("Calibrate")
        b.clicked.connect(lambda: self._call("calibrate", TARGET_REQUIRED, "CURRENT",
                                             self.cal_val.value()))
        g.addWidget(b)
        b = QPushButton("End calib.")
        b.clicked.connect(lambda: self._call("calibrate", TARGET_REQUIRED, "CURRENT", -1.0))
        g.addWidget(b)
        self.enc_val = QDoubleSpinBox()
        self.enc_val.setRange(-1e6, 1e6)
        g.addWidget(QLabel("set encoder"))
        g.addWidget(self.enc_val)
        b = QPushButton("Set")
        b.setToolTip("Changes the raw encoder value (fw ≥ 6). Re-base the segment afterwards.")
        b.clicked.connect(self._set_encoder)
        g.addWidget(b)
        b = QPushButton("Reboot")
        b.clicked.connect(self._reboot)
        g.addWidget(b)
        b = QPushButton("OTA")
        b.clicked.connect(self._ota)
        g.addWidget(b)
        b = QPushButton("Re-send limb.yml rates")
        b.clicked.connect(lambda: self._rates_sent.clear())
        g.addWidget(b)
        lay.addWidget(box)
        lay.addStretch(1)
        return w

    def _zero_currents(self):
        if self.sup is None:
            return
        ok, msg = self.sup.zero_currents()
        if not ok:
            QMessageBox.warning(self, "Zero currents", msg)

    def _update_currents(self, st):
        sums = [0.0, 0.0, 0.0]
        counts = [0, 0, 0]
        for r, m in enumerate(ALL_MOTORS):
            ms = st.motors.get(m)
            vals = [ms.current, ms.baseline, ms.current_net] if ms else [None] * 3
            noise = ms.current_noise if ms else None
            stuck = bool(ms and ms.current_stuck)
            for c, v in enumerate(vals):
                self.cur_table.item(r, c + 1).setText(fmt(v, 3))
                if v is not None and not stuck:
                    sums[c] += v
                    counts[c] += 1
            self.cur_table.item(r, 4).setText("STUCK" if stuck else ("" if noise is None else f"±{noise:.3f}"))
        last = len(ALL_MOTORS)
        for c in range(3):
            self.cur_table.item(last, c + 1).setText(f"{sums[c]:.3f}" if counts[c] else "—")
        n_stuck = sum(1 for ms in st.motors.values() if ms.current_stuck)
        self.cur_table.item(last, 4).setText(f"({n_stuck} stuck left out)" if n_stuck else "")

    def _target(self, required=False):
        t = self.target_combo.currentText()
        if t in ("", "(all)"):
            if required:
                QMessageBox.warning(self, "Target", "Pick a single ESP as target for this command.")
                raise _Abort()
            return None
        return t

    def _call(self, method, *args, **kwargs):
        """Calls a BrainInterface method. A first positional arg of TARGET or
        TARGET_REQUIRED is replaced by the selected ESP (None = all)."""
        if self.link is None or self.link.interface() is None:
            logger.warning("not connected")
            return
        try:
            if args and args[0] in (TARGET, TARGET_REQUIRED):
                args = (self._target(required=args[0] is TARGET_REQUIRED),) + args[1:]
            res = getattr(self.link.interface(), method)(*args, **kwargs)
        except _Abort:
            return
        except Exception as e:
            logger.warning("%s failed: %s", method, e)
            return
        ok = res[0] if isinstance(res, tuple) else res
        logger.info("%s %s %s", method, args[0] if args else "(all)", "queued" if ok else "NOT queued")

    def _set_rates(self):
        r = {k: sb.value() for k, sb in self.rate_spins.items()}
        self._call("set_rates", TARGET, r["camera"], r["current"], r["temp"], r["encoder"], r["switch"])

    def _configure(self):
        self._call("configure", TARGET, self.cfg_log.currentText(), self.cfg_res.currentText(),
                   self.cfg_mac.isChecked(), self.cfg_slew.value())

    def _safety_add(self):
        self._call("safety", TARGET, clear_limiters=False, limiter_type=self.saf_type.currentText(),
                   positive_direction_limit=self.saf_pos.value(), negative_direction_limit=self.saf_neg.value(),
                   abs_value=self.saf_abs.isChecked(), low_pass_size=self.saf_lp.value(),
                   back_off_required=self.saf_back.isChecked())

    def _set_encoder(self):
        try:
            t = self._target(required=True)
        except _Abort:
            return
        self._call("set_encoder", t, self.enc_val.value())
        if self.sup and role_of(t):
            self.sup.unbase_segment(role_of(t)[0])

    def _reboot(self):
        t = self.target_combo.currentText()
        if QMessageBox.question(self, "Reboot", f"Reboot {t}? Its encoder will reset.") != QMessageBox.Yes:
            return
        self._call("reboot", TARGET)
        self._rates_sent.clear()

    def _ota(self):
        try:
            t = self._target(required=True)
        except _Abort:
            return
        if QMessageBox.question(self, "OTA", f"Put {t} into OTA update mode?") == QMessageBox.Yes:
            self._call("ota", t)

    # ------------------------------------------------------------ files tab
    def _build_files_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        row = QHBoxLayout()
        self.file_combo = QComboBox()
        self.file_combo.addItems(["labels.yml (limb)", "commands.yml (limb)", "calibration.json (limb)",
                                  "poses.yml (limb)", "limb.yml", "brain.yml"])
        self.file_combo.currentIndexChanged.connect(lambda _: self._load_file_into_editor())
        row.addWidget(self.file_combo)
        self.file_path_label = QLabel()
        row.addWidget(self.file_path_label, 1)
        lay.addLayout(row)
        self.editor = QPlainTextEdit()
        self.editor.setFont(QFont("monospace", 10))
        lay.addWidget(self.editor, 1)
        row = QHBoxLayout()
        for text, fn in (("Save", self._save_file), ("Revert", self._load_file_into_editor),
                         ("Save && reconnect", self._save_and_reconnect), ("New limb…", self._new_limb)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        return w

    def _current_file(self):
        i = self.file_combo.currentIndex()
        if i >= 4:
            return cfg.LIMB_CONFIG_PATH if i == 4 else cfg.BRAIN_CONFIG_PATH
        if self.setup is None:
            return None
        f = self.setup.files
        return (f.labels, f.commands, f.calibration, f.poses)[i]

    def _load_file_into_editor(self):
        path = self._current_file()
        if path is None:
            self.editor.setPlainText("")
            return
        self.file_path_label.setText(str(path))
        self.editor.setPlainText(path.read_text() if path.exists() else "")

    def _save_file(self) -> bool:
        path = self._current_file()
        if path is None:
            return False
        text = self.editor.toPlainText()
        try:
            cfg.validate_file_text(path, text)
        except ValueError as e:
            QMessageBox.warning(self, "Invalid file", f"{path.name}: {e}")
            return False
        path.write_text(text)
        logger.info("saved %s", path)
        # changes that apply without reconnecting
        if self.setup is not None and self.sup is not None:
            if path == cfg.LIMB_CONFIG_PATH:
                self.setup.settings = cfg.load_settings()
                self.sup.apply_settings(self.setup.settings)
                self.link.set_unsigned_encoders(self.setup.settings.get("unsigned_encoders"))
                self._fill_limit_spins()
                self.teleop.p = TeleopParams.from_settings(self.setup.settings)
                logger.info("limb.yml applied")
            elif path == self.setup.files.calibration:
                self.setup.calibration.gap = cfg.Calibration.load(path).gap
                logger.info("calibration reloaded")
            elif path == self.setup.files.poses:
                self._refresh_poses()
            else:
                logger.info("reconnect to apply %s", path.name)
        return True

    def _save_and_reconnect(self):
        if self._save_file():
            self.connect_limb(self.limb_combo.currentText())

    def _new_limb(self):
        name, ok = QInputDialog.getText(self, "New limb", "Name for the new limb folder:")
        if not ok or not name:
            return
        copy_from = self.setup.name if self.setup else None
        if copy_from and QMessageBox.question(
                self, "New limb", f"Copy labels and groups from '{copy_from}'? (No = empty files)") != QMessageBox.Yes:
            copy_from = None
        try:
            cfg.create_limb(name, copy_from)
        except ValueError as e:
            QMessageBox.warning(self, "New limb", str(e))
            return
        self.limb_combo.clear()
        self.limb_combo.addItems(cfg.list_limbs())
        self.limb_combo.setCurrentText(name)
        logger.info("created limb '%s'; edit its labels.yml with that limb's MACs, then reconnect", name)

    # ------------------------------------------------------------ connection
    def disconnect_limb(self):
        self.release_all()
        if self.sup is not None:
            self.sup.stop()
            self.sup = None
        if self.link is not None:
            self.link.stop()
            self.link = None

    def connect_limb(self, name: str):
        if not name:
            QMessageBox.warning(self, "Limb", "No limb selected (create one in limb_control/limbs/).")
            return
        self.disconnect_limb()
        try:
            setup = cfg.load_limb(name)
        except Exception as e:
            QMessageBox.critical(self, "Limb", f"Cannot load limb '{name}': {e}")
            return
        self.setup = setup
        simulate = self.sim_check.isChecked()
        link = (FakeLink if simulate else RobotLink)(setup.brain_config(), SensorParams.from_settings(setup.settings))
        link.set_unsigned_encoders(setup.settings.get("unsigned_encoders"))
        try:
            ok = link.start()
        except Exception as e:
            logger.exception("connect failed")
            ok = False
            err = str(e)
        else:
            err = "BrainInterface did not initialize; check the port in brain.yml and the log below"
        if not ok:
            QMessageBox.critical(self, "Connect", f"{err}\n\nIf this happened on a reconnect, restart the app.")
            self.link = None
            return
        self.link = link
        self.sup = Supervisor(link, setup)
        self.sup.set_current_trip(self.trip_check.isChecked())
        self.sup.set_unsafe(self.unsafe_btn.isChecked())
        self.sup.start()
        self._rates_sent.clear()
        for k, sb in self.rate_spins.items():
            sb.setValue(int(setup.settings["rates_ms"].get(k, 0)))
        self._fill_limit_spins()
        self._build_limb_widgets()
        self._refresh_poses()
        self._targets_filled = False
        self.setWindowTitle(f"Limb control: {name} ({link.kind})")
        missing = [m for m in cfg.ALL_MOTORS if m not in setup.motors]
        if missing:
            logger.warning("labels file has no ESP for: %s", ", ".join(missing))

    # ------------------------------------------------------------ actions
    def release_all(self):
        for b in self.buttons:
            b.active = False
            b.setStyleSheet("")
        self.active.clear()
        if self.sup:
            self.sup.release_all()

    def estop(self):
        if self.teleop.disarm("STOP"):
            logger.info("controller disarmed (STOP)")
        self.release_all()
        if self.sup:
            self.sup.estop()
        self.resume_btn.setEnabled(True)

    def resume(self):
        if self.sup:
            self.sup.resume()
        self.resume_btn.setEnabled(False)

    def _toggle_unsafe(self, on: bool):
        if on:
            r = QMessageBox.warning(
                self, "Unsafe mode",
                "Disable all position and bending limits?\n\nSTOP, the deadman and the stale-encoder check stay on. "
                "The current trip stays as set in the toolbar.",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if r != QMessageBox.Yes:
                self.unsafe_btn.setChecked(False)
                return
        self.unsafe_btn.setStyleSheet(f"background:{RED};color:white" if on else "")
        if self.sup:
            self.sup.set_unsafe(on)

    # ------------------------------------------------------------ periodic updates
    def _tick(self):
        self._tick_pad()
        if self.sup is None or self.link is None:
            self.banner.setText("Not connected")
            self.banner.setStyleSheet(f"padding:4px;font-weight:bold;background:{ORANGE};color:white")
            return
        for fn in list(self.active.values()):  # deadman feed
            fn()
        if self.sup.moving():
            self.sup.keepalive_move()  # position moves stop if the GUI stops refreshing them
        st = self.sup.status()
        snap = self.link.snapshot()
        for lbl, tile in self.tiles.items():
            n = snap.get(lbl)
            if n is not None:
                tile.set_image(n.jpeg, n.image_seq)
            tile.set_status(st.motors.get(lbl), n.fps if n else 0.0)
        for lbl, w in self.drive_labels.items():
            ms = st.motors.get(lbl)
            if ms:
                w.setText(f"pos {fmt(ms.pos)}  cmd {ms.sent:+.2f}  {ms.reason}")
        self._update_banner(st)
        self._update_calibrate(st)
        self._update_position(st)
        self._update_currents(st)
        self._update_shape(st)

    def _update_banner(self, st):
        parts, color = [], GREEN
        if self.link.kind == "simulation":
            parts.append("SIMULATION")
        if st.estopped:
            parts.append("STOPPED: press Resume")
            color = RED
        if st.unsafe:
            parts.append("UNSAFE MODE: NO LIMITS")
            color = RED
        not_based = [s for s in SEGMENTS if not st.based.get(s)]
        if not_based:
            parts.append(" & ".join(not_based).upper() + " NOT BASED (no position limits)")
            if color == GREEN:
                color = ORANGE
        elif len(st.gap) < len(GUIDES):
            parts.append("gap not measured: segment-to-segment limit off")
            if color == GREEN:
                color = ORANGE
        faults = [m for m, ms in st.motors.items() if ms.dir_fault]
        if faults:
            parts.append("ENCODER DIRECTION FAULT: " + ", ".join(faults))
            color = RED
        stuck = [m for m, ms in st.motors.items() if ms.current_stuck]
        if stuck:
            parts.append("current sensor stuck: " + ", ".join(stuck))
        offline = [m for m, ms in st.motors.items() if not ms.connected]
        if offline:
            parts.append(f"offline: {', '.join(offline)}")
        if st.bend_over:
            worst = max(st.bend_over, key=lambda b: b.use)
            parts.append(f"BEND LIMIT {worst.name} {worst.use * 100:.0f}%"
                         + ("" if st.bend_stop else " (warning only)"))
            if color == GREEN:
                color = ORANGE
        if st.alarms:
            parts.append("last: " + st.alarms[-1])
        if not parts or parts == ["SIMULATION"]:
            parts.append("all limits active")
        self.banner.setText("   |   ".join(parts))
        self.banner.setStyleSheet(f"padding:4px;font-weight:bold;background:{color};color:white")

    def _update_calibrate(self, st):
        for seg, lbl in self.based_labels.items():
            ok = st.based.get(seg)
            lbl.setText(f"<b>{seg}</b>: " + ("<span style='color:green'>based</span>" if ok
                                             else "<span style='color:#ef6c00'>NOT based</span>"))
        for r, g in enumerate(GUIDES):
            row = st.guides.get(g, {})
            for c, k in enumerate(("B", "T", "C", "gap", "s1", "s2", "s3")):
                item = self.guide_table.item(r, c)
                if item is None:
                    item = QTableWidgetItem()
                    self.guide_table.setItem(r, c, item)
                item.setText(fmt(row.get(k)))
        lines = []
        mode = "stops motors" if st.bend_stop else "warning only"
        for b in st.bend:
            r = "straight" if b.radius_mm == float("inf") else f"R {b.radius_mm:6.0f} mm"
            lines.append(f"bend {b.section:<11} {b.pair:<10} diff {b.diff:+7.2f} / allowed ±{b.allowed:6.2f}  "
                         f"{b.angle_deg:+6.1f}°  {r:<12} {b.use * 100:4.0f}%")
        if not lines:
            lines.append("bend: section lengths unknown (base the segments, Mark touching)")
        lines.append(f"(bend limit {mode}; radius ≥ {float(self.setup.settings['limits']['bend_radius_mm']):g} mm)")
        self.bend_label.setText("\n".join(lines))

    def _slow_tick(self):
        if self.link is None:
            return
        snap = self.link.snapshot()
        # send the stream rates from limb.yml to every ESP once it is online
        rates = self.setup.settings["rates_ms"]
        iface = self.link.interface()
        for lbl, n in snap.items():
            if n.addressable and lbl not in self._rates_sent and iface is not None:
                res = iface.set_rates(lbl, int(rates["camera"]), int(rates["current"]), int(rates["temp"]),
                                      int(rates["encoder"]), int(rates["switch"]))
                if res[0]:
                    self._rates_sent.add(lbl)
        # node table
        rows = sorted(snap.values(), key=lambda n: n.label)
        self.node_table.setRowCount(len(rows))
        for r, n in enumerate(rows):
            caps = ",".join(k for k, v in n.capabilities.items() if v)
            role = role_of(n.label)
            in_limb = n.mac.upper() in self.setup.labels
            vals = [n.label, n.mac, "/".join(role) if role else ("label only" if in_limb else "other"),
                    "" if n.version is None else str(n.version), caps, "yes" if n.addressable else "no",
                    fmt(n.encoder, 3), "" if n.current is None else f"{n.current:.3f}",
                    "; ".join(x for x in (
                        "current STUCK" if n.current_stuck else "",
                        f"encoder direction from command (ESP reads {fmt(n.encoder_hw, 3)})"
                        if n.encoder_unsigned else "",
                        f"{n.encoder_resets} encoder resets" if n.encoder_resets else "",
                        f"{n.encoder_rejected} enc / {n.current_rejected} cur readings dropped"
                        if (n.encoder_rejected or n.current_rejected) else "") if x)]
            for c, v in enumerate(vals):
                item = self.node_table.item(r, c)
                if item is None:
                    item = QTableWidgetItem()
                    self.node_table.setItem(r, c, item)
                item.setText(v)

    def _append_log(self, text: str, level: int):
        if level >= logging.WARNING:
            self.log_view.appendHtml(f"<span style='color:{RED}'>{_html(text)}</span>")
        else:
            self.log_view.appendPlainText(text)

    def closeEvent(self, e):
        self.timer.stop()
        if self.pad_reader is not None:
            self.pad_reader.stop()
        self.slow_timer.stop()
        self.disconnect_limb()
        for name in ("limb_control", "brain"):
            logging.getLogger(name).removeHandler(self._log_handler)
        super().closeEvent(e)


class _Abort(Exception):
    pass


TARGET = object()            # placeholder: selected ESP or None for all
TARGET_REQUIRED = object()   # placeholder: selected ESP, refuse "(all)"


def _wrapped(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setWordWrap(True)
    return lbl


def _html(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def run(limb: str | None, simulate: bool) -> int:
    app = QApplication.instance() or QApplication([])
    win = MainWindow(limb, simulate)
    win.show()
    return app.exec()
