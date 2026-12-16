"""Gamepad decoding and gamepad -> motor mapping."""

import os
import struct
import threading
import time

import pytest

from limb_control.gamepad import DINPUT, XINPUT, GamepadReader, PadDecoder, PadState, pick_layout
from limb_control.teleop import BINDINGS, Teleop, TeleopParams, guide_rows

GUIDES = ("up", "down", "left", "right")


def ev(typ, number, value, init=False):
    return struct.pack("IhBB", 0, value, typ | (0x80 if init else 0), number)


AX, BT = 0x02, 0x01


# ------------------------------------------------------------------ decoding
def test_layout_detection():
    assert pick_layout("Logitech Logitech Cordless RumblePad 2", 6, 12) is DINPUT
    assert pick_layout("Logitech Gamepad F710", 8, 11) is XINPUT


def test_decode_dinput():
    d = PadDecoder(DINPUT)
    edges = d.feed(ev(BT, 2, 0, init=True) + ev(AX, 0, 0, init=True))
    assert edges == []                                   # initial state: no edges
    edges = d.feed(ev(AX, 0, -16000) + ev(AX, 1, -32767) + ev(BT, 2, 1) + ev(BT, 6, 1) + ev(AX, 5, -32767))
    st = d.state
    assert st.lx == pytest.approx(-16000 / 32767)
    assert st.ly == pytest.approx(1.0)                   # js reports up as negative
    assert st.pressed("b") and st.lt == 1.0              # D mode: LT is button 6
    assert ("b", True) in edges and ("lt", True) in edges and ("up", True) in edges
    assert ("mode_swap", True) not in edges


def test_decode_xinput_triggers_and_buttons():
    d = PadDecoder(XINPUT)
    d.feed(ev(AX, 2, -32767, init=True) + ev(AX, 5, -32767, init=True))
    assert d.state.lt == 0.0
    edges = d.feed(ev(AX, 2, 0) + ev(BT, 7, 1) + ev(BT, 1, 1))
    assert d.state.lt == pytest.approx(0.5, abs=0.01)
    assert ("start", True) in edges and ("b", True) in edges


def test_mode_swap_detected():
    """Mode LED on: the D-pad arrives as the left stick jumping straight from 0 to full scale."""
    d = PadDecoder(DINPUT)
    d.feed(ev(AX, 0, 0, init=True))
    assert ("mode_swap", True) in d.feed(ev(AX, 0, -32767))
    d2 = PadDecoder(DINPUT)
    d2.feed(ev(AX, 0, 0, init=True))
    assert ("mode_swap", True) not in d2.feed(ev(AX, 0, -9000) + ev(AX, 0, -25000) + ev(AX, 0, -32767) + ev(AX, 0, 0))


def test_reader_reconnects_and_reports_disconnect(tmp_path):
    """A FIFO stands in for /dev/input/js0: closing the writer = device gone."""
    path = str(tmp_path / "js0")
    os.mkfifo(path)
    r = GamepadReader(path)
    r.start()
    w = os.open(path, os.O_WRONLY)
    os.write(w, ev(BT, 1, 1))
    time.sleep(0.4)
    connected, st, edges = r.poll()
    assert connected and ("connected", True) in edges
    os.close(w)
    time.sleep(0.3)
    connected, st, edges = r.poll()
    assert not connected and ("disconnected", True) in edges
    assert st == PadState()                              # nothing held after a disconnect
    r.stop()


# ------------------------------------------------------------------ teleop
def pad(**kw):
    buttons = kw.pop("buttons", {})
    return PadState(**kw, buttons=buttons)


def armed_teleop(**params):
    t = Teleop(TeleopParams(**params))
    _, actions = t.update(pad(), [("start", True)], 0.0, 0.6, 0.3)
    assert actions == ["arm"] and t.armed
    return t


def test_disarmed_does_nothing_but_stop_works():
    t = Teleop()
    speeds, actions = t.update(pad(lx=-1.0), [("l3", True)], 0.0, 0.6, 0.3)
    assert speeds == {} and actions == []
    speeds, actions = t.update(pad(), [("b", True)], 0.0, 0.6, 0.3)
    assert actions == ["estop"]


def test_arming_needs_centred_controls():
    t = Teleop()
    _, actions = t.update(pad(lx=0.8), [("start", True)], 0.0, 0.6, 0.3)
    assert actions == ["refused"] and not t.armed
    _, actions = t.update(pad(buttons={"lb": True}), [("start", True)], 0.0, 0.6, 0.3)
    assert actions == ["refused"]
    _, actions = t.update(pad(), [("start", True)], 0.0, 0.6, 0.3)
    assert actions == ["arm"] and t.armed
    _, actions = t.update(pad(), [("back", True)], 0.0, 0.6, 0.3)
    assert actions == ["disarm"] and not t.armed


def test_left_stick_left_bends_bottom_left():
    t = armed_teleop()
    speeds, _ = t.update(pad(lx=-1.0), [], 0.1, 0.6, 0.3)
    assert speeds == {"bottom_right": pytest.approx(0.6), "bottom_left": pytest.approx(-0.6)}
    speeds, _ = t.update(pad(ry=1.0), [], 0.2, 0.6, 0.3)   # right stick up: top toward "up"
    assert speeds == {"top_down": pytest.approx(0.6), "top_up": pytest.approx(-0.6)}


def test_deadzone_and_minimum_speed():
    t = armed_teleop(deadzone=0.15)
    assert t.update(pad(lx=0.1), [], 0.1, 0.6, 0.3)[0] == {}
    speeds, _ = t.update(pad(lx=0.2), [], 0.1, 0.6, 0.3)
    assert abs(speeds["bottom_left"]) == pytest.approx(0.3 + 0.3 * (0.05 / 0.85))  # just above the minimum


def test_slides_and_saturation():
    t = armed_teleop()
    speeds, _ = t.update(pad(buttons={"lb": True}), [], 0.1, 0.5, 0.3)
    assert speeds == {f"bottom_{g}": pytest.approx(0.5) for g in GUIDES}
    speeds, _ = t.update(pad(rt=1.0), [], 0.1, 0.5, 0.3)
    assert speeds == {f"top_{g}": pytest.approx(-0.5) for g in GUIDES}
    # slide + full bend: scaled down together, nothing above the slider speed
    speeds, _ = t.update(pad(lx=1.0, buttons={"lb": True}), [], 0.1, 0.5, 0.3)
    assert speeds["bottom_left"] == pytest.approx(0.5)
    assert "bottom_right" not in speeds                    # s - x = 0
    assert speeds["bottom_up"] == pytest.approx(0.3 + 0.2 * 0.5)


def test_a_bends_both_segments():
    t = armed_teleop()
    speeds, _ = t.update(pad(lx=-1.0, rx=1.0, buttons={"a": True}), [], 0.1, 0.6, 0.3)
    assert speeds["bottom_right"] > 0 and speeds["top_right"] > 0
    assert speeds["bottom_left"] < 0 and speeds["top_left"] < 0


def test_invert():
    t = armed_teleop(invert={"left_x": True})
    speeds, _ = t.update(pad(lx=-1.0), [], 0.1, 0.6, 0.3)
    assert speeds["bottom_left"] > 0


def test_buttons_and_y_hold():
    t = armed_teleop(hold_s=1.0)
    assert t.update(pad(), [("l3", True)], 0.1, 0.6, 0.3)[1] == ["straighten bottom"]
    assert t.update(pad(), [("r3", True)], 0.1, 0.6, 0.3)[1] == ["straighten top"]
    assert t.update(pad(), [("up", True)], 0.1, 0.6, 0.3)[1] == ["speed+"]
    held = pad(buttons={"y": True})
    assert t.update(held, [("y", True)], 1.0, 0.6, 0.3)[1] == []
    assert t.update(held, [], 1.5, 0.6, 0.3)[1] == []
    assert t.update(held, [], 2.05, 0.6, 0.3)[1] == ["spread"]
    assert t.update(held, [], 3.0, 0.6, 0.3)[1] == []          # once per press
    # a short tap does nothing
    t.update(pad(), [("y", False)], 3.1, 0.6, 0.3)
    t.update(held, [("y", True)], 4.0, 0.6, 0.3)
    t.update(pad(), [("y", False)], 4.5, 0.6, 0.3)
    assert t.update(pad(), [], 6.0, 0.6, 0.3)[1] == []


def test_disconnect_and_mode_swap_disarm():
    t = armed_teleop()
    speeds, actions = t.update(pad(lx=-1.0), [("disconnected", True)], 0.1, 0.6, 0.3)
    assert speeds == {} and actions == ["disarm"] and not t.armed
    t = armed_teleop()
    speeds, actions = t.update(pad(lx=-1.0), [("mode_swap", True)], 0.1, 0.6, 0.3)
    assert speeds == {} and not t.armed and t.mode_swap and "Mode LED" in t.message


def test_guide_lists_every_binding():
    rows = dict(guide_rows())
    assert rows["B"].startswith("STOP")
    assert len(rows) == len(BINDINGS)
