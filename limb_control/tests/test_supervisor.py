"""Supervisor against the simulated limb, on simulated time."""

import copy
import json
import random

import pytest

from limb_control import fake_link
from limb_control.config import DEFAULT_SETTINGS, LIMBS_DIR, Calibration, LimbFiles, LimbSetup, load_yaml
from limb_control.fake_link import FakeLink
from limb_control.sensors import SensorParams
from limb_control.supervisor import Supervisor

GUIDES = ("up", "down", "left", "right")
FULL_TRAVEL_S = fake_link.GUIDE_LENGTH / fake_link.SPEED_AT_FULL  # time to cross a whole guide at drive 1.0


class SimClock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


@pytest.fixture
def rig(tmp_path, monkeypatch):
    (tmp_path / "limbs" / "t").mkdir(parents=True)
    labels = load_yaml(LIMBS_DIR / "v4_limb1" / "labels.yml")
    commands = load_yaml(LIMBS_DIR / "v4_limb1" / "commands.yml")
    monkeypatch.setattr("limb_control.config.LIMBS_DIR", tmp_path / "limbs")
    settings = copy.deepcopy(DEFAULT_SETTINGS)
    settings["limits"]["bend_stop"] = False  # bend limit warns only (tested in test_limits / below)
    setup = LimbSetup(
        name="t", files=LimbFiles("t"), labels={k.upper(): v for k, v in labels.items()},
        commands=commands, calibration=Calibration(), settings=settings, brain={},
    )
    clock = SimClock()
    link = FakeLink(setup.brain_config(), SensorParams.from_settings(settings), realtime=False, cameras=False,
                    clock=clock)
    link.start()
    sup = Supervisor(link, setup, clock=clock)
    return link, sup, clock


def run(rig, seconds, refresh=None, dt=0.02):
    """Advances simulated time; `refresh` is called every tick like the GUI timer."""
    link, sup, clock = rig
    for _ in range(int(round(seconds / dt))):
        if refresh:
            refresh()
        sup.step()
        clock.t += dt
        link.step(dt)


def group(sup, name, value):
    return lambda: sup.set_group("limb", name, "all", value)


def settle(rig, seconds=1.0):
    """Idle time so every motor gets an idle-current baseline."""
    run(rig, seconds)


def home_both(rig):
    link, sup, _ = rig
    run(rig, FULL_TRAVEL_S, refresh=lambda: (group(sup, "bottom", -1.0)(), group(sup, "top", 1.0)()))
    sup.release_all()
    sup.reset_trips()
    settle(rig)
    assert sup.base_segment("bottom")[0] and sup.base_segment("top")[0]


def test_unbased_segment_can_reach_end_stop_and_be_based(rig):
    link, sup, _ = rig
    sup.set_current_trip(False)
    run(rig, FULL_TRAVEL_S, refresh=group(sup, "bottom", -1.0))
    assert all(link.sim_xb[g] == 0.0 for g in GUIDES)  # nothing in software stopped it
    sup.release_all()
    ok, _ = sup.base_segment("bottom")
    assert ok
    assert all(abs(sup.positions()[f"bottom_{g}"]) < 1e-9 for g in GUIDES)


def test_current_trip_stops_motor_at_end_stop(rig):
    link, sup, _ = rig
    settle(rig)  # idle baselines (~14.2 A offset, like the real sensors)
    assert all(sup.status().motors[m].baseline == pytest.approx(fake_link.IDLE_OFFSET) for m in sup.motors)
    run(rig, FULL_TRAVEL_S, refresh=lambda: sup.set_motor("bottom_up", -1.0))
    st = sup.status().motors["bottom_up"]
    assert st.trip_dir == -1.0
    assert link.sim_xb["up"] == 0.0
    sup.set_motor("bottom_up", -1.0)
    assert sup.step()["bottom_up"] == 0.0           # blocked toward the stop
    sup.set_motor("bottom_up", 1.0)
    assert sup.step()["bottom_up"] == pytest.approx(1.0)  # backing off is allowed and clears it
    assert sup.status().motors["bottom_up"].trip_dir == 0.0


def test_running_current_does_not_trip(rig):
    link, sup, _ = rig
    settle(rig)
    run(rig, 2.0, refresh=lambda: sup.set_motor("top_up", 0.5))
    assert sup.status().motors["top_up"].trip_dir == 0.0
    assert link._cmd["top_up"] == pytest.approx(0.5)


def test_no_baseline_no_trip(rig):
    """Before a motor has ever been idle there is no baseline, so the 14 A offset never trips it."""
    link, sup, _ = rig
    run(rig, 0.3, refresh=lambda: sup.set_motor("top_up", 0.5))
    assert sup.status().motors["top_up"].trip_dir == 0.0


def test_based_bottom_cannot_go_below_margin(rig):
    link, sup, _ = rig
    sup.set_current_trip(False)
    home_both(rig)
    run(rig, 2.0, refresh=group(sup, "bottom", 0.5))
    run(rig, 5.0, refresh=group(sup, "bottom", -1.0))
    for g in GUIDES:
        assert link.sim_xb[g] == pytest.approx(sup.params.margin, abs=0.03)


def test_coupled_limit_after_mark_touching(rig):
    link, sup, _ = rig
    sup.set_current_trip(False)
    home_both(rig)
    run(rig, FULL_TRAVEL_S, refresh=group(sup, "top", -1.0))  # top down onto bottom (C unknown: allowed)
    sup.release_all()
    ok, msg = sup.mark_touching()
    assert ok, msg
    saved = json.loads(sup.setup.files.calibration.read_text())
    true_c = fake_link.GUIDE_LENGTH - fake_link.SEGMENT_SPACE
    assert saved["gap"]["up"] == pytest.approx(true_c, abs=0.01)
    run(rig, 8.0, refresh=group(sup, "top", 1.0))  # top back up a bit
    sup.release_all()
    top_before = dict(link.sim_xt)
    run(rig, FULL_TRAVEL_S, refresh=group(sup, "bottom", 1.0))
    for g in GUIDES:
        free = fake_link.GUIDE_LENGTH - link.sim_xt[g] - link.sim_xb[g] - fake_link.SEGMENT_SPACE
        assert free == pytest.approx(sup.params.margin, abs=0.03)
        assert link.sim_xt[g] == pytest.approx(top_before[g])
    # now move the top up: the bottom's ceiling rises with it
    run(rig, 3.0, refresh=group(sup, "top", 1.0))
    sup.release_all()
    b_before = dict(link.sim_xb)
    run(rig, 3.0, refresh=group(sup, "bottom", 1.0))
    assert all(link.sim_xb[g] > b_before[g] + 1.0 for g in GUIDES)


def test_unsafe_mode_disables_limits(rig):
    link, sup, _ = rig
    sup.set_current_trip(False)
    home_both(rig)
    run(rig, 1.0, refresh=lambda: sup.set_motor("bottom_up", 1.0))
    sup.set_unsafe(True)
    run(rig, 2.0, refresh=lambda: sup.set_motor("bottom_up", -1.0))
    assert link.sim_xb["up"] == 0.0


def test_deadman_stops_unrefreshed_command(rig):
    link, sup, clock = rig
    sup.set_motor("top_up", 0.5)
    assert sup.step()["top_up"] == pytest.approx(0.5)
    run(rig, sup.deadman_s + 0.1)  # nobody refreshes
    assert link._cmd["top_up"] == 0.0


def test_estop_is_latched(rig):
    link, sup, _ = rig
    sup.estop()
    sup.set_motor("top_up", 0.5)
    assert sup.step()["top_up"] == 0.0
    sup.resume()
    sup.set_motor("top_up", 0.5)
    assert sup.step()["top_up"] == pytest.approx(0.5)


def test_stale_encoder_stops_motor(rig):
    link, sup, _ = rig
    link.sim_encoder_frozen.add("top_up")
    run(rig, sup.stale_timeout_s + 0.1)
    sup.set_motor("top_up", 0.5)
    sup.set_motor("top_down", 0.5)
    sent = sup.step()
    assert sent["top_up"] == 0.0
    assert sent["top_down"] == pytest.approx(0.5)
    assert sup.status().motors["top_up"].reason == "encoder stale"


def test_encoder_reset_unbases_segment_but_glitch_does_not(rig):
    link, sup, _ = rig
    home_both(rig)
    # one garbage reading: filtered, still based
    link.sim_raw_offsets["top_left"] += 5000
    link.step(0.0)
    link.sim_raw_offsets["top_left"] -= 5000
    run(rig, 0.2)
    assert sup.is_based("top")
    # a persistent jump (ESP reboot): un-based
    link.sim_raw_offsets["top_left"] += 5000
    run(rig, 0.5)
    assert not sup.is_based("top")
    assert sup.is_based("bottom")


def test_direction_fault_detected_and_blocks(rig):
    """Like top_left / bottom_right on the real limb: encoder falls for + and - commands."""
    link, sup, _ = rig
    link.sim_direction_fault.add("top_left")
    run(rig, 1.0, refresh=lambda: (sup.set_motor("top_left", 0.5), sup.set_motor("top_up", 0.5)))
    st = sup.status().motors
    assert st["top_left"].dir_fault
    assert not st["top_up"].dir_fault
    sup.set_motor("top_left", -0.5)
    assert sup.step()["top_left"] == 0.0  # blocked both ways
    sup.set_unsafe(True)
    sup.set_motor("top_left", -0.5)
    assert sup.step()["top_left"] == pytest.approx(-0.5)  # unsafe overrides
    sup.clear_faults()
    assert not sup.status().motors["top_left"].dir_fault


def test_direction_check_ignores_reversal_coast(rig):
    link, sup, _ = rig
    for _ in range(3):
        run(rig, 0.6, refresh=lambda: sup.set_motor("bottom_down", 0.6))
        run(rig, 0.6, refresh=lambda: sup.set_motor("bottom_down", -0.6))
    assert not sup.status().motors["bottom_down"].dir_fault


def test_invert_flips_drive_and_encoder(rig):
    link, sup, _ = rig
    s = copy.deepcopy(sup.settings)
    s["invert"] = {"top_up": True}
    sup.apply_settings(s)
    sup.set_motor("top_up", 0.5)
    sup.step()
    assert link._cmd["top_up"] == pytest.approx(-0.5)


def test_unsigned_encoder_tracks_position_with_broken_direction(rig):
    """bottom_right on the real limb: motor reverses, encoder always counts down.
    With direction-from-command the position follows the true position and limits work."""
    link, sup, _ = rig
    link.sim_direction_fault.add("bottom_right")
    link.set_unsigned_encoders(["bottom_right"])
    sup.set_current_trip(False)
    run(rig, 0.1)
    start_true = link.true_position("bottom_right")
    start_enc = link.snapshot()["bottom_right"].encoder
    run(rig, 2.0, refresh=lambda: sup.set_motor("bottom_right", 0.8))
    run(rig, 1.0, refresh=lambda: sup.set_motor("bottom_right", -0.8))
    run(rig, 0.5)
    moved_true = link.true_position("bottom_right") - start_true
    moved_enc = link.snapshot()["bottom_right"].encoder - start_enc
    assert moved_true > 1.0
    assert moved_enc == pytest.approx(moved_true, abs=1e-6)
    assert link.snapshot()["bottom_right"].encoder_hw < start_enc  # the ESP itself only counted down
    assert not sup.status().motors["bottom_right"].dir_fault
    assert sup.status().motors["bottom_right"].unsigned
    # base it at the bottom stop and check the base limit holds
    run(rig, FULL_TRAVEL_S, refresh=group(sup, "bottom", -1.0))
    sup.release_all()
    assert sup.base_segment("bottom")[0]
    run(rig, 1.0, refresh=lambda: sup.set_motor("bottom_right", 1.0))
    run(rig, 3.0, refresh=lambda: sup.set_motor("bottom_right", -1.0))
    assert link.sim_xb["right"] == pytest.approx(sup.params.margin, abs=0.03)


def test_toggling_unsigned_unbases_segment(rig):
    link, sup, _ = rig
    home_both(rig)
    link.set_unsigned_encoders(["top_left"])
    run(rig, 0.1)
    assert not sup.is_based("top")
    assert sup.is_based("bottom")


# ------------------------------------------------------------------ position moves
def calibrated(rig):
    """Both segments based at their stops, gap known, then both moved to mid-travel."""
    link, sup, _ = rig
    sup.set_current_trip(False)
    home_both(rig)
    sup.setup.calibration.gap = {g: fake_link.GUIDE_LENGTH - fake_link.SEGMENT_SPACE for g in GUIDES}
    run(rig, 4.0, refresh=lambda: (group(sup, "bottom", 1.0)(), group(sup, "top", -1.0)()))
    sup.release_all()
    run(rig, 0.5)


def run_move(rig, max_s=30.0, keepalive=True):
    link, sup, _ = rig
    t = 0.0
    while sup.moving() and t < max_s:
        run(rig, 0.1, refresh=sup.keepalive_move if keepalive else None)
        t += 0.1
    run(rig, 0.3)  # coast


def test_position_commands_need_based_and_gap(rig):
    link, sup, _ = rig
    ok, msg = sup.step_motor("bottom_up", 0.5, 0.5)
    assert not ok and "base" in msg
    sup.set_current_trip(False)
    home_both(rig)
    ok, msg = sup.step_motor("bottom_up", 0.5, 0.5)
    assert not ok and "Mark touching" in msg
    assert not sup.moving()


def test_move_reaches_targets_together(rig):
    link, sup, _ = rig
    calibrated(rig)
    pos = sup.positions()
    targets = {"bottom_up": pos["bottom_up"] + 3.0, "bottom_down": pos["bottom_down"] - 1.5,
               "top_left": pos["top_left"] + 1.0}
    # speed 0.9: the shortest move (1.0 of 3.0) gets 0.3, exactly the minimum drive, so the shape is kept
    ok, msg = sup.start_move(targets, "test", 0.9)
    assert ok, msg
    start = {m: pos[m] for m in targets}
    sent = []
    run(rig, 0.6, refresh=lambda: (sup.keepalive_move(), sent.append(dict(link._cmd))))
    mid = sup.positions()
    fractions = [(mid[m] - start[m]) / (targets[m] - start[m]) for m in targets]
    assert max(fractions) - min(fractions) < 0.1   # straight line: everyone equally far along
    assert all(v == 0 or abs(v) >= 0.3 - 1e-9 for cmd in sent for v in cmd.values())
    run_move(rig)
    end = sup.positions()
    tol = sup.move_params.tolerance + 0.03   # + coasting
    for m, t in targets.items():
        assert end[m] == pytest.approx(t, abs=tol)
    assert "done" in sup.status().move["result"]


def test_move_outside_limits_refused(rig):
    link, sup, _ = rig
    calibrated(rig)
    ok, msg = sup.start_move({"bottom_up": 0.0}, "test", 0.5)
    assert not ok and "bottom_up at base" in msg
    assert not sup.moving()


def test_straighten_levels_segment(rig):
    link, sup, _ = rig
    calibrated(rig)
    assert sup.bend("bottom", "up/down", 1.0, 0.5)[0]
    run_move(rig)
    p = sup.positions()
    assert p["bottom_up"] - p["bottom_down"] == pytest.approx(2.0, abs=0.15)
    ok, msg = sup.straighten("bottom", 0.5)
    assert ok, msg
    run_move(rig)
    p = sup.positions()
    vals = [p[f"bottom_{g}"] for g in GUIDES]
    assert max(vals) - min(vals) < 2 * sup.move_params.tolerance + 0.06


def test_move_cancelled_by_stop_manual_and_deadman(rig):
    link, sup, _ = rig
    calibrated(rig)
    assert sup.slide("bottom", 3.0, 0.5)[0]
    run(rig, 0.3, refresh=sup.keepalive_move)
    sup.estop()
    assert not sup.moving() and "STOP" in sup.move_result
    sup.resume()
    assert sup.slide("bottom", 3.0, 0.5)[0]
    sup.set_motor("top_up", 0.3)
    assert not sup.moving() and "manual" in sup.move_result
    sup.release_all()
    assert sup.slide("bottom", 3.0, 0.5)[0]
    run(rig, 1.0)  # GUI never refreshes it
    assert not sup.moving() and "deadman" in sup.move_result
    assert all(v == 0.0 for v in link._cmd.values())


def test_move_aborts_when_stuck(rig):
    link, sup, _ = rig
    calibrated(rig)
    link.sim_encoder_frozen.add("bottom_left")
    assert sup.slide("bottom", 2.0, 0.5)[0]
    run_move(rig, max_s=10.0)
    assert "no progress" in sup.move_result and "bottom_left" in sup.move_result


def test_zero_currents(rig):
    link, sup, _ = rig
    run(rig, 0.3, refresh=lambda: sup.set_motor("top_up", 0.5))
    ok, msg = sup.zero_currents()
    assert not ok and "top_up" in msg
    sup.release_all()
    rng = random.Random(1)  # noisy idle readings, like the real sensors (a constant one counts as stuck)
    run(rig, 1.5, refresh=lambda: link.sim_current_override.update(
        {m: rng.uniform(-0.05, 0.05) for m in sup.motors}))
    ok, msg = sup.zero_currents()
    assert ok, msg
    st = sup.status().motors
    assert all(st[m].current_net == pytest.approx(0.0, abs=0.06) for m in sup.motors)
    assert all(st[m].current_noise > 0.01 for m in sup.motors)
    assert st["top_up"].current == pytest.approx(fake_link.IDLE_OFFSET, abs=0.06)


def test_minimum_drive_everywhere(rig):
    """Slower than speed.min (0.3) the motors stall: slider, groups and limit slow-down never go below it."""
    link, sup, _ = rig
    sup.set_motor("top_up", 0.1)
    assert sup.step()["top_up"] == pytest.approx(0.3)
    sup.set_motor("top_up", -0.05)
    assert sup.step()["top_up"] == pytest.approx(-0.3)
    sup.set_current_trip(False)
    home_both(rig)
    run(rig, 2.0, refresh=group(sup, "bottom", 0.5))
    sent = []
    run(rig, 5.0, refresh=lambda: (group(sup, "bottom", -1.0)(), sent.append(link._cmd.get("bottom_up", 0.0))))
    assert all(v == 0 or abs(v) >= 0.3 - 1e-9 for v in sent)
    assert link.sim_xb["up"] == pytest.approx(sup.params.margin, abs=0.03)  # still stops at the limit


def test_teleop_deadman_and_cancels_move(rig):
    link, sup, _ = rig
    sup.set_teleop({"top_up": 0.5})
    assert sup.step()["top_up"] == pytest.approx(0.5)
    run(rig, sup.deadman_s + 0.1)               # GUI stops refreshing
    assert link._cmd["top_up"] == 0.0
    calibrated(rig)
    assert sup.slide("bottom", 2.0, 0.5)[0]
    sup.set_teleop({})                          # armed but idle: the move continues
    assert sup.moving()
    sup.set_teleop({"top_left": -0.4})
    assert not sup.moving() and "manual" in sup.move_result


def test_bend_limit_warns_or_stops(rig, caplog):
    """Warn mode: a bend past the limit still moves and is logged once; stop mode refuses it."""
    link, sup, _ = rig
    calibrated(rig)
    pos = sup.positions()
    over = pos["bottom_up"] + 9.0   # section 1 is ~10.8 long: limit ~ (1 + 0.4 * 10.8) / 0.8 = 6.6
    assert sup.bend_warnings({"bottom_up": over})
    ok, msg = sup.start_move({"bottom_up": over}, "bend test", 0.6)
    assert ok and "bend limit" in msg
    with caplog.at_level("WARNING"):
        run_move(rig)
        run(rig, 1.0)
    assert sup.positions()["bottom_up"] == pytest.approx(over, abs=0.15)
    st = sup.status()
    assert [b.name for b in st.bend_over] == ["base-bottom up/down"] and not st.bend_stop
    assert sum("bend limit exceeded" in r.getMessage() for r in caplog.records) == 1
    # stop mode: going further is refused, coming back is fine
    sup.set_bend_stop(True)
    assert sup.status().bend_stop
    ok, msg = sup.start_move({"bottom_up": over + 1.0}, "further", 0.6)
    assert not ok and "bend base-bottom up/down" in msg
    ok, msg = sup.start_move({"bottom_up": pos["bottom_up"]}, "back", 0.6)
    assert ok, msg
    run_move(rig)
    assert not sup.status().bend_over
