"""Position-command math (motion.py)."""

import pytest

from limb_control import motion
from limb_control.limits import LimitParams
from limb_control.motion import MoveParams

GUIDES = ("up", "down", "left", "right")
GAP = {g: 30.0 for g in GUIDES}
P = LimitParams(margin=0.2, slowdown_zone=1.0, min_speed_fraction=0.15, bend_radius_mm=150.0, bend_slack=1.0,
                bend_stop=True)


def pose(b=(5.0, 5.0, 5.0, 5.0), t=(-5.0, -5.0, -5.0, -5.0)):
    out = {f"bottom_{g}": v for g, v in zip(GUIDES, b)}
    out.update({f"top_{g}": v for g, v in zip(GUIDES, t)})
    return out


def test_straighten_keeps_mean_and_levels():
    pos = pose(b=(4.0, 6.0, 5.5, 4.5))
    t = motion.straighten(pos, "bottom")
    assert set(t) == {f"bottom_{g}" for g in GUIDES}
    assert all(v == pytest.approx(5.0) for v in t.values())
    both = motion.straighten(pose(b=(4, 6, 5, 5), t=(-1, -3, -2, -2)), "both")
    assert both["top_up"] == pytest.approx(-2.0) and both["bottom_left"] == pytest.approx(5.0)


def test_bend_keeps_segment_planar():
    pos = pose()
    t = motion.bend(pos, "top", "up/down", 0.4)
    assert t == {"top_up": pytest.approx(-4.6), "top_down": pytest.approx(-5.4)}
    full = {**pos, **t}
    assert full["top_up"] + full["top_down"] == pytest.approx(full["top_left"] + full["top_right"])
    t = motion.bend(pos, "both", "left/right", -0.2)
    assert t["bottom_left"] == pytest.approx(4.8) and t["bottom_right"] == pytest.approx(5.2)
    assert t["top_left"] == pytest.approx(-5.2)


def test_slide_and_step():
    pos = pose()
    assert motion.slide(pos, "bottom", 1.0) == {f"bottom_{g}": pytest.approx(6.0) for g in GUIDES}
    assert motion.step(pos, "top_left", -0.1) == {"top_left": pytest.approx(-5.1)}


def test_spread_evenly_gives_equal_sections():
    gap = {"up": 30.0, "down": 30.3, "left": 29.7, "right": 30.0}
    t = motion.spread_evenly(gap)
    for g in GUIDES:
        b, tt = t[f"bottom_{g}"], t[f"top_{g}"]
        s1, s2, s3 = b, gap[g] - b + tt, -tt
        assert s1 == pytest.approx(s2) == pytest.approx(s3)
    with pytest.raises(ValueError):
        motion.spread_evenly({"up": 30.0})


def test_builders_need_based_positions():
    pos = pose()
    pos["bottom_up"] = None
    with pytest.raises(ValueError):
        motion.straighten(pos, "bottom")
    assert motion.straighten(pos, "top")  # the other segment is fine


def test_check_targets():
    pos = pose()
    assert motion.check_targets({"bottom_up": 6.0}, pos, GAP, P) == (True, [])
    ok, problems = motion.check_targets({"bottom_up": 0.1}, pos, GAP, P)
    assert not ok and "bottom_up at base" in problems[0]
    p_off = LimitParams(margin=0.2, slowdown_zone=1.0, min_speed_fraction=0.15, bend_stop=False)
    # coupled: B - T <= C - m  ->  bottom_up may go to at most 30 - 0.2 - 5 = 24.8
    assert motion.check_targets({"bottom_up": 24.7}, pos, GAP, p_off)[0]
    ok, problems = motion.check_targets({"bottom_up": 24.9}, pos, GAP, p_off)
    assert not ok and "segments touching on up" in problems[0]
    # just based: sitting at the stop, inside the margin. Moving away is fine, further in is not
    at_stop = pose(b=(0.0, 0.0, 0.0, 0.0), t=(0.0, 0.0, 0.0, 0.0))
    assert motion.check_targets({"bottom_up": 0.1}, at_stop, GAP, P)[0]
    assert motion.check_targets({"top_left": -1.0}, at_stop, GAP, P)[0]
    ok, problems = motion.check_targets({"bottom_up": -0.05}, at_stop, GAP, P)
    assert not ok and len(problems) == 1 and "bottom_up at base" in problems[0]
    # bend limit only when it stops the motors: bottom_up alone from 5 may reach (0.2*5 + 1 + 5)/0.8 = 8.75
    assert motion.check_targets({"bottom_up": 8.7}, pos, GAP, P)[0]
    ok, problems = motion.check_targets({"bottom_up": 9.0}, pos, GAP, P)
    assert not ok and "bend base-bottom up/down" in problems[0]
    assert motion.check_targets({"bottom_up": 9.0}, pos, GAP, p_off)[0]


def test_bend_overruns_warns_only_when_worse():
    pos = pose()
    assert motion.bend_overruns({"bottom_up": 8.7}, pos, GAP, P) == []
    warn = motion.bend_overruns({"bottom_up": 9.0}, pos, GAP, P)
    assert len(warn) == 1 and warn[0].startswith("base-bottom up/down")
    # already past the limit: going back toward straight is no warning, further is
    past = pose(b=(10.0, 5.0, 5.0, 5.0))
    assert motion.bend_overruns({"bottom_up": 9.5}, past, GAP, P) == []
    assert motion.bend_overruns({"bottom_up": 11.0}, past, GAP, P)


def test_move_speeds_coordinated():
    p = MoveParams(tolerance=0.05, slow_zone=0.5, min_frac=0.2, min_drive=0.1)
    v = motion.move_speeds({"a": 2.0, "b": -1.0, "c": 0.01}, 0.6, p)
    assert v["a"] == pytest.approx(0.6)
    assert v["b"] == pytest.approx(-0.3)   # half the distance, half the speed: both arrive together
    assert v["c"] == 0.0                   # within tolerance
    # near the end the move slows, but never below the deadband
    v = motion.move_speeds({"a": 0.2, "b": 0.06}, 0.6, p)
    assert v["a"] == pytest.approx(0.6 * 0.4)
    assert v["b"] == pytest.approx(0.1)
    assert motion.move_speeds({"a": 0.01}, 0.6, p) == {"a": 0.0}
