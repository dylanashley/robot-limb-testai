"""Limb shape from the section lengths (shape.py)."""

import math

import pytest

from limb_control.limits import LimitParams, guide_table
from limb_control.shape import Geometry, limb_shape

GUIDES = ("up", "down", "left", "right")
GAP = {g: 108.0 for g in GUIDES}
G = Geometry()


def pose(b=36.0, t=-36.0, **kw):
    p = {f"bottom_{g}": b for g in GUIDES}
    p.update({f"top_{g}": t for g in GUIDES})
    p.update(kw)
    return p


def test_straight_limb():
    sh = limb_shape(guide_table(pose(), GAP), G)
    assert sh.complete and sh.reason == ""
    height = 3 * 36 + 2 * G.segment_mm + G.tip_plate_mm   # from the base plate's face
    for plane in sh.planes.values():
        x, y, head = plane.tip
        assert x == pytest.approx(0.0) and head == pytest.approx(0.0)
        assert y == pytest.approx(height)
    assert sh.segment_pos == {"bottom": pytest.approx(36.0), "top": pytest.approx(-36.0)}
    assert all(s["radius_mm"] == math.inf for s in sh.sections.values())


def test_bottom_motor_bend_is_an_s_bend():
    # bottom_up +10 / bottom_down -10: base-bottom up guide 20 longer -> bends toward down by 20/60 rad,
    # and the bottom-top section gets the opposite difference
    sh = limb_shape(guide_table(pose(bottom_up=46.0, bottom_down=26.0), GAP), G)
    ud = sh.planes["up/down"]
    sec = [p for p in ud.pieces if p.name == "base-bottom"][0]
    assert sec.angle_deg == pytest.approx(math.degrees(20 / 60))
    bottom = [p for p in ud.pieces if p.name == "bottom"][0]
    assert bottom.heading_deg == pytest.approx(math.degrees(20 / 60))
    mid = [p for p in ud.pieces if p.name == "bottom-top"][0]
    assert mid.angle_deg == pytest.approx(-math.degrees(20 / 60))
    assert ud.tip[0] > 15            # tip pushed toward down (+x), but parallel to the base again
    assert ud.tip[2] == pytest.approx(0.0, abs=1e-9)
    # the guide on the inside of the bend (down) is shorter along the drawing too
    da = sum(math.dist(a, b) for a, b in zip(sec.guide_a, sec.guide_a[1:]))
    db = sum(math.dist(a, b) for a, b in zip(sec.guide_b, sec.guide_b[1:]))
    assert (da, db) == (pytest.approx(46.0, rel=1e-3), pytest.approx(26.0, rel=1e-3))
    assert sh.planes["left/right"].tip[0] == pytest.approx(0.0)


def test_tip_angle_fixed_by_gap_constants():
    """The guides are fixed at base and tip: the angles of the three sections always add up to
    (C_a - C_b) / spacing, whatever the motors do."""
    gap = dict(GAP, up=114.0)            # up guide 6 units longer in total
    for p in (pose(), pose(bottom_up=40.0, top_down=-30.0), pose(bottom_down=50.0, top_up=-20.0, top_left=-40.0)):
        ud = limb_shape(guide_table(p, gap), G).planes["up/down"]
        assert ud.tip[2] == pytest.approx(math.degrees(6 / 60))


def test_not_based_stops_the_chain():
    p = pose()
    p.update({f"top_{g}": None for g in GUIDES})
    sh = limb_shape(guide_table(p, GAP), G)
    assert not sh.complete and "top segment not based" in sh.reason
    names = [x.name for x in sh.planes["up/down"].pieces]
    assert names == ["base", "base-bottom", "bottom"]
    sh = limb_shape(guide_table(pose(), {}), G)
    assert "Mark touching" in sh.reason
    sh = limb_shape(guide_table({m: None for m in p}, GAP), G)
    assert "bottom segment not based" in sh.reason and [x.name for x in sh.planes["up/down"].pieces] == ["base"]


def test_stop_lengths_lengthen_end_sections():
    q = LimitParams(bottom_stop=15.0, top_stop=20.0)
    plain = limb_shape(guide_table(pose(), GAP), G).planes["up/down"].tip[1]
    longer = limb_shape(guide_table(pose(), GAP, q), G).planes["up/down"].tip[1]
    assert longer - plain == pytest.approx(35.0)
