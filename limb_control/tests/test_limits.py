import pytest

from limb_control.config import ALL_MOTORS
import math

from limb_control.limits import (
    LimitParams, bend_info, build_constraints, guide_table, headroom, limit_speeds, speed_factor,
)

# bend limit: radius 150 mm with 60 mm guide spacing -> kappa 0.4; slack 1.0; enforced
P = LimitParams(margin=1.0, slowdown_zone=5.0, min_speed_fraction=0.2, bend_radius_mm=150.0, bend_slack=1.0,
                bend_stop=True)
NO_BEND = LimitParams(margin=1.0, slowdown_zone=5.0, min_speed_fraction=0.2, bend_stop=False)


def unbased():
    return {m: None for m in ALL_MOTORS}


def based(b=50.0, t=-50.0):
    pos = {}
    for m in ALL_MOTORS:
        pos[m] = b if m.startswith("bottom") else t
    return pos


GAP = {"up": 300.0, "down": 300.0, "left": 300.0, "right": 300.0}


def test_unbased_motors_move_freely():
    wanted = {m: -1.0 for m in ALL_MOTORS}
    allowed, reasons = limit_speeds(wanted, unbased(), GAP, P)
    assert allowed == wanted
    assert reasons == {}
    assert build_constraints(unbased(), GAP, P) == []


def test_bottom_base_limit_blocks_only_toward_base():
    # end-stop limit alone (a single motor at the stop is also bend-limited, see test_bend_limit_*)
    pos = based(b=1.0)  # exactly at margin
    allowed, reasons = limit_speeds({"bottom_up": -0.5}, pos, {}, NO_BEND)
    assert allowed["bottom_up"] == 0.0
    assert "base" in reasons["bottom_up"]
    allowed, _ = limit_speeds({"bottom_up": 0.5}, pos, {}, NO_BEND)
    assert allowed["bottom_up"] == 0.5  # moving away is always allowed


def test_top_tip_limit():
    pos = based(t=-1.0)
    allowed, _ = limit_speeds({"top_left": 0.5}, pos, {}, NO_BEND)
    assert allowed["top_left"] == 0.0
    allowed, _ = limit_speeds({"top_left": -0.5}, pos, {}, NO_BEND)
    assert allowed["top_left"] == -0.5


def test_coupled_limit_follows_other_segment():
    # top segment 100 below the tip, so the bottom may go up to C - 100 - m = 199
    P = NO_BEND
    pos = based(b=50.0, t=-100.0)
    room, name = headroom("bottom_up", 1.0, pos, build_constraints(pos, GAP, P))
    assert room == pytest.approx(300 - 100 - 1 - 50)
    assert "touching" in name
    # top moves down 60 -> the bottom's ceiling drops by 60
    pos["top_up"] = -160.0
    room2, _ = headroom("bottom_up", 1.0, pos, build_constraints(pos, GAP, P))
    assert room2 == pytest.approx(room - 60)
    # and the top's floor depends on the bottom
    room_top, _ = headroom("top_up", -1.0, pos, build_constraints(pos, GAP, P))
    assert room_top == pytest.approx(300 - 1 - 50 - 160)


def test_coupled_limit_needs_gap_constant():
    pos = based(b=50.0, t=-100.0)
    room, name = headroom("bottom_up", 1.0, pos, build_constraints(pos, {}, P))
    # without C only the bend limits restrict upward motion of a single motor
    assert "touching" not in (name or "")


def test_slowdown_zone():
    assert speed_factor(None, P) == 1.0
    assert speed_factor(10.0, P) == 1.0
    assert speed_factor(2.5, P) == pytest.approx(0.5)
    assert speed_factor(0.1, P) == pytest.approx(0.2)  # min fraction
    assert speed_factor(0.0, P) == 0.0
    assert speed_factor(-3.0, P) == 0.0


def test_bend_limit_section1():
    """|s_a - s_b| <= 0.4 * mean + 1. bottom_up alone from 50: x <= 0.4 * (50 + x/2) + 1 -> x <= 26.25."""
    pos = based(b=50.0)
    room, name = headroom("bottom_up", 1.0, pos, build_constraints(pos, {}, P))
    assert room == pytest.approx(26.25)
    assert "bend base-bottom" in name
    # moving the opposite guide the same way reduces the bend: unrestricted by bend
    pos["bottom_up"] = 75.0
    room_down, _ = headroom("bottom_down", 1.0, pos, build_constraints(pos, {}, P))
    assert room_down is None or room_down > 1.0


def test_bend_limit_grows_with_section_length():
    rooms = []
    for b in (0.0, 10.0, 36.0):
        pos = based(b=b)
        rooms.append(headroom("bottom_up", 1.0, pos, build_constraints(pos, {}, P))[0])
    assert rooms == [pytest.approx(1.25), pytest.approx(6.25), pytest.approx((1 + 0.4 * 36) / 0.8)]


def test_bend_limit_top_section():
    pos = based(t=-36.0)
    room, name = headroom("top_left", 1.0, pos, build_constraints(pos, {}, P))  # left section 3 gets shorter
    assert "bend top-tip left/right" in name
    assert room == pytest.approx((1 + 0.4 * 36) / 1.2)


def test_bend_limit_middle_section_uses_gap():
    pos = based(b=50.0, t=-100.0)
    gap = dict(GAP)
    gap["up"] = 310.0  # unequal C: up section 2 already 10 longer
    c = [x for x in build_constraints(pos, gap, P) if x.name.startswith("bend bottom-top up/down")]
    assert len(c) == 2
    g = guide_table(pos, gap)
    assert g["up"]["s2"] - g["down"]["s2"] == pytest.approx(10.0)
    info = {b.name: b for b in bend_info(g, P)}["bottom-top up/down"]
    assert info.allowed == pytest.approx(0.4 * 155 + 1)
    assert min(x.slack(pos) for x in c) == pytest.approx(info.allowed - 10.0)


def test_bend_info_angle_radius_direction():
    pos = based(b=36.0)
    pos["bottom_up"], pos["bottom_down"] = 46.0, 26.0
    info = {b.name: b for b in bend_info(guide_table(pos, GAP), P)}
    b = info["base-bottom up/down"]
    assert b.angle_deg == pytest.approx(math.degrees(20 / 60))
    assert b.radius_mm == pytest.approx(36 / (20 / 60))
    assert b.toward == "down" and b.use == pytest.approx(20 / (0.4 * 36 + 1))
    assert info["base-bottom left/right"].radius_mm == math.inf and info["base-bottom left/right"].use == 0


def test_bend_warn_mode_does_not_limit():
    pos = based(b=36.0)
    pos["bottom_up"] = 66.0
    assert not any(c.name.startswith("bend") for c in build_constraints(pos, GAP, NO_BEND))
    allowed, reasons = limit_speeds({"bottom_up": 0.5}, pos, GAP, NO_BEND)
    assert allowed["bottom_up"] == 0.5 and not reasons
    over = [b for b in bend_info(guide_table(pos, GAP), NO_BEND) if b.use > 1]
    assert [b.name for b in over] == ["base-bottom up/down"]
    # enforced: blocked
    allowed, reasons = limit_speeds({"bottom_up": 0.5}, pos, GAP, P)
    assert allowed["bottom_up"] == 0.0 and "bend" in reasons["bottom_up"]


def test_coordinated_scaling_keeps_shape():
    pos = based(b=50.0, t=-100.0)
    pos["bottom_up"] = 197.0  # 2 from the coupled limit (C - |T| - m = 199)
    wanted = {f"bottom_{g}": 1.0 for g in ("up", "down", "left", "right")}
    # bend limit off for this check
    p = NO_BEND
    allowed, _ = limit_speeds(wanted, pos, GAP, p, coordinated=True)
    assert len(set(allowed.values())) == 1
    assert allowed["bottom_down"] == pytest.approx(0.4)
    allowed_ind, _ = limit_speeds(wanted, pos, GAP, p, coordinated=False)
    assert allowed_ind["bottom_down"] == 1.0
    assert allowed_ind["bottom_up"] == pytest.approx(0.4)


def test_violated_limit_allows_recovery():
    pos = based(b=-5.0)  # pushed below the base margin (e.g. based slightly high)
    allowed, _ = limit_speeds({"bottom_left": -0.3, "bottom_right": 0.3}, pos, {}, NO_BEND, coordinated=False)
    assert allowed["bottom_left"] == 0.0
    assert allowed["bottom_right"] == 0.3


def test_bend_limits_can_be_switched_off():
    pos = based(b=50.0, t=-100.0)
    pos["bottom_up"] = 79.5
    names = [c.name for c in build_constraints(pos, GAP, NO_BEND)]
    assert not any(n.startswith("bend") for n in names)
    assert any("touching" in n for n in names) and any("base" in n for n in names)  # other limits stay
    room, name = headroom("bottom_up", 1.0, pos, build_constraints(pos, GAP, NO_BEND))
    assert "touching" in name
    assert any(n.startswith("bend") for n in (c.name for c in build_constraints(pos, GAP, NO_BEND, bend=True)))


def test_limb_yml_bend_limit_warns_by_default():
    from limb_control.config import load_settings
    p = LimitParams.from_settings(load_settings())
    assert p.bend_stop is False
    assert p.guide_spacing_mm == 60.0 and p.kappa == pytest.approx(60.0 / p.bend_radius_mm)


def test_guide_left_at_the_stops_counts_in_end_sections():
    """bottom_stop / top_stop: guide still between the plates at the stops (only bend limit and shape)."""
    q = LimitParams(margin=1.0, slowdown_zone=5.0, min_speed_fraction=0.2, bend_stop=True,
                    bottom_stop=15.0, top_stop=20.0)
    pos = based(b=0.0, t=0.0)
    g = guide_table(pos, GAP, q)
    assert g["up"]["s1"] == 15.0 and g["up"]["s3"] == 20.0 and g["up"]["s2"] == 300.0
    assert guide_table(pos, GAP)["up"]["s1"] == 0.0
    # a lone bottom motor at its stop: (1 + 0.4 * 15) / 0.8 instead of 1.25
    room, name = headroom("bottom_up", 1.0, pos, build_constraints(pos, GAP, q))
    assert room == pytest.approx((1 + 0.4 * 15) / 0.8) and "bend base-bottom" in name
    # end-stop limits unchanged
    room, name = headroom("bottom_up", -1.0, pos, build_constraints(pos, GAP, q))
    assert "at base" in name
    p = LimitParams.from_settings({"limits": {"margin": 0.2, "slowdown_zone": 1, "min_speed_fraction": 0.1},
                                   "geometry": {"bottom_stop_mm": 30.0, "top_stop_mm": 10.0, "mm_per_unit": 2.0}})
    assert (p.bottom_stop, p.top_stop) == (15.0, 5.0)
