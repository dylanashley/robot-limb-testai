"""Sensor filters, using the patterns recorded on the real limb (2026-12-03)."""

from limb_control.sensors import CurrentFilter, EncoderFilter, SensorParams

P = SensorParams()


def test_startup_garbage_encoder_rejected():
    f = EncoderFilter(P)
    # bottom_up sent 27 readings of 100253717.0 right after connecting, then 0.0059
    for _ in range(27):
        assert f.feed(100253717.0) == (False, False)
    assert f.feed(0.0059) == (True, False)
    assert f.last == 0.0059
    assert f.rejected == 27


def test_single_encoder_glitch_ignored_but_reset_accepted():
    f = EncoderFilter(P)
    for v in (1.0, 1.01, 1.02):
        f.feed(v)
    assert f.feed(80.0) == (False, False)      # one-off glitch
    assert f.feed(1.03) == (True, False)       # back to normal: glitch discarded
    # a real reset (ESP reboot -> encoder restarts near 0 far from 40): persists
    f2 = EncoderFilter(P)
    f2.feed(40.0)
    results = [f2.feed(0.0 + i * 0.01) for i in range(P.encoder_confirm)]
    assert results[-1] == (True, True)
    assert all(r == (False, False) for r in results[:-1])
    assert f2.resets == 1 and abs(f2.last - 0.04) < 1e-9


def test_inconsistent_jumps_never_accepted():
    f = EncoderFilter(P)
    f.feed(0.0)
    for v in (50, 900, 50, 900, 50, 900, 50, 900):
        assert f.feed(v)[0] is False
    assert f.last == 0.0


def test_nan_and_non_numbers_rejected():
    f = EncoderFilter(P)
    assert f.feed(float("nan")) == (False, False)
    assert f.feed(None) == (False, False)
    c = CurrentFilter(P)
    assert c.feed(float("inf")) is None


def test_current_garbage_rejected_and_median():
    c = CurrentFilter(P)
    for v in (1096739.0, 1096805.0, 1096840.0):  # start-up garbage seen on bottom_left
        assert c.feed(v) is None
    vals = [14.1, 14.2, 25.0, 14.0, 14.3]  # one spike inside the window
    out = [c.feed(v) for v in vals]
    assert out[-1] == 14.2  # median ignores the spike


def test_stuck_current_sensor_detected():
    c = CurrentFilter(P)
    for _ in range(P.current_stuck_samples + 1):
        c.feed(19.572)  # top_right
    assert c.stuck
    c.feed(19.6)
    assert not c.stuck
    noisy = CurrentFilter(P)
    for i in range(100):
        noisy.feed(14.0 + (i % 7) * 0.03)
    assert not noisy.stuck


def test_params_from_settings():
    p = SensorParams.from_settings({"sensors": {"warmup_s": 2, "encoder_confirm": 3, "unknown": 1}})
    assert p.warmup_s == 2.0 and p.encoder_confirm == 3
