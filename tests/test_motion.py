import math

import pytest

from spx import motion

PUSH = {"m_s_per_km": 9.5, "toward_deg": 14.0}


def seen(speed, heading, feet):
    """What the finder would measure for an object really moving like this at this height."""
    a, p, k = math.radians(heading), math.radians(PUSH["toward_deg"]), PUSH["m_s_per_km"] * feet / 3280.84
    e = speed * math.sin(a) + k * math.sin(p)
    n = speed * math.cos(a) + k * math.cos(p)
    return {"speed": math.hypot(e, n), "heading": math.degrees(math.atan2(e, n)) % 360, "height_push": PUSH}


def test_the_true_motion_comes_back_at_the_true_height():
    for heading in (0, 77, 190, 284):
        f = seen(240.0, heading, 35000)
        speed, got = motion.at_height(f, 35000)
        assert speed == pytest.approx(240.0) and abs((got - heading + 180) % 360 - 180) < 1e-6


def test_near_the_ground_it_is_the_line_through_the_copies():
    f = seen(240.0, 77, 35000)
    assert motion.at_height(f, 0) == pytest.approx((f["speed"], f["heading"]))
    assert abs(f["heading"] - 77) > 10  # and at 35,000 ft that line is well off


def test_a_tracked_jet():
    """IFA6757, 13 December 2026: reported 273 m/s on 77 at 40,975 ft, measured on 61."""
    f = {"speed": 330.7, "heading": 60.7, "height_push": {"m_s_per_km": 9.38, "toward_deg": 14.4}}
    speed, heading = motion.at_height(f, 40975)
    assert abs(speed - 272.7) < 15 and abs(heading - 77.2) < 4


def test_something_standing_still_has_no_heading_and_the_slowest_is_found():
    f = seen(0.0, 0, 25000)
    assert motion.speed_range(f)[0] < 1 and motion.speed_range(f)[1] > 60
    f = seen(0.0, 0, 30000)
    row = next(r for r in motion.by_height(f) if r["height_ft"] == 30000)
    assert row["speed_m_s"] < 1 and row["heading"] is None


def test_the_other_strip_turns_the_line_but_not_the_push():
    f = seen(100.0, 200, 0)
    speed, heading = motion.at_height(f, 0, other_strip=True)
    assert speed == pytest.approx(100.0) and heading == pytest.approx(20.0)
    assert motion.at_height(f, 40000, other_strip=True)[0] < motion.at_height(f, 40000)[0]


def test_nothing_is_made_up_without_a_height_push():
    f = {"speed": 100.0, "heading": 10.0}
    assert motion.by_height(f) == [] and motion.speed_range(f) is None
