import math

from spx import wind
from spx.annotate import link_passes

PROFILE = [(0.0, 5.0, 0.0), (5000.0, 15.0, 0.0), (10000.0, 30.0, 5.0), (20000.0, 10.0, 0.0)]
PUSH = (9.6 * math.sin(math.radians(13)), 9.6 * math.cos(math.radians(13)))  # m/s per km


def test_balloon_at_10km_fits_the_wind_and_a_jet_does_not():
    balloon = (30.0 + 10 * PUSH[0], 5.0 + 10 * PUSH[1])  # wind at 10 km plus the height push
    fit = wind.best_fit(balloon, PUSH, PROFILE)
    assert fit["drifting"] and abs(fit["height_ft"] - 32800) < 700
    jet = (-240.0, 20.0)
    assert not wind.best_fit(jet, PUSH, PROFILE)["drifting"]


def res(scene, time, finds):
    return {"scene": scene, "key": scene, "datetime": time, "finds": finds}


def test_only_slow_things_are_linked_between_passes():
    still = {"n": 0, "lat": 36.5, "lon": -75.2, "speed": 3.0, "heading": 90.0}
    jet = {"n": 1, "lat": 36.9, "lon": -75.8, "speed": 240.0, "heading": 270.0}
    again = {"n": 0, "lat": 36.5, "lon": -75.19, "speed": 2.0, "heading": 80.0}
    a = res("S2B_T18SVF_x", "2025-07-25T15:53:00Z", [still, jet])
    b = res("S2A_T18SVF_y", "2025-07-25T16:03:00Z", [again])
    link_passes([a, b])
    assert still["other_pass"]["satellite"] == "S2A" and "other_pass" not in jet
