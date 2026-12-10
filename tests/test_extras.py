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


def test_six_copy_track_tells_a_turn_from_a_stray_neighbour():
    from spx import heat
    frac = {"blue": 0.0, "nir": 0.26, "green": 0.52, "red": 1.0, "swir16": 1.5, "swir22": 2.12}

    def find(acc):  # copies along +col at 25 px per unit, bending in +row
        return {"row": 100.0, "col": 100.0,
                "blobs": {b: {"dr": 0.5 * acc * frac[b] ** 2, "dc": 25 * frac[b]}
                          for b in ("blue", "nir", "green", "red")}}

    def at(name, acc):
        return (100 + 0.5 * acc * frac[name] ** 2, 100 + 25 * frac[name])

    straight = heat.track6(find(0), {n: at(n, 0) for n in ("swir16", "swir22")}, frac)
    assert not straight["curved"] and straight["worst_heat_off_m"] < 1 and straight["copies"] == 6
    turning = heat.track6(find(6), {n: at(n, 6) for n in ("swir16", "swir22")}, frac)
    assert turning["curved"] and turning["bend_m_s2"] > 40
    stray = heat.track6(find(0), {"swir16": (130.0, 150.0), "swir22": at("swir22", 0)}, frac)
    assert not stray["curved"] and stray["heat_doubtful"]


def test_what_counts_as_compelling():
    from spx.compelling import reasons
    base = {"speed": 150.0, "cross_m_s": 120.0, "blobs": {b: {"peak": 30.0} for b in "bgrn"},
            "aircraft": {"match": None}}
    assert reasons(base) == {}                                                 # ordinary and unmatched
    assert "fast" in reasons({**base, "cross_m_s": 420.0})
    assert "hot" in reasons({**base, "heat": {"swir22": {"found": True, "vs_red": 6.4}}})
    assert "cold" in reasons({**base, "heat": {"swir16": {"found": False}, "swir22": {"found": False}}})
    assert "curved" in reasons({**base, "track6": {"curved": True, "worst_heat_off_m": 60, "bend_m_s2": 40}})
    assert reasons({**base, "cross_m_s": 420.0, "aircraft": {"match": {"callsign": "X"}}}) == {}   # a flight explains it
    assert reasons({**base, "cross_m_s": 420.0, "wind": {"drifting": True}}) == {}                 # drifting
    assert reasons({**base, "cross_m_s": 420.0, "aircraft": {"error": "403"}}) == {}               # not checked yet


def test_hand_labels_override_the_rules(tmp_path, monkeypatch):
    from spx import compelling, store
    monkeypatch.setattr(store, "COMPELLING", tmp_path)
    res = {"scene": "S2B_X", "key": "S2B_X__w72", "datetime": "2026-10-28T15:53:00Z", "aoi": "w72",
           "_dir": str(tmp_path / "none"), "finds": []}
    plain = {"n": 0, "lat": 36.5, "lon": -75.2, "speed": 150.0, "cross_m_s": 100.0,
             "blobs": {b: {"peak": 30.0} for b in "bgrn"}, "aircraft": {"match": None}}
    hot = {**plain, "n": 1, "lat": 36.7, "heat": {"swir22": {"found": True, "vs_red": 6.0}}}
    assert compelling.effective(res, plain) == {} and "hot" in compelling.effective(res, hot)
    compelling.set_label(res, plain, True)      # you tick an ordinary one
    compelling.set_label(res, hot, False)       # you untick one the rules flagged
    assert "picked" in compelling.effective(res, plain) and compelling.effective(res, hot) == {}
    moved = {**plain, "lat": 36.5004}           # found again a few metres off: same label
    assert compelling.label_for(res, moved) is True
    labels = compelling.load_labels()
    assert {(l["compelling"], tuple(l["rules_said"])) for l in labels} == {(True, ()), (False, ("hot",))}
    d = compelling.write_folder(res, hot, {"hot": "x"}, tmp_path)
    compelling.unselect(res, hot, tmp_path)
    assert not d.exists() and (tmp_path / "_unselected" / d.name / "details.json").exists()


def test_a_ship_is_not_compelling():
    from spx.compelling import reasons
    ship = {"speed": 38.0, "cross_m_s": 15.0, "overlay_before": 0.92, "aircraft": {"match": None},
            "blobs": {b: {"peak": 500.0} for b in "bgrn"},
            "track6": {"curved": True, "worst_heat_off_m": 47, "bend_m_s2": 51}}
    assert reasons(ship) == {}
    assert "curved" in reasons({**ship, "overlay_before": 0.3})
