"""Naming the reporting aircraft, on made-up traffic."""

import datetime as dt

import numpy as np
import pytest

pytest.importorskip("airportsdata")
from spx import jets  # noqa: E402

DAY = dt.datetime(2026, 4, 21, tzinfo=dt.timezone.utc)
MDW, MCO, TPA = (41.786, -87.753), (28.429, -81.309), (27.975, -82.533)
TEXT = ("PRELIM INFO FROM FAA OPS: CHICAGO, IL/UAS SIGHTING/1200C/CHICAGO TRACON ADVISED, B738, "
        "MCO - MDW, REPORTED SILVER UAS WHILE NW BOUND AT 3,000 FEET 8 SE MDW. NO EVASIVE ACTION TAKEN.")


def flight(hx, name, start, end, leave, land):
    """One aircraft flown straight, a point every 30 s: rows of t, hex, lat, lon, alt."""
    t = np.arange(leave * 60, land * 60 + 1, 30.0)
    f = (t - t[0]) / (t[-1] - t[0])
    alt = np.minimum(35000, np.minimum((t - t[0]) * 30, 1000 + (t[-1] - t) * 15))
    return name, hx, np.c_[t + DAY.timestamp(), np.full_like(t, hx), start[0] + f * (end[0] - start[0]),
                           start[1] + f * (end[1] - start[1]), alt]


def loader(*flights):
    def load(s):
        a = s.replace(tzinfo=dt.timezone.utc).timestamp()
        rows = np.concatenate([f[2] for f in flights])
        rows = rows[(rows[:, 0] >= a) & (rows[:, 0] < a + 1800)]
        here = set(rows[:, 1].astype(int))
        return {"t": rows[:, 0], "hex": rows[:, 1].astype(int), "lat": rows[:, 2], "lon": rows[:, 3],
                "alt": rows[:, 4], "gs": np.full(len(rows), 300.0),
                "names": {f[1]: f[0] for f in flights if f[1] in here}}
    return load


def report(**kw):
    return {"id": "r1", "utc": "2026-04-21T17:00:00Z", "lat": MDW[0] - 0.1, "lon": MDW[1] + 0.05,
            "pos_km": 7, "altitude_ft": 3000, "text": TEXT} | kw


def test_reads_the_route_type_and_heading():
    p = jets.parse(TEXT)
    assert p["type"] == "B738" and p["heading"] == 315
    assert p["from"] == pytest.approx(MCO, abs=0.01) and p["to"] == pytest.approx(MDW, abs=0.01)
    far = jets.parse("CHICAGO TRACON ADVISED, B789, LONDON, ENGLAND (EGLL) - ORD, REPORTED WHITE UAS")
    assert far["type"] == "B789" and far["from"][0] == pytest.approx(51.47, abs=0.02)


def test_names_the_flight_from_the_stated_origin_and_corrects_the_time():
    # Two jets land three minutes apart after sharing most of the way up from Florida.
    load = loader(flight(1, "SWA2619", MCO, MDW, 14 * 60 + 40, 17 * 60 + 14),
                  flight(2, "SWA2084", TPA, MDW, 14 * 60 + 40, 17 * 60 + 11))
    r = jets.identify(report(), load)
    assert (r["result"], r["flight"]) == ("named", "SWA2619")
    assert 9 <= r["off_min"] <= 15 and r["utc"] == r["passed_utc"] != r["logged_utc"]


def test_a_flight_from_elsewhere_is_not_named_and_nothing_is_dropped():
    load = loader(flight(2, "SWA2084", (25.0, -100.0), MDW, 14 * 60 + 30, 17 * 60 + 5))
    r = jets.identify(report(), load)
    assert r["result"] == "not found" and r["utc"] == r["logged_utc"] and r["id"] == "r1"


def test_seen_only_on_the_way_is_likely_and_leaves_the_time_alone():
    name, hx, rows = flight(1, "SWA2619", MCO, MDW, 14 * 60 + 40, 17 * 60 + 14)
    late = name, hx, rows[rows[:, 0] > DAY.timestamp() + (15 * 60 + 10) * 60]
    r = jets.identify(report(), loader(late))
    assert (r["result"], r["flight"]) == ("likely", "SWA2619") and r["utc"] == r["logged_utc"]


def test_before_the_history_starts():
    assert jets.identify(report(utc="2021-03-29T18:45:00Z"), None)["result"] == "not checked"


@pytest.mark.parametrize("kind,name,ok", [
    ("B712", "DAL2417", True), ("B712", "SWA12", False), ("CRJ2", "SKW4800", True),
    ("CRJ2", "UAL529", False), ("B738", "LXJ200", False), ("A320", "SWA12", False),
    ("C172", "N123AB", True), ("C172", "DAL1", False), ("BCS3", "AAL2980", False), ("BCS3", "JBU12", True)])
def test_type_and_callsign(kind, name, ok):
    assert jets.suits(kind, name) is ok
