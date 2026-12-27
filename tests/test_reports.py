import datetime as dt
import gzip
import struct

import pytest

from spx import adsb, reports

WHEN = dt.datetime(2026, 1, 1, 12, 0)


def history(path, aircraft, start=WHEN, minutes=(-15, 15)):
    """A history file: `aircraft` is address, name, lat, lon, ft, kt, degrees east a minute."""
    out = b""
    for hx, name, *_ in aircraft:
        out += struct.pack("<ii8s", hx, 1 << 30, name.encode().ljust(8))
    body = b""
    for half in range(minutes[0] * 2, minutes[1] * 2 + 1):
        ms = int(start.replace(tzinfo=dt.timezone.utc).timestamp() * 1000) + half * 30000
        body += struct.pack("<iIIi", adsb.MAGIC, ms >> 32, ms & 0xFFFFFFFF, 30000)
        body += out
        for hx, _, lat, lon, ft, kt, east in aircraft:
            body += struct.pack("<iiihh", hx, int(lat * 1e6), int((lon + east * half / 2) * 1e6),
                                ft // 25, int(kt * 10))
    path.write_bytes(gzip.compress(body))
    return reports.read(path)


def report(**kw):
    return {"cn": "X", "d": "2026-01-01", "t": "1200", "p": "HIGH", "k": "uap", "sum": "",
            "nar": ["ABC123 reported a silver cylinder at FL300."], "loc": "5000N / 10000W",
            "lat": 50.0, "lon": -100.0, "how": "exact", "ap": 0, "ob": "P", **kw}


ME = (0xC00001, "ABC0123", 50.0, -100.0, 30000, 400, 0.1)


def test_reporting_flight_tracked_and_alone_is_a_strong_result(tmp_path):
    r = reports.check(report(), [history(tmp_path / "a", [ME])])
    assert (r["result"], r["strength"]) == ("no tracked aircraft fits", "strong")
    assert r["reporting_flight"] == "ABC0123"


def test_an_aircraft_beside_the_reporting_flight_is_named(tmp_path):
    other = (0xC00002, "XYZ9", 50.02, -100.0, 30500, 400, 0.1)
    r = reports.check(report(), [history(tmp_path / "a", [ME, other])])
    assert (r["result"], r["strength"], r["nearest"]) == ("aircraft nearby", "strong", "XYZ9")


def test_same_place_but_far_above_or_minutes_apart_is_not_near(tmp_path):
    above = (0xC00002, "XYZ9", 50.02, -100.0, 40000, 400, 0.1)
    later = (0xC00003, "XYZ8", 50.0, -101.0, 30000, 400, 0.1)  # same route, ten minutes behind
    r = reports.check(report(), [history(tmp_path / "a", [ME, above, later])])
    assert r["result"] == "no tracked aircraft fits"


def test_an_empty_sky_is_never_called_no_aircraft(tmp_path):
    far = (0xC00002, "XYZ9", 40.0, -80.0, 30000, 400, 0.1)
    r = reports.check(report(), [history(tmp_path / "a", [far])])
    assert r["result"] == "cannot be tested"


def test_a_guessed_place_cannot_be_tested(tmp_path):
    other = (0xC00002, "XYZ9", 50.0, -100.0, 30000, 400, 0.1)
    r = reports.check(report(how="approx: control unit", ap=1), [history(tmp_path / "a", [other])])
    assert r["result"] == "cannot be tested"


def test_aircraft_on_the_ground_do_not_count(tmp_path):
    parked = (0xC00002, "XYZ9", 50.0, -100.0, reports.GROUND, 5, 0)
    r = reports.check(report(), [history(tmp_path / "a", [ME, parked])])
    assert r["near_count"] == 0


def test_the_window_reaches_into_the_next_file():
    assert reports.half_hours(dt.datetime(2026, 1, 1, 0, 10)) == [
        dt.datetime(2025, 12, 31, 23, 30), dt.datetime(2026, 1, 1, 0, 0)]


@pytest.mark.parametrize("loc, lon, want", [("5339N / 06071W", -6.1183, -61.1833),
                                            ("5000N / 10000W", -100.0, -100.0)])
def test_misread_longitudes_are_mended(loc, lon, want):
    assert reports.place(report(loc=loc, lon=lon))[1] == pytest.approx(want, abs=1e-3)


def test_flight_names_and_heights_are_read_from_the_record():
    r = report(nar=["An A320 (C-FGHI/ACA0292) at FL350 near CYYZ"])
    assert reports.flights(r) == ["CFGHI", "ACA292"] and reports.height_ft(r) == 35000
    assert reports.height_ft(report(nar=["a ball at 15 500ft"])) == 15500


def test_a_site_that_refuses_is_asked_once(monkeypatch, tmp_path):
    import urllib.error
    asked = []

    def no(slot, sources):
        asked.append(sources[0])
        raise urllib.error.HTTPError(sources[0], 403, "no", {}, None)
    monkeypatch.setattr(adsb, "DIR", tmp_path)
    monkeypatch.setattr(adsb, "fetch", no)
    monkeypatch.setattr(reports, "PAUSE", 0)
    refused = set()
    for _ in range(2):
        with pytest.raises(Exception):
            reports.get(WHEN, refused)
    assert len(asked) == len(reports.SOURCES) and not any("adsb.lol" in a for a in asked)


def test_a_reporting_flight_far_from_the_recorded_place_weakens_the_result(tmp_path):
    away = (0xC00001, "ABC123", 50.0, -98.0, 30000, 400, 0.0)  # 143 km east
    r = reports.check(report(), [history(tmp_path / "a", [away])])
    assert r["strength"] == "weak" and "km from the recorded place" in r["why"]


def test_an_unnamed_reporting_flight_is_not_mistaken_for_the_object(tmp_path):
    files = [history(tmp_path / "a", [ME])]
    r = reports.check(report(nar=["An aircraft reported a cylinder at FL300."]), files)
    assert r["result"] == "cannot be tested" and "may be the flight" in r["why"]
    r = reports.check(report(nar=["A citizen reported a cylinder."], ob="C"), files)
    assert r["result"] == "aircraft nearby"


def test_the_reporting_flight_is_found_by_its_registration(tmp_path):
    assert reports.canadian_address("CGPBN") == 0xC06C6C  # as sent by C-GPBN
    me = (0xC06C6C, "JZA12", 50.0, -100.0, 30000, 400, 0.1)
    r = reports.check(report(nar=["Jazz JZA8012 (C-GPBN) reported a balloon."]),
                      [history(tmp_path / "a", [me])])
    assert r["reporting_flight"] == "JZA12" and r["result"] == "no tracked aircraft fits"


def test_distances_are_not_read_as_heights():
    for t in ("a balloon 100 feet above the aircraft", "passing within 100ft of a balloon"):
        assert reports.height_ft(report(nar=[t])) is None


def test_an_empty_download_is_not_kept(monkeypatch, tmp_path):
    import io
    monkeypatch.setattr(adsb, "DIR", tmp_path)
    monkeypatch.setattr(adsb.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b""))
    with pytest.raises(ValueError, match="empty"):
        adsb.fetch(WHEN, ("https://example.test/globe_history",))
    assert not list(tmp_path.iterdir())
