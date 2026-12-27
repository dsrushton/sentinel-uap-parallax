from datetime import datetime, timezone
from types import SimpleNamespace

from spx import match as m


def item(name, when, coll=m.COLLECTION, platform="sentinel-2a"):
    return SimpleNamespace(id=name, collection_id=coll, datetime=when, assets={},
                           properties={"platform": platform, "eo:cloud_cover": 5.0})


class Catalogue:
    """Answers a search with the items inside its dates, as the real one does."""
    def __init__(self, *items):
        self.all = items

    def search(self, collections, intersects, datetime, query=None):
        if isinstance(datetime, str):
            a, b = (m.when(x + "T00:00:00") for x in datetime.split("/"))
        else:
            a, b = datetime
        want = query["platform"]["eq"] if query else None
        got = [i for i in self.all if i.collection_id in collections and a <= i.datetime <= b
               and want in (None, i.properties["platform"])]
        return SimpleNamespace(items=lambda: got)


def at(*a):
    return datetime(*a, tzinfo=timezone.utc)


REPORT = {"id": "x", "utc": "2023-09-09T15:50:00Z", "lat": 45.4, "lon": -72.8, "pos_km": 3}


def test_window_and_loiter():
    assert m.classify(10) == m.classify(-10) == "in-window"
    assert m.classify(10.1) == "outside"
    assert m.classify(-54, loiter=True) == "loiter"
    assert m.classify(60.1, loiter=True) == "outside"


def test_weak_position_is_not_searched():
    for pos in (None, "", 0, 25):
        assert m.match({**REPORT, "pos_km": pos}, None)["match"] == "weak-place"


def test_no_pass_is_kept():
    assert m.match(REPORT, Catalogue())["match"] == "none"


def test_collection_1_wins_and_cloud_is_local(monkeypatch):
    t = at(2023, 9, 9, 15, 50, 40)
    monkeypatch.setattr(m, "local_cloud", lambda *a: (0.93, 1.0))
    out = m.match(REPORT, Catalogue(item("old", t, m.OLD_COLLECTION), item("new", t)))
    assert (out["match"], out["scene"], out["gap_min"]) == ("in-window", "new", 0.7)
    assert out["cloud"] == 0.93 and out["tile_cloud"] == 5.0


def test_strip_that_missed_the_place(monkeypatch):
    monkeypatch.setattr(m, "local_cloud", lambda *a: None)
    out = m.match(REPORT, Catalogue(item("new", at(2023, 9, 9, 15, 50))))
    assert out["match"] == "outside-strip"


def test_old_scene_time_is_worked_back_from_a_later_pass(monkeypatch):
    monkeypatch.setattr(m, "local_cloud", lambda *a: (0.0, 1.0))
    # Listed at 16:21, but the same satellite passes at 16:30:20 on the 10-day repeat.
    cat = Catalogue(item("old", at(2018, 9, 22, 16, 21), m.OLD_COLLECTION),
                    item("ref", at(2020, 9, 11, 16, 30, 20)))
    out = m.match({**REPORT, "utc": "2018-09-22T16:30:00Z"}, cat)
    assert out["gap_min"] == 0.3 and out["time_from"] == "repeat"
