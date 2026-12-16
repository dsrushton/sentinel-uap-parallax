import numpy as np

from spx import geometry


def fake_geo():
    """Two strips side by side: the west one looks blue-first, the east one red-first."""
    n = 23
    cols = np.tile(np.arange(n), (n, 1))
    def strip(mask, sign):
        blue = (np.where(mask, 0.10, np.nan), np.where(mask, 0.0, np.nan))
        red = (np.where(mask, 0.10, np.nan), np.where(mask, sign * 0.0096, np.nan))
        return {1: blue, 3: red}
    return {"ulx": 400000.0, "uly": 4100000.0, "crs": "EPSG:32618", "step": 5000.0,
            "strips": {1: strip(cols <= 11, -1), 2: strip(cols >= 11, +1)}}


def result(col):
    return {"scene": "X", "finds": [{"row": 5000, "col": col, "speed": 240.0, "heading": 270.0,
                                     "aircraft": {"match": {"speed_m_s": 240.0, "track_deg": 270.0,
                                                            "alt_ft": 30000}}}],
            "window": {"transform": [10, 0, 400000, 0, -10, 4100000], "crs": "EPSG:32618"}}


def test_the_strip_is_read_from_the_mask_when_there_is_one(monkeypatch):
    """The 5 km grids put this find on the west strip; the per-pixel map says east."""
    from rasterio.transform import from_origin
    monkeypatch.setattr(geometry, "load", lambda *_: fake_geo())
    monkeypatch.setattr(geometry, "metadata_href", lambda s: "")
    a = np.ones((1098, 1098), np.uint8)
    a[:, 530:] = 2  # the real hand-over is at 53 km, not the 55 km the grids suggest
    mask = {b: (a, from_origin(400000, 4100000, 100, 100)) for b in ("blue", "green", "red", "nir")}
    monkeypatch.setattr(geometry, "masks", lambda _: mask)
    r = result(5380)  # 53.8 km east
    r["finds"][0]["blobs"] = {b: {"dr": 0, "dc": 10 * i} for i, b in enumerate(("blue", "nir", "green", "red"))}
    geometry.annotate(r, {})
    f = r["finds"][0]
    assert f["strip"]["number"] == 2 and f["strip"]["source"] == "mask" and f["heading_certain"]
    assert f["heading"] == 90.0 and f["strip"]["edge_m"] == 900
    r = result(5290)  # copies either side of the hand-over: not certain
    r["finds"][0]["blobs"] = {"blue": {"dr": 0, "dc": 0}, "red": {"dr": 0, "dc": 30}}
    geometry.annotate(r, {})
    assert not r["finds"][0]["heading_certain"] and r["finds"][0]["strip"]["by_copy"] == {"blue": 1, "red": 2}


def test_heading_is_turned_round_on_a_red_first_strip(monkeypatch):
    monkeypatch.setattr(geometry, "load", lambda *_: fake_geo())
    monkeypatch.setattr(geometry, "metadata_href", lambda s: "")
    west, east = result(2000), result(9000)
    geometry.annotate(west, {})
    geometry.annotate(east, {})
    assert west["finds"][0]["heading"] == 270.0 and west["finds"][0]["strip"]["blue_first"]
    assert east["finds"][0]["heading"] == 90.0 and not east["finds"][0]["strip"]["blue_first"]
    assert east["finds"][0]["heading_raw"] == 270.0
    geometry.annotate(east, {})  # running it again must not turn it back
    assert east["finds"][0]["heading"] == 90.0


def test_near_a_strip_edge_the_heading_is_not_certain(monkeypatch):
    monkeypatch.setattr(geometry, "load", lambda *_: fake_geo())
    monkeypatch.setattr(geometry, "metadata_href", lambda s: "")
    r = result(5520)  # 55.2 km east: the strips meet at 55 km
    geometry.annotate(r, {})
    assert not r["finds"][0]["heading_certain"]
