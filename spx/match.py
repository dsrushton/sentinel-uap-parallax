"""Match dated, placed reports to the Sentinel-2 pass worth searching.

Input is a JSON list (or CSV) of reports with: id, utc (ISO), lat, lon, pos_km (how far out
the position may be), and optionally rating and loiter. For each report this asks the
catalogue for every pass over the point on the days around it, keeps the nearest in time, and
reads the cloud over the place itself (not the whole tile) from the scene classification.

Only well-placed reports are looked up. One with no pos_km, or more than MAX_POS_KM, comes back
labelled "weak-place": a report filed under an airport rarely happened at the airport, so its
position should be worked out from the wording (distance, direction, runway) first.

Nothing is dropped: a report with no pass comes back labelled "none". A pass counts as usable
within WINDOW_MIN of the report, or within LOITER_MIN when the report is marked as a loiter.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from .config import COLLECTION, STAC_URL

# Older processing of the same passes. Collection-1 has almost nothing before November 2017 or
# in 2022, so without this those years look as if the satellite never came.
OLD_COLLECTION = "sentinel-2-l2a"
WINDOW_MIN = 10.0  # minutes either side of the report
LOITER_MIN = 60.0  # the same, for something the record says stayed around
MAX_POS_KM = 10.0  # a position vaguer than this is not worth a search
LOOK_H = 12.0  # how far either side of the report to look for a pass
CLOUD_BOX_KM = 10.0  # half-width of the box the cloud is read in
SCL_NODATA = 0
# Until November 2018 the older collection gives the start of the whole strip as the time of
# every scene in it, up to 15 minutes before the place was imaged; for some scenes in early
# 2019 it is as much as 16 minutes late.
TIMES_GOOD_FROM = datetime(2019, 8, 1, tzinfo=timezone.utc)
# Each satellite comes back over the same place at the same clock time every 10 days, so a
# later pass with a sound time gives the time of an earlier one.
REPEAT = timedelta(days=10)
REPEAT_YEAR = "2020-03-01/2020-12-31"


def load_reports(path: str | Path) -> list[dict]:
    path = Path(path)
    if path.suffix == ".csv":
        with path.open(newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    return json.loads(path.read_text(encoding="utf-8"))


def when(text: str) -> datetime:
    t = datetime.fromisoformat(text.replace("Z", "+00:00"))
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def classify(gap_min: float, loiter: bool = False) -> str:
    if abs(gap_min) <= WINDOW_MIN:
        return "in-window"
    return "loiter" if loiter and abs(gap_min) <= LOITER_MIN else "outside"


def repeat_time(client, lat: float, lon: float, t: datetime, platform: str) -> datetime | None:
    """When this satellite was over the point nearest to t, worked back from its 2020 passes."""
    items = client.search(
        collections=[COLLECTION], intersects={"type": "Point", "coordinates": [lon, lat]},
        datetime=REPEAT_YEAR, query={"platform": {"eq": platform}},
    ).items()
    back = [i.datetime - REPEAT * round((i.datetime - t) / REPEAT) for i in items]
    return min(back, key=lambda b: abs(b - t), default=None)


def passes(client, lat: float, lon: float, t: datetime) -> list[dict]:
    """Every pass over the point within LOOK_H of t, nearest first, one entry per satellite
    and overflight. A Collection-1 scene is preferred where both collections have the pass."""
    span = timedelta(hours=LOOK_H)
    items = client.search(
        collections=[COLLECTION, OLD_COLLECTION],
        intersects={"type": "Point", "coordinates": [lon, lat]},
        datetime=[t - span, t + span],
    ).items()
    groups: list[dict] = []
    for it in sorted(items, key=lambda i: (i.collection_id != COLLECTION, i.id)):
        g = next((g for g in groups if g["platform"] == it.properties.get("platform")
                  and abs((it.datetime - g["time"]).total_seconds()) < 1800), None)
        if g is None:
            g = {"platform": it.properties.get("platform"), "time": it.datetime, "items": []}
            groups.append(g)
        g["items"].append(it)
    for g in groups:
        if t < TIMES_GOOD_FROM and g["items"][0].collection_id == OLD_COLLECTION:
            fixed = repeat_time(client, lat, lon, g["time"], g["platform"])
            if fixed and abs(fixed - g["time"]) < timedelta(minutes=30):
                g["time"], g["time_from"] = fixed, "repeat"
    return sorted(groups, key=lambda g: abs((g["time"] - t).total_seconds()))


def local_cloud(item, lat: float, lon: float, half_km: float) -> tuple[float, float] | None:
    """(share of cloud, share of the box the scene covers) around the point, 0 to 1."""
    import rasterio
    from pyproj import Transformer
    from rasterio.windows import from_bounds

    from .scan import GDAL_ENV, SCL_CLOUD
    with rasterio.Env(**GDAL_ENV), rasterio.open(item.assets["scl"].href) as ds:
        x, y = Transformer.from_crs("EPSG:4326", ds.crs, always_xy=True).transform(lon, lat)
        r = half_km * 1000
        win = from_bounds(x - r, y - r, x + r, y + r, ds.transform)
        n = max(1, int(2 * r / 20 / 2))  # every second 20 m pixel is plenty for a share
        scl = ds.read(1, window=win, out_shape=(n, n), boundless=True, fill_value=SCL_NODATA)
    seen = scl != SCL_NODATA
    if not seen.any():
        return None
    return float(np.isin(scl, SCL_CLOUD).sum() / seen.sum()), float(seen.mean())


def match(report: dict, client) -> dict:
    lat, lon, t = float(report["lat"]), float(report["lon"]), when(report["utc"])
    out = {"id": report["id"], "rating": report.get("rating", ""), "utc": report["utc"],
           "lat": lat, "lon": lon, "match": "none"}
    if not 0 < float(report.get("pos_km") or 0) <= MAX_POS_KM:
        return {**out, "match": "weak-place"}
    found = passes(client, lat, lon, t)
    if not found:
        return out
    # Of the tiles covering the point, take the one that shows most of the box.
    best, best_cloud = found[0], None
    gap = (best["time"] - t).total_seconds() / 60
    kind = classify(gap, str(report.get("loiter", "")).lower() in ("1", "true", "yes"))
    item = best["items"][0]
    if kind != "outside":
        for it in best["items"]:
            if it.collection_id != item.collection_id:
                continue
            c = local_cloud(it, lat, lon, CLOUD_BOX_KM)
            if c and (best_cloud is None or c[1] > best_cloud[1] + 0.01):
                item, best_cloud = it, c
        if best_cloud is None:  # the tile is listed, but the satellite's strip missed the place
            return {**out, "match": "outside-strip", "scene": item.id}
    return {**out, "match": kind, "gap_min": round(gap, 1),
            "pass_utc": best["time"].isoformat(timespec="seconds").replace("+00:00", "Z"),
            "time_from": best.get("time_from", "catalogue"),
            "platform": best["platform"], "scene": item.id, "collection": item.collection_id,
            "baseline": item.properties.get("s2:processing_baseline", ""),
            "tile_cloud": round(item.properties.get("eo:cloud_cover", -1), 1),
            "cloud": None if best_cloud is None else round(best_cloud[0], 3),
            "covered": None if best_cloud is None else round(best_cloud[1], 3)}


def open_catalogue():
    from pystac_client import Client
    return Client.open(STAC_URL)


def match_all(reports: list[dict]) -> list[dict]:
    from concurrent.futures import ThreadPoolExecutor
    client = open_catalogue()

    def one(r):
        try:
            return match(r, client)
        except Exception as e:  # one refused request must not stop the rest
            return {"id": r.get("id"), "match": "failed", "error": f"{type(e).__name__}: {e}"}

    with ThreadPoolExecutor(8) as ex:
        return list(ex.map(one, reports))


def add_to_list(result: dict, client, half_km: float = CLOUD_BOX_KM) -> str:
    """Put a matched scene on the scan list, in an area of its own around the report. Returns
    the area's name, for `spx scan --aoi <name>`."""
    from math import cos, radians

    from . import search
    from .config import AOIS, add_area, area_name
    lat, lon = result["lat"], result["lon"]
    dy = half_km / 111.2
    dx = dy / cos(radians(lat))
    aoi = area_name(f"report-{result['id']}")
    if aoi not in AOIS:
        add_area(aoi, (lon - dx, lat - dy, lon + dx, lat + dy))
    item = client.get_collection(result["collection"]).get_item(result["scene"])
    scenes = search.load()
    scenes[f"{item.id}|{aoi}"] = search.record(item, aoi)
    search.save(scenes)
    return aoi
