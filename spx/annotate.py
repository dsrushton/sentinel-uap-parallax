"""Everything worked out about a find after it is found: sensor strip and heading, hover,
wind drift, heat, and whether it was seen again in another pass. None of this removes a
find; it only adds to what is known about it.
"""

from __future__ import annotations

import json
import math
import os
from datetime import datetime


def annotate(result: dict, scene: dict) -> dict[str, str]:
    """Run every step on one scan result, in place. Returns the steps that failed."""
    from . import geometry, heat, wind
    failed = {}

    def flights():  # finds whose flight lookup failed at scan time get another go
        from datetime import datetime as dt_

        from .adsb import identify
        when = dt_.fromisoformat(result["datetime"].replace("Z", "+00:00")).replace(tzinfo=None)
        for f in result["finds"]:
            if "aircraft" not in f or "error" in f["aircraft"]:
                f["aircraft"] = identify(when, f["lat"], f["lon"])

    for name, fn in (("flights", flights), ("geometry", lambda: geometry.annotate(result, scene)),
                     ("wind", lambda: wind.annotate(result)),
                     ("heat", lambda: heat.annotate(result, scene))):
        try:
            fn()
        except Exception as e:  # each needs the network; a miss must not lose the find
            failed[name] = f"{type(e).__name__}: {e}"
    return failed


def annotate_all() -> list[str]:
    from . import store
    from .search import load as load_scenes
    scenes = {(s["id"], s["aoi"]): s for s in load_scenes().values()}
    lines = []
    for res in store.load_results():
        if not res["finds"] or (res["scene"], res["aoi"]) not in scenes:
            continue
        failed = annotate(res, scenes[(res["scene"], res["aoi"])])
        store.write_result(res)
        for f in res["finds"]:
            m = (f.get("aircraft") or {}).get("match") or {}
            lines.append(f"{res['datetime'][:10]} {res['aoi']:8s} {m.get('callsign') or 'no match':10s} "
                         f"{f['speed']:.0f} m/s on {f['heading']:.0f}"
                         + (f"  FAILED {failed}" if failed else ""))
    return lines


def link_passes(results: list[dict]) -> None:
    """Mark finds that turn up again in another satellite's pass the same day, in place.
    A find is looked for where its measured speed and heading would have carried it, so
    something standing still is looked for in the same spot."""
    def when(r):
        return datetime.fromisoformat(r["datetime"].replace("Z", "+00:00"))
    for r in results:
        for f in r["finds"]:
            f.pop("other_pass", None)
            for o in results:
                dt = (when(o) - when(r)).total_seconds()
                if o["scene"].split("_")[0] == r["scene"].split("_")[0] or not 60 < abs(dt) < 3600:
                    continue
                ang = math.radians(f["heading"])
                north = f["speed"] * math.cos(ang) * dt / 1000
                east = f["speed"] * math.sin(ang) * dt / 1000
                lat = f["lat"] + north / 111.0
                lon = f["lon"] + east / (111.0 * math.cos(math.radians(f["lat"])))
                moved = math.hypot(north, east)
                if moved > 30:  # too far to say it is the same object; only slow or
                    continue    # standing-still things can be followed between passes
                allow = 3.0 + 0.05 * moved  # km
                for g in o["finds"]:
                    d = math.hypot((g["lat"] - lat) * 111.0,
                                   (g["lon"] - lon) * 111.0 * math.cos(math.radians(lat)))
                    if d <= allow:
                        f["other_pass"] = {"satellite": o["scene"].split("_")[0],
                                           "minutes": round(dt / 60, 1), "km_off": round(d, 1),
                                           "key": o["key"], "n": g["n"]}


# Signs that a find is a scrap of cloud and not an object. Two or more are needed. Measured on
# 15 December 2026 over 186 finds: none of the 102 with a flight match showed two signs
# (seven showed one), and 44 of the 84 without a match did, 38 of them on 2 December 2026.
CLOUD_SIGNS = 2
GROUP, GROUP_KM, GROUP_M_S = 3, 60.0, 12.0  # this many others nearby moving the same way
BROAD = 0.3  # the bands already overlap this well as captured: a wide shape barely shifted
LARGE = 100  # pixels in its biggest copy; the largest matched aircraft is 38


def cloud_labels_file():
    from . import store
    return store.COMPELLING / "cloud_labels.json"


def load_cloud_labels() -> list[dict]:
    try:
        return json.loads(cloud_labels_file().read_text())
    except (OSError, ValueError):
        return []


def cloud_label_for(res: dict, f: dict, labels: list[dict] | None = None) -> bool | None:
    """True or False if you have marked this find as cloud or not cloud by hand, else None."""
    from .compelling import _same
    for lab in (load_cloud_labels() if labels is None else labels):
        if _same(lab, res, f):
            return bool(lab["cloud"])
    return None


def set_cloud_label(res: dict, f: dict, value: bool | None) -> None:
    """Record a hand label for cloud (None removes it), with what the rule said at the time.
    Like the compelling labels, these are tied to a place in a pass and are never discarded:
    they are what the rule's cut-offs will be checked against."""
    from .compelling import _same
    labels = [lab for lab in load_cloud_labels() if not _same(lab, res, f)]
    if value is not None:
        labels.append({"scene": res["scene"], "datetime": res["datetime"], "lat": f["lat"],
                       "lon": f["lon"], "cloud": bool(value), "rule_said": f.get("_cloud_rule") or [],
                       "speed": f["speed"], "marked": datetime.now().isoformat(timespec="seconds")})
    cloud_labels_file().parent.mkdir(parents=True, exist_ok=True)
    cloud_labels_file().write_text(json.dumps(labels, indent=1))


def mark_clouds(results: list[dict], labels: list[dict] | None = None) -> None:
    """Label finds that look like cloud, in place: f["cloud"] = {"signs": [...]}. A label
    only. Nothing is removed. The rule never labels a find with a flight match. A label you
    gave by hand wins over the rule either way; `_cloud_rule` keeps what the rule said and
    `_cloud_mark` your label."""
    from .store import pass_key
    labels = load_cloud_labels() if labels is None else labels
    for r in results:
        for f in r["finds"]:
            f["_cloud_mark"] = cloud_label_for(r, f, labels)
    passes: dict[str, list[dict]] = {}
    for r in results:
        passes.setdefault(pass_key(r["datetime"], r["scene"]), []).extend(r["finds"])

    def velocity(f):
        a = math.radians(f["heading"])
        return f["speed"] * math.sin(a), f["speed"] * math.cos(a)

    for finds in passes.values():
        for f in finds:
            f.pop("cloud", None)
            f["_cloud_rule"] = []
            if f.get("_cloud_mark"):
                f["cloud"] = {"signs": ["marked as cloud by you"], "by_hand": True}
            if (f.get("aircraft") or {}).get("match"):
                continue
            signs = []
            if (f.get("wind") or {}).get("drifting"):
                signs.append("moves with the wind")
            ve, vn = velocity(f)
            near = []  # others in the group, each place counted once (areas overlap)
            for g in finds:
                km = math.hypot((g["lat"] - f["lat"]) * 111.0,
                                (g["lon"] - f["lon"]) * 111.0 * math.cos(math.radians(f["lat"])))
                ge, gn = velocity(g)
                if (0.5 < km <= GROUP_KM and math.hypot(ge - ve, gn - vn) <= GROUP_M_S
                        and not any(abs(g["lat"] - a) < 0.005 and abs(g["lon"] - b) < 0.005
                                    for a, b in near)):
                    near.append((g["lat"], g["lon"]))
            if len(near) >= GROUP:
                signs.append(f"{len(near)} others nearby move the same way")
            if (f.get("overlay_before") or 0.0) >= BROAD:
                signs.append("a wide shape, barely shifted between colours")
            size = max(b["area"] for b in f["blobs"].values())
            if size >= LARGE:
                signs.append(f"{size} pixels, larger than any aircraft seen")
            if len(signs) >= CLOUD_SIGNS:
                f["_cloud_rule"] = signs
                if f.get("_cloud_mark") is None:
                    f["cloud"] = {"signs": signs}
