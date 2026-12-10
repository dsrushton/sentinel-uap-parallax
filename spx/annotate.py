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
    scenes = {f"{s['id']}__{s['aoi']}": s for s in load_scenes().values()}
    lines = []
    for res in store.load_results():
        if not res["finds"] or res["key"] not in scenes:
            continue
        failed = annotate(res, scenes[res["key"]])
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
