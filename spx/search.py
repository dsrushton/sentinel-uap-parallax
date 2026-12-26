"""Find Sentinel-2 scenes over an area of interest and keep a local list of them."""

from __future__ import annotations

import json
from datetime import date

from pystac_client import Client

from .config import AOIS, BANDS, COLLECTION, DATA, STAC_URL

SCENES = DATA / "scenes.json"


def load() -> dict:
    return json.loads(SCENES.read_text()) if SCENES.exists() else {}


def save(scenes: dict) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    SCENES.write_text(json.dumps(scenes, indent=1, sort_keys=True))


def record(it, aoi: str) -> dict:
    """What the scan needs to know about one catalogue item."""
    p = it.properties
    return {
        "id": it.id,
        "aoi": aoi,
        "datetime": p["datetime"],
        "platform": p.get("platform"),
        "cloud": round(p.get("eo:cloud_cover", -1), 2),
        "sun_elev": p.get("view:sun_elevation"),
        "assets": {k: it.assets[k].href for k in (*BANDS, "scl") if k in it.assets},
    }


def search(aoi: str, start: str, end: str | None, max_cloud: float) -> tuple[int, int]:
    """Add scenes to data/scenes.json. Returns (matched, newly added)."""
    end = end or date.today().isoformat()
    items = Client.open(STAC_URL).search(
        collections=[COLLECTION], bbox=AOIS[aoi], datetime=f"{start}/{end}",
        query={"eo:cloud_cover": {"lt": max_cloud}},
    ).items()
    scenes = load()
    seen = new = 0
    for it in items:
        seen += 1
        key = f"{it.id}|{aoi}"
        if key in scenes:
            continue
        scenes[key] = record(it, aoi)
        new += 1
    save(scenes)
    return seen, new
