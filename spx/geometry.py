"""Which way was a find really going, and how much of its apparent speed is height?

Sentinel-2's camera is twelve sensor strips side by side, each about 25 km wide on the
ground. Odd-numbered strips record the bands in one order (blue first, red last) and
even-numbered strips in the opposite order. The finder assumes blue first, so on an even
strip its heading comes out backwards. The speed is right either way.

Every scene comes with a small geometry file that gives, for each strip and band, the angle
the satellite looked from, on a 5 km grid. From it this module works out:

- which strip a find is on, so the heading can be turned round where needed (only as a
  fallback: see below);
- the height push: how far apart the copies of a motionless object would land for each
  kilometre of height, and in which direction. With a flight-tracking match, that gives the
  object's height from the copies alone, as a check.

Which strip a pixel came from is read from ESA's own per-pixel map (the detector footprint
mask, one small file per band), fetched from the public copy of the Level-1C product on
Google Cloud. The 5 km grids were used for this before, taking the edge between two strips
as the middle of where their grids overlap. On 8 December 2026 that put an edge about 850 m
from where it really was and turned a Gulfstream's heading round (see CLAUDE.md). The grids
are now only used when the mask cannot be fetched, with a wider margin of doubt.
"""

from __future__ import annotations

import functools
import json
import math
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np
from pyproj import Transformer

from .config import DATA, DetectConfig

META = DATA / "meta"
BAND_ID = {"blue": 1, "green": 2, "red": 3, "nir": 7,  # the geometry file's band numbers
           "swir16": 11, "swir22": 12}  # the two heat-sensitive bands (20 m pixels)
EDGE_M = 1500.0  # grid fallback only: nearer than this to its guessed edge, not certain
#                  (600 until 15 December 2026; the guess has been seen 850 m out)
MASKS = META / "detfoo"
MASK_BAND = {"blue": "B02", "green": "B03", "red": "B04", "nir": "B08"}
GCS = "https://storage.googleapis.com"
BUCKET = "gcp-public-data-sentinel-2"
UA = {"User-Agent": "Parallax/0.1 (research)"}


def _listing(prefix: str) -> list[str]:
    q = urllib.parse.urlencode({"prefix": prefix, "delimiter": "/", "maxResults": 100})
    req = urllib.request.Request(f"{GCS}/storage/v1/b/{BUCKET}/o?{q}", headers=UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read()).get("prefixes", [])


def mask_folder(scene_id: str) -> str | None:
    """Where the Level-1C product of a scene keeps its masks. A scene id is like
    S2A_T19TEH_20261208T152659_L2A; the product's tile folder carries the same time."""
    sat, tile, stamp = scene_id.split("_")[:3]
    t = tile[1:]
    found = []
    for product in _listing(f"tiles/{t[:2]}/{t[2]}/{t[3:]}/{sat}_MSIL1C_{stamp[:8]}"):
        found += _listing(product + "GRANULE/")
    exact = [g for g in found if g.rstrip("/").endswith(stamp)]
    pick = sorted(exact or (found if len(found) == 1 else []))
    return pick[-1] + "QI_DATA/" if pick else None  # the newest processing if there are two


@functools.lru_cache(maxsize=64)
def masks(scene_id: str) -> dict | None:
    """The strip number of every pixel, per sharp band: {band: (array, dataset transform)}.
    None when the files cannot be had; the caller then falls back to the 5 km grids."""
    import rasterio
    try:
        out, folder = {}, None
        for band, code in MASK_BAND.items():
            path = MASKS / f"{scene_id}_{code}.jp2"
            if not path.exists():
                folder = folder or mask_folder(scene_id)
                if folder is None:
                    return None
                MASKS.mkdir(parents=True, exist_ok=True)
                req = urllib.request.Request(f"{GCS}/{BUCKET}/{folder}MSK_DETFOO_{code}.jp2", headers=UA)
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = r.read()
                part = path.with_suffix(".part")
                part.write_bytes(data)
                part.replace(path)
            with rasterio.open(path) as ds:
                out[band] = (ds.read(1), ds.transform)
        return out
    except Exception:  # no network, an older product without these files, a bad file
        return None


def strip_at(mk: dict, copies: dict[str, tuple[float, float]]) -> dict | None:
    """The strip each colour copy of a find was recorded by, from the masks. `copies` gives
    each found copy's map position. Certain when every copy is on the same strip; when they
    differ, the find straddles the line where one strip hands over to the next."""
    seen, edge = {}, None
    for band, (x, y) in copies.items():
        if band not in mk:
            continue
        a, tf = mk[band]
        inv = ~tf
        c, r = int(inv.a * x + inv.b * y + inv.c), int(inv.d * x + inv.e * y + inv.f)
        if not (0 <= r < a.shape[0] and 0 <= c < a.shape[1]) or a[r, c] == 0:
            continue
        seen[band] = int(a[r, c])
        if edge is None:  # how far to the nearest pixel of another strip, up to 1.5 km
            w = 150
            box = a[max(r - w, 0):r + w + 1, max(c - w, 0):c + w + 1]
            rr, cc = np.nonzero((box != a[r, c]) & (box != 0))
            if rr.size:
                d = np.hypot(rr - min(r, w), cc - min(c, w)).min()
                edge = round(float(d) * abs(tf.a))
            else:
                edge = math.inf
    if not seen:
        return None
    numbers = sorted(set(seen.values()), key=lambda n: -list(seen.values()).count(n))
    return {"strip": numbers[0], "certain": len(numbers) == 1, "by_copy": seen,
            "edge_m": None if edge is None or math.isinf(edge) else edge}


def metadata_href(scene: dict) -> str:
    red = scene["assets"]["red"]
    # The older collection names the same file differently.
    return red.replace("B04.tif", "granule_metadata.xml" if "sentinel-s2-l2a-cogs" in red
                       else "metadata.xml")


def load(scene_id: str, href: str) -> dict:
    """Parsed geometry of one scene: per strip, the look vectors of blue and red."""
    path = META / f"{scene_id}.xml"
    if not path.exists():
        META.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(href, headers={"User-Agent": "Parallax/0.1 (research)"})
        with urllib.request.urlopen(req, timeout=60) as r:
            path.write_bytes(r.read())
    root = ET.parse(path).getroot()
    ulx = float(next(root.iter("ULX")).text)
    uly = float(next(root.iter("ULY")).text)
    crs = next(root.iter("HORIZONTAL_CS_CODE")).text
    strips: dict[int, dict] = {}
    for g in root.iter("Viewing_Incidence_Angles_Grids"):
        b, d = int(g.get("bandId")), int(g.get("detectorId"))
        if b not in BAND_ID.values():
            continue
        zen = np.array([[float(x) for x in row.text.split()] for row in g.find("Zenith/Values_List")])
        azi = np.array([[float(x) for x in row.text.split()] for row in g.find("Azimuth/Values_List")])
        t = np.tan(np.radians(zen))
        # ground-level vector pointing from the place towards the satellite, per metre of height
        strips.setdefault(d, {})[b] = (t * np.sin(np.radians(azi)), t * np.cos(np.radians(azi)))
    return {"ulx": ulx, "uly": uly, "crs": crs, "step": 5000.0, "strips": strips}


def _strip_table(geo: dict) -> list[dict]:
    """For each strip: its extent across the satellite's track, and its blue-to-red look
    difference (east, north per metre of height)."""
    out = []
    for d, bands in sorted(geo["strips"].items()):
        if BAND_ID["blue"] not in bands or BAND_ID["red"] not in bands:
            continue
        de = bands[BAND_ID["red"]][0] - bands[BAND_ID["blue"]][0]
        dn = bands[BAND_ID["red"]][1] - bands[BAND_ID["blue"]][1]
        ok = np.isfinite(de)
        if not ok.any():
            continue
        # Where each other band's copy falls along the blue-to-red line (blue 0, red 1).
        frac = {}
        for name, b in BAND_ID.items():
            if b in bands:
                e = float(np.nanmean(bands[b][0] - bands[BAND_ID["blue"]][0]))
                n = float(np.nanmean(bands[b][1] - bands[BAND_ID["blue"]][1]))
                frac[name] = round((e * float(np.nanmean(de)) + n * float(np.nanmean(dn)))
                                   / (float(np.nanmean(de)) ** 2 + float(np.nanmean(dn)) ** 2), 3)
        out.append({"strip": d, "ok": ok, "de": float(np.nanmean(de)), "dn": float(np.nanmean(dn)),
                    "frac": frac})
    if not out:
        return out
    # Along-track direction, from the look differences (they all lie along the track).
    ref = out[0]
    along = np.array([ref["de"], ref["dn"]]) / math.hypot(ref["de"], ref["dn"])
    across = np.array([along[1], -along[0]])
    rows, cols = np.mgrid[0:ref["ok"].shape[0], 0:ref["ok"].shape[1]]
    east = geo["ulx"] + cols * geo["step"]
    north = geo["uly"] - rows * geo["step"]
    c = east * across[0] + north * across[1]  # across-track position of every grid node
    for s in out:
        s["lo"], s["hi"] = float(c[s["ok"]].min()), float(c[s["ok"]].max())
        s["across"] = across
    return out


def locate(geo: dict, x: float, y: float) -> dict | None:
    """The strip at a map position (scene's UTM metres), whether that is certain, and the
    strip's blue-to-red look difference."""
    table = _strip_table(geo)
    if not table:
        return None
    c = x * table[0]["across"][0] + y * table[0]["across"][1]
    table.sort(key=lambda s: s["lo"])
    # Edges between neighbouring strips: the middle of where their grids meet or overlap.
    best, margin = None, None
    for i, s in enumerate(table):
        lo = -math.inf if i == 0 else (table[i - 1]["hi"] + s["lo"]) / 2
        hi = math.inf if i == len(table) - 1 else (s["hi"] + table[i + 1]["lo"]) / 2
        if lo <= c < hi:
            best, margin = s, min(c - lo, hi - c)
            break
    if best is None:
        return None
    return {"strip": best["strip"], "certain": bool(margin >= EDGE_M),
            "edge_m": None if math.isinf(margin) else round(margin), "de": best["de"], "dn": best["dn"],
            "frac": best["frac"]}


def annotate(result: dict, scene: dict, cfg: DetectConfig | None = None) -> bool:
    """Add strip, corrected heading and height push to every find of a scan result, in
    place. Safe to run again: the finder's own heading is kept as `heading_raw`."""
    if not result["finds"]:
        return False
    cfg = cfg or DetectConfig()
    t_red = cfg.dt["red"] - cfg.dt["blue"]
    geo = load(result["scene"], metadata_href(scene))
    T, crs = result["window"]["transform"], result["window"]["crs"]
    to_geo = Transformer.from_crs(crs, geo["crs"], always_xy=True)
    mk = masks(result["scene"])
    table = {s["strip"]: s for s in _strip_table(geo)}
    for f in result["finds"]:
        raw = f.setdefault("heading_raw", f["heading"])
        x, y = to_geo.transform(T[2] + T[0] * (f["col"] + 0.5), T[5] + T[4] * (f["row"] + 0.5))
        loc, source = locate(geo, x, y), "grid"
        if mk:  # the per-pixel map, read at each colour copy
            at = strip_at(mk, {b: to_geo.transform(T[2] + T[0] * (f["col"] + v["dc"] + 0.5),
                                                   T[5] + T[4] * (f["row"] + v["dr"] + 0.5))
                               for b, v in f.get("blobs", {}).items()})
            if at and at["strip"] in table:
                s = table[at["strip"]]
                loc = {**at, "de": s["de"], "dn": s["dn"], "frac": s["frac"]}
                source = "mask"
        if loc is None:
            f["strip"] = None
            f["heading"], f["heading_certain"] = raw, False
            continue
        # The satellite flies the way the red-minus-blue look difference points when red is
        # recorded after blue. Its track here runs south-south-west, so a look difference
        # pointing south means blue first (as the finder assumes); north means red first.
        blue_first = loc["dn"] < 0
        f["strip"] = {"number": loc["strip"], "blue_first": blue_first,
                      "certain": loc["certain"], "edge_m": loc["edge_m"], "frac": loc["frac"],
                      "source": source}
        if loc.get("by_copy") and not loc["certain"]:
            f["strip"]["by_copy"] = loc["by_copy"]
        f["heading"] = raw if blue_first else round((raw + 180) % 360, 1)
        f["heading_certain"] = loc["certain"]
        # Height push in the corrected frame: apparent m/s added per km of height.
        tau = t_red if blue_first else -t_red
        pe, pn = -loc["de"] / tau * 1000, -loc["dn"] / tau * 1000
        f["height_push"] = {"m_s_per_km": round(math.hypot(pe, pn), 2),
                            "toward_deg": round(math.degrees(math.atan2(pe, pn)) % 360, 1)}
        # Split the apparent speed into the part along the push (speed and height mixed)
        # and the part across it (real sideways speed, whatever the height).
        k = math.hypot(pe, pn)
        ae = f["speed"] * math.sin(math.radians(f["heading"]))
        an = f["speed"] * math.cos(math.radians(f["heading"]))
        along = (ae * pe + an * pn) / k
        cross = (ae * pn - an * pe) / k
        f["along_m_s"], f["cross_m_s"] = round(along, 1), round(cross, 1)
        # Hover: nothing sideways, and the rest points the way height pushes. Height can
        # only push one way, so an object "moving" the other way along the track is moving.
        f["hover"] = None
        if loc["certain"] and abs(cross) <= cfg.hover_cross and along > 0:
            # The same picture comes from something flying straight along the track, so
            # this is "could be standing still", never "is".
            f["hover"] = {"height_ft": round(along / k * 3280.84, -2)}
        m = (f.get("aircraft") or {}).get("match")
        if m and m.get("track_deg") is not None and loc["certain"]:
            ae, an = (f["speed"] * math.sin(math.radians(f["heading"])),
                      f["speed"] * math.cos(math.radians(f["heading"])))
            te, tn = (m["speed_m_s"] * math.sin(math.radians(m["track_deg"])),
                      m["speed_m_s"] * math.cos(math.radians(m["track_deg"])))
            # leftover apparent speed along the push direction, turned into height
            k = math.hypot(pe, pn)
            h_km = ((ae - te) * pe + (an - tn) * pn) / (k * k)
            f["height_check"] = {"from_copies_ft": round(h_km * 3280.84, -2),
                                 "reported_ft": m["alt_ft"]}
    return True
