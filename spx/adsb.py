"""Which known aircraft was at a find's place and time?

Uses the public half-hour history files of adsb.lol (the "heatmap" files of the tar1090
tracker): every position report received worldwide, in ten-second slices. One file is about
26 MB and is kept in data/adsb/. Aircraft that do not broadcast (many military flights) are
not in it, so no match does not mean nothing was there.
"""

from __future__ import annotations

import datetime as dt
import gzip
import math
import urllib.request

import numpy as np

from .config import DATA

DIR = DATA / "adsb"
# The same half-hour files are published by several trackers. Any one can refuse a file,
# so they are tried in turn.
SOURCES = ("https://adsb.lol/globe_history", "https://globe.airplanes.live/globe_history",
           "https://globe.adsb.fi/globe_history")
TAIL = "/{d:%Y/%m/%d}/heatmap/{slot:02d}.bin.ttf"
MAGIC = 0xE7F7C9D


def slot_path(when: dt.datetime):
    return DIR / f"{when:%Y-%m-%d}_{when.hour * 2 + (when.minute >= 30):02d}.bin.ttf"


def source(when: dt.datetime) -> str:
    """The site that supplied the stored file for this half hour. Files stored before this
    was noted say "not recorded"."""
    note = slot_path(when).with_suffix(".src")
    return note.read_text().strip() if note.exists() else "not recorded"


def fetch(when: dt.datetime, sources=None):
    """The stored history file for a half hour, downloaded first if need be."""
    slot = when.hour * 2 + (when.minute >= 30)
    path = slot_path(when)
    if not path.exists():
        DIR.mkdir(parents=True, exist_ok=True)
        last = None
        for src in sources or SOURCES:
            try:
                req = urllib.request.Request(src + TAIL.format(d=when, slot=slot),
                                             headers={"User-Agent": "Parallax/0.1 (research)"})
                with urllib.request.urlopen(req, timeout=300) as r:
                    data = r.read()
            except Exception as e:
                last = e
                continue
            if not data:  # seen once: the site listed the half hour but had nothing in it
                last = ValueError(f"{src.split('/')[2]} has an empty file for {when:%Y-%m-%d} {slot:02d}")
                continue
            if data[:2] != b"\x1f\x8b":  # some serve it unpacked
                data = gzip.compress(data, 1)
            path.write_bytes(data)
            path.with_suffix(".src").write_text(src.split("/")[2] + "\n")
            break
        else:
            raise last
    return path


def near(when: dt.datetime, lat: float, lon: float, seconds: float = 45,
         km: float = 25) -> list[dict]:
    """Aircraft reported within `km` and `seconds` of a place and time, nearest first.
    Each has its track through that window."""
    raw = gzip.open(fetch(when)).read()
    raw = raw[:len(raw) // 16 * 16]
    i32 = np.frombuffer(raw, "<i4")
    u32 = i32.view("<u4")
    i16 = np.frombuffer(raw, "<i2")
    u8 = np.frombuffer(raw, "u1")
    T = when.replace(tzinfo=dt.timezone.utc).timestamp()
    starts = [int(s) for s in np.flatnonzero(i32 == MAGIC) if s % 4 == 0]
    dlat, dlon = km / 111.0, km / (111.0 * math.cos(math.radians(lat)))
    tracks: dict[int, list] = {}
    info: dict[int, str] = {}
    for k, s in enumerate(starts):
        t = u32[s + 2] / 1000 + u32[s + 1] * 4294967.296
        e = starts[k + 1] if k + 1 < len(starts) else len(i32)
        n = (e - s - 4) // 4
        blk = i32[s + 4:s + 4 + 4 * n].reshape(-1, 4)
        la, lo = blk[:, 1], blk[:, 2]
        is_info = la >= (1 << 30)
        for j in np.flatnonzero(is_info):
            off = (s + 4 + 4 * int(j) + 2) * 4
            info[int(blk[j, 0]) & 0xFFFFFF] = bytes(u8[off:off + 8]).decode("ascii", "replace").strip()
        if abs(t - T) > seconds:
            continue
        ok = ~is_info & (np.abs(la / 1e6 - lat) < dlat) & (np.abs(lo / 1e6 - lon) < dlon)
        for j in np.flatnonzero(ok):
            w = (s + 4 + 4 * int(j) + 3) * 2
            tracks.setdefault(int(blk[j, 0]), []).append({
                "dt": round(t - T), "lat": la[j] / 1e6, "lon": lo[j] / 1e6,
                "alt_ft": int(i16[w]) * 25, "gs_kt": i16[w + 1] / 10})
    out = []
    for hx, tr in tracks.items():
        tr.sort(key=lambda p: abs(p["dt"]))
        p = tr[0]
        d = math.hypot((p["lat"] - lat) * 111.0, (p["lon"] - lon) * 111.0 * math.cos(math.radians(lat)))
        out.append({"hex": f"{hx & 0xFFFFFF:06x}", "callsign": info.get(hx & 0xFFFFFF, ""),
                    "km": round(d, 2), "nearest": p, "track": sorted(tr, key=lambda p: p["dt"])})
    return sorted(out, key=lambda a: a["km"])


def lookup(hex_: str) -> dict:
    """Registration and type for an aircraft address, from hexdb.io. Empty if unknown."""
    import json
    try:
        req = urllib.request.Request(f"https://hexdb.io/api/v1/aircraft/{hex_}",
                                     headers={"User-Agent": "Parallax/0.1 (research)"})
        with urllib.request.urlopen(req, timeout=20) as r:
            d = json.loads(r.read())
        return {"registration": d.get("Registration", ""), "type": d.get("Type", ""),
                "type_code": d.get("ICAOTypeCode", ""), "maker": d.get("Manufacturer", ""),
                "owner": d.get("RegisteredOwners", "")}
    except Exception:
        return {}


def identify(when: dt.datetime, lat: float, lon: float, max_km: float = 4.0) -> dict:
    """The known aircraft at a find, or how far away the nearest known one was.

    The match allows a few kilometres: the scene time is an average for the tile (a jet
    covers 250 m a second) and a high object is drawn up to about a kilometre from where
    it really is, because the satellite looks at it from the side."""
    found = near(when, lat, lon, seconds=45, km=150)
    out = {"source": source(when), "known_within_150km": len(found),
           "nearest_known_km": found[0]["km"] if found else None, "match": None}
    best = None
    for a in found:
        d = min(math.hypot((p["lat"] - lat) * 111.0,
                           (p["lon"] - lon) * 111.0 * math.cos(math.radians(lat)))
                for p in a["track"])
        if d <= max_km and (best is None or d < best[0]):
            best = (d, a)
    if best:
        d, a = best
        tr = a["track"]
        hdg = None
        if len(tr) >= 2:
            dn = (tr[-1]["lat"] - tr[0]["lat"]) * 111.0
            de = (tr[-1]["lon"] - tr[0]["lon"]) * 111.0 * math.cos(math.radians(lat))
            hdg = round(math.degrees(math.atan2(de, dn)) % 360, 1)
        p = a["nearest"]
        out["match"] = {"hex": a["hex"], "callsign": a["callsign"], "km": round(d, 2),
                        "alt_ft": p["alt_ft"], "speed_m_s": round(p["gs_kt"] * 0.5144, 1),
                        "track_deg": hdg, **lookup(a["hex"])}
    return out
