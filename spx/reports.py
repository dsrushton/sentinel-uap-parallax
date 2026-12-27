"""Check CADORS object reports against flight history: was a tracked aircraft there?

Separate from the satellite search. Each report ends in one of three results:

- "aircraft nearby": a tracked aircraft was close enough to be what was seen. That does not
  say it was.
- "no tracked aircraft fits": reception was working there and nothing tracked was close.
- "cannot be tested": the history has a hole there, or the place is only a guess.

The reporting flight is often in the history itself. When the record does not name it, or it
cannot be picked out, an aircraft at that spot may simply be the one that made the report, so
that case is "cannot be tested" too.

Most of the care goes into that last result. The history is empty over much of the north and the
ocean, so finding nobody means nothing until something shows that aircraft could be seen
there. The best proof is the reporting flight itself.
"""

from __future__ import annotations

import csv
import datetime as dt
import gzip
import json
import math
import re
import time
import urllib.error
from collections import Counter
from pathlib import Path

import numpy as np

from . import adsb
from .config import DATA

FIRST = "2023-01-27"  # the oldest day found on adsb.fi (24 January 2023 is not there)
# adsb.lol is left out: it asks automated clients to use a key (adsb.lol/request).
SOURCES = tuple(s for s in adsb.SOURCES if "adsb.lol" not in s)
PAUSE = 1.5  # seconds between downloads

WINDOW = 15  # minutes either side that are read
CLOSE = 5  # minutes either side in which an aircraft can count as near
REPORTER_KM = 350  # the reporting flight can be this far from the marker (an airport, often)
NEAR_KM, NEAR_FT = 20, 2000
LIGHT_KM, LIGHT_BELOW_FT = 60, 5000  # a light carries further, and is seen level or above
GROUND = -123 * 25  # how the files write "on the ground"

LIGHT = re.compile(r"\blights?\b|\blighted\b|\bflash|\bbright\b", re.I)
BALLOON = re.compile(r"balloon", re.I)
RADAR = re.compile(r"radar target|static target|stationary target|target was observed", re.I)
SILENT = re.compile(r"non[- ]?transponder|no transponder|without (?:a )?transponder", re.I)


def read(path) -> dict:
    """One history file as arrays: time (s), address, position, altitude (ft), speed (kt)."""
    raw = gzip.open(path).read()
    rec = np.frombuffer(raw[:len(raw) // 16 * 16], "<i4").reshape(-1, 4)
    head = rec[:, 0] == adsb.MAGIC
    at = np.flatnonzero(head)
    if not len(at):
        raise ValueError(f"{path}: not a history file")
    u = rec.view("<u4")
    times = u[at, 2] / 1000 + u[at, 1] * 4294967.296
    t = np.repeat(times, np.diff(np.append(at, len(rec))))
    rec, head = rec[at[0]:], head[at[0]:]
    info = (rec[:, 1] >= 1 << 30) & ~head
    names = {int(r[0]) & 0xFFFFFF: r[2:4].tobytes().decode("ascii", "replace").strip("\0 ")
             for r in rec[info]}
    ok = ~head & ~info
    p = rec[ok]
    last = p[:, 3:4].copy().view("<i2")
    return {"t": t[ok], "hex": p[:, 0] & 0xFFFFFF,
            # not a real aircraft address, or relayed by a ground radar: can double a track
            "relayed": ((p[:, 0] >> 24) & 1 == 1) | ((p[:, 0].view("<u4") >> 27) == 3),
            "lat": p[:, 1] / 1e6, "lon": p[:, 2] / 1e6, "alt": last[:, 0].astype(int) * 25,
            "gs": last[:, 1] / 10, "names": {k: v for k, v in names.items() if v}}


def load_reports(page: str | Path) -> list[dict]:
    """The records embedded in the CADORS map page."""
    text = Path(page).read_text(encoding="utf-8")
    at = text.index("const R=") + len("const R=")
    return json.JSONDecoder().raw_decode(text[at:])[0]


def wanted(r: dict) -> bool:
    return (r["k"] == "uap" and r["p"] in ("HIGH", "MODERATE") and r["d"] >= FIRST
            and bool(r["t"]) and r["lat"] is not None)


def place(r: dict) -> tuple[float, float, bool]:
    """Position, and whether the map's longitude was mended. A few longitudes such as 06071W
    (71 minutes) were read as 6 degrees; they are read here as 60 degrees 71 minutes."""
    m = re.fullmatch(r"\s*\d{4}N\s*/\s*(\d{3})(\d{2})W\s*", r["loc"] or "")
    if m:
        lon = -(int(m[1]) + int(m[2]) / 60)
        if abs(lon - r["lon"]) > 5:
            return r["lat"], lon, True
    return r["lat"], r["lon"], False


def airborne(r: dict) -> bool:
    """Was the report made from an aircraft? Records that do not say are taken as yes."""
    text = " ".join(r["nar"]) or r["sum"]
    if RADAR.search(text):
        return False
    return r["ob"] == "" or ("P" in r["ob"] and "C" not in r["ob"])


def canadian_address(reg: str) -> int | None:
    """The fixed transponder address of C-Fxxx and C-Gxxx: they are dealt out in order."""
    m = re.fullmatch(r"C([FG])([A-Z])([A-Z])([A-Z])", reg)
    if not m:
        return None
    a, b, c = (ord(x) - 65 for x in m.groups()[1:])
    return (0xC00001 if m[1] == "F" else 0xC044A9) + a * 676 + b * 26 + c


def spread_km(r: dict) -> float | None:
    """How far the event may be from the marker. None: the place is only a guess."""
    how = r["how"] or ""
    if r["ap"] or how.startswith("approx"):
        return None
    if how == "exact":
        return 5.0
    nm = re.match(r"\s*(\d+)\s*NM\b", r["loc"] or "")
    return 10.0 + (int(nm[1]) * 1.852 if nm else 0)


def plain(name: str) -> str:
    """KLM048 and KLM48 are the same flight; C-GNVC is sent as CGNVC."""
    name = name.upper().replace("-", "")
    m = re.fullmatch(r"([A-Z]{2,3})0*(\d.*)", name)
    return m[1] + m[2] if m else name


def flights(r: dict) -> list[str]:
    """Flight names and registrations in the record, in the order written."""
    text = " ".join(r["nar"]) or r["sum"]
    found = re.findall(r"\bC-?[FGI][A-Z]{3}\b|\b[A-Z]{2,4}\d{1,4}[A-Z]{0,2}\b|\bN\d{1,5}[A-Z]{0,2}\b", text)
    skip = re.compile(r"(FL|CY|KM|NM|RWY|EMB|ERJ|CRJ|ATR|DHC|EH|AW|EC)\d|C[A-Z]{2}\d$")
    return list(dict.fromkeys(plain(f) for f in found if not skip.match(f)))


def height_ft(r: dict) -> float | None:
    text = " ".join(r["nar"]) or r["sum"]
    m = re.search(r"\bFL ?(\d{3})\b", text)
    if m:
        return int(m[1]) * 100.0
    for m in re.finditer(r"(within |by |about )?\b(\d{1,2}[ ,]?\d{3}|\d{3,4}) ?(?:ft|feet)\b( \w+)?",
                         text, re.I):
        # "100 ft above", "within 100ft" and "a 200 foot strip" are distances, not heights
        if m[1] and m[1].lower() in ("within ", "by ") or (m[3] or "").strip().lower() in (
                "above", "below", "of", "away", "long", "wide", "in", "from", "distance"):
            continue
        return float(re.sub(r"\D", "", m[2]))
    return None


def dist_km(lat, lon, lat0, lon0):
    return np.hypot((lat - lat0) * 111.0, (lon - lon0) * 111.0 * np.cos(np.radians(lat0)))


def half_hours(when: dt.datetime) -> list[dt.datetime]:
    """Every half hour the window touches."""
    end = when + dt.timedelta(minutes=WINDOW)
    s = when - dt.timedelta(minutes=WINDOW)
    s = s.replace(minute=s.minute // 30 * 30)
    out = []
    while s <= end:
        out.append(s)
        s += dt.timedelta(minutes=30)
    return out


def tracks(files: list[dict], when: dt.datetime, lat: float, lon: float) -> list[dict]:
    """Airborne aircraft within REPORTER_KM and WINDOW, one track each."""
    t0 = when.replace(tzinfo=dt.timezone.utc).timestamp()
    parts, names = [], {}
    for d in files:
        names.update(d["names"])
        k = ((np.abs(d["t"] - t0) <= WINDOW * 60) & (d["alt"] != GROUND)
             & (dist_km(d["lat"], d["lon"], lat, lon) <= REPORTER_KM))
        parts.append(np.c_[d["t"][k] - t0, d["lat"][k], d["lon"][k], d["alt"][k], d["gs"][k],
                           d["hex"][k], d["relayed"][k]])
    a = np.concatenate(parts)
    a = a[np.lexsort((a[:, 0], a[:, 5]))]
    out = []
    for g in np.split(a, np.flatnonzero(np.diff(a[:, 5])) + 1) if len(a) else []:
        if g[:, 4].max() < 30 and g[:, 4].max() >= 0 and np.ptp(g[:, 3]) < 100:
            continue  # parked or taxiing, with the ground flag not set
        hx = int(g[0, 5])
        out.append({"hex": f"{hx:06x}", "name": names.get(hx, ""), "pts": g[:, :5],
                    "relayed": bool(g[:, 6].all())})
    return out


def closest(track: dict, ref: np.ndarray) -> dict | None:
    """Nearest approach to a moving or fixed reference (rows of s, lat, lon, ft) in CLOSE."""
    p = track["pts"][np.abs(track["pts"][:, 0]) <= CLOSE * 60]
    if not len(p):
        return None
    i = np.abs(p[:, :1] - ref[None, :, 0]).argmin(axis=1)
    m = ref[i]
    ok = np.abs(p[:, 0] - m[:, 0]) <= 20
    if not ok.any():
        return None
    p, m = p[ok], m[ok]
    d = np.hypot((p[:, 1] - m[:, 1]) * 111.0,
                 (p[:, 2] - m[:, 2]) * 111.0 * np.cos(np.radians(m[:, 1])))
    j = int(d.argmin())
    return {"name": track["name"] or track["hex"], "km": round(float(d[j]), 1),
            "minutes": round(float(p[j, 0]) / 60, 1), "alt_ft": int(p[j, 3]),
            "above_ft": None if np.isnan(m[j, 3]) else int(p[j, 3] - m[j, 3]),
            "beside": len(d) >= 3 and float(np.median(d)) < 1.5}


def check(r: dict, files: list[dict]) -> dict:
    """Judge one report from its half-hour files."""
    when = dt.datetime.strptime(r["d"] + r["t"], "%Y-%m-%d%H%M")
    lat, lon, mended = place(r)
    text = " ".join(r["nar"]) or r["sum"]  # the record's own words, not our summary of them
    light, spread = bool(LIGHT.search(text)), spread_km(r)
    all_ = tracks(files, when, lat, lon)
    named = flights(r)
    address = {n: canadian_address(n) for n in named}
    # every named flight, in the order written: the reporting one first, then other witnesses
    witnesses = [a for n in named for a in all_ if np.abs(a["pts"][:, 0]).min() <= 120
                 and (a["name"] and plain(a["name"]) == n or int(a["hex"], 16) == address[n])]
    me = witnesses[0] if witnesses else None
    ft = height_ft(r)
    if me:
        ref = me["pts"][:, :4]
    else:
        s = np.arange(-CLOSE * 60, CLOSE * 60 + 1, 30.0)
        ref = np.c_[s, np.full_like(s, lat), np.full_like(s, lon),
                    np.full_like(s, np.nan if ft is None else ft)]
    around = [c for a in all_ if not any(a is w for w in witnesses) and (c := closest(a, ref))
              # the reporting flight's own track again, relayed under another address
              and not (me and a["relayed"] and c["beside"])]
    around.sort(key=lambda c: c["km"])

    reach = NEAR_KM + (0 if me else spread or 0)
    near = [c for c in around if c["km"] <= reach
            and (c["above_ft"] is None or abs(c["above_ft"]) <= NEAR_FT)]
    if light and not near:
        near = [c for c in around if c["km"] <= LIGHT_KM + (0 if me else spread or 0)
                and (c["above_ft"] is None or c["above_ft"] >= -LIGHT_BELOW_FT)]
        far_light = True
    else:
        far_light = False

    # Could an aircraft have been seen there at all? Something low, or seen from the ground,
    # needs low traffic as proof.
    low = ft < 5000 if ft is not None else r["ob"] == "C"
    seen = [a for a in all_ if dist_km(a["pts"][:, 1], a["pts"][:, 2], lat, lon).min() <= 100
            and (not low or a["pts"][:, 3].min() < 10000)]

    if not me and spread is None:
        result, strength = "cannot be tested", ""
        why = "The place is only a guess and the reporting flight was not found."
    elif near and not me and airborne(r):
        result, strength = "cannot be tested", ""
        why = (f"{near[0]['name']} was there, but it may be the flight that made the report: "
               + ("the one named was not found." if named else "the record does not name it."))
    elif near:
        c, result = near[0], "aircraft nearby"
        if far_light or not me:
            strength = "weak"
        else:
            strength = ("strong" if c["km"] <= 5 and abs(c["above_ft"]) <= 1000 else
                        "moderate" if c["km"] <= 10 else "weak")
        rel = "" if c["above_ft"] is None else f", {abs(c['above_ft']):,} ft " + (
            "higher" if c["above_ft"] >= 0 else "lower")
        why = (f"{c['name']} came within {c['km']:.0f} km{rel}, {c['minutes']:+.0f} min from the "
               f"report time, measured from {'the reporting flight' if me else 'the reported place'}.")
    elif not me and len(seen) < 3:
        result, strength = "cannot be tested", ""
        why = (f"Only {len(seen)} tracked aircraft{' below 10,000 ft' if low else ''} within 100 km "
               "in half an hour: too few to show that one would have been seen.")
    else:
        result = "no tracked aircraft fits"
        if me:
            strength = "moderate" if light else "strong"
            why = "The reporting flight was tracked and nothing tracked was close to it."
        else:
            strength = "weak" if named or light or ft is None or spread > 25 else "moderate"
            why = (f"{len(seen)} aircraft were tracked within 100 km, none close"
                   + (", but the reporting flight was not among them." if named else "."))
        if SILENT.search(text):
            strength, why = "weak", why + " The object was said to have no transponder."
    if me and spread is not None:  # was it where the record puts it?
        p = me["pts"][np.abs(me["pts"][:, 0]).argmin()]
        off = float(dist_km(p[1], p[2], lat, lon))
        if off > spread + 60:
            strength = "weak" if strength else ""
            why += (f" The reporting flight was {off:.0f} km from the recorded place at that time, "
                    "so the time, place or flight may be wrong.")
    if BALLOON.search(text):
        why += " The record mentions a balloon, which would not normally be tracked."
    n = around[0] if around else None
    return {"report": r["cn"], "utc": f"{when:%Y-%m-%d %H:%M}", "rating": r["p"],
            "result": result, "strength": strength, "why": why,
            "reporting_flight": me["name"] if me else "",
            "named_in_record": " ".join(named), "near_count": len(near),
            "nearest": n["name"] if n else "", "nearest_km": n["km"] if n else "",
            "nearest_above_ft": "" if not n or n["above_ft"] is None else n["above_ft"],
            "tracked_within_100km": len(seen), "says_balloon": bool(BALLOON.search(text)),
            "says_light": light, "lat": round(lat, 4), "lon": round(lon, 4),
            "position_from": r["how"], "longitude_mended": mended,
            "history_from": " ".join(sorted({adsb.source(s) for s in half_hours(when)})),
            "place": r["loc"], "summary": r["sum"]}


def get(slot: dt.datetime, refused: set[str]) -> dict:
    """One half hour, trying each site. A site that refuses us is not asked again."""
    if not adsb.slot_path(slot).exists():
        last: Exception = RuntimeError("every history site has refused this run")
        for src in SOURCES:
            if src in refused:
                continue
            time.sleep(PAUSE)
            try:
                adsb.fetch(slot, (src,))
                break
            except urllib.error.HTTPError as e:
                last = e
                if e.code in (401, 403, 429):
                    refused.add(src)
                    print(f"  {src.split('/')[2]} refused ({e.code}); not asking it again", flush=True)
            except Exception as e:
                last = e
        else:
            raise last
    return read(adsb.slot_path(slot))


def run(page: str, only: set[str] = frozenset()) -> Path:
    todo = [r for r in load_reports(page) if (r["cn"] in only if only else wanted(r))]
    todo.sort(key=lambda r: (r["d"], r["t"]))
    print(f"{len(todo)} reports to check", flush=True)
    rows, refused = [], set()
    for r in todo:
        try:
            when = dt.datetime.strptime(r["d"] + r["t"], "%Y-%m-%d%H%M")
            row = check(r, [get(s, refused) for s in half_hours(when)])
        except Exception as e:  # one missing file must not stop a long run, nor read as "nobody"
            row = {"report": r["cn"], "utc": f"{r['d']} {r['t']}", "rating": r["p"],
                   "result": "not checked", "strength": "", "why": f"{type(e).__name__}: {e}",
                   "place": r["loc"], "summary": r["sum"]}
        rows.append(row)
        print(f"  {row['report']}: {row['result']} {row['strength']}", flush=True)
    out = DATA / "reports" / f"{dt.date.today()}{'-part' if only else ''}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = max(rows, key=len).keys() if rows else ["report"]
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)
    for (res, rating), n in sorted(Counter((x["result"], x["rating"]) for x in rows).items()):
        print(f"{n:4d}  {res}, {rating}")
    print(out)
    return out
