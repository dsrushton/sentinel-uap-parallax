"""Name the aircraft that made an FAA sighting report, and correct the report's time and place.

FAA reports give the aircraft type, route, height, heading and a rough position, but not the
flight, and the logged time can be 20 minutes out. That is more than the 10 minutes allowed
between a report and a satellite pass, so the time has to be right before a pass is chosen.

Two steps, both from flight history (`adsb.py`, 27 January 2023 on):

1. Which aircraft passed the reported place at the reported height and heading, from 15 minutes
   before the logged time to 30 after?
2. Which of those was really flying the stated route? Another history file, from when the flight
   should have been nearer its far end, shows where each one came from (or went to).

Results: "named" (one aircraft was seen at the far end of that route), "likely" (one was on the
line of the route, but not seen at the far end), "one of several", "only one fits" (no route in
the report, but only one aircraft of a suitable kind was there: weaker), "not found",
"not enough detail", "not checked". Only "named" changes the time, and the logged time is kept
beside it. Nothing is dropped.

A name is strong evidence, not proof: given a wrong route on purpose, 7% of reports still got one.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import math
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from .reports import FIRST, GROUND, dist_km, get, plain

BEFORE, AFTER = 15, 30  # minutes round the logged time in which the aircraft may have passed
RARE_MIN = 10  # a bigger correction than this is flagged
SLACK_KM = 5.0  # added to how well the place is known
MAX_FT, MAX_TURN = 1000, 50  # how far height and heading may be from the report
KM_PER_MIN, CLIMB_MIN = 13.0, 15.0  # a jet's cruise, and what take-off and landing add
FAR_PARTS = (0.7, 0.4)  # how much of the route back to look; the second if the first is a gap
END_SPAN = (0.75, 1.15)  # the part of the route time in which it should be at the far end
END_KM, END_FT = 40, 15000  # low and this close to the far airport: it was landing or leaving
MIN_ROUTE_KM = 120  # shorter than this, the far end tells nothing apart

COMPASS = {n: i * 22.5 for i, n in enumerate(
    "N NNE NE ENE E ESE SE SSE S SSW SW WSW W WNW NW NNW".split())}
COMPASS |= {"NORTH": 0.0, "EAST": 90.0, "SOUTH": 180.0, "WEST": 270.0, "NORTHEAST": 45.0,
            "SOUTHEAST": 135.0, "SOUTHWEST": 225.0, "NORTHWEST": 315.0}
REGIONAL_TYPE = re.compile(r"^(CRJ\w|E135|E145|E170|E75[LS]|E175)$")
MAINLINE_TYPE = re.compile(r"^(A3\w\w|A2\dN|A20N|A19N|B7\w\w|B3[789]M|B3XM|BCS\d|E19\d|MD\d\d|MD11|DC\d+)$")
MAINLINE = set("AAL DAL UAL SWA JBU NKS FFT ASA AAY HAL SCX MXY VXP ACA WJA BAW DLH AFR FDX UPS".split())
CHARTER = set("EJA LXJ VJA VJT JTL XOJ TWY GAJ JRE SGX CNS WUP EJM".split())  # business jets
REGIONAL = set("SKW RPA ENY EDV JIA ASH PDT GJS AWI QXE JZA UCA".split())


def parse(text: str) -> dict:
    """Aircraft type, both ends of the route, and heading, as far as the report gives them."""
    up = " ".join(text.upper().split())
    kind = re.search(r"\bADVISED[ ,]+(?:[A-Z]+ )*?([A-Z]{1,4}\d[A-Z0-9]{0,2}|[A-Z]\d{1,3}[A-Z]?|CRJ\d)\s*,", up)
    ends = re.search(r",\s*([^,/]*?(?:, [A-Z ]+?)?(?:\([A-Z0-9]{3,4}\))?|[A-Z]{3}) - "
                     r"([^/]*?),? (?:REPORTED|OBSERVED|ADVISED)", up[kind.end() - 1:] if kind else up)
    way = re.search(r"\b([A-Z]+) ?BOUND\b", up)
    return {"type": kind[1] if kind else "",
            "from": airport(ends[1]) if ends else None, "to": airport(ends[2]) if ends else None,
            "heading": COMPASS.get(way[1]) if way else None}


@lru_cache(1)
def _airports() -> tuple[dict, dict]:
    import airportsdata
    return airportsdata.load("IATA"), airportsdata.load("ICAO")


def airport(text: str) -> tuple[float, float] | None:
    """Where an end of a route is: "MDW", or "LONDON, ENGLAND (EGLL)"."""
    m = re.search(r"\(([A-Z0-9]{3,4})\)", text) or re.fullmatch(r"\W*([A-Z]{3})\W*", text)
    if not m:
        return None
    iata, icao = _airports()
    a = icao.get(m[1]) if len(m[1]) == 4 else iata.get(m[1])
    return (a["lat"], a["lon"]) if a else None


def suits(kind: str, name: str) -> bool:
    """Could a flight with this callsign be this type? Only clear mismatches say no."""
    line = name[:3] if re.match(r"[A-Z]{3}\d", name) else ""
    if REGIONAL_TYPE.match(kind):
        return bool(line) and line not in MAINLINE | CHARTER
    if MAINLINE_TYPE.match(kind):
        if kind == "B712":
            return line in ("DAL", "HAL")
        if kind.startswith("BCS"):
            return bool(line) and line not in REGIONAL | CHARTER | {"AAL", "UAL", "SWA"}
        if line == "SWA":
            return kind.startswith(("B73", "B3"))
        return bool(line) and line not in REGIONAL | CHARTER
    return line not in MAINLINE | REGIONAL


def apart(a: float, b: float) -> float:
    return abs((a - b + 180) % 360 - 180)


def passing(files: list[dict], when: dt.datetime, lat: float, lon: float, km: float,
            alt_ft: float | None, heading: float | None) -> list[dict]:
    """Aircraft that went by the place in the window, at the height and heading reported."""
    t0 = when.replace(tzinfo=dt.timezone.utc).timestamp()
    out, names = {}, {}
    for d in files:
        names.update(d["names"])
    rows = [np.c_[d["t"], d["lat"], d["lon"], d["alt"], d["gs"], d["hex"]][
        (d["t"] >= t0 - BEFORE * 60) & (d["t"] <= t0 + AFTER * 60) & (d["alt"] != GROUND)
        & (dist_km(d["lat"], d["lon"], lat, lon) <= km + 15)] for d in files]
    a = np.concatenate(rows)
    a = a[np.lexsort((a[:, 0], a[:, 5]))]
    for g in np.split(a, np.flatnonzero(np.diff(a[:, 5])) + 1) if len(a) else []:
        if len(g) < 2:
            continue
        before, after = np.r_[g[:1], g[:-1]], np.r_[g[1:], g[-1:]]
        way = np.degrees(np.arctan2((after[:, 2] - before[:, 2]) * math.cos(math.radians(lat)),
                                    after[:, 1] - before[:, 1])) % 360
        d = dist_km(g[:, 1], g[:, 2], lat, lon)
        ok = (d <= km) & (g[:, 4] >= 50)
        if alt_ft is not None:
            ok &= np.abs(g[:, 3] - alt_ft) <= MAX_FT
        if heading is not None:
            ok &= np.abs((way - heading + 180) % 360 - 180) <= MAX_TURN
        if not ok.any():
            continue
        i = int(np.where(ok, d, np.inf).argmin())
        hx = int(g[i, 5])
        out[hx] = {"hex": f"{hx & 0xFFFFFF:06x}", "id": hx, "name": names.get(hx, ""), "t": float(g[i, 0]),
                   "lat": float(g[i, 1]), "lon": float(g[i, 2]), "alt_ft": int(g[i, 3]),
                   "km": round(float(d[i]), 1), "heading": round(float(way[i]))}
    return sorted(out.values(), key=lambda c: c["t"])


def position(d: dict, c: dict, t: float) -> tuple[float, float] | None:
    """Where this flight was at time t, or None if it was not heard within five minutes. An
    aircraft flying under another callsign was on an earlier or later flight: also None."""
    k = np.flatnonzero((d["hex"] == c["id"]) & (np.abs(d["t"] - t) <= 300))
    if not len(k) or plain(d["names"].get(c["id"], c["name"])) != plain(c["name"]):
        return None
    k = k[np.abs(d["t"][k] - t).argmin()]
    return float(d["lat"][k]), float(d["lon"][k])


def between(p, spot, end, part: float) -> bool:
    """Is p on the way between the place and the far end, and well along toward the end?"""
    whole = float(dist_km(*spot, *end))
    to_end, back = float(dist_km(*p, *end)), float(dist_km(*p, *spot))
    return to_end + back <= 1.2 * whole + 60 and to_end <= (1.2 - part) * whole


def slot(t: float) -> dt.datetime:
    d = dt.datetime.fromtimestamp(t, dt.timezone.utc).replace(tzinfo=None)
    return d.replace(minute=d.minute // 30 * 30, second=0, microsecond=0)


def at_end(d: dict, c: dict, end) -> bool:
    """Was this flight low beside the far airport at any time in this file?"""
    if plain(d["names"].get(c["id"], "")) != plain(c["name"]):
        return False
    k = (d["hex"] == c["id"]) & (d["alt"] <= END_FT)
    return bool(k.any()) and float(dist_km(d["lat"][k], d["lon"][k], *end).min()) <= END_KM


def on_route(cands: list[dict], end, spot, arriving: bool, load) -> tuple[list[dict], bool]:
    """The candidates that were flying to or from `end`, and whether they were seen there."""
    whole = float(dist_km(*spot, *end))
    seconds = (whole / KM_PER_MIN + CLIMB_MIN) * 60 * (-1 if arriving else 1)
    good: list[dict] = []
    for part in FAR_PARTS:
        for c in cands:
            t = c["t"] + part * seconds
            p = position(load(slot(t)), c, t)
            if p and between(p, spot, end, part):
                good.append(c)
        if good:
            break
    there = []
    for c in good:
        t0, t1 = sorted(c["t"] + part * seconds for part in END_SPAN)
        s = slot(t0)
        while s <= slot(t1):
            if at_end(load(s), c, end):
                there.append(c)
                break
            s += dt.timedelta(minutes=30)
    return (there, True) if there else (good, False)


def identify(r: dict, load) -> dict:
    """One report: id, utc, lat, lon, pos_km, altitude_ft, text. `load` gives a half-hour file."""
    when = dt.datetime.fromisoformat(r["utc"].replace("Z", "+00:00")).replace(tzinfo=None)
    lat, lon = float(r["lat"]), float(r["lon"])
    out = {**{k: r[k] for k in ("id", "utc", "lat", "lon", "pos_km")}, "logged_utc": r["utc"],
           "result": "", "flight": "", "hex": "", "off_min": "", "candidates": ""}
    if f"{when:%Y-%m-%d}" < FIRST:
        return {**out, "result": "not checked", "why": "Before flight history starts."}
    said = parse(r["text"])
    alt = float(r["altitude_ft"]) if r.get("altitude_ft") else None
    if alt is None and said["heading"] is None:
        return {**out, "result": "not enough detail", "why": "No height or heading."}
    s, files = slot((when - dt.timedelta(minutes=BEFORE)).replace(tzinfo=dt.timezone.utc).timestamp()), []
    while s <= when + dt.timedelta(minutes=AFTER):
        files.append(load(s))
        s += dt.timedelta(minutes=30)
    found = passing(files, when, lat, lon, float(r["pos_km"]) + SLACK_KM, alt, said["heading"])
    found = [c for c in found if suits(said["type"], plain(c["name"]))]
    spot = (lat, lon)
    ends = [(float(dist_km(*spot, *e)), e, arriving)
            for e, arriving in ((said["from"], True), (said["to"], False)) if e]
    end = max(ends, default=None, key=lambda e: e[0])
    if end and end[0] >= MIN_ROUTE_KM:
        good, seen = on_route(found, end[1], spot, end[2], load)
        sure, basis = (("named", "was seen at the far end of the stated route") if seen else
                       ("likely", "was on the line of the stated route"))
    else:
        good, sure, basis = found, "only one fits", "was the only suitable aircraft there"
    out["candidates"] = " ".join(plain(c["name"]) or c["hex"] for c in good or found)
    if not good:
        return {**out, "result": "not found",
                "why": f"{len(found)} suitable aircraft passed; none was seen on the stated route."
                if found else "No suitable aircraft passed the place in the window."}
    if len(good) > 1:
        return {**out, "result": "one of several", "why": f"{len(good)} aircraft fit equally well."}
    c = good[0]
    passed = dt.datetime.fromtimestamp(c["t"], dt.timezone.utc)
    off = (passed.replace(tzinfo=None) - when).total_seconds() / 60
    out |= {"result": sure, "flight": plain(c["name"]) or c["hex"], "hex": c["hex"],
            "off_min": round(off, 1), "passed_utc": f"{passed:%Y-%m-%dT%H:%M:%SZ}",
            "flight_lat": round(c["lat"], 4), "flight_lon": round(c["lon"], 4),
            "flight_alt_ft": c["alt_ft"],
            "why": f"{plain(c['name']) or c['hex']} {basis} and passed {c['km']} km from the place."}
    if abs(off) > RARE_MIN:
        out["why"] += f" That is {abs(off):.0f} minutes from the logged time, which is rare: check it."
    if sure == "named":  # ready for `spx match`: the real time, and where the aircraft was
        out |= {"utc": out["passed_utc"], "lat": out["flight_lat"], "lon": out["flight_lon"]}
    return out


FIELDS = ("id utc lat lon pos_km logged_utc result flight hex off_min passed_utc flight_lat "
          "flight_lon flight_alt_ft candidates why").split()


def run(path: str | Path, out: str | Path) -> list[dict]:
    path, out = Path(path), Path(out)
    if path.suffix == ".csv":
        with path.open(newline="", encoding="utf-8") as f:
            todo = list(csv.DictReader(f))
    else:
        todo = json.loads(path.read_text(encoding="utf-8"))
    refused: set[str] = set()

    @lru_cache(8)  # a file is about 26 MB packed and several times that open
    def load(s):
        return get(s, refused)

    rows = []
    for r in sorted(todo, key=lambda r: r["utc"]):
        try:
            row = identify(r, load)
        except Exception as e:  # one missing file must not stop a long run
            row = {**{k: r.get(k, "") for k in FIELDS}, "logged_utc": r.get("utc", ""),
                   "result": "not checked", "why": f"{type(e).__name__}: {e}"}
        rows.append(row)
        print(f"  {row['id']}: {row['result']} {row['flight']} {row['off_min']}", flush=True)
        with out.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, FIELDS, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    return rows
