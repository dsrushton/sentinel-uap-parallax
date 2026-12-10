"""Could a find be something drifting with the wind, like a balloon?

A balloon moves with the wind at its height. For every height from the sea to 30 km this
works out what the finder would have measured for an object drifting with the wind there
(the wind's speed, plus the height push for that height), and finds the height that comes
closest to what was measured. A close fit means "consistent with a balloon at about that
height". No fit at any height means it was not drifting.

Winds aloft come from Open-Meteo's archive of weather-model analyses (free, no account).
"""

from __future__ import annotations

import json
import math
import urllib.parse
import urllib.request

import numpy as np

from .config import DATA

DIR = DATA / "wind"
LEVELS = (1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 70, 50, 30)
API = "https://historical-forecast-api.open-meteo.com/v1/forecast"
FIT_M_S = 6.0  # a mismatch under this counts as drifting with the wind


def profile(date: str, hour: int, lat: float, lon: float) -> list[tuple[float, float, float]]:
    """Wind at each level: (height m, eastward m/s, northward m/s), lowest first."""
    lat, lon = round(lat * 4) / 4, round(lon * 4) / 4
    path = DIR / f"{date}_{lat}_{lon}.json"
    if path.exists():
        d = json.loads(path.read_text())
    else:
        names = [f"{v}_{p}hPa" for p in LEVELS
                 for v in ("wind_speed", "wind_direction", "geopotential_height")]
        q = urllib.parse.urlencode({"latitude": lat, "longitude": lon, "start_date": date,
                                    "end_date": date, "hourly": ",".join(names),
                                    "wind_speed_unit": "ms", "timezone": "UTC"})
        req = urllib.request.Request(f"{API}?{q}", headers={"User-Agent": "Parallax/0.1 (research)"})
        with urllib.request.urlopen(req, timeout=40) as r:
            d = json.loads(r.read())
        DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(d))
    h = d["hourly"]
    out = []
    for p in LEVELS:
        z, s, a = (h[f"geopotential_height_{p}hPa"][hour], h[f"wind_speed_{p}hPa"][hour],
                   h[f"wind_direction_{p}hPa"][hour])
        if None in (z, s, a):
            continue
        # direction is where the wind comes from; the air moves the opposite way
        out.append((z, -s * math.sin(math.radians(a)), -s * math.cos(math.radians(a))))
    return sorted(out)


def best_fit(apparent: tuple[float, float], push_per_km: tuple[float, float],
             prof: list[tuple[float, float, float]]) -> dict:
    """The height at which wind drift plus height push comes closest to `apparent`
    (east, north m/s)."""
    z = np.array([p[0] for p in prof])
    hs = np.arange(0.0, 30000.0, 100.0)
    we = np.interp(hs, z, [p[1] for p in prof])
    wn = np.interp(hs, z, [p[2] for p in prof])
    miss = np.hypot(we + hs / 1000 * push_per_km[0] - apparent[0],
                    wn + hs / 1000 * push_per_km[1] - apparent[1])
    i = int(np.argmin(miss))
    return {"height_ft": round(hs[i] * 3.28084, -2), "mismatch_m_s": round(float(miss[i]), 1),
            "wind_m_s": round(float(np.hypot(we[i], wn[i])), 1),
            "wind_from_deg": round(math.degrees(math.atan2(-we[i], -wn[i])) % 360),
            "drifting": bool(miss[i] <= FIT_M_S)}


def annotate(result: dict) -> None:
    date, hour = result["datetime"][:10], int(result["datetime"][11:13])
    if int(result["datetime"][14:16]) >= 30:
        hour = min(hour + 1, 23)
    for f in result["finds"]:
        push = f.get("height_push")
        if not push or not f.get("heading_certain"):
            continue
        prof = profile(date, hour, f["lat"], f["lon"])
        if len(prof) < 5:
            continue
        a = (f["speed"] * math.sin(math.radians(f["heading"])),
             f["speed"] * math.cos(math.radians(f["heading"])))
        p = (push["m_s_per_km"] * math.sin(math.radians(push["toward_deg"])),
             push["m_s_per_km"] * math.cos(math.radians(push["toward_deg"])))
        f["wind"] = best_fit(a, p, prof)
