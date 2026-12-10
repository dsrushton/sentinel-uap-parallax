"""How bright is a find in the two heat-sensitive bands?

Sentinel-2's shortwave-infrared bands (1.6 and 2.2 micrometres, 20 m pixels) are recorded
about half a second and a full second after red. The scene's geometry file says exactly
where along the track each of those copies should land, so this reads a small patch there
and measures it.

Sunlit paint reflects in these bands too, so brightness here is not heat on its own. What
is worth watching is how it compares with the visible copies: hot exhaust adds to it, and a
bright object that is missing here, or far brighter here, is out of the ordinary. Matched
aircraft give the ordinary range.
"""

from __future__ import annotations

import numpy as np
import rasterio
from rasterio.windows import Window

from .scan import FINDS, GDAL_ENV

SWIR = {"swir16": "B11.tif", "swir22": "B12.tif"}
HALF = 24  # patch half-size in 20 m pixels


def _copy_xy(result: dict, f: dict, frac: float) -> tuple[float, float]:
    """Map position (scene's UTM metres) where a band's copy should be."""
    T = result["window"]["transform"]
    b, r = f["blobs"].get("blue"), f["blobs"].get("red")
    if b and r:
        row = f["row"] + b["dr"] + frac * (r["dr"] - b["dr"])
        col = f["col"] + b["dc"] + frac * (r["dc"] - b["dc"])
    else:  # a band missing: use the fitted line (red is 1.005 s after blue)
        ang, px_s = np.radians(f.get("heading_raw", f["heading"])), f["speed"] / 10
        row = f["row"] - frac * 1.005 * px_s * np.cos(ang)
        col = f["col"] + frac * 1.005 * px_s * np.sin(ang)
    return T[2] + T[0] * (col + 0.5), T[5] + T[4] * (row + 0.5)


def _visible_signal(result: dict, f: dict) -> float | None:
    """Red copy's total brightness above the sea, times pixel area (so 10 m and 20 m
    bands can be compared)."""
    try:
        z = np.load(FINDS / result["key"] / f"{f['n']}.npz")
    except OSError:
        return None
    a = z["red"].astype(np.float32)
    half = a.shape[0] // 2
    dr, dc = z["offsets"][2]  # BANDS order: blue, green, red, nir
    r, c = int(round(half + dr)), int(round(half + dc))
    patch = a[max(r - 4, 0):r + 5, max(c - 4, 0):c + 5] - np.median(a)
    return float(patch.sum()) * 100.0


def annotate(result: dict, scene: dict) -> None:
    for f in result["finds"]:
        frac = (f.get("strip") or {}).get("frac") or {}
        vis = _visible_signal(result, f)
        out = {}
        for name, tail in SWIR.items():
            if name not in frac:
                continue
            x, y = _copy_xy(result, f, frac[name])
            href = scene["assets"]["red"].replace("B04.tif", tail)
            with rasterio.Env(**GDAL_ENV), rasterio.open(href) as ds:
                col, row = ~ds.transform * (x, y)
                a = ds.read(1, window=Window(int(col) - HALF, int(row) - HALF, 2 * HALF, 2 * HALF),
                            boundless=True, fill_value=0).astype(np.float32)
            if not a.any():
                continue
            med = float(np.median(a))
            sig = 1.4826 * float(np.median(np.abs(a - med))) or 1.0
            near = a[HALF - 2:HALF + 3, HALF - 2:HALF + 3]  # within 40 m of the predicted spot
            i, j = np.unravel_index(int(np.argmax(near)), near.shape)
            r, c = HALF - 2 + i, HALF - 2 + j
            total = float((a[r - 1:r + 2, c - 1:c + 2] - med).sum()) * 400.0
            out[name] = {"sigma": round((float(near.max()) - med) / sig, 1),
                         "vs_red": round(total / vis, 2) if vis and vis > 0 else None}
        if out:
            f["heat"] = out
