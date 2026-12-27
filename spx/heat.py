"""The two heat-sensitive copies of a find: where they land and how bright they are.

Sentinel-2's shortwave-infrared bands (1.6 and 2.2 micrometres, 20 m pixels) are recorded
about half a second and a full second after red. The scene's geometry file says where along
the track each of those copies should land if the object kept going straight. This looks
for each copy around that spot, out to 400 m, so an object that turned is still found, and
records how far from the straight-track spot it landed.

With the four sharper copies that makes six positions over about two seconds, which is a
much better test for a turn or an acceleration than four over one second (`track6`).

Brightness: sunlit paint reflects in these bands too, so brightness here is not heat on its
own. Reflection is about as bright in both bands; a glowing-hot source is far brighter at
2.2 than at 1.6. Matched aircraft give the ordinary range.

Only a small patch around each find is read and kept. Whole heat-band scenes are not stored.
"""

from __future__ import annotations

import math

import numpy as np
import rasterio
from rasterio.windows import Window
from scipy import ndimage

from .config import BANDS, PIXEL_M
from pathlib import Path

from .scan import GDAL_ENV

SWIR = {"swir16": "B11.tif", "swir22": "B12.tif"}
HALF = 40  # patch half-size in 20 m pixels (1.6 km across)
SEARCH_M = 400.0  # how far from the straight-track spot a copy is looked for
MIN_SIGMA = 5.0  # a copy fainter than this is "not seen"
T_RED = 1.005  # seconds from blue to red; the other bands scale from the geometry file
SWIR_WEIGHT = 0.4  # heat copies are located less exactly (coarser pixels)
BEND_M = 35.0  # a heat copy this far off the straight track, or more, marks a curved track
SMOOTH_M = 12.0  # ...but only if all the copies then sit this close to one smooth bend


def visible_points(f: dict) -> dict[str, tuple[float, float]]:
    """(row, col) of each sharp copy, in pixels of the scanned window."""
    return {b: (f["row"] + v["dr"], f["col"] + v["dc"]) for b, v in f["blobs"].items()}


def line_through(points: dict[str, tuple[float, float]], frac: dict[str, float],
                 weights: dict[str, float] | None = None, bend: bool = False):
    """Weighted least squares through copies against their place in the recording order
    (`frac`: blue 0, red 1). Returns the coefficients (start, step per unit, and half the
    bend if asked), and the RMS miss in pixels."""
    names = [n for n in points if n in frac]
    t = np.array([frac[n] for n in names])
    p = np.array([points[n] for n in names])
    w = np.sqrt(np.array([(weights or {}).get(n, 1.0) for n in names]))
    cols = [np.ones_like(t), t] + ([0.5 * t * t] if bend else [])
    A = np.stack(cols, axis=1)
    coef, *_ = np.linalg.lstsq(A * w[:, None], p * w[:, None], rcond=None)
    miss = float(np.sqrt((((p - A @ coef) * w[:, None]) ** 2).sum() / max(float((w ** 2).sum()), 1e-9)))
    return coef, miss


def track6(f: dict, heat_points: dict[str, tuple[float, float]], frac: dict[str, float]) -> dict:
    """The track through every copy found, sharp and heat. Speeds are in the finder's own
    frame (blue taken as first); the bend does not depend on which band was first."""
    vis = visible_points(f)
    pts = {**vis, **heat_points}
    w = {n: (SWIR_WEIGHT if n in heat_points else 1.0) for n in pts}
    line_vis, _ = line_through(vis, frac)
    out = {"copies": len(pts), "seconds": round(max(frac[n] for n in pts) * T_RED, 2), "heat_off_m": {}}
    for n, p in heat_points.items():  # how far each heat copy is from the straight track
        want = line_vis[0] + line_vis[1] * frac[n]
        step = line_vis[1] / max(float(np.hypot(*line_vis[1])), 1e-9)
        d = np.array(p) - want
        out["heat_off_m"][n] = {"along": round(float(d @ step) * PIXEL_M, 1),
                                "across": round(float(d[0] * step[1] - d[1] * step[0]) * PIXEL_M, 1)}
    curve_miss = None
    if len(pts) >= 4:
        line, miss = line_through(pts, frac, w)
        curve, curve_miss = line_through(pts, frac, w, bend=True)
        out["speed"] = round(float(np.hypot(*line[1])) / T_RED * PIXEL_M, 1)
        out["line_miss_m"] = round(miss * PIXEL_M, 1)
        out["curve_miss_m"] = round(curve_miss * PIXEL_M, 1)
        out["bend_m_s2"] = round(float(np.hypot(*curve[2])) / T_RED ** 2 * PIXEL_M, 1)
    worst = max((math.hypot(v["along"], v["across"]) for v in out["heat_off_m"].values()), default=0.0)
    out["worst_heat_off_m"] = round(worst, 1)
    # A real turn carries both heat copies off the line together, onto one smooth bend.
    # One copy far off while the other is on the line means the search picked up a
    # neighbour (a cloud scrap, another object), not a turn.
    off = worst >= BEND_M
    smooth = len(heat_points) == 2 and curve_miss is not None and curve_miss * PIXEL_M <= SMOOTH_M
    out["curved"] = bool(off and smooth)
    out["heat_doubtful"] = bool(off and not smooth)
    return out


def _find_copy(a: np.ndarray, centre: tuple[float, float], radius_px: float):
    """Nearest spot of at least MIN_SIGMA to `centre` (row, col), within `radius_px`.
    Returns (row, col, sigma) or None. `a` is already in noise units."""
    lab, n = ndimage.label(a >= MIN_SIGMA)
    if not n:
        return None
    idx = np.arange(1, n + 1)
    cents = ndimage.center_of_mass(np.clip(a, 0, None), lab, idx)
    peaks = ndimage.maximum(a, lab, idx)
    best = None
    for (r, c), pk in zip(cents, peaks):
        d = math.hypot(r - centre[0], c - centre[1])
        if d <= radius_px and (best is None or d < best[0]):
            best = (d, r, c, float(pk))
    return None if best is None else best[1:]


def _visible_signal(result: dict, f: dict) -> float | None:
    """Red copy's total brightness above the sea, times pixel area (so 10 m and 20 m
    bands can be compared)."""
    try:
        z = np.load(Path(result["_dir"]) / f"{f['n']}.npz")
    except OSError:
        return None
    a = z["red"].astype(np.float32)
    half = a.shape[0] // 2
    dr, dc = z["offsets"][list(BANDS).index("red")]
    r, c = int(round(half + dr)), int(round(half + dc))
    patch = a[max(r - 4, 0):r + 5, max(c - 4, 0):c + 5] - np.median(a)
    return float(patch.sum()) * 100.0


def annotate(result: dict, scene: dict) -> None:
    T = result["window"]["transform"]
    for f in result["finds"]:
        frac = (f.get("strip") or {}).get("frac") or {}
        vis = visible_points(f)
        if len(vis) < 2 or "red" not in frac:
            continue
        line_vis, _ = line_through(vis, frac)
        red_signal = _visible_signal(result, f)
        out, pts, keep = {}, {}, {}
        for name, tail in SWIR.items():
            if name not in frac:
                continue
            want = line_vis[0] + line_vis[1] * frac[name]  # (row, col) in window pixels
            x, y = T[2] + T[0] * (want[1] + 0.5), T[5] + T[4] * (want[0] + 0.5)
            href = scene["assets"]["red"].replace("B04.tif", tail)
            with rasterio.Env(**GDAL_ENV), rasterio.open(href) as ds:
                col, row = ~ds.transform * (x, y)
                c0, r0 = int(math.floor(col)) - HALF, int(math.floor(row)) - HALF
                raw = ds.read(1, window=Window(c0, r0, 2 * HALF, 2 * HALF), boundless=True,
                              fill_value=0).astype(np.float32)
                x0, y0 = ds.transform * (c0, r0)
                res = ds.res[0]
            if not raw.any():
                continue
            med = float(np.median(raw))
            sig = 1.4826 * float(np.median(np.abs(raw - med))) or 1.0
            sign = -1 if f.get("dark") else 1  # a shadow is dark in these bands too
            z = sign * (raw - med) / sig
            centre = (row - r0 - 0.5, col - c0 - 0.5)  # predicted spot, in patch pixels
            hit = _find_copy(z, centre, SEARCH_M / res)
            keep[name] = raw.astype(np.uint16)
            keep[name + "_origin"] = np.array([x0, y0, res])
            if hit is None:
                out[name] = {"found": False, "sigma": round(float(z[int(centre[0]) - 1:int(centre[0]) + 2,
                                                                   int(centre[1]) - 1:int(centre[1]) + 2].max()), 1)}
                continue
            r, c, pk = hit
            ri, ci = int(round(r)), int(round(c))
            total = float((raw[max(ri - 1, 0):ri + 2, max(ci - 1, 0):ci + 2] - med).sum()) * res * res
            # back to window pixels, so it sits on the same grid as the sharp copies
            cx, cy = x0 + (c + 0.5) * res, y0 - (r + 0.5) * res
            pts[name] = ((cy - T[5]) / T[4] - 0.5, (cx - T[2]) / T[0] - 0.5)
            out[name] = {"found": True, "sigma": round(pk, 1),
                         "vs_red": round(total / red_signal, 2) if red_signal and red_signal > 0 else None}
        if out:
            f["heat"] = out
            f["track6"] = track6(f, pts, frac)
            for name, v in f["track6"]["heat_off_m"].items():
                out[name]["off_m"] = round(math.hypot(v["along"], v["across"]), 1)
        if keep:
            Path(result["_dir"]).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(Path(result["_dir"]) / f"{f['n']}_heat.npz", **keep)
