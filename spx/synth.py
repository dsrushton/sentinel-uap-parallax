"""Planted synthetic objects: the recall half of the gate, as in the ISS detector.

A planted object is a small Gaussian spot put into each band at the position it would have
at that band's sensing time, so it carries the same band-offset signature as a real mover.
"""

from __future__ import annotations

import numpy as np


def plant(bands: dict[str, np.ndarray], row: float, col: float, vel_px_s: tuple[float, float],
          dt: dict[str, float], amp: float = 400.0, sigma: float = 1.0,
          only: tuple[str, ...] | None = None) -> None:
    r = int(np.ceil(4 * sigma)) + 1
    for name, img in bands.items():
        if only and name not in only:
            continue
        t = dt[name]
        y, x = row + vel_px_s[0] * t, col + vel_px_s[1] * t
        y0, x0 = int(round(y)) - r, int(round(x)) - r
        yy, xx = np.mgrid[y0:y0 + 2 * r + 1, x0:x0 + 2 * r + 1]
        spot = amp * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * sigma * sigma))
        ys = slice(max(y0, 0), min(y0 + 2 * r + 1, img.shape[0]))
        xs = slice(max(x0, 0), min(x0 + 2 * r + 1, img.shape[1]))
        img[ys, xs] += spot[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0]
