"""Pictures of one find, made from its saved band crops.

`captured`  red, green, blue stacked as the satellite recorded them: separate colour copies.
`rebuilt`   each band shifted back along its measured offset so the copies land on top of
            each other: the object put back together in colour.
`mono`      one band on its own.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .config import BANDS

HALF = 40  # a crop is 80 x 80 px = 800 m, or bigger when the copies are further apart
RGB = ("red", "green", "blue")


def crop(img: np.ndarray, r0: int, c0: int, half: int = HALF) -> np.ndarray:
    out = np.zeros((2 * half, 2 * half), np.float32)
    rs, cs = max(r0, 0), max(c0, 0)
    re, ce = min(r0 + 2 * half, img.shape[0]), min(c0 + 2 * half, img.shape[1])
    if re > rs and ce > cs:
        out[rs - r0:re - r0, cs - c0:ce - c0] = img[rs:re, cs:ce]
    return out


def _sub(crops: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {b: v - np.median(v) for b, v in crops.items()}  # sea goes to black


def _tone(x: np.ndarray, gain: float) -> np.ndarray:
    return (np.clip(x / gain, 0, 1) ** 0.6 * 255).astype(np.uint8)


def _gain(sub: dict[str, np.ndarray], names) -> float:
    return max(float(np.percentile(np.stack([sub[b] for b in names]), 99.97)), 1.0)


def captured(crops: dict[str, np.ndarray], nir: bool = False) -> np.ndarray:
    """With `nir`, the near-infrared copy is added in magenta (red plus blue). It has no
    colour of its own, so this is a made-up one, to show where the fourth copy falls."""
    s = _sub(crops)
    g = _gain(s, RGB)
    chan = {b: np.clip(s[b] / g, 0, 1) for b in RGB}
    if nir and "nir" in s:
        n = np.clip(s["nir"] / _gain(s, ("nir",)), 0, 1)
        chan["red"] = np.clip(chan["red"] + n, 0, 1)
        chan["blue"] = np.clip(chan["blue"] + n, 0, 1)
    return np.dstack([(chan[b] ** 0.6 * 255).astype(np.uint8) for b in RGB])


def rebuilt(crops: dict[str, np.ndarray], offsets: dict[str, tuple[float, float]],
            zoom: int = 1) -> np.ndarray:
    """offsets: (drow, dcol) of each band's copy from the centre of the crop."""
    s = _sub(crops)
    g = _gain(s, RGB)
    out = []
    for b in RGB:
        a = ndimage.shift(s[b], (-offsets[b][0], -offsets[b][1]), order=1, mode="nearest")
        if zoom > 1:
            a = ndimage.zoom(a, zoom, order=3)
        out.append(_tone(a, g))
    return np.dstack(out)


def mono(crops: dict[str, np.ndarray], band: str) -> np.ndarray:
    s = _sub(crops)
    return _tone(s[band], _gain(s, (band,)))


def overview(bands: dict[str, np.ndarray], step: int = 8) -> np.ndarray:
    """Small natural-colour picture of the whole scanned window."""
    out = []
    for b in RGB:
        a = bands[b]
        h, w = (a.shape[0] // step) * step, (a.shape[1] // step) * step
        out.append(a[:h, :w].reshape(h // step, step, w // step, step).mean(axis=(1, 3)))
    x = np.stack(out)
    lo, hi = np.percentile(x[x > 0], (1, 99.5)) if (x > 0).any() else (0, 1)
    return (np.clip((x - lo) / max(hi - lo, 1), 0, 1) ** 0.7 * 255).astype(np.uint8).transpose(1, 2, 0)


__all__ = ["BANDS", "HALF", "captured", "rebuilt", "mono", "overview", "crop"]


def natural(crops: dict[str, np.ndarray], offsets: dict[str, tuple[float, float]] | None = None,
            gamma: float = 0.55) -> np.ndarray:
    """The crop in the same colours as the map's true-colour tiles, sea included. With
    offsets, each band is first moved back so the copies land on top of each other."""
    out = []
    for b in RGB:
        a = crops[b]
        if offsets:
            a = ndimage.shift(a, (-offsets[b][0], -offsets[b][1]), order=1, mode="nearest")
        v = np.clip(0.1015 * (a - 1000.0), 0, 255) / 255.0  # the catalogue's true-colour scaling
        out.append((v ** gamma * 255).astype(np.uint8))
    return np.dstack(out)
