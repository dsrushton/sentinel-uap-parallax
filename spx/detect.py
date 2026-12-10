"""Find objects that show up as separate colour copies.

Pure numpy/scipy, no I/O, so it can be tested on synthetic images.

Each band is sensed a fraction of a second after the last. Something on the sea lands in the
same pixel in every band. Something fast or high lands a few pixels apart in each band: a red
copy, a green copy, a blue copy (and a near-infrared one). The finder picks out bright spots
in each band on its own, collects spots that sit near each other across bands, and keeps the
sets whose copies are spread out along a straight line in band order.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .config import BANDS, PIXEL_M, DetectConfig


@dataclass
class Blob:
    band: str
    row: float
    col: float
    peak: float  # peak robust z
    area: int  # pixels over threshold


@dataclass
class Find:
    row: float  # fitted position at B02 time, window pixels
    col: float
    blobs: dict[str, Blob] = field(default_factory=dict)
    vel_px_s: tuple[float, float] = (0.0, 0.0)  # (drow/dt, dcol/dt)
    resid_px: float = 0.0
    span_px: float = 0.0
    score: float = 0.0

    @property
    def speed_m_s(self) -> float:
        """Apparent speed: true ground speed plus the height-parallax term, which also
        grows with band time. Separating the two needs the viewing geometry (later)."""
        return float(np.hypot(*self.vel_px_s) * PIXEL_M)

    @property
    def heading_deg(self) -> float:
        dr, dc = self.vel_px_s  # rows grow southward, cols eastward (north-up UTM grid)
        return float(np.degrees(np.arctan2(dc, -dr)) % 360)


@dataclass
class Result:
    finds: list[Find]
    surface: int  # objects whose copies coincide (ships, boats): counted only
    blobs_per_band: dict[str, int]
    thr_per_band: dict[str, float]


def anomaly(img: np.ndarray, mask: np.ndarray, size: int) -> np.ndarray:
    """Local-background-subtracted image in robust z units. Masked pixels are 0."""
    x = np.where(mask, img, 0).astype(np.float32)
    m = mask.astype(np.float32)
    num = ndimage.uniform_filter(x, size)
    den = ndimage.uniform_filter(m, size)
    bg = np.divide(num, den, out=np.zeros_like(num), where=den > 0.2)
    r = np.where(mask, x - bg, 0)
    vals = r[mask]
    if vals.size == 0:
        return r
    if vals.size > 2_000_000:
        vals = np.random.default_rng(0).choice(vals, 2_000_000, replace=False)
    med = np.median(vals)
    sigma = 1.4826 * np.median(np.abs(vals - med)) or 1.0
    return np.where(mask, (r - med) / sigma, 0).astype(np.float32)


def find_blobs(z: np.ndarray, band: str, thr: float, max_area: int) -> list[Blob]:
    lab, n = ndimage.label(z > thr)
    if n == 0:
        return []
    idx = np.arange(1, n + 1)
    areas = ndimage.sum_labels(np.ones_like(z), lab, idx).astype(int)
    peaks = ndimage.maximum(z, lab, idx)
    cents = ndimage.center_of_mass(np.clip(z, 0, None), lab, idx)
    return [Blob(band, float(r), float(c), float(p), int(a))
            for a, p, (r, c) in zip(areas, peaks, cents) if a <= max_area]


def group(blobs: list[Blob], radius: float) -> list[list[Blob]]:
    """Single-link groups of blobs within `radius` pixels."""
    if not blobs:
        return []
    pts = np.array([[b.row, b.col] for b in blobs])
    pairs = cKDTree(pts).query_pairs(radius, output_type="ndarray")
    parent = np.arange(len(blobs))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    groups: dict[int, list[Blob]] = {}
    for i, b in enumerate(blobs):
        groups.setdefault(find(i), []).append(b)
    return list(groups.values())


def fit(blobs: dict[str, Blob], dt: dict[str, float]):
    """Least squares p(t) = p0 + v t. Returns p0 (row, col), v (px/s), RMS residual (px)."""
    t = np.array([dt[b] for b in blobs])
    p = np.array([[bl.row, bl.col] for bl in blobs.values()])
    A = np.stack([np.ones_like(t), t], axis=1)
    coef, *_ = np.linalg.lstsq(A, p, rcond=None)
    rms = float(np.sqrt(((p - A @ coef) ** 2).sum(axis=1).mean()))
    return coef[0], coef[1], rms


def measure(g: list[Blob], cfg: DetectConfig) -> Find | str | None:
    """A Find, or "surface" for a set whose copies coincide, or None for anything else."""
    if len(g) > cfg.max_group:
        return None
    best: dict[str, Blob] = {}
    for b in g:
        if b.band not in best or b.peak > best[b.band].peak:
            best[b.band] = b
    if len(best) < cfg.min_bands:
        return None
    pts = np.array([[b.row, b.col] for b in best.values()])
    span = float(np.max(np.linalg.norm(pts[:, None] - pts[None], axis=2)))
    if span < cfg.min_span:
        return "surface"
    p0, v, rms = fit(best, cfg.dt)
    if rms > cfg.max_resid:
        return None
    peak = min(b.peak for b in best.values())  # the faintest copy sets how sure we are
    score = (len(best) / 4) * np.exp(-rms / 1.5) * min(1.0, np.log10(max(peak, 1.0)) / 1.5)
    return Find(float(p0[0]), float(p0[1]), best, (float(v[0]), float(v[1])),
                rms, span, float(score))


def detect(bands: dict[str, np.ndarray], mask: np.ndarray, cfg: DetectConfig) -> Result:
    blobs: list[Blob] = []
    counts, thrs = {}, {}
    for name in BANDS:
        if name not in bands:
            continue
        z = anomaly(bands[name], mask, cfg.bg_size)
        t = cfg.z_thr
        bb = find_blobs(z, name, t, cfg.max_blob_area)
        # Glint or broken cloud can throw up tens of thousands of blobs: raise the bar.
        while len(bb) > cfg.max_blobs_per_band and t < 40:
            t *= 1.5
            bb = find_blobs(z, name, t, cfg.max_blob_area)
        counts[name], thrs[name] = len(bb), t
        blobs.extend(bb)
    finds, surface = [], 0
    for g in group(blobs, cfg.group_radius):
        m = measure(g, cfg)
        if m == "surface":
            surface += 1
        elif m is not None:
            finds.append(m)
    finds.sort(key=lambda f: -f.score)
    return Result(finds, surface, counts, thrs)
