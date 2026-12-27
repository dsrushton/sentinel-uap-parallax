"""Ground-subtraction search over land: take away what the same ground looked like on other
days, then look for what is left, bright or dark.

The normal land search takes the middle value of the three visible bands as "the ground" and
looks for what is brighter. That loses faint aircraft over busy ground, and anything dark.
Here each band is predicted, block by block, from the visible bands of the same pass and from
the same band on a few clear days, and the search is made on what the prediction misses.

A find needs all four sharp colours: blue, green and red on an evenly timed line, then the
near-infrared copy where those three say it must be. The heat bands take no part; they are
read afterwards for every find, as usual (heat.py).

A dark find is most likely a shadow. An aircraft's shadow crosses the ground at the aircraft's
own speed, with no height push, so its measured speed and heading are right as they stand.

The clear days are read over the network (`references`). The rest is pure numpy. This adds
finds beside the normal search and never removes any.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import numpy as np
from scipy import ndimage

from .config import BANDS, STAC_URL, DetectConfig
from .detect import Blob, Find, find_blobs, fit, line_search, overlay_match

REFS = 4  # clear days to compare with
REF_DAYS = 75  # look this far either side of the pass: the ground changes with the seasons
REF_CLOUD = 0.03  # a comparison day may have this much cloud in the window
REF_TRY = 12  # at most this many days are looked at
BLOCK = 40  # px; the prediction is worked out afresh for each block of this size
SMOOTH = 0.7  # px; an aircraft copy is one to three pixels across
BACKGROUND = 6.0  # px; anything wider than about this is not a small object
Z = 4.0  # each visible copy, in units of the local noise
NIR_Z = 3.5  # the infrared copy, looked for only where the other three say it must be
TOTAL_Z = 9.0  # the faintest visible copy and the infrared copy added together
OWN = 0.65  # each copy must be at least this much stronger in its own colour
TIMED = 0.6  # px; how evenly the copies must be spaced in time
VISIBLE = ("blue", "green", "red")


def references(scene: dict, bbox, shape, n: int = REFS) -> dict[str, dict[str, np.ndarray]]:
    """The same window on a few clear days near the pass: {day: {band: pixels}}. Only days whose
    picture covers the whole window are used."""
    import rasterio
    from pystac_client import Client

    from .scan import GDAL_ENV, SCL_CLOUD, _window
    client = Client.open(STAC_URL)
    blue = scene["assets"]["blue"]
    collection = "sentinel-2-l2a" if "sentinel-s2-l2a-cogs" in blue else "sentinel-2-c1-l2a"
    tile = _tile(scene["id"])
    t = datetime.fromisoformat(scene["datetime"].replace("Z", "+00:00"))
    items = client.search(collections=[collection], bbox=bbox,
                          datetime=[t - timedelta(days=REF_DAYS), t + timedelta(days=REF_DAYS)],
                          query={"eo:cloud_cover": {"lt": 40}}).items()
    near = sorted((i for i in items if _tile(i.id) == tile and i.datetime.date() != t.date()),
                  key=lambda i: (i.properties["eo:cloud_cover"] > 10, abs(i.datetime - t)))

    def read(item, name):
        with rasterio.Env(**GDAL_ENV), rasterio.open(item.assets[name].href) as ds:
            return ds.read(1, window=_window(ds, bbox))

    def clear(item):
        try:
            scl = read(item, "scl")
        except rasterio.errors.RasterioError:  # a few listed files are missing: try another day
            return False
        return (scl == 0).mean() < 0.001 and np.isin(scl, SCL_CLOUD).mean() <= REF_CLOUD

    out: dict[str, dict[str, np.ndarray]] = {}
    with ThreadPoolExecutor(8) as ex:
        for k in range(0, min(len(near), REF_TRY), n):
            some = near[k:k + n]
            for item in (i for i, ok in zip(some, ex.map(clear, some)) if ok):
                day = item.datetime.date().isoformat()
                if len(out) == n or day in out:
                    continue
                try:
                    got = dict(zip(BANDS, ex.map(read, [item] * len(BANDS), BANDS)))
                except rasterio.errors.RasterioError:
                    continue
                if all(a.shape == shape for a in got.values()):
                    out[day] = got
            if len(out) == n:
                break
    return out


def _tile(scene_id: str) -> str:
    """The satellite tile in a scene name: S2A_T12SUC_... and the older S2A_12SUC_... ."""
    return scene_id.split("_")[1].lstrip("T").zfill(5)


def _starts(n: int, size: int) -> list[int]:
    """Block starts that cover n pixels; the last block is pulled back to fit."""
    return [*range(0, max(n - size, 0), size), max(n - size, 0)]


def leftover(target: np.ndarray, others: list[np.ndarray]) -> np.ndarray:
    """What `others` do not explain of `target`, in units of the local noise. The fit is
    repeated without the pixels it misses badly, so an object does not explain itself."""
    h, w = target.shape
    s = min(BLOCK, h, w)
    cols = _starts(w, s)
    out = np.zeros((h, w), np.float32)
    for r in _starts(h, s):
        def cut(a):
            return np.stack([a[r:r + s, c:c + s].ravel() for c in cols]).astype(np.float64)
        y = cut(target)
        x = np.stack([cut(a) for a in others], axis=-1)
        mid = x.mean(axis=1, keepdims=True)
        scale = x.std(axis=1, keepdims=True) + 1e-6
        x = np.concatenate([(x - mid) / scale, np.ones((*y.shape, 1))], axis=-1)
        keep = np.ones_like(y)
        for _ in range(3):
            xt = np.swapaxes(x * keep[..., None], 1, 2)
            a = xt @ x + 1e-3 * np.eye(x.shape[-1])
            miss = y - (x @ np.linalg.solve(a, xt @ y[..., None]))[..., 0]
            sig = 1.4826 * np.median(np.abs(miss - np.median(miss, axis=1, keepdims=True)),
                                     axis=1, keepdims=True) + 1e-6
            keep = (np.abs(miss) < 4 * sig).astype(np.float64)
        for c, m in zip(cols, miss / sig):
            out[r:r + s, c:c + s] = m.reshape(s, s)
    return np.clip(out, -20, 20)


def subtract(bands: dict[str, np.ndarray], refs: list[dict[str, np.ndarray]],
             mask: np.ndarray) -> dict[str, np.ndarray]:
    """Each band with the ground taken away: about 0 with a spread of 1 where nothing
    changed, positive where brighter than expected, negative where darker."""
    out = {}
    for b in BANDS:
        same = [bands[o] for o in VISIBLE if o != b]
        z = leftover(bands[b], same + [ref[b] for ref in refs])
        z = ndimage.gaussian_filter(z - ndimage.gaussian_filter(z, BACKGROUND), SMOOTH)
        sig = 1.4826 * np.median(np.abs(z[mask])) if mask.any() else 1.0
        out[b] = np.where(mask, z / (sig or 1.0), 0).astype(np.float32)
    return out


def _own(zs: dict[str, np.ndarray], f: Find) -> float:
    """How single-coloured the copies are, worst copy counting: 1 when no other visible band
    shows anything at that pixel, 0 when one shows as much. A cloud edge or a change on the
    ground shows in several at once. Only the same sign counts: a strong copy leaves a faint
    opposite mark in the bands that were predicted from it."""
    worst = 1.0
    for b in VISIBLE:
        r, c = int(round(f.blobs[b].row)), int(round(f.blobs[b].col))
        box = np.s_[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2]
        own = float(zs[b][box].max())
        other = max(float(zs[o][box].max()) for o in VISIBLE if o != b)
        worst = min(worst, 1.0 - max(other, 0.0) / own if own > 0 else 0.0)
    return worst


def search(zs: dict[str, np.ndarray], cfg: DetectConfig) -> list[Find]:
    """Blue, green and red spots of one sign on an evenly timed line, in either recording
    order, with the infrared copy in its place."""
    out = []
    for sign in (1, -1):
        z = {b: sign * a for b, a in zs.items()}
        blobs = [b for n in VISIBLE for b in find_blobs(z[n], n, Z, cfg.max_blob_area)]
        for f in line_search(blobs, cfg):
            f.purity = _own(z, f)
            nir = _copy_at(z["nir"], f, cfg)
            faintest = min(b.peak for b in f.blobs.values())
            if f.purity < OWN or nir is None or faintest + nir.peak < TOTAL_Z:
                continue
            f.blobs["nir"] = nir
            p0, v, f.resid_px = fit(f.blobs, cfg.dt)
            if f.resid_px > TIMED:
                continue
            f.row, f.col, f.vel_px_s = float(p0[0]), float(p0[1]), (float(v[0]), float(v[1]))
            f.line_resid_px, f.subtracted, f.dark = f.resid_px, True, sign < 0
            f.overlay_before, f.overlay = overlay_match(z, f)
            out.append(f)
    return sorted(out, key=lambda f: -f.score)


def _copy_at(z: np.ndarray, f: Find, cfg: DetectConfig) -> Blob | None:
    """The infrared copy, if there is one within a pixel or so of where it has to be."""
    t = cfg.dt["nir"]
    r, c = int(round(f.row + f.vel_px_s[0] * t)), int(round(f.col + f.vel_px_s[1] * t))
    if not (2 <= r < z.shape[0] - 2 and 2 <= c < z.shape[1] - 2):
        return None
    box = z[r - 2:r + 3, c - 2:c + 3]
    i, j = np.unravel_index(box.argmax(), box.shape)
    peak = float(box[i, j])
    if peak < NIR_Z:
        return None
    return Blob("nir", float(r - 2 + i), float(c - 2 + j), peak, int((box > NIR_Z).sum()))


def new_only(finds: list[Find], known: list[Find]) -> list[Find]:
    """Finds the normal search does not already have (same place and speed, give or take)."""
    def same(a, b):
        return (np.hypot(a.row - b.row, a.col - b.col) < 5
                and np.hypot(a.vel_px_s[0] - b.vel_px_s[0], a.vel_px_s[1] - b.vel_px_s[1]) < 5)
    return [f for f in finds if not any(same(f, k) for k in known)]


def extra_finds(scene: dict, bbox, bands: dict[str, np.ndarray], mask: np.ndarray,
                known: list[Find], cfg: DetectConfig) -> tuple[list[Find], list[str]]:
    """What this search adds to the normal one, and the clear days it compared with. With
    fewer than two clear days there is nothing to compare with, and it adds nothing."""
    refs = references(scene, bbox, mask.shape)
    if len(refs) < 2:
        return [], []
    found = search(subtract(bands, list(refs.values()), mask), cfg)
    return new_only(found, known), sorted(refs)
