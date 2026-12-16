"""Map tiles for the app: Sentinel-2 true colour for a date, and a street map for context.

Tiles are the usual 256 px web-map squares (zoom, x, y). A Sentinel tile is cut on demand
out of the scene's true-colour file in the cloud (only the bytes for that square are read)
and kept in data/tiles/, so a place is fetched once.
"""

from __future__ import annotations

import hashlib
import io
import math
import urllib.request

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds
from rasterio.transform import from_bounds as transform_from_bounds

from .config import DATA
from .scan import GDAL_ENV

TILES = DATA / "tiles"
TILE = 256
R = 6378137.0
NATIVE_ZOOM = 14  # about 7.6 m a pixel here; Sentinel's 10 m pixels show as pixels above it
GAMMA = 0.55  # the catalogue's true colour is very dark over open sea
OSM = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
UA = {"User-Agent": "Parallax/0.1 (desktop research app)"}


def world_px(lon: float, lat: float, z: int) -> tuple[float, float]:
    n = TILE * 2 ** z
    x = (lon + 180.0) / 360.0 * n
    y = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n
    return x, y


def lonlat(x: float, y: float, z: int) -> tuple[float, float]:
    n = TILE * 2 ** z
    lon = x / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))
    return lon, lat


def tile_bounds(z: int, x: int, y: int) -> tuple[float, float, float, float]:
    """left, bottom, right, top in web-mercator metres."""
    span = 2 * math.pi * R / 2 ** z
    left = -math.pi * R + x * span
    top = math.pi * R - y * span
    return left, top - span, left + span, top


def visual_href(scene: dict) -> str:
    return scene["assets"]["red"].replace("B04.tif", "TCI.tif")


def tone(rgb: np.ndarray) -> np.ndarray:
    lut = (255 * (np.arange(256) / 255.0) ** GAMMA).astype(np.uint8)
    return lut[rgb]


_BOUNDS: dict[str, tuple] = {}  # scene file -> its extent in web-mercator metres


def scene_tile(date: str, scenes: list[dict], z: int, x: int, y: int) -> Image.Image | None:
    """RGBA tile of that date's scenes, or None where they have no picture."""
    # A saved square is only good for the scenes it was made from. When more scenes of the
    # pass are listed later (a new search area), squares go in a new folder named for the
    # set of scenes, so the new ones show. Squares from before that were completely filled
    # are still used; part-filled and empty ones are made again. Nothing is deleted.
    day = date.replace(" ", "_")
    tag = hashlib.sha1("|".join(sorted(s["id"] for s in scenes)).encode()).hexdigest()[:8]
    path = TILES / "s2" / f"{day}__{tag}" / str(z) / f"{x}_{y}.png"
    empty = path.with_suffix(".none")
    if path.exists():
        return Image.open(path).convert("RGBA")
    if empty.exists():
        return None
    for older in sorted((TILES / "s2").glob(f"{day}*/{z}/{x}_{y}.png")):
        img = Image.open(older).convert("RGBA")
        if img.getextrema()[3][0] == 255:  # no gaps in it
            return img
    bounds = tile_bounds(z, x, y)
    out = np.zeros((TILE, TILE, 4), np.uint8)
    resampling = Resampling.nearest if z > NATIVE_ZOOM else Resampling.bilinear
    grid = transform_from_bounds(*bounds, TILE, TILE)
    for s in scenes:
        if out[..., 3].all():
            break
        href = visual_href(s)
        b = _BOUNDS.get(href)
        if b and (bounds[0] >= b[2] or bounds[2] <= b[0] or bounds[1] >= b[3] or bounds[3] <= b[1]):
            continue
        try:
            with rasterio.Env(**GDAL_ENV), rasterio.open(href) as src:
                if href not in _BOUNDS:
                    _BOUNDS[href] = transform_bounds(src.crs, "EPSG:3857", *src.bounds)
                with WarpedVRT(src, crs="EPSG:3857", resampling=resampling, transform=grid,
                               width=TILE, height=TILE) as vrt:
                    a = vrt.read()
        except Exception:
            continue
        got = a.any(axis=0) & (out[..., 3] == 0)
        out[got, :3] = tone(a.transpose(1, 2, 0))[got]
        out[got, 3] = 255
    path.parent.mkdir(parents=True, exist_ok=True)
    if not out[..., 3].any():
        empty.touch()
        return None
    img = Image.fromarray(out, "RGBA")
    img.save(path)
    return img


def street_tile(z: int, x: int, y: int) -> Image.Image | None:
    """OpenStreetMap tile, darkened to sit behind the imagery. © OpenStreetMap contributors."""
    path = TILES / "osm" / str(z) / f"{x}_{y}.png"
    if not path.exists():
        n = 2 ** z
        if not (0 <= y < n):
            return None
        try:
            req = urllib.request.Request(OSM.format(z=z, x=x % n, y=y), headers=UA)
            with urllib.request.urlopen(req, timeout=20) as r:
                data = r.read()
        except Exception:
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    a = np.asarray(Image.open(io.BytesIO(path.read_bytes())).convert("RGB")).astype(np.float32)
    grey = a.mean(axis=2, keepdims=True)
    a = 255 - (grey + (a - grey) * 0.25)  # invert and mute, as on the CADORS map
    a = a * 0.72 + 12
    return Image.fromarray(a.clip(0, 255).astype(np.uint8)).convert("RGBA")
