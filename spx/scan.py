"""Read one scene's window over the area of interest, run the detector, write the results.

Only the pixel window that covers the area is read from the cloud-optimised GeoTIFFs;
whole scenes are never downloaded.
"""

from __future__ import annotations

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone

import numpy as np
import rasterio
from PIL import Image
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds
from scipy import ndimage

from . import render
from .config import AOIS, BANDS, DATA, LAND_AOIS, PIXEL_M, ROOT, DetectConfig
from .detect import Find, Result, detect

DETECTIONS = DATA / "detections"
FINDS = DATA / "finds"
CACHE = DATA / "cache"
GDAL_ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", AWS_NO_SIGN_REQUEST="YES",
                GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="1",
                CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif")
SCL_WATER = 6
SCL_CLOUD = (8, 9, 10)  # cloud medium and high probability, thin cirrus


def code_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True)
        return out.stdout.strip() or "uncommitted"
    except OSError:
        return "unknown"


def _window(ds, bbox) -> Window | None:
    left, bottom, right, top = transform_bounds("EPSG:4326", ds.crs, *bbox)
    w = from_bounds(left, bottom, right, top, ds.transform).round_offsets().round_lengths()
    try:
        return w.intersection(Window(0, 0, ds.width, ds.height))
    except rasterio.errors.WindowError:
        return None


def read_scene(scene: dict, use_cache: bool = False):
    """Returns (bands dict of float32, scl uint8 at 10 m, affine transform, crs) or None
    when the scene does not overlap the area."""
    key = f"{scene['id']}__{scene['aoi']}"
    cache = CACHE / f"{key}.npz"
    if use_cache and cache.exists():
        try:
            z = np.load(cache)
            return ({b: z[b].astype(np.float32) for b in BANDS}, z["scl"],
                    rasterio.Affine(*z["transform"]), str(z["crs"]))
        except Exception:  # a half-written file from an interrupted run: fetch it again
            cache.unlink(missing_ok=True)
    bbox = AOIS[scene["aoi"]]
    with rasterio.Env(**GDAL_ENV):
        with rasterio.open(scene["assets"]["blue"]) as ds:
            win = _window(ds, bbox)
            if win is None or win.width < 64 or win.height < 64:
                return None
            transform, crs = ds.window_transform(win), ds.crs.to_string()
        shape = (int(win.height), int(win.width))

        def read(name):
            with rasterio.Env(**GDAL_ENV), rasterio.open(scene["assets"][name]) as ds:
                if name == "scl":  # 20 m: same ground window, read at 10 m size
                    w = Window(win.col_off / 2, win.row_off / 2, win.width / 2, win.height / 2)
                    return ds.read(1, window=w, out_shape=shape, resampling=Resampling.nearest)
                return ds.read(1, window=win)

        with ThreadPoolExecutor(5) as ex:
            arrs = dict(zip((*BANDS, "scl"), ex.map(read, (*BANDS, "scl"))))
    scl = arrs.pop("scl")
    if use_cache:
        CACHE.mkdir(parents=True, exist_ok=True)
        part = cache.with_name(cache.stem + ".part.npz")  # so a stopped run leaves no half file
        np.savez_compressed(part, scl=scl, transform=np.array(transform)[:6], crs=crs, **arrs)
        part.replace(cache)
    return {b: a.astype(np.float32) for b, a in arrs.items()}, scl, transform, crs


def cache_file(scene: dict):
    return CACHE / f"{scene['id']}__{scene['aoi']}.npz"


def keep_pass(key: str):
    """Save the scan pixels of every listed scene of one pass. Yields a line per scene.
    Scenes already saved are left as they are."""
    from . import search, store
    scenes = sorted((s for s in search.load().values()
                     if store.pass_key(s["datetime"], s["id"]) == key),
                    key=lambda s: (s["id"], s["aoi"]))
    yield f"{len(scenes)} scenes in the pass of {key}"
    for s in scenes:
        f, name = cache_file(s), f"{s['id'].split('_')[1]} {s['aoi']}"
        try:
            if f.exists():
                yield f"  {name}: already kept"
            elif read_scene(s, use_cache=True) is None:
                yield f"  {name}: no overlap with the area"
            else:
                yield f"  {name}: kept, {f.stat().st_size / 1e6:.0f} MB"
        except Exception as e:  # one refused file must not stop the rest
            yield f"  {name}: FAILED {type(e).__name__}: {e}"


def water_mask(scl: np.ndarray, bands: dict[str, np.ndarray], cfg: DetectConfig) -> np.ndarray:
    """Open water, with small non-water patches kept in (an aircraft or ship is often
    classed as cloud or 'unclassified'), and a margin kept clear of coast and big cloud."""
    valid = np.all([b > 0 for b in bands.values()], axis=0)
    non = (scl != SCL_WATER) | ~valid
    lab, n = ndimage.label(non)
    if n:
        sizes = ndimage.sum_labels(non, lab, np.arange(1, n + 1))
        big = np.zeros(n + 1, bool)
        big[1:] = sizes >= cfg.mask_min_hole
        non = big[lab]
    if cfg.mask_erode:
        non = ndimage.binary_dilation(non, iterations=cfg.mask_erode)
    return ~non & valid


def _record(f: Find, i: int, to_ll, transform) -> dict:
    x, y = transform * (f.col + 0.5, f.row + 0.5)
    lon, lat = to_ll.transform(x, y)
    return {
        "n": i, "lat": round(lat, 5), "lon": round(lon, 5),
        "row": round(f.row, 2), "col": round(f.col, 2), "bands": len(f.blobs),
        "speed": round(f.speed_m_s, 1), "heading": round(f.heading_deg, 1),
        "span": round(f.span_px, 2), "resid": round(f.resid_px, 2), "score": round(f.score, 3),
        "noise": round(f.noise, 2), "far": f.far, "clutter": f.clutter,
        "subtracted": f.subtracted, "dark": f.dark,
        "curved": f.curved, "accel": round(f.accel_px_s2 * PIXEL_M, 1),
        "line_resid": round(f.line_resid_px, 2),
        "overlay": round(f.overlay, 2), "overlay_before": round(f.overlay_before, 2),
        "purity": round(f.purity, 2),
        "blobs": {k: {"dr": round(b.row - f.row, 2), "dc": round(b.col - f.col, 2),
                      "peak": round(b.peak, 1), "area": b.area} for k, b in f.blobs.items()},
    }


def _save_crops(path, bands: dict[str, np.ndarray], f: Find, cfg: DetectConfig) -> None:
    """The four band crops around a find, plus where each band's copy sits in the crop."""
    dt = cfg.dt
    offs = {}
    for b in BANDS:
        if b in f.blobs:
            offs[b] = (f.blobs[b].row - f.row, f.blobs[b].col - f.col)
        else:  # no copy found in this band: use where the fitted line puts it
            offs[b] = (f.vel_px_s[0] * dt[b], f.vel_px_s[1] * dt[b])
    cr = f.row + np.mean([o[0] for o in offs.values()])
    cc = f.col + np.mean([o[1] for o in offs.values()])
    # Room for the two heat copies as well: they land up to 2.1 times the blue-to-red
    # distance down the track.
    half = max(render.HALF, int(1.7 * f.span_px) + 20)
    r0, c0 = int(round(cr)) - half, int(round(cc)) - half
    # offsets relative to the crop centre, so the rebuilt object lands in the middle
    rel = np.array([[f.row + offs[b][0] - (r0 + half), f.col + offs[b][1] - (c0 + half)]
                    for b in BANDS], np.float32)
    np.savez_compressed(path, offsets=rel, origin=np.array([r0, c0]), half=half,
                        **{b: render.crop(bands[b], r0, c0, half).astype(np.uint16) for b in BANDS})


def is_land(scene: dict, land: bool | None = None) -> bool:
    """Search this scene the land way? `land` is the toggle; None means the area's default."""
    return scene["aoi"] in LAND_AOIS if land is None else land


def result_key(scene: dict, land: bool | None = None) -> str:
    """A scene searched the other way from its area's default is kept beside the usual
    result, not over it."""
    key = f"{scene['id']}__{scene['aoi']}"
    ground = is_land(scene, land)
    return key if ground == (scene["aoi"] in LAND_AOIS) else f"{key}__{'land' if ground else 'sea'}"


def scan_scene(scene: dict, cfg: DetectConfig, use_cache: bool = False,
               land: bool | None = None, subtract: bool = False) -> dict | None:
    """`subtract` adds the ground-subtraction search (ground.py) to a land search. What the
    normal search finds is the same with or without it."""
    ground = is_land(scene, land)
    got = read_scene(scene, use_cache)
    if got is None:
        return None
    bands, scl, transform, crs = got
    if ground:  # search all the ground the satellite imaged
        mask = np.all([b > 0 for b in bands.values()], axis=0)
    else:
        mask = water_mask(scl, bands, cfg)
    # Cloud inside the window we scan. The catalogue's figure is for the whole 110 km tile.
    cloud = float(np.isin(scl, SCL_CLOUD).mean())
    skipped = cloud > cfg.max_window_cloud
    res = (Result([], 0, {}, {}) if skipped
           else detect(bands, mask, cfg, ground=ground))
    days = None  # the clear days the ground was compared with
    if subtract and ground and not skipped:
        from .ground import extra_finds
        more, days = extra_finds(scene, AOIS[scene["aoi"]], bands, mask, res.finds, cfg)
        res.finds.extend(more)
    to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    key = result_key(scene, land)
    from . import store
    out_dir = store.scene_dir(key)  # under the day this search is run
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.npz"):
        old.unlink()
    recs = []
    when = datetime.fromisoformat(scene["datetime"].replace("Z", "+00:00")).replace(tzinfo=None)
    for i, f in enumerate(res.finds):
        _save_crops(out_dir / f"{i}.npz", bands, f, cfg)
        r = _record(f, i, to_ll, transform)
        try:  # which known aircraft was there? Needs the network; a miss is not fatal.
            from .adsb import identify
            r["aircraft"] = identify(when, r["lat"], r["lon"])
        except Exception as e:
            r["aircraft"] = {"error": f"{type(e).__name__}: {e}"}
        recs.append(r)
    Image.fromarray(render.overview(bands)).save(out_dir / "overview.jpg", quality=85)
    h, w = mask.shape
    out = {
        "key": key, "scene": scene["id"], "aoi": scene["aoi"], "datetime": scene["datetime"],
        "platform": scene.get("platform"), "cloud": scene.get("cloud"),
        "sun_elev": scene.get("sun_elev"),
        "window": {"shape": [h, w], "pixel_m": PIXEL_M, "overview_step": 8,
                   "transform": list(transform)[:6], "crs": crs},
        "water_fraction": round(float(mask.mean()), 4),
        "searched": "all ground" if ground else "open water",
        "window_cloud": round(cloud, 4), "skipped_for_cloud": skipped,
        "surface_objects": res.surface, "subtracted_days": days,
        "blobs_per_band": res.blobs_per_band, "thr_per_band": res.thr_per_band,
        "versions": {"config": cfg.fingerprint(), "config_values": asdict(cfg),
                     "code": code_commit(),
                     "scanned": datetime.now(timezone.utc).isoformat(timespec="seconds")},
        "finds": recs,
    }
    from .annotate import annotate  # strip and heading, hover, wind, heat
    out["_dir"] = str(out_dir)
    failed = annotate(out, scene)
    if failed:
        out["annotate_errors"] = failed
    store.write_result(out)
    return out


def already_scanned(scene: dict, cfg: DetectConfig, land: bool | None = None,
                    subtract: bool = False) -> bool:
    from . import store
    res = store.latest(result_key(scene, land))
    if not res:
        return False
    if subtract and is_land(scene, land) and res.get("subtracted_days") is None \
            and not res.get("skipped_for_cloud"):
        return False  # searched, but not this way yet
    # The cloud limit only decides whether a scene is searched, not what the search finds,
    # so a change to it makes a scene due again only if it was skipped and would now pass.
    def rest(values):
        return {k: v for k, v in values.items() if k != "max_window_cloud"}
    then = res["versions"].get("config_values")
    now = json.loads(json.dumps(asdict(cfg)))
    if then is None or rest(then) != rest(now):
        return res["versions"]["config"] == cfg.fingerprint()
    return not (res.get("skipped_for_cloud") and res["window_cloud"] <= cfg.max_window_cloud)


def load_results() -> list[dict]:
    from . import store
    return store.load_results()
