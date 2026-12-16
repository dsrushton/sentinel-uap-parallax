"""Injection-recovery test of spx.detect.detect (sea mode) on cached real sea windows.

Plants synthetic moving objects (100 to 3,900 m/s, several brightnesses, missing copies, bends)
and counts what the search recovers. It needs the kept scan pixels of four W-72 scenes in
data/cache (see SCENES).

Run from the project directory:  uv run python bench/inject.py [--quick]
then:                            uv run python bench/analyse.py
Writes data/bench/results.json (one record per plant, plus baseline and false finds). A full
run is about 10 minutes on 8 processes. Results of 15 December 2026 are kept beside it.
"""
import json, sys, time, os
import numpy as np
from multiprocessing import Pool
from scipy import ndimage

from spx.config import DetectConfig, BANDS
from spx.scan import water_mask
from spx.detect import detect, noise_map

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "bench")
CFG = DetectConfig()
DT = CFG.dt
T_RED = DT["red"]
WIN = 3000
SCENES = [  # (file, row0, col0)
    ("data/cache/S2B_T18SWG_20261107T154746_L2A__w72.npz", 400, 300),
    ("data/cache/S2C_T18SVG_20261013T154609_L2A__w72.npz", 400, 2400),
    ("data/cache/S2A_T18SVF_20261104T154658_L2A__w72.npz", 3200, 2400),
    ("data/cache/S2C_T18SWF_20250829T155046_L2A__w72.npz", 3200, 300),
]
MID = [500, 1167, 1833, 2500]  # track midpoints, 667 px apart
TARGETS = [6, 8, 10, 12, 15, 20, 40]
SPEEDS = [100, 200, 300, 340, 400, 500, 600, 800, 1000, 1500, 2000, 3000, 3900]
NHEAD = 8

_cache = {}


def load(si):
    """Window bands, mask (from the full scene, as a scan does), noise map per band,
    distance to mask edge."""
    if si in _cache:
        return _cache[si]
    f, r0, c0 = SCENES[si]
    z = np.load(f)
    full = {b: z[b].astype(np.float32) for b in BANDS}
    m = water_mask(z["scl"], full, CFG)
    sl = (slice(r0, r0 + WIN), slice(c0, c0 + WIN))
    bands = {b: full[b][sl].copy() for b in BANDS}
    mask = m[sl].copy()
    del full
    noise = {}
    for b in BANDS:  # mirror detect.anomaly to get the per-pixel noise divisor
        x = np.where(mask, bands[b], 0).astype(np.float32)
        mm = mask.astype(np.float32)
        num = ndimage.uniform_filter(x, CFG.bg_size)
        den = ndimage.uniform_filter(mm, CFG.bg_size)
        bg = np.divide(num, den, out=np.zeros_like(num), where=den > 0.2)
        r = np.where(mask, x - bg, 0)
        sig, typ = noise_map(r, mask, CFG.noise_tile)
        noise[b] = np.repeat(np.repeat(sig, CFG.noise_tile, 0), CFG.noise_tile, 1)[:WIN, :WIN]
    edge = ndimage.distance_transform_edt(mask)
    _cache[si] = (bands, mask, noise, edge)
    return _cache[si]


def positions(p):
    """Planted positions per band: p0 + v t + a t^2 / 2."""
    out = {}
    for b in BANDS:
        if p["only"] and b not in p["only"]:
            continue
        t = DT[b]
        out[b] = (p["r0"] + p["v"][0] * t + 0.5 * p["a"][0] * t * t,
                  p["c0"] + p["v"][1] * t + 0.5 * p["a"][1] * t * t)
    return out


def plant_spot(img, y, x, amp, sigma):
    """Same as spx.synth.plant for one band (Gaussian spot at a sub-pixel position)."""
    r = int(np.ceil(4 * sigma)) + 1
    y0, x0 = int(round(y)) - r, int(round(x)) - r
    yy, xx = np.mgrid[y0:y0 + 2 * r + 1, x0:x0 + 2 * r + 1]
    img[y0:y0 + 2 * r + 1, x0:x0 + 2 * r + 1] += amp * np.exp(
        -((yy - y) ** 2 + (xx - x) ** 2) / (2 * sigma * sigma))


def peak_frac(y, x, sigma):
    dy, dx = y - round(y), x - round(x)
    return float(np.exp(-(dy * dy + dx * dx) / (2 * sigma * sigma)))


def run(job):
    si, plants, base_pts = job
    bands0, mask, noise, edge = load(si)
    bands = {b: a.copy() for b, a in bands0.items()}
    for p in plants:
        p["amp"] = {}
        for b, (y, x) in p["pos"].items():
            s = float(noise[b][int(round(y)), int(round(x))])
            amp = p["target"] * s / peak_frac(y, x, p["sigma"])
            p["amp"][b] = amp
            plant_spot(bands[b], y, x, amp, p["sigma"])
    t = time.time()
    res = detect(bands, mask, CFG, ground=False)
    el = time.time() - t
    finds = [dict(row=f.row, col=f.col, speed=f.speed_m_s, heading=f.heading_deg, far=f.far,
                  curved=f.curved, accel=f.accel_px_s2, nb=len(f.blobs), overlay=f.overlay,
                  resid=f.resid_px,
                  blobs={b: (bl.row, bl.col, bl.peak) for b, bl in f.blobs.items()})
             for f in res.finds]
    recs, used = [], set()
    for p in plants:
        best = None
        for k, f in enumerate(finds):
            dblue = float(np.hypot(f["row"] - p["pos_full"]["blue"][0], f["col"] - p["pos_full"]["blue"][1]))
            dcopy = min((float(np.hypot(bl[0] - p["pos_full"][b][0], bl[1] - p["pos_full"][b][1]))
                         for b, bl in f["blobs"].items()), default=1e9)
            if dcopy <= 5 or dblue <= 5:
                used.add(k)
                if best is None or dblue < best[0]:
                    best = (dblue, dcopy, k)
        rec = {kk: p[kk] for kk in ("si", "kind", "speed", "heading", "target", "sigma", "only", "acc", "amp")}
        rec["n_match"] = sum(1 for k, f in enumerate(finds) if any(
            np.hypot(bl[0] - p["pos_full"][b][0], bl[1] - p["pos_full"][b][1]) <= 5 for b, bl in f["blobs"].items()))
        if best:
            f = finds[best[2]]
            rec.update(found_any=True, found_blue=best[0] <= 5, dblue=best[0], far=f["far"],
                       fspeed=f["speed"], fheading=f["heading"], nb=f["nb"], curved=f["curved"],
                       accel=f["accel"], peaks={b: bl[2] for b, bl in f["blobs"].items()},
                       resid=f["resid"], overlay=f["overlay"])
        else:
            rec.update(found_any=False, found_blue=False)
        recs.append(rec)
    false = []
    for k, f in enumerate(finds):
        if k in used:
            continue
        pts = [(f["row"], f["col"])] + [bl[:2] for bl in f["blobs"].values()]
        if any(np.hypot(y - by, x - bx) <= 10 for y, x in pts for by, bx in base_pts):
            continue
        # near a plant but not within 5 px: a mix of plant copies and noise
        near_plant = any(np.hypot(y - q[0], x - q[1]) <= 30 for y, x in pts
                         for p in plants for q in p["pos_full"].values())
        false.append(dict(si=si, near_plant=near_plant, **{kk: f[kk] for kk in ("row", "col", "speed", "far", "nb", "heading")}))
    return recs, false, el


def make_plants(rng, si, kind, speeds, targets, sigma=1.0, only=None, acc=0.0, nhead=NHEAD):
    out = []
    for v in speeds:
        for tg in targets:
            for h in range(nhead):
                hd = (h * 360 / nhead + si * 360 / nhead / 4) % 360
                out.append(dict(si=si, kind=kind, speed=v, heading=hd, target=tg, sigma=sigma,
                                only=only, acc=acc))
    return out


def place(plants, slot, rng, edge, base_pts):
    """Fill r0, c0, v, a, pos for a plant at grid slot; returns False if no clean spot."""
    p = plants
    vpx = p["speed"] / 10.0
    h = np.radians(p["heading"])
    v = (-vpx * np.cos(h), vpx * np.sin(h))
    an = p["acc"] / 10.0  # px/s^2, across the track (to the right of the heading)
    a = (an * np.sin(h), an * np.cos(h))
    p["v"], p["a"] = v, a
    mr, mc = MID[slot // 4], MID[slot % 4]
    for _ in range(40):
        jr, jc = rng.uniform(-40, 40, 2)
        p["r0"] = mr + jr - v[0] * T_RED / 2
        p["c0"] = mc + jc - v[1] * T_RED / 2
        full = dict(p, only=None)
        pos = positions(full)
        ok = all(20 <= y < WIN - 20 and 20 <= x < WIN - 20 and edge[int(y), int(x)] >= 30 for y, x in pos.values())
        ok = ok and not any(np.hypot(y - by, x - bx) < 60 for y, x in pos.values() for by, bx in base_pts)
        if ok:
            p["pos_full"] = pos
            p["pos"] = positions(p)
            return True
    return False


def main():
    quick = "--quick" in sys.argv
    rng = np.random.default_rng(1)
    t0 = time.time()
    # Baseline
    with Pool(4) as pool:
        base = pool.map(baseline, range(len(SCENES)))
    base_pts = {si: [pt for f in b for pt in [(f["row"], f["col"])] + [bl[:2] for bl in f["blobs"].values()]]
                for si, b in enumerate(base)}
    print("baseline done", time.time() - t0, [len(b) for b in base], flush=True)
    jobs = []
    for si in range(len(SCENES)):
        _, _, _, edge = load(si)
        pl = []
        sp = SPEEDS if not quick else [300, 1000, 3000]
        tg = TARGETS if not quick else [10, 20]
        pl += make_plants(rng, si, "main", sp, tg)
        if not quick:
            pl += make_plants(rng, si, "sig06", [300, 600, 1000, 2000, 3000], TARGETS, sigma=0.6)
            for b in BANDS:
                pl += make_plants(rng, si, "miss", [300, 500, 700, 1000], [20],
                                  only=tuple(x for x in BANDS if x != b))
            for acc in (50, 150, 300):
                pl += make_plants(rng, si, "curve", [300, 800, 2000], [20], acc=acc)
        order = rng.permutation(len(pl))
        pl = [pl[i] for i in order]
        while pl:
            chunk, rest, slot = [], [], 0
            for p in pl:
                if slot < 16 and place(p, slot, rng, edge, base_pts[si]):
                    chunk.append(p); slot += 1
                else:
                    rest.append(p)
            if not chunk:
                print("could not place", len(rest)); break
            jobs.append((si, chunk, base_pts[si]))
            pl = rest
    _cache.clear()
    print(len(jobs), "runs", flush=True)
    recs, false, els = [], [], []
    jobs.sort(key=lambda j: j[0])
    with Pool(8) as pool:
        for i, (r, f, el) in enumerate(pool.imap_unordered(run, jobs, chunksize=4)):
            recs += r; false += f; els.append(el)
            if i % 20 == 0:
                print(i, time.time() - t0, flush=True)
    json.dump(dict(base=base, recs=recs, false=false, els=els, total_s=time.time() - t0,
                   scenes=SCENES), open(f"{OUT}/results{'_quick' if quick else ''}.json", "w"))
    print("done", time.time() - t0)


def baseline(si):
    bands, mask, noise, edge = load(si)
    t = time.time()
    res = detect({b: a.copy() for b, a in bands.items()}, mask, CFG, ground=False)
    print("baseline", si, time.time() - t, "mask", mask.mean(), res.blobs_per_band, flush=True)
    return [dict(row=f.row, col=f.col, speed=f.speed_m_s, heading=f.heading_deg, far=f.far, nb=len(f.blobs),
                 blobs={b: (bl.row, bl.col, bl.peak) for b, bl in f.blobs.items()}) for f in res.finds]


if __name__ == "__main__":
    main()
