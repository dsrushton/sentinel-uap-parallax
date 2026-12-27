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
    noise: float = 1.0  # local noise over the scene's typical noise; 1 is calm open water
    overlay: float = 0.0  # how well the copies match once laid on top of each other (0 to 1)
    overlay_before: float = 0.0  # the same match as captured; high means nothing really moved
    far: bool = False  # found by the far search (copies too far apart to group)
    curved: bool = False  # the copies sit on a bend, not a straight line
    accel_px_s2: float = 0.0  # size of the bend, as an apparent acceleration
    line_resid_px: float = 0.0  # how far the copies miss a straight line
    purity: float = 1.0  # land mode: 1 when each copy is bright in its own colour only
    clutter: bool = False  # found by the rough-sea search, among a clump of bright specks
    subtracted: bool = False  # found by the ground-subtraction search (ground.py)
    dark: bool = False  # darker than the ground: most likely a shadow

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


def noise_map(r: np.ndarray, mask: np.ndarray, tile: int) -> tuple[np.ndarray, float]:
    """Noise level of each tile (robust, so one bright object does not raise it), and the
    typical level over the scene. Rough water, glint and cloud edges get a high level."""
    h, w = r.shape
    H, W = -(-h // tile) * tile, -(-w // tile) * tile
    a = np.full((H, W), np.nan, np.float32)
    a[:h, :w] = np.where(mask, r, np.nan)
    blocks = a.reshape(H // tile, tile, W // tile, tile).swapaxes(1, 2).reshape(
        H // tile, W // tile, tile * tile)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(blocks, axis=2)
            sig = 1.4826 * np.nanmedian(np.abs(blocks - med[..., None]), axis=2)
    thin = np.isfinite(blocks).mean(axis=2) < 0.1
    sig[thin] = np.nan
    typical = float(np.nanmedian(sig)) if np.isfinite(sig).any() else 1.0
    typical = typical or 1.0
    sig = np.where(np.isfinite(sig), sig, typical)
    sig = np.maximum(sig, 0.5 * typical)  # a dead-calm tile must not blow up the scores
    sig = ndimage.maximum_filter(sig, 3)  # a tile beside a rough one is treated as rough
    return sig, typical


def anomaly(img: np.ndarray, mask: np.ndarray, size: int, tile: int = 64):
    """Brightness above the local background, in units of the local noise. Masked pixels
    are 0. Also returns the noise level of each tile relative to the scene's typical level."""
    x = np.where(mask, img, 0).astype(np.float32)
    m = mask.astype(np.float32)
    num = ndimage.uniform_filter(x, size)
    den = ndimage.uniform_filter(m, size)
    bg = np.divide(num, den, out=np.zeros_like(num), where=den > 0.2)
    r = np.where(mask, x - bg, 0)
    if not mask.any():
        return r, np.ones((1, 1), np.float32)
    sig, typical = noise_map(r, mask, tile)
    full = np.repeat(np.repeat(sig, tile, axis=0), tile, axis=1)[:r.shape[0], :r.shape[1]]
    return np.where(mask, r / full, 0).astype(np.float32), (sig / typical).astype(np.float32)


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


def fit_curve(blobs: dict[str, Blob], dt: dict[str, float]):
    """Least squares p(t) = p0 + v t + a t^2 / 2. Returns p0, v, a, RMS residual (px)."""
    t = np.array([dt[b] for b in blobs])
    p = np.array([[bl.row, bl.col] for bl in blobs.values()])
    A = np.stack([np.ones_like(t), t, 0.5 * t * t], axis=1)
    coef, *_ = np.linalg.lstsq(A, p, rcond=None)
    rms = float(np.sqrt(((p - A @ coef) ** 2).sum(axis=1).mean()))
    return coef[0], coef[1], coef[2], rms


def curved_find(best: dict[str, Blob], span: float, line_rms: float,
                cfg: DetectConfig) -> Find | None:
    """Copies that miss a straight line: keep them when all four sit, in band order, on a
    smooth bend. That is what a turn or a hard acceleration within the second looks like."""
    if len(best) < len(BANDS) or min(b.peak for b in best.values()) < cfg.curve_z:
        return None
    dt = cfg.dt
    order = sorted(best, key=lambda n: dt[n])
    pts = np.array([[best[n].row, best[n].col] for n in order])
    chord = pts[-1] - pts[0]
    along = (pts - pts[0]) @ chord / max(float(chord @ chord), 1e-9)
    if np.any(np.diff(along) <= 0):
        return None  # not in band order along the track: unrelated spots
    p0, v, a, rms = fit_curve(best, dt)
    if rms > cfg.curve_resid:
        return None
    t_end = dt[order[-1]] - dt[order[0]]
    mean_v = chord / t_end  # average over the second; the bend is reported separately
    peak = min(b.peak for b in best.values())
    score = np.exp(-rms / 1.5) * min(1.0, np.log10(max(peak, 1.0)) / 1.5)
    return Find(float(pts[0][0]), float(pts[0][1]), best, (float(mean_v[0]), float(mean_v[1])),
                rms, span, float(score), curved=True, accel_px_s2=float(np.hypot(*a)),
                line_resid_px=line_rms)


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
        return curved_find(best, span, rms, cfg)
    peak = min(b.peak for b in best.values())  # the faintest copy sets how sure we are
    if len(best) < len(BANDS) and peak < cfg.z_thr_3band:
        return None  # faint specks line up in three bands by chance; four rarely do
    score = (len(best) / 4) * np.exp(-rms / 1.5) * min(1.0, np.log10(max(peak, 1.0)) / 1.5)
    bend = float(np.hypot(*fit_curve(best, cfg.dt)[2])) if len(best) == len(BANDS) else 0.0
    return Find(float(p0[0]), float(p0[1]), best, (float(v[0]), float(v[1])),
                rms, span, float(score), line_resid_px=rms, accel_px_s2=bend)


def overlay_match(bands: dict[str, np.ndarray], f: Find) -> tuple[float, float]:
    """Do the copies make one object when laid on top of each other? Returns the average
    match between bands (correlation, 0 to 1) as captured and after moving each band back
    along its measured offset. A real mover matches badly before and well after; a wave,
    wake or cloud edge that only looked like copies matches better before."""
    names = list(f.blobs)
    half = int(f.span_px / 2) + 10
    cr = int(round(np.mean([f.blobs[b].row for b in names])))
    cc = int(round(np.mean([f.blobs[b].col for b in names])))
    h, w = bands[names[0]].shape

    def match(imgs):
        out = []
        for i in range(len(imgs)):
            for j in range(i + 1, len(imgs)):
                x, y = imgs[i].ravel(), imgs[j].ravel()
                x, y = x - x.mean(), y - y.mean()
                d = float(np.sqrt((x * x).sum() * (y * y).sum()))
                out.append(float((x * y).sum()) / d if d > 0 else 0.0)
        return float(np.mean(out))

    # As captured: the patch around the middle of the copies, cut short at the picture's edge.
    r0, r1, c0, c1 = max(cr - half, 0), min(cr + half + 1, h), max(cc - half, 0), min(cc + half + 1, w)
    raw = [bands[b][r0:r1, c0:c1].astype(np.float32) for b in names]
    # Rebuilt: a 17 px window at the fitted blue position, each band read from where its own
    # copy is. Reading it straight from the picture means a copy is never outside the patch,
    # however fast the object or whichever copy is missing (until 15 December 2026 the patch
    # was centred on the mean of the copies and could leave the red copy out).
    pr, pc = int(round(f.row)), int(round(f.col))
    rr, cc_ = np.mgrid[max(pr - 8, 0):min(pr + 9, h), max(pc - 8, 0):min(pc + 9, w)].astype(np.float32)
    moved = [ndimage.map_coordinates(bands[b], [rr - (f.row - f.blobs[b].row), cc_ - (f.col - f.blobs[b].col)],
                                     order=1, mode="nearest") for b in names]
    return match(raw), match(moved)


FAR_BEND = 50.0  # px/s2 (500 m/s2, about 50 g): the sharpest bend the far search follows


def far_search(blobs: list[Blob], taken: set[int], cfg: DetectConfig) -> list[Find]:
    """Very fast objects. Their copies land hundreds of pixels apart, too far to be grouped
    as neighbours. Take strong spots that appear in one band only (nothing from another band
    at the same place), pair two of them up to `far_radius` apart, and keep the pair when
    the bands recorded between them have spots where the flight puts them.

    Three ways in. All four copies on a straight line. Three copies on a straight line (one
    colour missing: too faint, off the strip, or hidden). Or all four on a smooth bend, for
    something turning or speeding up hard within the second; a bend needs all four, because
    any three spots fit one."""
    dt = cfg.dt
    strong = [b for b in blobs if b.peak >= cfg.far_z and id(b) not in taken]
    per = {n: [b for b in strong if b.band == n] for n in BANDS}
    if sum(bool(v) for v in per.values()) < cfg.min_bands:
        return []
    pts = {n: np.array([[b.row, b.col] for b in v]).reshape(-1, 2) for n, v in per.items()}
    trees = {n: cKDTree(p) for n, p in pts.items() if len(p)}
    # one band only: no spot from any other band within min_span of it
    alone = {}
    for n in trees:
        ok = np.ones(len(per[n]), bool)
        for m in trees:
            if m != n:
                near = trees[m].query_ball_point(pts[n], cfg.min_span)
                ok &= np.array([len(x) == 0 for x in near])
        alone[n] = ok
    order = sorted(BANDS, key=lambda n: dt[n])
    cands = []  # (copies, -faintest peak, rms, Find)

    def add(best, p0, v, rms, span, **more):
        peak = min(b.peak for b in best.values())
        score = (len(best) / 4) * np.exp(-rms / 1.5) * min(1.0, np.log10(max(peak, 1.0)) / 1.5)
        cands.append((-len(best), -peak, rms,
                      Find(float(p0[0]), float(p0[1]), best, (float(v[0]), float(v[1])), rms,
                           span, float(score), far=True, **more)))

    # The first and last copy of a set: blue and red, or with one of those missing, blue and
    # green, or near-infrared and red.
    for first, last in ((order[0], order[-1]), (order[0], order[-2]), (order[1], order[-1])):
        if first not in trees or last not in trees:
            continue
        between = [n for n in order if dt[first] < dt[n] < dt[last]]
        t_all = dt[last] - dt[first]
        reach = cfg.far_radius * t_all / (dt[order[-1]] - dt[order[0]])
        for i, near in enumerate(trees[last].query_ball_point(pts[first], reach)):
            if not alone[first][i]:
                continue
            for j in near:
                if not alone[last][j]:
                    continue
                step = pts[last][j] - pts[first][i]
                span = float(np.hypot(*step))
                if span <= cfg.group_radius:
                    continue  # near enough that the ordinary grouping has already judged it
                ends = {first: per[first][i], last: per[last][j]}
                best = dict(ends)
                for n in between:
                    if n not in trees:
                        continue
                    want = pts[first][i] + step * (dt[n] - dt[first]) / t_all
                    d, k = trees[n].query(want)
                    if d <= cfg.far_tol and alone[n][k]:
                        best[n] = per[n][k]
                if len(best) >= max(cfg.min_bands, 3):
                    p0, v, rms = fit(best, dt)
                    if rms <= cfg.max_resid:
                        add(best, p0, v, rms, span, line_resid_px=rms)
                        if len(best) == len(BANDS):
                            continue  # with a copy off the line, a bend through all four is
                            #           tried as well, and is preferred if it fits
                # A bend. From the blue-to-red line, a steady sideways pull moves the copy at
                # time t off the line by a * t * (T - t) / 2. Take each near-infrared spot that
                # could be such a copy, work out the pull, and look for green where it says.
                if (first, last) != (order[0], order[-1]) or any(n not in trees for n in between):
                    continue
                n1, n2 = between
                t1, t2 = dt[n1] - dt[first], dt[n2] - dt[first]
                k1, k2 = t1 * (t_all - t1) / 2, t2 * (t_all - t2) / 2
                line1 = pts[first][i] + step * t1 / t_all
                for a in trees[n1].query_ball_point(line1, FAR_BEND * k1):
                    if not alone[n1][a]:
                        continue
                    off = pts[n1][a] - line1
                    want = pts[first][i] + step * t2 / t_all + off * k2 / k1
                    d, b = trees[n2].query(want)
                    if d > cfg.far_tol or not alone[n2][b]:
                        continue
                    bent = {**ends, n1: per[n1][a], n2: per[n2][b]}
                    f = curved_find(bent, span, fit(bent, dt)[2], cfg)
                    if f is not None:
                        f.far = True
                        cands.append((-4, -min(x.peak for x in bent.values()), f.resid_px, f))
    out, used = [], set()
    for *_, f in sorted(cands, key=lambda c: c[:3]):
        if any(id(b) in used for b in f.blobs.values()):
            continue  # each spot belongs to one find: most copies, then brightest, wins
        used.update(id(b) for b in f.blobs.values())
        out.append(f)
    return out


# Rough sea. On a sea full of whitecaps or glint, an object's copies sit in a clump of specks,
# and a clump of more than `max_group` spots is thrown out whole. These settings are for the
# second look at those clumps. Kept out of DetectConfig, like the land settings.
CLUTTER_WHITE = 1.5  # px; spots of two or more other colours this near make a spot white: foam
CLUTTER_TOL = 1.2  # px; how close the middle copies must sit to their place on the line
CLUTTER_RESID = 1.0  # px; the four copies must fit a straight, evenly timed track this well


def clutter_search(blobs: list[Blob], cfg: DetectConfig) -> list[Find]:
    """The rough-sea search: a second look at the clumps the grouping threw out. Foam is
    white, bright in every colour at the same place, so spots with other colours on top of
    them are set aside. Among what is left the pattern is looked for directly, as on land:
    a blue spot, a red spot within reach, and near-infrared and green spots where a straight
    flight puts them. All four copies are needed, because among this many specks three line
    up by chance."""
    dt = cfg.dt
    per = {n: [b for b in blobs if b.band == n] for n in BANDS}
    if any(not v for v in per.values()):
        return []
    pts = {n: np.array([[b.row, b.col] for b in v]) for n, v in per.items()}
    trees = {n: cKDTree(p) for n, p in pts.items()}
    for n in BANDS:  # set the white ones aside
        others = np.zeros(len(per[n]), int)
        for m in BANDS:
            if m != n:
                others += np.array([len(x) > 0 for x in trees[m].query_ball_point(pts[n], CLUTTER_WHITE)])
        per[n] = [b for b, k in zip(per[n], others) if k < 2]
    if any(not v for v in per.values()):
        return []
    pts = {n: np.array([[b.row, b.col] for b in v]) for n, v in per.items()}
    trees = {n: cKDTree(p) for n, p in pts.items()}
    order = sorted(BANDS, key=lambda n: dt[n])
    first, last = order[0], order[-1]
    t_all = dt[last] - dt[first]
    # as far as the ordinary search reaches: neighbouring copies up to group_radius apart
    reach = cfg.group_radius * t_all / max(dt[b] - dt[a] for a, b in zip(order, order[1:]))
    cands = []
    for i, near in enumerate(trees[last].query_ball_point(pts[first], reach)):
        for j in near:
            step = pts[last][j] - pts[first][i]
            span = float(np.hypot(*step))
            if span < cfg.min_span:
                continue
            best = {first: per[first][i], last: per[last][j]}
            for n in order[1:-1]:
                d, k = trees[n].query(pts[first][i] + step * (dt[n] - dt[first]) / t_all)
                if d <= CLUTTER_TOL:
                    best[n] = per[n][k]
            if len(best) < len(BANDS):
                continue
            p0, v, rms = fit(best, dt)
            if rms > CLUTTER_RESID:
                continue
            cands.append((min(b.peak for b in best.values()), rms, best, p0, v, span))
    out, used = [], set()
    for peak, rms, best, p0, v, span in sorted(cands, key=lambda c: (-c[0], c[1])):
        if any(id(b) in used for b in best.values()):
            continue  # each spot belongs to one find: the brightest set wins
        used.update(id(b) for b in best.values())
        score = np.exp(-rms / 1.5) * min(1.0, np.log10(max(peak, 1.0)) / 1.5)
        out.append(Find(float(p0[0]), float(p0[1]), best, (float(v[0]), float(v[1])), rms, span,
                        float(score), line_resid_px=rms, clutter=True))
    return out


def extend(f: Find, blobs: list[Blob], cfg: DetectConfig) -> None:
    """A find with a band missing: follow its line out to where the missing copy should be,
    however far that is, and take the spot there if there is one."""
    dt = cfg.dt
    for name in BANDS:
        if name in f.blobs:
            continue
        want = (f.row + f.vel_px_s[0] * dt[name], f.col + f.vel_px_s[1] * dt[name])
        near = [b for b in blobs if b.band == name
                and abs(b.row - want[0]) <= 2 * cfg.far_tol and abs(b.col - want[1]) <= 2 * cfg.far_tol]
        if not near:
            continue
        trial = dict(f.blobs)
        trial[name] = max(near, key=lambda b: b.peak)
        p0, v, rms = fit(trial, dt)
        if rms <= cfg.max_resid:
            pts = np.array([[b.row, b.col] for b in trial.values()])
            f.blobs, f.row, f.col = trial, float(p0[0]), float(p0[1])
            f.vel_px_s, f.resid_px = (float(v[0]), float(v[1])), rms
            f.span_px = float(np.max(np.linalg.norm(pts[:, None] - pts[None], axis=2)))
            f.far = True


def remove_ground(zs: dict[str, np.ndarray], mask: np.ndarray, tile: int) -> dict[str, np.ndarray]:
    """Over land the ground itself is full of bright spots: roofs, rock, roads. They sit in
    the same pixel in every band, while a copy of something flying is bright in one band
    only. So take away, pixel by pixel, the middle value of the three visible bands. A roof
    cancels; a single-colour copy stays. Then measure the noise again on what is left."""
    vis = [zs[b] for b in ("blue", "green", "red") if b in zs]
    if len(vis) < 3:
        return zs
    mid = np.maximum(np.sort(np.stack(vis), axis=0)[1], 0)  # never brighten a shadow
    out = {}
    for n, z in zs.items():
        r = np.where(mask, z - mid, 0).astype(np.float32)
        # What is left is far calmer than the land was, so judge brightness against that.
        sig, _ = noise_map(r, mask, tile)
        full = np.repeat(np.repeat(sig, tile, axis=0), tile, axis=1)[:r.shape[0], :r.shape[1]]
        out[n] = (r / full).astype(np.float32)
    return out


# Land mode. Kept out of DetectConfig so the sea search's settings fingerprint does not change.
LAND_Z = 4.0  # blob threshold once the ground has been removed (the sea search uses z_thr)
LAND_RADIUS = 60.0  # px between the blue and red copies
LAND_TOL = 1.2  # px; how close the green copy must sit to its place on the blue-red line
LAND_RESID = 1.0  # px; the three colours must fit a straight, evenly timed track this well
LAND_PURITY = 0.6  # each copy must be at least this much brighter in its own colour


def purity(bands: dict[str, np.ndarray], f: Find) -> float:
    """How single-coloured the copies are, worst copy counting. At a real copy's pixel only
    its own band is bright. A glint, a roof or a road marking is bright in the other visible
    bands at the same pixel too. 1 is perfectly single-coloured, 0 is white."""
    vis = [b for b in ("blue", "green", "red") if b in bands]
    h, w = bands[vis[0]].shape
    worst = 1.0
    for name in vis:
        if name not in f.blobs:
            continue
        r, c = int(round(f.blobs[name].row)), int(round(f.blobs[name].col))
        r0, r1, c0, c1 = max(r - 15, 0), min(r + 16, h), max(c - 15, 0), min(c + 16, w)
        ex = {b: bands[b][r0:r1, c0:c1] - np.median(bands[b][r0:r1, c0:c1]) for b in vis}
        win = ex[name][max(r - 1 - r0, 0):r + 2 - r0, max(c - 1 - c0, 0):c + 2 - c0]
        i = np.unravel_index(win.argmax(), win.shape)
        pr, pc = max(r - 1 - r0, 0) + i[0], max(c - 1 - c0, 0) + i[1]
        own = float(ex[name][pr, pc])
        other = max(float(ex[b][pr, pc]) for b in vis if b != name)
        worst = min(worst, 1.0 - max(other, 0.0) / own if own > 0 else 0.0)
    return float(worst)


def line_search(blobs: list[Blob], cfg: DetectConfig) -> list[Find]:
    """Land mode's replacement for grouping. Over land there are too many stray spots for
    'spots near each other' to work, so look for the pattern itself: a blue spot, a red spot
    up to LAND_RADIUS away, and a green spot at the right fraction of the way between them.
    Works for either recording order (blue first or red first): the fraction is the same."""
    dt = cfg.dt
    per = {n: [b for b in blobs if b.band == n] for n in ("blue", "green", "red")}
    if any(not v for v in per.values()):
        return []
    pts = {n: np.array([[b.row, b.col] for b in v]) for n, v in per.items()}
    trees = {n: cKDTree(p) for n, p in pts.items()}
    frac = (dt["green"] - dt["blue"]) / (dt["red"] - dt["blue"])
    cands = []
    for i, near in enumerate(trees["red"].query_ball_point(pts["blue"], LAND_RADIUS)):
        for j in near:
            step = pts["red"][j] - pts["blue"][i]
            if np.hypot(*step) < cfg.min_span:
                continue
            d, k = trees["green"].query(pts["blue"][i] + step * frac)
            if d > LAND_TOL:
                continue
            best = {"blue": per["blue"][i], "green": per["green"][k], "red": per["red"][j]}
            p0, v, rms = fit(best, dt)
            if rms > LAND_RESID:
                continue
            cands.append((min(b.peak for b in best.values()), rms, best, p0, v, float(np.hypot(*step))))
    out, used = [], set()
    for peak, rms, best, p0, v, span in sorted(cands, key=lambda c: (-c[0], c[1])):
        if any(id(b) in used for b in best.values()):
            continue  # each spot belongs to one find: the brightest set wins
        used.update(id(b) for b in best.values())
        score = 0.75 * np.exp(-rms / 1.5) * min(1.0, np.log10(max(peak, 1.0)) / 1.5)
        out.append(Find(float(p0[0]), float(p0[1]), best, (float(v[0]), float(v[1])), rms, span,
                        float(score), line_resid_px=rms))
    return out


def detect(bands: dict[str, np.ndarray], mask: np.ndarray, cfg: DetectConfig,
           ground: bool = False, keep_all: bool = False) -> Result:
    """`ground=True` is for land: bright spots fixed to the ground are removed first, and
    the lay-the-copies-together check is made on what is left, not on the raw picture."""
    blobs: list[Blob] = []
    counts, thrs, noise = {}, {}, {}
    zs = {}
    for name in BANDS:
        if name in bands:
            zs[name], noise[name] = anomaly(bands[name], mask, cfg.bg_size, cfg.noise_tile)
    if ground:
        zs = remove_ground(zs, mask, cfg.noise_tile)
    for name in BANDS:
        if name not in bands:
            continue
        z = zs[name]
        t = LAND_Z if ground else cfg.z_thr
        bb = find_blobs(z, name, t, cfg.max_blob_area)
        # A very busy scene can still throw up tens of thousands of blobs: raise the bar.
        while len(bb) > cfg.max_blobs_per_band and t < 40:
            t *= 1.5
            bb = find_blobs(z, name, t, cfg.max_blob_area)
        counts[name], thrs[name] = len(bb), t
        blobs.extend(bb)
    raw, surface, taken, clumps = [], 0, set(), []
    if ground:  # the near-infrared copy, where there is one, is added by `extend`
        for m in line_search(blobs, cfg):
            extend(m, blobs, cfg)
            m.far = False
            raw.append(m)
    for g in ([] if ground else group(blobs, cfg.group_radius)):
        m = measure(g, cfg)
        if m is None and len(g) >= len(BANDS):
            clumps.extend(g)  # a clump, or a set with stray specks in it: looked at again below
        if m == "surface":
            surface += 1
        elif m is not None:
            if len(m.blobs) < len(BANDS):
                extend(m, blobs, cfg)
            raw.append(m)
            taken.update(id(b) for b in m.blobs.values())
    if not ground:
        for m in far_search(blobs, taken, cfg):
            if len(m.blobs) < len(BANDS):
                extend(m, blobs, cfg)  # the fourth copy may lie further out along the line
            raw.append(m)
            taken.update(id(b) for b in m.blobs.values())
        raw.extend(clutter_search([b for b in clumps if id(b) not in taken], cfg))
    finds = []
    for m in raw:
        i, j = int(m.row) // cfg.noise_tile, int(m.col) // cfg.noise_tile
        m.noise = float(max(n[min(max(i, 0), n.shape[0] - 1), min(max(j, 0), n.shape[1] - 1)]
                            for n in noise.values()))
        m.overlay_before, m.overlay = overlay_match(zs if ground else bands, m)
        if ground:
            # The lay-together match is recorded but not used to drop: a one- or two-pixel
            # copy among houses scores badly on it even when it is a tracked aircraft.
            m.purity = purity(bands, m)
            if keep_all or m.purity >= LAND_PURITY:
                finds.append(m)
        elif m.clutter:
            # On textured water the picture as captured already matches from colour to
            # colour, because the waves do, so "better once rebuilt than before" is not a
            # fair test. As on land, each copy must be bright in its own colour only.
            m.purity = purity(bands, m)
            if keep_all or (m.overlay >= cfg.min_overlay and m.purity >= LAND_PURITY):
                finds.append(m)
        elif keep_all or (m.overlay >= cfg.min_overlay and m.overlay > m.overlay_before):
            finds.append(m)
    finds.sort(key=lambda f: -f.score)
    return Result(finds, surface, counts, thrs)
