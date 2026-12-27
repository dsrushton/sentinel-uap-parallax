"""The compelling folder: finds worth a second look, each with a picture and the reasons.

A find is compelling when no flight explains it, it is not simply drifting with the wind,
and at least one of these holds. The list is meant to be changed as we learn what matters.

    fast    faster than sound across the satellite's track (that part of the speed is real
            whatever the height), or an apparent speed no aircraft reaches
    curved  it turned or changed speed within the two seconds it was watched
    hot     far brighter in the heat bands than any known aircraft
    cold    plainly visible but missing from both heat bands
    still   offset straight along the track and not drifting with the wind: standing still
            at height, or flying exactly along the track
    twice   turned up again in another satellite's pass

Each compelling find gets a folder under data/compelling/ named by when, where and why. It
stays in its day folder too.

Your own judgement overrides the rules. Ticking or unticking "Compelling" on a find in the
app is saved in data/compelling/labels.json: a yes puts the find in the folder whatever the
rules say, a no takes it out (its folder is moved to data/compelling/_unselected/, never
deleted). Those yes and no labels are the start of a training set for what is interesting.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import motion, render, store
from .config import BANDS

SOUND = 340.0  # m/s
FASTEST = 600.0  # m/s apparent; above any aircraft even with the height push added
HOT = 2.0  # heat band over red; matched aircraft run 0.3 to 0.9
COLD = 0.1
SURFACE = 0.85  # copies already coincide this well as captured: a ship, not something aloft
PLAIN = 15.0  # sigma in every sharp band: bright enough that a missing heat copy means something


def on_surface(f: dict) -> bool:
    """A big ship can pass as a find: its bright parts differ a little from band to band,
    which looks like slightly separated copies. But its copies already sit on top of each
    other as captured, which nothing moving in the air does."""
    return (f.get("overlay_before") or 0.0) >= SURFACE


def reasons(f: dict) -> dict[str, str]:
    if on_surface(f):
        return {}
    air = f.get("aircraft") or {}
    if air.get("match") or "error" in air or not air:
        return {}  # explained by a flight, or the flight check has not been done
    if f.get("cloud"):
        return {}  # two or more signs of cloud (annotate.mark_clouds)
    wind = f.get("wind") or {}
    if wind.get("drifting"):
        return {}  # cloud scrap, contrail piece or balloon
    out = {}
    cross = abs(f.get("cross_m_s") or 0.0)
    if cross >= SOUND:
        out["fast"] = f"{cross:.0f} m/s across the track, faster than sound"
    elif f["speed"] >= FASTEST:
        out["fast"] = f"{f['speed']:.0f} m/s apparent"
    t6 = f.get("track6") or {}
    if f.get("curved"):
        out["curved"] = f"misses a straight line by {f.get('line_resid', 0) * 10:.0f} m in one second"
    elif t6.get("curved"):
        out["curved"] = (f"heat copies {t6['worst_heat_off_m']:.0f} m off a straight track, "
                         f"a bend of about {t6['bend_m_s2']:.0f} m/s2")
    heat = f.get("heat") or {}
    ratio = max((v.get("vs_red") or 0 for v in heat.values()), default=0)
    if ratio >= HOT:
        out["hot"] = f"{ratio:.1f} times its red brightness in the heat band"
    peaks = [b["peak"] for b in f["blobs"].values()]
    if (len(heat) == 2 and len(peaks) == len(BANDS) and min(peaks) >= PLAIN
            and all(v.get("found") is False or (v.get("vs_red") or 0) <= COLD for v in heat.values())):
        out["cold"] = "plain in all four sharp bands, missing from both heat bands"
    if f.get("hover") and not f.get("dark"):  # a shadow has no height to stand still at
        out["still"] = (f"offset straight along the track and not drifting with the wind: "
                        f"standing still at {f['hover']['height_ft']:,.0f} ft, or flying along the track")
    if f.get("other_pass"):
        out["twice"] = f"seen again {abs(f['other_pass']['minutes']):.0f} min apart"
    return out


def labels_file() -> Path:
    return store.COMPELLING / "labels.json"


def load_labels() -> list[dict]:
    try:
        return json.loads(labels_file().read_text())
    except (OSError, ValueError):
        return []


def _same(lab: dict, res: dict, f: dict) -> bool:
    """Labels are tied to a place in a pass, not to a find's number, which changes when a
    scene is searched again."""
    return (lab["scene"] == res["scene"] and abs(lab["lat"] - f["lat"]) < 0.002
            and abs(lab["lon"] - f["lon"]) < 0.002)


def label_for(res: dict, f: dict, labels: list[dict] | None = None) -> bool | None:
    """True or False if you have marked this find by hand, else None."""
    for lab in (load_labels() if labels is None else labels):
        if _same(lab, res, f):
            return bool(lab["compelling"])
    return None


def set_label(res: dict, f: dict, value: bool | None) -> None:
    """Record a hand label (None removes it), keeping what the rules said at the time."""
    from datetime import datetime
    labels = [lab for lab in load_labels() if not _same(lab, res, f)]
    if value is not None:
        labels.append({"scene": res["scene"], "datetime": res["datetime"], "lat": f["lat"],
                       "lon": f["lon"], "compelling": bool(value),
                       "rules_said": sorted(reasons(f)), "speed": f["speed"],
                       "marked": datetime.now().isoformat(timespec="seconds")})
    labels_file().parent.mkdir(parents=True, exist_ok=True)
    labels_file().write_text(json.dumps(labels, indent=1))


def effective(res: dict, f: dict, labels: list[dict] | None = None) -> dict[str, str]:
    """Why this find is in the compelling set, or {} if it is not: your label if you gave
    one, the rules otherwise."""
    mark = label_for(res, f, labels)
    if mark is False:
        return {}
    why = reasons(f)
    if mark is True and not why:
        why = {"picked": "marked compelling by hand"}
    return why


def _prefix(res: dict, f: dict) -> str:
    t = res["datetime"]
    ns, ew = ("N" if f["lat"] >= 0 else "S"), ("E" if f["lon"] >= 0 else "W")
    return f"{t[:10]}_{t[11:13]}{t[14:16]}_{abs(f['lat']):.3f}{ns}_{abs(f['lon']):.3f}{ew}"


def folder_name(res: dict, f: dict, why: dict) -> str:
    return f"{_prefix(res, f)}__{'-'.join(why)}"


def unselect(res: dict, f: dict, root: Path | None = None) -> None:
    """Take a find's folder out of the compelling set without deleting it."""
    root = root or store.COMPELLING
    if not root.exists():
        return
    for d in root.glob(f"{_prefix(res, f)}__*"):
        dest = root / "_unselected" / d.name
        dest.parent.mkdir(exist_ok=True)
        if dest.exists():
            shutil.rmtree(dest)  # an older unselected copy of the same folder
        shutil.move(str(d), str(dest))


def write_folder(res: dict, f: dict, why: dict, root: Path | None = None) -> Path:
    root = root or store.COMPELLING
    name = folder_name(res, f, why)
    for old in root.glob(f"{_prefix(res, f)}__*") if root.exists() else ():
        if old.name != name:  # the reasons changed: keep the folder, under its new name
            old.rename(root / name)
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    for kind in ("", "_heat"):
        src = store.find_file(res, f["n"], kind)
        if src.exists():
            shutil.copy2(src, d / f"crops{kind}.npz")
    try:
        picture(res, f, why).save(d / "picture.png", optimize=True)
    except Exception as e:
        (d / "picture_failed.txt").write_text(f"{type(e).__name__}: {e}\n")
    (d / "details.json").write_text(json.dumps({
        "why": why, "marked_by_hand": label_for(res, f),
        "found_in": f"{res.get('_day', '')}/{res['key']}", "scene": res["scene"],
        "datetime": res["datetime"], "area": res["aoi"],
        "by_height": [] if motion.matched(f) else motion.by_height(f),
        "find": {k: v for k, v in f.items() if not k.startswith("_")}}, indent=1))
    return d


def heat_layers(res: dict, f: dict, origin, size: int) -> dict[str, np.ndarray]:
    """The two heat patches laid on a find's crop grid, for drawing."""
    path = store.find_file(res, f["n"], "_heat")
    if not path.exists() or "transform" not in res.get("window", {}):
        return {}
    hz = np.load(path)
    r0, c0 = (int(v) for v in origin)
    return {name: render.on_grid(hz[name].astype(np.float32), hz[name + "_origin"],
                                 res["window"]["transform"], r0, c0, size)
            for name in ("swir16", "swir22") if name in hz}


def picture(res: dict, f: dict, why: dict) -> Image.Image:
    """As captured (all six copies) beside rebuilt, with a line saying what and why."""
    z = np.load(store.find_file(res, f["n"]))
    crops = {b: z[b].astype(np.float32) for b in BANDS}
    offs = {b: tuple(z["offsets"][k]) for k, b in enumerate(BANDS)}
    size = crops["blue"].shape[0]
    cap = render.captured(crops, nir=True, heat=heat_layers(res, f, z["origin"], size))
    k = max(1, 480 // size)
    cap = np.kron(cap, np.ones((k, k, 1), np.uint8))
    reb = np.asarray(Image.fromarray(render.rebuilt(crops, offs, zoom=k)).resize(cap.shape[1::-1]))
    body = np.hstack([cap, np.full((cap.shape[0], 8, 3), 20, np.uint8), reb])
    lines = [f"{res['datetime'][:10]} {res['datetime'][11:16]} UTC   {f['lat']:.4f}, {f['lon']:.4f}   "
             f"{f['speed']:.0f} m/s on {f['heading']:.0f} deg as measured   no flight match",
             *(f"{k.upper()}: {v}" for k, v in why.items()),
             "left: as captured (blue, magenta, green, red, then heat in orange and white)"
             "   right: rebuilt"]
    heights = [] if motion.matched(f) else motion.by_height(f)
    if heights and f.get("heading_certain"):  # otherwise each has two answers: see the app
        lines.insert(-1, "if at " + ",  ".join(
            f"{v['height_ft'] // 1000}k ft: {v['speed_m_s']:.0f} m/s"
            + (f" on {v['heading']:.0f}" if v["heading"] is not None else "") for v in heights[1:]))
    try:
        font = ImageFont.truetype("/usr/share/fonts/liberation/LiberationSans-Regular.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    top = 12 + 21 * len(lines)
    out = Image.new("RGB", (max(body.shape[1], 900), body.shape[0] + top), (20, 21, 23))
    d = ImageDraw.Draw(out)
    for i, line in enumerate(lines):
        d.text((10, 8 + 21 * i), line, fill=(217, 89, 38) if 0 < i < len(lines) - 1 else (236, 235, 231),
               font=font)
    out.paste(Image.fromarray(body), (0, top))
    return out


def sync(results: list[dict] | None = None, root: Path | None = None) -> list[str]:
    """Bring the compelling folder in line with the rules and your labels. Folders are
    written or refreshed; ones you unticked are moved to _unselected; none are deleted."""
    root = root or store.COMPELLING
    results = results if results is not None else store.load_results()
    from .annotate import link_passes, mark_clouds
    link_passes(results)
    mark_clouds(results)
    labels = load_labels()
    done, seen = [], set()
    for res in sorted(results, key=lambda r: r["datetime"]):
        for f in res["finds"]:
            spot = (res["datetime"][:10], round(f["lat"], 2), round(f["lon"], 2))
            if spot in seen:  # the same object found in two areas: handle it once
                continue
            why = effective(res, f, labels)
            if not why:  # unticked by you, or the rules no longer flag it: out, not deleted
                unselect(res, f, root)
                continue
            seen.add(spot)
            done.append(write_folder(res, f, why, root).name)
    return done
