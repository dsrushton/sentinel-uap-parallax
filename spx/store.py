"""Where finds are kept on disk.

    data/runs/<day the search was run>/<scene>__<area>/
        result.json          everything measured in that scene
        <n>.npz              the four sharp band crops around find n
        <n>_heat.npz         the two heat-band patches around find n
        overview.jpg         small picture of the scanned area
    data/compelling/<when>_<where>__<reasons>/
        picture.png, details.json and copies of the find's crops

    data/kept.json           the passes ticked "Keep" in the app
    data/cache/<scene>__<area>.npz   the scan pixels of a kept pass

A scene searched again on a later day gets a new entry under that day; the app shows the
newest. Raw scene pixels are not kept, only these small crops, unless the pass is ticked
"Keep": then `spx keep` saves the pixels of every scene of that pass. Nothing deletes them.

Scans made before this layout existed sit in data/detections and data/finds; they are read
from there until `spx organise` moves them under their day.
"""

from __future__ import annotations

import json
import os
import shutil
from datetime import date
from pathlib import Path

from .config import DATA

RUNS = DATA / "runs"
COMPELLING = DATA / "compelling"
OLD_RESULTS = DATA / "detections"
OLD_FINDS = DATA / "finds"


KEPT = DATA / "kept.json"


def pass_key(datetime_: str, scene_id: str) -> str:
    """One overpass: the date and which satellite. Two satellites can pass minutes apart."""
    return f"{datetime_[:10]} {scene_id.split('_')[0]}"


def load_kept() -> dict[str, dict]:
    """The passes marked to keep, as {"2026-12-08 S2A": {"since": day}}."""
    return _read(KEPT) or {}


def set_kept(key: str, keep: bool) -> None:
    """Mark or unmark a pass. Unmarking deletes nothing: saved pixels stay on disk."""
    kept = load_kept()
    if keep:
        kept.setdefault(key, {"since": today()})
    else:
        kept.pop(key, None)
    KEPT.parent.mkdir(parents=True, exist_ok=True)
    tmp = KEPT.with_suffix(".tmp")
    tmp.write_text(json.dumps(kept, indent=1, sort_keys=True))
    os.replace(tmp, KEPT)


def today() -> str:
    return date.today().isoformat()


def scene_dir(key: str, day: str | None = None) -> Path:
    return RUNS / (day or today()) / key


def write_result(res: dict) -> None:
    """Save a result in one step, so the app never reads half a file. Keys starting with
    an underscore are working notes (where it lives on disk) and are not saved."""
    path = Path(res.get("_file") or Path(res["_dir"]) / "result.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({k: v for k, v in res.items() if not k.startswith("_")}, indent=1))
    os.replace(tmp, path)


def _read(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None  # missing, or being written by a running scan


def load_results() -> list[dict]:
    """The newest result for every scene and area, each with `_dir` (its folder) and
    `_day` (the day that search was run)."""
    out: dict[str, dict] = {}
    if RUNS.exists():
        for day in sorted(p.name for p in RUNS.iterdir() if p.is_dir()):
            for d in sorted((RUNS / day).iterdir()):
                res = _read(d / "result.json")
                if res:
                    res["_dir"], res["_day"] = str(d), day
                    out[res["key"]] = res  # later days replace earlier ones
    if OLD_RESULTS.exists():
        for p in sorted(OLD_RESULTS.glob("*.json")):
            res = _read(p)
            if res and res["key"] not in out:
                res["_dir"], res["_file"] = str(OLD_FINDS / res["key"]), str(p)
                res["_day"] = (res.get("versions", {}).get("scanned") or "")[:10]
                out[res["key"]] = res
    return list(out.values())


def latest(key: str) -> dict | None:
    return next((r for r in load_results() if r["key"] == key), None)


def find_file(res: dict, n: int, kind: str = "") -> Path:
    return Path(res["_dir"]) / f"{n}{kind}.npz"


def organise() -> list[str]:
    """Move results from the old layout into data/runs/<day scanned>/. Safe to run again."""
    moved = []
    if not OLD_RESULTS.exists():
        return moved
    for p in sorted(OLD_RESULTS.glob("*.json")):
        res = _read(p)
        if not res:
            continue
        day = (res.get("versions", {}).get("scanned") or today())[:10]
        dest = scene_dir(res["key"], day)
        if (dest / "result.json").exists():
            continue  # a newer-layout result for that day already exists; leave the old one
        dest.mkdir(parents=True, exist_ok=True)
        src = OLD_FINDS / res["key"]
        if src.exists():
            for f in src.iterdir():
                shutil.move(str(f), str(dest / f.name))
            src.rmdir()
        shutil.move(str(p), str(dest / "result.json"))
        moved.append(f"{day}/{res['key']}")
    for d in (OLD_RESULTS, OLD_FINDS):
        if d.exists() and not any(d.iterdir()):
            d.rmdir()
    return moved
