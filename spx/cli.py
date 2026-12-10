"""spx: search scenes, scan them, open the app."""

from __future__ import annotations

import argparse
import time

from .config import AOIS, DEFAULT_AOI, DetectConfig


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="spx", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("search", help="find scenes and add them to data/scenes.json")
    s.add_argument("--aoi", default=DEFAULT_AOI, choices=AOIS)
    s.add_argument("--start", required=True, help="YYYY-MM-DD")
    s.add_argument("--end", help="YYYY-MM-DD (default today)")
    s.add_argument("--max-cloud", type=float, default=30.0, help="percent of the whole tile")

    s = sub.add_parser("scan", help="run the detector on listed scenes")
    s.add_argument("--aoi", default=DEFAULT_AOI, choices=AOIS)
    s.add_argument("--limit", type=int, default=0, help="at most this many scenes")
    s.add_argument("--scene", help="only scenes whose id contains this text")
    s.add_argument("--redo", action="store_true", help="scan again even if already done")
    s.add_argument("--cache", action="store_true",
                   help="keep the pixels in data/cache (about 100 MB a scene) for re-runs")

    sub.add_parser("annotate", help="redo strip, heading, hover, wind and heat for saved finds")
    sub.add_parser("compelling", help="refresh the compelling folder from saved finds")
    sub.add_parser("organise", help="move older results into a folder per search day")

    s = sub.add_parser("app", help="open the desktop app")
    s.add_argument("--snapshot", help="save a picture of the window to this file and quit")

    a = ap.parse_args(argv)
    cfg = DetectConfig()

    if a.cmd == "search":
        from .search import search
        seen, new = search(a.aoi, a.start, a.end, a.max_cloud)
        print(f"{seen} scenes matched, {new} new")

    elif a.cmd == "scan":
        from .scan import already_scanned, scan_scene
        from .search import load
        todo = [s for s in load().values() if s["aoi"] == a.aoi
                and (not a.scene or a.scene in s["id"])
                and (a.redo or not already_scanned(s, cfg))]
        todo.sort(key=lambda s: s["datetime"], reverse=True)
        if a.limit:
            todo = todo[:a.limit]
        print(f"{len(todo)} scenes to scan (config {cfg.fingerprint()})", flush=True)
        for s in todo:
            t = time.time()
            try:
                out = scan_scene(s, cfg, a.cache)
            except Exception as e:  # one bad scene must not stop a long run
                print(f"  {s['id']}: FAILED {type(e).__name__}: {e}")
                continue
            if out is None:
                print(f"  {s['id']}: no overlap with {a.aoi}")
                continue
            if out["skipped_for_cloud"]:
                print(f"  {s['id']}: skipped, {out['window_cloud']:.0%} cloud in the area", flush=True)
                continue
            print(f"  {s['id']}: cloud {out['window_cloud']:.0%}, {len(out['finds'])} finds, "
                  f"{out['surface_objects']} on the surface, {time.time() - t:.0f}s", flush=True)

    elif a.cmd == "annotate":
        from .annotate import annotate_all
        from .compelling import sync
        print("\n".join(annotate_all()))
        print(f"{len(sync())} compelling")

    elif a.cmd == "compelling":
        from .compelling import sync
        print("\n".join(sync()))

    elif a.cmd == "organise":
        from .store import organise
        print("\n".join(organise()) or "nothing to move")

    if a.cmd == "scan":
        from .compelling import sync
        print(f"{len(sync())} finds in the compelling folder", flush=True)

    elif a.cmd == "app":
        from .app import run
        run(a.snapshot)


if __name__ == "__main__":
    main()
