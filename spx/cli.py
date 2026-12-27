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

    s = sub.add_parser("match", help="find the satellite pass for each report in a file")
    s.add_argument("reports", help="JSON or CSV with id, utc, lat, lon, pos_km (and loiter)")
    s.add_argument("--out", required=True, help="where to write the matches (JSON)")
    s.add_argument("--add", action="store_true",
                   help="put the usable passes on the scan list, one area per report")

    s = sub.add_parser("scan", help="run the detector on listed scenes")
    s.add_argument("--aoi", default=DEFAULT_AOI, choices=AOIS)
    s.add_argument("--limit", type=int, default=0, help="at most this many scenes")
    s.add_argument("--scene", help="only scenes whose id contains this text")
    s.add_argument("--redo", action="store_true", help="scan again even if already done")
    m = s.add_mutually_exclusive_group()
    m.add_argument("--land", dest="land", action="store_true", default=None,
                   help="search every pixel the land way (default: what the area is set to)")
    m.add_argument("--sea", dest="land", action="store_false",
                   help="search open water only, the sea way")
    s.add_argument("--subtract", action="store_true",
                   help="over land, also compare with clear days: finds fainter aircraft and "
                        "shadows, and is slower")
    s.add_argument("--cache", action="store_true",
                   help="keep the pixels in data/cache (about 100 MB a scene) for re-runs")

    s = sub.add_parser("keep", help="save the scan pixels of one pass in data/cache")
    s.add_argument("--pass", dest="key", required=True, help='as the app names it: "2026-12-08 S2A"')

    sub.add_parser("annotate", help="redo strip, heading, hover, wind and heat for saved finds")
    sub.add_parser("compelling", help="refresh the compelling folder from saved finds")
    sub.add_parser("organise", help="move older results into a folder per search day")

    s = sub.add_parser("reports", help="check CADORS object reports against flight history")
    s.add_argument("--site", default="../cadors-map-site/public/index.html",
                   help="the CADORS map page, which holds the reports")
    s.add_argument("--only", nargs="*", default=[], metavar="NUMBER", help="only these reports")

    s = sub.add_parser("jets", help="name the aircraft behind FAA reports and correct their times")
    s.add_argument("reports", help="JSON or CSV with id, utc, lat, lon, pos_km, altitude_ft, text")
    s.add_argument("--out", required=True, help="where to write the answer (CSV, fit for `spx match`)")

    s = sub.add_parser("app", help="open the desktop app")
    s.add_argument("--snapshot", help="save a picture of the window to this file and quit")

    a = ap.parse_args(argv)
    cfg = DetectConfig()

    if a.cmd == "search":
        from .search import search
        seen, new = search(a.aoi, a.start, a.end, a.max_cloud)
        print(f"{seen} scenes matched, {new} new")

    elif a.cmd == "match":
        import json
        from collections import Counter
        from pathlib import Path
        from .match import add_to_list, load_reports, match_all, open_catalogue
        found = match_all(load_reports(a.reports))
        Path(a.out).write_text(json.dumps(found, indent=1))
        print(", ".join(f"{n} {k}" for k, n in Counter(f["match"] for f in found).items()))
        if a.add:
            client = open_catalogue()
            for f in found:
                if f["match"] in ("in-window", "loiter"):
                    print(f"  {add_to_list(f, client)}: {f['gap_min']:+} min, "
                          f"{f['cloud']:.0%} cloud", flush=True)

    elif a.cmd == "scan":
        from .scan import already_scanned, scan_scene
        from .search import load
        todo = [s for s in load().values() if s["aoi"] == a.aoi
                and (not a.scene or a.scene in s["id"])
                and (a.redo or not already_scanned(s, cfg, a.land, a.subtract))]
        todo.sort(key=lambda s: s["datetime"], reverse=True)
        from .store import load_kept, pass_key
        kept = load_kept()  # a pass ticked "Keep" in the app has its pixels saved
        if a.limit:
            todo = todo[:a.limit]
        print(f"{len(todo)} scenes to scan (config {cfg.fingerprint()})", flush=True)
        for s in todo:
            t = time.time()
            try:
                keep = a.cache or pass_key(s["datetime"], s["id"]) in kept
                out = scan_scene(s, cfg, keep, a.land, a.subtract)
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

    elif a.cmd == "keep":
        from .scan import keep_pass
        from .store import set_kept
        set_kept(a.key, True)
        for line in keep_pass(a.key):
            print(line, flush=True)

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

    elif a.cmd == "reports":
        from .reports import run
        run(a.site, set(a.only))

    elif a.cmd == "jets":
        from collections import Counter
        from .jets import run
        rows = run(a.reports, a.out)
        print(", ".join(f"{n} {k}" for k, n in Counter(r["result"] for r in rows).items()))

    if a.cmd == "scan":
        from .compelling import sync
        print(f"{len(sync())} finds in the compelling folder", flush=True)

    elif a.cmd == "app":
        from .app import run
        run(a.snapshot)


if __name__ == "__main__":
    main()
