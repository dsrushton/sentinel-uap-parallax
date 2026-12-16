import json, sys, collections
import numpy as np

d = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "data/bench/results.json"))
recs = d["recs"]
CALM = {1, 2, 3}
print("scenes:", [s[0].split("/")[-1] for s in d["scenes"]])
print("baseline finds per scene:", [len(b) for b in d["base"]])
print("runs", len(d["els"]), "mean detect s", np.mean(d["els"]), "total s", d["total_s"])


def hdiff(a, b):
    return abs((a - b + 180) % 360 - 180)


def cell(rs):
    n = len(rs)
    fb = [r for r in rs if r["found_blue"]]
    if not n:
        return "-"
    nf = sum(r["far"] for r in fb)
    no = len(fb) - nf
    path = ("F" if nf else "") + ("O" if no else "")
    return f"{len(fb)/n:4.2f}{path:>2}"


def table(kind, scenes, sigma=1.0, title=""):
    rs = [r for r in recs if r["kind"] == kind and r["si"] in scenes and r["sigma"] == sigma]
    speeds = sorted({r["speed"] for r in rs}); tg = sorted({r["target"] for r in rs})
    print(f"\n== {title} recall (fitted blue within 5 px), O=ordinary F=far; n per cell = "
          f"{len(rs)//max(len(speeds)*len(tg),1)}")
    print("speed  " + " ".join(f"{t:>7}" for t in tg))
    for v in speeds:
        print(f"{v:5d}  " + " ".join(f"{cell([r for r in rs if r['speed']==v and r['target']==t]):>7}" for t in tg))
    return rs


for sc, name in ((CALM, "CALM scenes 1-3"), ({0}, "ROUGH scene 0")):
    rs = table("main", sc, title=f"main sigma=1.0, {name}")
    table("sig06", sc, sigma=0.6, title=f"sigma=0.6, {name}")

# loose vs strict
rs = [r for r in recs if r["kind"] == "main"]
print("\nloose (any copy within 5 px) but not strict:", sum(r["found_any"] and not r["found_blue"] for r in rs))

# accuracy
print("\n== accuracy (main+sig06, recovered, calm+rough): speed err %, heading err deg")
acc = [r for r in recs if r["kind"] in ("main", "sig06") and r["found_blue"]]
by = collections.defaultdict(list)
for r in acc:
    by[(r["speed"], r["far"])].append(r)
print("speed far  n  med|dv|%  max|dv|%  med|dh|  max|dh|  frac(dv<10%&dh<10)  nbands=4 frac")
for k in sorted(by):
    rr = by[k]
    dv = np.array([abs(r["fspeed"] - r["speed"]) / r["speed"] * 100 for r in rr])
    dh = np.array([hdiff(r["fheading"], r["heading"]) for r in rr])
    ok = np.mean((dv < 10) & (dh < 10))
    print(f"{k[0]:5d} {str(k[1]):5} {len(rr):3d} {np.median(dv):8.2f} {dv.max():8.2f} {np.median(dh):7.2f} {dh.max():7.2f} {ok:8.2f} {np.mean([r['nb']==4 for r in rr]):8.2f}")

# achieved peak sigma
print("\n== achieved peak z (detector's Blob.peak), recovered main+sig06, by target")
for sg in (1.0, 0.6):
    for t in sorted({r["target"] for r in acc}):
        pk = [p for r in acc if r["target"] == t and r["sigma"] == sg for p in r["peaks"].values()]
        if pk:
            print(f"sigma={sg} target {t:3d}: median {np.median(pk):6.2f}  10-90% {np.percentile(pk,10):6.2f}-{np.percentile(pk,90):6.2f}  n={len(pk)}")
print("\n== planted raw amplitude (DN), median per target and band, calm / rough")
for sc in (CALM, {0}):
    for t in sorted({r["target"] for r in recs if r["kind"] == "main"}):
        rr = [r for r in recs if r["kind"] == "main" and r["target"] == t and r["si"] in sc]
        print(f"  {'calm' if sc==CALM else 'rough'} {t:3d}: " + " ".join(
            f"{b}={np.median([r['amp'][b] for r in rr]):7.0f}" for b in ("blue", "green", "red", "nir")))

# direction dependence: recall by heading bin for speeds >= 1000, main, calm, targets >= 12
print("\n== direction: recall by heading (calm, main) for target>=15")
for vs in ((100, 200, 300, 340, 400, 500, 600, 800), (1000, 1500), (2000, 3000, 3900)):
    rr = [r for r in recs if r["kind"] == "main" and r["si"] in CALM and r["target"] >= 15 and r["speed"] in vs]
    byh = collections.defaultdict(list)
    for r in rr:
        off = min(r["heading"] % 90, 90 - r["heading"] % 90)  # 0 = along a pixel axis, 45 = diagonal
        byh[round(off, 2)].append(r["found_blue"])
    print(f"  speeds {vs}: " + "  ".join(f"off-axis {k:5.2f}: {np.mean(v):.2f} (n={len(v)})" for k, v in sorted(byh.items())))
for v in (1500, 2000, 3000, 3900):
    rr = [r for r in recs if r["kind"] == "main" and r["si"] in CALM and r["target"] >= 15 and r["speed"] == v]
    byh = collections.defaultdict(list)
    for r in rr:
        off = min(r["heading"] % 90, 90 - r["heading"] % 90)
        byh[round(off, 2)].append(r["found_blue"])
    print(f"  {v}: " + "  ".join(f"{k:5.2f}:{np.mean(x):.2f}" for k, x in sorted(byh.items())))

# missing copy
print("\n== missing copy (20 sigma), recall [far count], by speed x band left out; scenes calm / rough")
for sc in (CALM, {0}):
    rr = [r for r in recs if r["kind"] == "miss" and r["si"] in sc]
    for v in sorted({r["speed"] for r in rr}):
        line = []
        for b in ("blue", "nir", "green", "red"):
            x = [r for r in rr if r["speed"] == v and b not in r["only"]]
            fb = [r for r in x if r["found_blue"]]
            line.append(f"no-{b}: {len(fb)}/{len(x)} [F{sum(r['far'] for r in fb)}]")
        print(f"  {'calm' if sc==CALM else 'rough'} {v:5d}  " + "  ".join(line))
    fb = [r for r in rr if r["found_blue"]]
    if fb:
        dv = [abs(r["fspeed"] - r["speed"]) / r["speed"] * 100 for r in fb]
        dh = [hdiff(r["fheading"], r["heading"]) for r in fb]
        print(f"   accuracy: median dv {np.median(dv):.2f}% max {np.max(dv):.2f}%, median dh {np.median(dh):.2f} max {np.max(dh):.2f}; nbands {collections.Counter(r['nb'] for r in fb)}")

# curve
print("\n== curved (20 sigma), accel across track")
for sc in (CALM, {0}):
    rr = [r for r in recs if r["kind"] == "curve" and r["si"] in sc]
    for v in sorted({r["speed"] for r in rr}):
        for a in sorted({r["acc"] for r in rr}):
            x = [r for r in rr if r["speed"] == v and r["acc"] == a]
            fb = [r for r in x if r["found_blue"]]
            fa = [r for r in x if r["found_any"]]
            cur = sum(r["curved"] for r in fb)
            accs = [r["accel"] * 10 for r in fb]
            dv = [abs(r["fspeed"] - r["speed"]) / r["speed"] * 100 for r in fb]
            dh = [hdiff(r["fheading"], r["heading"]) for r in fb]
            print(f"  {'calm' if sc==CALM else 'rough'} v={v:4d} a={a:3.0f}: found {len(fb)}/{len(x)} (any copy {len(fa)}) far={sum(r['far'] for r in fb)} curved={cur} "
                  f"reported bend m/s2 med={np.median(accs) if accs else float('nan'):.0f} "
                  f"dv med {np.median(dv) if dv else float('nan'):.1f}% dh med {np.median(dh) if dh else float('nan'):.1f}")

# false finds
print("\n== false finds (not within 5 px of a plant copy, not at a baseline find)")
ff = d["false"]
print("total", len(ff), "near a plant (30 px):", sum(f["near_plant"] for f in ff))
for f in ff[:30]:
    print("  ", f)
print("plants with >1 find touching them:", sum(r["n_match"] > 1 for r in recs))
