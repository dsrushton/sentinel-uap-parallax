"""Ground subtraction: a faint or dark mover must be found, unchanged ground must not."""

import numpy as np

from spx import motion
from spx.config import BANDS, DetectConfig
from spx.detect import detect
from spx.ground import _tile, new_only, search, subtract
from spx.synth import plant

CFG = DetectConfig()
RED_FIRST = {b: CFG.dt["red"] - t for b, t in CFG.dt.items()}


def days(seed=3, n=320, others=3):
    """The same busy ground on several days, each with its own light and its own noise. The
    first day is the pass being searched."""
    rng = np.random.default_rng(seed)
    ground = {b: rng.normal(0, 150, (n, n)) for b in BANDS}
    shared = rng.normal(0, 250, (n, n))
    out = []
    for _ in range(others + 1):
        gain, level = rng.uniform(0.8, 1.2), rng.uniform(1200, 2000)
        out.append({b: (level + gain * (shared + ground[b]) + rng.normal(0, 12, (n, n))).astype(np.float32)
                    for b in BANDS})
    return out[0], out[1:], np.ones((n, n), bool)


def test_unchanged_ground_makes_no_finds():
    bands, refs, mask = days()
    assert search(subtract(bands, refs, mask), CFG) == []


def test_a_dark_pair_the_normal_search_misses_is_found():
    bands, refs, mask = days()
    v = (22.0, -4.0)
    for r, c in ((120, 150), (147, 160)):
        plant(bands, r, c, v, CFG.dt, amp=-160.0)
    assert detect(bands, mask, CFG, ground=True).finds == []
    finds = search(subtract(bands, refs, mask), CFG)
    assert len(finds) == 2
    for f in finds:
        assert f.dark and f.subtracted and set(f.blobs) == set(BANDS)
        assert abs(f.speed_m_s - np.hypot(*v) * 10) < 12


def test_a_bright_mover_recorded_red_first_is_found():
    bands, refs, mask = days(seed=8)
    plant(bands, 160, 160, (-9.0, 14.0), RED_FIRST, amp=160.0)
    finds = search(subtract(bands, refs, mask), CFG)
    assert len(finds) == 1 and not finds[0].dark


def test_the_infrared_copy_is_required():
    bands, refs, mask = days()
    plant(bands, 120, 150, (22.0, -4.0), CFG.dt, amp=-160.0, only=("blue", "green", "red"))
    assert search(subtract(bands, refs, mask), CFG) == []


def test_a_find_the_normal_search_has_is_not_repeated():
    bands, refs, mask = days(seed=8)
    plant(bands, 160, 160, (-9.0, 14.0), CFG.dt, amp=160.0)
    finds = search(subtract(bands, refs, mask), CFG)
    assert finds and new_only(finds, finds) == [] and new_only(finds, []) == finds


def test_a_shadow_gets_no_speeds_by_height():
    f = {"speed": 230.0, "heading": 350.0, "heading_certain": True,
         "height_push": {"m_s_per_km": 9.4, "toward_deg": 13.4}}
    assert motion.by_height(f) and motion.speed_range(f)
    assert motion.by_height({**f, "dark": True}) == [] and motion.speed_range({**f, "dark": True}) is None


def test_tile_is_read_from_both_kinds_of_scene_name():
    assert _tile("S2A_T12SUC_20260413T181805_L2A") == _tile("S2A_12SUC_20260413_0_L2A") == "12SUC"
