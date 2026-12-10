import numpy as np

from spx.config import BANDS, DetectConfig
from spx.detect import detect
from spx.synth import plant

CFG = DetectConfig()


def scene(seed=1, n=400):
    rng = np.random.default_rng(seed)
    bands = {b: rng.normal(300, 8, (n, n)).astype(np.float32) for b in BANDS}
    return bands, np.ones((n, n), bool)


def test_aircraft_is_found_and_ship_is_only_counted():
    bands, mask = scene()
    v = (-12.0, 18.0)  # px/s, heading north-east
    plant(bands, 200, 150, v, CFG.dt)  # aircraft: copies spread out
    plant(bands, 80, 300, (0, 0), CFG.dt)  # ship: copies coincide
    res = detect(bands, mask, CFG)
    assert len(res.finds) == 1 and res.surface == 1
    f = res.finds[0]
    assert len(f.blobs) == 4
    assert abs(f.row - 200) < 0.5 and abs(f.col - 150) < 0.5
    assert abs(f.speed_m_s - np.hypot(*v) * 10) < 10
    assert 30 < f.heading_deg < 70
    assert f.resid_px < 0.5


def test_two_colour_copies_are_not_enough():
    bands, mask = scene()
    plant(bands, 200, 200, (10, 0), CFG.dt, only=("blue", "green"))
    assert detect(bands, mask, CFG).finds == []


def test_masked_area_is_ignored():
    bands, mask = scene()
    plant(bands, 100, 100, (20, 0), CFG.dt)
    mask[50:200, 50:150] = False
    assert detect(bands, mask, CFG).finds == []


def test_rough_water_does_not_make_finds_and_calm_water_still_does():
    rng = np.random.default_rng(3)
    n = 512
    bands = {}
    for b in BANDS:  # each band gets its own glint: bright specks that differ band to band
        a = rng.normal(300, 8, (n, n)).astype(np.float32)
        a[:, 256:] += rng.exponential(60, (n, 256)).astype(np.float32)
        bands[b] = a
    mask = np.ones((n, n), bool)
    plant(bands, 200, 100, (0, 20), CFG.dt)  # aircraft over the calm half
    res = detect(bands, mask, CFG)
    assert len(res.finds) == 1
    assert res.finds[0].col < 256 and res.finds[0].noise < 2


def test_very_fast_object_is_found_by_the_far_search():
    bands, mask = scene(n=600)
    v = (0.0, 150.0)  # 1500 m/s eastward: copies up to 150 px apart
    plant(bands, 300, 200, v, CFG.dt)
    res = detect(bands, mask, CFG)
    assert len(res.finds) == 1
    f = res.finds[0]
    assert f.far and len(f.blobs) == 4
    assert abs(f.speed_m_s - 1500) < 15 and 85 < f.heading_deg < 95


def test_large_object_is_found():
    bands, mask = scene(n=600)
    plant(bands, 300, 300, (-10.0, 15.0), CFG.dt, sigma=6.0)  # about 150 m across
    res = detect(bands, mask, CFG)
    assert len(res.finds) == 1 and max(b.area for b in res.finds[0].blobs.values()) > 100
