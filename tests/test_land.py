"""Land mode: bright ground must not make finds, a faint single-coloured mover must."""

import numpy as np

from spx.config import BANDS, DetectConfig
from spx.detect import detect
from spx.synth import plant

CFG = DetectConfig()


def land(seed=5, n=400):
    """Textured ground with 'roofs': bright spots at the same pixel in every band."""
    rng = np.random.default_rng(seed)
    ground = rng.normal(0, 60, (n, n))
    roofs = np.zeros((n, n))
    for r, c in rng.integers(20, n - 20, (120, 2)):
        roofs[r:r + 2, c:c + 2] = rng.uniform(600, 2500)
    level = {"blue": 1500, "green": 1800, "red": 2100, "nir": 3200}
    bands = {b: (level[b] + ground + roofs + rng.normal(0, 8, (n, n))).astype(np.float32)
             for b in BANDS}
    return bands, np.ones((n, n), bool)


def test_roofs_make_no_finds_and_an_aircraft_among_them_is_found():
    bands, mask = land()
    assert detect(bands, mask, CFG, ground=True).finds == []
    v = (-6.0, 15.0)
    plant(bands, 200, 150, v, CFG.dt, amp=500.0, only=("blue", "green", "red"))
    finds = detect(bands, mask, CFG, ground=True).finds
    assert len(finds) == 1
    f = finds[0]
    assert abs(f.speed_m_s - np.hypot(*v) * 10) < 10 and f.purity > 0.7


def test_copies_in_reverse_order_are_found_too():
    """Even sensor strips record red first, so the copies run the other way."""
    bands, mask = land()
    back = {b: CFG.dt["red"] - t for b, t in CFG.dt.items()}
    plant(bands, 120, 260, (10.0, -12.0), back, amp=500.0, only=("blue", "green", "red"))
    assert len(detect(bands, mask, CFG, ground=True).finds) == 1


def test_a_glint_lined_up_with_two_roofs_is_dropped_for_not_being_single_coloured():
    bands, mask = land()
    v = (0.0, 12.0)
    plant(bands, 200, 150, v, CFG.dt, amp=500.0, only=("blue", "green", "red"))
    r, c = 200, int(round(150 + v[1] * CFG.dt["green"]))
    for b in ("blue", "red"):  # the green copy is now white: bright in every colour there
        bands[b][r - 1:r + 2, c - 1:c + 2] += 450
    assert detect(bands, mask, CFG, ground=True).finds == []


def test_toggle_keeps_the_other_search_beside_the_usual_one():
    from spx.scan import is_land, result_key
    sea = {"id": "S", "aoi": "vb-core"}
    rocks = {"id": "S", "aoi": "red-rocks"}
    assert not is_land(sea) and is_land(rocks)  # each area's usual setting
    assert is_land(sea, True) and not is_land(rocks, False)  # the toggle wins
    assert result_key(sea) == result_key(sea, False) == "S__vb-core"
    assert result_key(sea, True) == "S__vb-core__land"  # never written over the sea result
    assert result_key(rocks) == "S__red-rocks" and result_key(rocks, False) == "S__red-rocks__sea"
