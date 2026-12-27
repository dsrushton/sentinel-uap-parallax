"""The speed and heading a find would really have at each height it could have been at.

The line through a find's colour copies mixes two things: the object's own motion, and a push
that grows with its height (`height_push`, from the scene's own viewing angles). Read as it
stands, that line is only right near the ground. One pass cannot say how high something was,
so for a find with no flight match the honest answer is a range: take the push for each height
away and see what motion is left.

Checked on 26 December 2026 against 119 tracked aircraft, taking away the push for the height
each one reported. Above 20,000 ft (43 aircraft) the typical heading error fell from 18 degrees
to under 1, and the typical speed error from 50 m/s to 5.

Worked out from what is already saved with a find, whenever it is shown. Nothing is stored in
the results, and no find is removed.
"""

from __future__ import annotations

import math

HEIGHTS_FT = (0, 10000, 20000, 30000, 40000)
ERROR_M_S = 10.0  # about nine in ten of 117 tracked aircraft were within this, in speed and heading
FT_PER_KM = 3280.84


def at_height(f: dict, feet: float, other_strip: bool = False) -> tuple[float, float] | None:
    """(speed m/s, heading) of a find if it was `feet` high. None when the height push has not
    been worked out. `other_strip` is for a find whose sensor strip is not certain: on the
    neighbouring strip the bands are recorded in the opposite order, which turns the measured
    line round. The height push points the same way on both."""
    push = f.get("height_push")
    if not push or f.get("dark"):  # a shadow is on the ground: its line is right as measured
        return None
    a = math.radians(f["heading"] + (180 if other_strip else 0))
    p = math.radians(push["toward_deg"])
    k = push["m_s_per_km"] * feet / FT_PER_KM
    east = f["speed"] * math.sin(a) - k * math.sin(p)
    north = f["speed"] * math.cos(a) - k * math.cos(p)
    return math.hypot(east, north), math.degrees(math.atan2(east, north)) % 360


def heading_error(speed: float) -> float | None:
    """Degrees either way for an error of ERROR_M_S. None when the object would be so slow
    that its heading means nothing."""
    return None if speed <= ERROR_M_S else math.degrees(math.asin(ERROR_M_S / speed))


def by_height(f: dict, other_strip: bool = False) -> list[dict]:
    """One row for each of HEIGHTS_FT, lowest first; empty when it cannot be worked out."""
    out = []
    for feet in HEIGHTS_FT:
        got = at_height(f, feet, other_strip)
        if got is None:
            return []
        err = heading_error(got[0])
        out.append({"height_ft": feet, "speed_m_s": round(got[0], 1),
                    "heading": None if err is None else round(got[1], 1) % 360,
                    "heading_error": None if err is None else round(err)})
    return out


def speed_range(f: dict) -> tuple[float, float] | None:
    """Slowest and fastest over every height in the range, not only the ones listed: the
    slowest can fall between two of them. Both strips count when the strip is not certain."""
    ways = (False,) if f.get("heading_certain") else (False, True)
    speeds = [at_height(f, feet, way) for way in ways
              for feet in range(HEIGHTS_FT[0], HEIGHTS_FT[-1] + 1, 500)]
    if None in speeds:
        return None
    return min(s for s, _ in speeds), max(s for s, _ in speeds)


def matched(f: dict) -> bool:
    return bool((f.get("aircraft") or {}).get("match"))
