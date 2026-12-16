"""Settings. Fixed facts are module constants; tunable detection settings live in
`DetectConfig`, which is passed in explicitly and fingerprinted into every output."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# Element 84 Earth Search. Collection-1 L2A is public COGs: no account, no egress fees.
# L1C on the same catalogue is requester-pays JP2 (needs AWS credentials), so not used yet.
STAC_URL = "https://earth-search.aws.element84.com/v1"
COLLECTION = "sentinel-2-c1-l2a"

# lon_min, lat_min, lon_max, lat_max (WGS84)
AOIS = {
    # Water off Virginia Beach, from the coast out ~50 km. Quick to scan.
    "vb-core": (-75.90, 36.60, -75.30, 37.05),
    # Roughly the W-72 warning area, where the 2014-15 Navy sightings happened. Approximate.
    "w72": (-75.75, 36.20, -74.60, 37.30),
    # The next swath up the coast from W-72: the water off the Delmarva peninsula and New
    # Jersey, out about 150 km (roughly the W-386 and W-107 warning areas). About four
    # times the area of the W-72 box. The land in it is masked out by the sea search.
    "coast-ne": (-75.30, 37.30, -73.00, 39.70),
    # The swath after that: the water south of Long Island and southern New England, from
    # New York harbour to Cape Cod (roughly the W-105 and W-106 warning areas).
    "coast-li": (-73.90, 39.70, -69.80, 41.50),
    # And the next: the Gulf of Maine off Boston, from Cape Cod Bay up to southern Maine and
    # out about 200 km.
    "coast-bos": (-71.10, 41.50, -68.50, 43.30),
    # A square about 300 km on a side, south of the coast-ne box and sharing its southern
    # edge: the W-72 box, the water off Kitty Hawk and Cape Hatteras, and out about 300 km
    # from the Outer Banks. It overlaps w72 and part of vb-core.
    "coast-obx": (-75.80, 34.60, -72.45, 37.30),
    # Red Rocks Amphitheater, Morrison CO, and the Denver foothills around it (NUFORC 202722,
    # 5 Aug 2026). All land.
    "red-rocks": (-105.65, 39.25, -104.85, 40.00),
}
# Areas with no sea to speak of: every pixel is searched, not only open water. The finder was
# tuned on water, so over land it sees high, fast aircraft and is unproven on low, slow ones.
LAND_AOIS = {"red-rocks"}
DEFAULT_AOI = "vb-core"

# Areas drawn on the map in the app. They are kept with the data, not in this file, and are
# added to AOIS when the program starts. A drawn area cannot replace a built-in one.
USER_AOIS = DATA / "areas.json"


def area_name(text: str) -> str:
    """A name safe to use in folder names: lower case letters, digits and hyphens."""
    import re
    return re.sub(r"[^a-z0-9]+", "-", text.strip().lower()).strip("-")


def _user_areas() -> dict:
    try:
        return {k: tuple(v) for k, v in json.loads(USER_AOIS.read_text()).items()}
    except (OSError, ValueError):
        return {}


def add_area(name: str, bbox) -> str:
    """Save a drawn area (west, south, east, north) and make it usable at once. Returns the
    name it was saved under. Raises ValueError for a name that is empty or already taken."""
    name = area_name(name)
    if not name:
        raise ValueError("The name needs at least one letter or number.")
    if name in AOIS:
        raise ValueError(f"There is already an area called {name}.")
    areas = _user_areas()
    areas[name] = tuple(round(float(v), 3) for v in bbox)
    USER_AOIS.parent.mkdir(parents=True, exist_ok=True)
    USER_AOIS.write_text(json.dumps(areas, indent=1, sort_keys=True))
    AOIS[name] = areas[name]
    return name


AOIS.update({k: v for k, v in _user_areas().items() if k not in AOIS})

# The four 10 m bands, by Earth Search asset key.
BANDS = ("blue", "green", "red", "nir")
BAND_NAMES = {"blue": "B02", "green": "B03", "red": "B04", "nir": "B08"}

PIXEL_M = 10.0


@dataclass(frozen=True)
class DetectConfig:
    # Approximate sensing time of each band relative to B02, seconds. Each band's detector
    # sits at a different place on the focal plane, so it sees a point a moment later.
    # These are ESA's published figures (Sentinel-2 MSI technical guide, the table of
    # inter-band delays; reprinted as Table 2 of Binet, Bergsma and Poulain 2022, "Accurate
    # Sentinel-2 inter-band time delays", and Table 1 of Heiselberg 2019). Checked 15 December
    # 2026. They are averages: the real delay runs about 3% longer at the swath edges than
    # the middle, and varies about 2% along the orbit. The same table gives the heat bands
    # as 1.468 s (B11) and 2.085 s (B12); those are not used here, because where the heat
    # copies fall is taken from each scene's own geometry file (`frac` in geometry.py).
    band_dt: tuple[tuple[str, float], ...] = (
        ("blue", 0.0), ("nir", 0.264), ("green", 0.527), ("red", 1.005))
    bg_size: int = 31  # local background box, px
    noise_tile: int = 64  # px; noise is measured per tile of this size (640 m)
    z_thr: float = 8.0  # blob threshold, in units of the local noise
    z_thr_3band: float = 12.0  # every copy must reach this when one band is missing
    min_overlay: float = 0.5  # how well the copies must match once laid on top of each other
    max_window_cloud: float = 0.20  # skip a scene when more of the window than this is cloud
    #                                (0.10 until 15 December 2026)
    max_blob_area: int = 2500  # px (500 m square); bigger is cloud or glint
    max_blobs_per_band: int = 20000  # above this the threshold is raised for that band
    group_radius: float = 40.0  # px; ~250 m/s for 1 s plus parallax, with margin
    max_group: int = 8  # blobs; a bigger clump is clutter
    # Far search, for very fast objects whose copies land too far apart to be grouped:
    # a strong spot seen in one band only is paired with others up to this far away.
    far_radius: float = 400.0  # px between the first and last copy (4 km: about 4 km/s)
    far_z: float = 12.0  # every copy must be at least this strong
    far_tol: float = 1.5  # px; how close the middle copies must sit to the straight line
    min_bands: int = 3
    min_span: float = 4.0  # px between the furthest colour copies; less is a ship or boat
    max_resid: float = 1.5  # px; nearer than this to a straight line counts as straight
    # Curved tracks: copies that miss a straight line but sit on a smooth bend (turning or
    # accelerating within the second). Kept as their own kind, not thrown away.
    curve_resid: float = 0.6  # px; how close all four copies must sit to the bend
    curve_z: float = 12.0  # every copy must be at least this strong
    hover_cross: float = 8.0  # m/s; sideways speed below this, with the rest along the
    #                           satellite's track, reads as standing still at height
    mask_min_hole: int = 3000  # px; non-water patches smaller than this count as water
    mask_erode: int = 10  # px kept clear of coast and cloud edges

    @property
    def dt(self) -> dict[str, float]:
        return dict(self.band_dt)

    def fingerprint(self) -> str:
        return hashlib.sha1(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:10]
