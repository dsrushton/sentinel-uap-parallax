# Parallax — working notes

What the project is and how to run it: see `README.md`. This file holds the things to keep
in mind while working on it, and the checks that are still open.

## Approach

- A straight finder: look for separate colour copies, lay them back together, see what the
  object is, then look for more. Not a rejector-first design.
- It is a desktop app (Qt), not a web page.
- Finds with no flight match matter as much as the matched ones. Do not filter on match.
- Keep room for larger objects and very fast ones. The colour-copy search can be followed a
  long way out once one copy is found (`extend` and `far_search` in `spx/detect.py`).
- Do not let corrections for the satellite's geometry remove finds. They may relabel a find
  (heading, height), never drop it.

## Open check: heading and sensor-strip order — KEEP MONITORING

The heading of a find depends on which band was recorded first, and that differs by sensor
strip: odd strips blue first, even strips red first (`spx/geometry.py`). This was worked out
from the data, not taken from the satellite's documentation, so it stays under watch.

**The rule to apply on every new batch of scans:** for each find with a flight match,
compare the measured heading with the heading the aircraft reported. A match that comes out
roughly opposite means the strip assignment or the order rule is wrong. Stop and look before
trusting any heading.

Evidence so far (10 December 2026): eight matched aircraft on four strips, both kinds,
every heading right and every height within about 10%.

| Flight | Type | Strip | Heading measured / reported | Height from copies / reported |
|---|---|---|---|---|
| AAL787, 25 Jul 2025 | Boeing 777 | 1 (blue first) | 291° / 268° | 32,800 / 30,000 ft |
| AAL1738, 17 Aug 2025 | Boeing 737 | 12 (red first) | 116° / 141° | 36,700 / 35,250 ft |
| BISON45, 28 Oct 2026 | V-22 Osprey | 11 (blue first) | 92° / 101° | 5,400 / 5,100 ft |
| N918BA, 28 Oct 2026 | Icon A5 | 11 (blue first) | 206° / 203° | 300 / 150 ft |
| AAL2641, 28 Oct 2026 | Boeing 737 | 11 (blue first) | 160° / 175° | 35,100 / 34,650 ft |
| AAL533, 10 Nov 2026 | Boeing 737 | 10 (red first) | 14° / 12° | 26,700 / 29,000 ft |
| PDT5799, 17 Nov 2026 | Embraer 145 | 1 (blue first) | 22° / 21° | 12,400 / 14,125 ft |
| EVC4, 17 Nov 2026 | King Air | 11 (blue first) | 112° / 124° | 5,300 / 4,450 ft |

Plus the cloud test: 4 Aug 2025 scene, 79 cloud patches on strips 1 to 4, red copy north of
blue on every odd-strip patch and south on every even-strip patch.

Strip 2 (red first), land mode, 5 Aug 2026 near Denver: UAL2476 measured 66° against 73°
reported, UAL2045 277° against 271°. Same pass, strip 1: UAL1320 257° / 247°, N888 266° /
258°, SKW5506 282° / 272°, N422MP 43° / 56°. Heights were not compared for these.

Not yet checked by a known aircraft: strips 3 to 9. Many unmatched objects are on strips 2
to 5. The cloud check covers strips 1 to 4.

Known weak points:

- Which strip a find is on is inferred from 5 km angle grids, not read from a per-pixel map.
  Finds within 600 m of a strip edge are marked uncertain.
- The exact per-pixel strip map (ESA's detector footprint mask) is not on the free source.
- Band timings in `spx/config.py` are from memory. Heights worked out from matched aircraft
  run 4% to 9% high; part of that is pressure altitude reading low in warm air.

## What is worked out about each find (`spx annotate` redoes it for saved finds)

None of this removes a find. It adds labels.

- **Curved track** (`detect.py`): four copies that miss a straight line but sit on a smooth
  bend. Needs a bend of roughly 150 m/s2 or more to count; gentler bends pass as straight
  and carry a bend figure.
- **Along the track only / hover** (`geometry.py`): no sideways speed, the rest pointing the
  way height pushes. Reads as standing still at a height, OR flying straight along the
  track. AAL533 did exactly that and read as "standing still at 107,000 ft". Never state
  hover as fact.
- **Wind** (`wind.py`): fits or does not fit something drifting with the wind at some
  height. Fits have so far been cirrus scraps, contrail pieces and small clouds.
- **Six-copy track** (`heat.py`, `track6`): the two heat copies land past the red one, at 1.5
  and 2.1 times the blue-to-red distance, so each find is followed for about 2.1 s. On the
  eight matched aircraft they land within about 5 m of a straight track, and the bend reads
  1 to 6 m/s2 (it was 8 to 19 from four copies). A find is "curved" when a heat copy is 35 m
  or more off AND all six copies sit on one smooth bend. One copy far off with the other on
  the line means the 400 m search grabbed a neighbour; that is marked doubtful, not curved.
- **Infrared** (`heat.py`): brightness in the 1.6 and 2.2 micrometre bands against the red
  copy. Matched aircraft run 0.3 to 0.9. Not heat by itself: sunlit paint reflects there too.
  Reflection is about equal in the two bands; real heat is far brighter at 2.2 than 1.6.
  Only a 1.6 km patch per find is kept (`<n>_heat.npz`); whole heat-band scenes are not stored.
- **Seen in two passes** (`annotate.py`): only for things that would have moved under 30 km
  between passes. Faster objects cannot be followed, and triangulating is not attempted.

## Where things are kept (`spx/store.py`)

- `data/runs/<day the search was run>/<scene>__<area>/`: `result.json`, the crops around
  each find, the heat patches, an overview picture. A scene searched again on a later day
  gets a new entry under that day; the app shows the newest.
- `data/compelling/<when>_<where>__<reasons>/`: a picture, `details.json` and copies of the
  crops for each compelling find (`spx/compelling.py`, `spx compelling` refreshes it). The
  find stays in its day folder too. The program never deletes from this folder, so folders
  can be renamed, annotated or added by hand.
- Raw scene pixels are NOT kept. The app scans without saving them. `--cache` on the command
  line still exists for a tuning session, but it is not the normal way to work.
- **Hand labels win.** Ticking or unticking "Compelling" on a find in the app is saved in
  `data/compelling/labels.json` (yes and no, with what the rules said at the time). A yes
  puts the find in the folder whatever the rules say; a no moves its folder to
  `data/compelling/_unselected/`. Labels are tied to a place in a pass, not a find number,
  so they survive a rescan. These labels are the start of a training set: do not discard them.
- What counts as compelling is one function, `compelling.reasons`: no flight match, not
  drifting with the wind, and fast, curved, hot, cold, still or seen twice. The labels are
  expected to change as we go.

## Land mode (`ground=True` in `detect.py`, areas listed in `LAND_AOIS`)

The sea search is untouched by it: five cached sea scenes give identical finds before and after.

- Three steps differ from the sea search. Bright spots fixed to the ground are removed (the
  middle value of the three visible bands, pixel by pixel). Grouping is replaced by a direct
  search for blue, green and red spots on a line with the right spacing, either order. And
  each copy must be bright in its own colour only (`purity`), which is what drops glints.
- The lay-together match (`overlay`) is recorded but does not drop land finds: tracked
  aircraft of one or two pixels among houses score badly on it.
- Measured on the Red Rocks pass (5 Aug 2026, four tiles): 6 of about 17 tracked aircraft
  found (UAL1320, SKW5506, N888, UAL2476, N422MP, UAL2045), no false finds. Missed: three jets too faint in
  one colour, and all eight light aircraft. Red is the weak colour over reddish soil.
- Lowering `LAND_Z` below 5 added only chance line-ups, all with poor purity.
- Known gaps: a copy that lands on a bright roof fails the purity check; nothing slower than
  about 40 m/s is looked for (`min_span`); the 0.5 purity cut rests on one glint and five
  aircraft.
- In busy airspace the 4 km flight match can name a chance line-up after a nearby airliner.
  Check the measured speed and heading against the tracked ones before trusting a name.

## Other things to know

- Flight history is tried from adsb.lol, airplanes.live and adsb.fi in turn; any one can
  refuse a file. A find whose lookup failed shows "Not checked", not "Unidentified".
- Scans started before 10 December 2026 used the finder without the curved-track search.
- The W-72 box in `spx/config.py` is approximate, drawn from memory.
- The front page (`README.md`) is deliberately simple. Do not rewrite it for small changes.
