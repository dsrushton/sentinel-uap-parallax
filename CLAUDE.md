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

Evidence so far (10 December 2026):

| Check | Result |
|---|---|
| AAL787, Boeing 777, 25 Jul 2025, strip 1 (blue first) | measured 291°, reported 268°. Agrees; shape in the picture points north-west too |
| AAL1738, Boeing 737, 17 Aug 2025, strip 12 (red first) | measured 116° after turning round, reported 141°. Agrees. Blue-first would give 296° and need an impossible 46 km of height to explain |
| Clouds, 4 Aug 2025 scene, 79 patches on strips 1 to 4 | red copy north of blue on every odd-strip patch, south of blue on every even-strip patch. No exceptions |

Not yet checked by a known aircraft: strips 2 and 3, where the four unmatched objects are
(25 July pair on strip 2, 29 August pair on strip 3). The cloud check covers those strips;
no airliner has yet.

Known weak points:

- Which strip a find is on is inferred from 5 km angle grids, not read from a per-pixel map.
  Finds within 600 m of a strip edge are marked uncertain.
- The exact per-pixel strip map (ESA's detector footprint mask) is not on the free source.
- Band timings in `spx/config.py` are from memory. Heights worked out from matched aircraft
  run 4% to 9% high; part of that is pressure altitude reading low in warm air.

## Other things to know

- adsb.lol sometimes refuses a half-hour history file. adsb.fi serves the same format
  (uncompressed); the finder does not fall back to it on its own yet.
- The W-72 box in `spx/config.py` is approximate, drawn from memory.
- The front page (`README.md`) is deliberately simple. Do not rewrite it for small changes.
