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

`coast-ne` scan (15 December 2026; passes of 30 Nov, 2 Dec and 12 Dec 2026): 27 more matched
aircraft, headings right on strips 1, 2, 3 (ten aircraft), 4, 5, 6, 9, 11 and 12. Examples:
strip 3 SCORE23 235° / 210°, strip 4 N441UC 31° / 40°, strip 5 VXP1181 236° / 220°, strip 6
VA01 268° / 281°, strip 9 SWA1031 86° / 101°. Heights were not compared. Two finds came out
opposite to the name they were given (39.535, -74.129 named PDT6104; 38.963, -74.784 named
N5354R), but in both cases the same aircraft is also matched, heading right, to another find
on the same strip: these are wrong names from the 4 km match, not a strip error.

`coast-li` scan (15 December 2026; passes of 2, 9 and 12 Dec 2026): 51 matched aircraft,
headings right on every strip from 1 to 11, including the last two unchecked ones: strip 7
N769GA 71° / 84° and N280WA 72° / 81°, strip 8 N949WW 37° / 43° and JBU2220 265° / 251°.
None opposite. Three slow light aircraft were 48° to 56° off (N8222D, N5666R, N24447).
Heights were not compared.

**One opposite heading, from a strip edge (found 15 December 2026).** `coast-bos`, Sentinel-2A
pass of 8 Dec 2026, 43.011, -68.748: measured 231° against N887MM (Gulfstream G550, 45,000 ft)
reporting 65°. The speed fits (379 m/s apparent against 294 reported plus the height push) and
the heading before the strip turn-round was 51°, so it is that aircraft with the wrong strip:
placed on strip 2 (red first), 664 m from the strip edge, just outside the 600 m "uncertain"
margin, and marked certain. Its red copy is missing, which also fits a strip edge. The height
from copies came out at -164,500 ft, which is a second sign of a wrong strip. So the order
rule held and the strip assignment failed: the 600 m margin (`EDGE_M` in `geometry.py`) is too
narrow, at least for an object at 45,000 ft.

**Cause found and fixed the same day.** The edge between two strips was guessed as the middle
of where their 5 km angle grids overlap. ESA's per-pixel map for that scene (the detector
footprint mask) puts the real hand-over about 850 m from the guess: the Gulfstream was on
strip 1, 160 to 220 m from the line, and its red copy would have landed across it. The strip
is now read from that map at every colour copy (`masks` and `strip_at` in `geometry.py`),
fetched from the public Level-1C copy on Google Cloud (`gcp-public-data-sentinel-2`, about
260 KB a scene, kept in `data/meta/detfoo`). Copies on two different strips make the heading
uncertain. The grid guess is only a fallback, with `EDGE_M` widened to 1,500 m.

After relabelling all 254 saved finds (every one got a map): 141 matched records, none
uncertain, headings right on every strip 1 to 12 (6 to 18 aircraft each), median difference
9 degrees. Three records changed from reversed to right: N887MM (51 / 65), EJM75 (14 / 15) and a
second record of TCN751 (31 / 35) that had been marked certain 5 km from the guessed edge, at
a tile corner. So the grid guess could be wrong by kilometres, not just hundreds of metres.
The only ones still roughly opposite are the two wrong names (PDT6104, N5354R).

Every strip from 1 to 12 has now been checked by a known aircraft. Before these two scans,
strips 3 to 9 had not. Many unmatched objects are on strips 2
to 5. The cloud check covers strips 1 to 4.

Known weak points:

- Which strip a find is on now comes from ESA's per-pixel map. If that cannot be fetched the
  5 km grids are used and `strip.source` reads "grid": treat those headings with doubt.
- The hand-over line differs by up to about 60 m between the sharp bands, so a find within a
  copy's length of it can have copies on two strips. Those are marked uncertain.
- Band timings in `spx/config.py` are ESA's published figures (checked 15 December 2026).
  They are averages: about 3% longer at the swath edges, 2% variation along the orbit.
- Heights from copies against reported, on 81 matched aircraft above 5,000 ft: median 0.92,
  middle 80% from 0.63 to 1.09. Earlier small samples ran 4% to 9% high. Not understood yet.

## What is worked out about each find (`spx annotate` redoes it for saved finds)

None of this removes a find. It adds labels.

- **Curved track** (`detect.py`): four copies that miss a straight line but sit on a smooth
  bend. Needs a bend of roughly 150 m/s2 or more to count; gentler bends pass as straight
  and carry a bend figure.
- **Along the track only / hover** (`geometry.py`): no sideways speed, the rest pointing the
  way height pushes. Reads as standing still at a height, OR flying straight along the
  track. AAL533 did exactly that and read as "standing still at 107,000 ft". Never state
  hover as fact.
- **Speed and heading by height** (`motion.py`, worked out when a find is shown, not saved in
  the result). The line through the copies mixes the object's motion with a push that grows
  with height (about 9.5 m/s per km, toward 13 to 18 degrees in the scenes so far), so it is
  only right near the ground. A find with no flight match shows its speed and heading at 0 to
  40,000 ft instead; the measured line stays, marked as such. Checked 26 December 2026 on 119
  tracked aircraft at their reported heights: median heading error above 20,000 ft (43 of
  them) 18 degrees before, 0.7 after. The push comes from each scene's own angle file, so
  latitude needs no rule of its own. A contrail gives the true heading through the air, and
  with the wind aloft that fixes the height too (within about 1,500 ft on four of six tracked
  jets; far off for the two flying within 15 degrees of the push direction). Reading
  contrails is not built in yet.
- **Wind** (`wind.py`): fits or does not fit something drifting with the wind at some
  height. Fits have so far been cirrus scraps, contrail pieces and small clouds.
- **Cloud, most likely** (`annotate.py`, `mark_clouds`; worked out when results are loaded,
  like "seen in two passes", not saved in the result). A find with no flight match is labelled
  cloud when it shows two or more of four signs: it moves with the wind; three or more other
  finds within 60 km in the same pass move the same way (within 12 m/s); its bands already
  overlap as captured (`overlay_before` 0.3 or more: a wide shape barely shifted); its biggest
  copy is 100 pixels or more (the largest matched aircraft is 38; it was 60 at first). Measured 15 December 2026 on
  186 distinct finds: 0 of 102 matched aircraft showed two signs (7 showed one: four land-mode
  jets and two slow light aircraft on the overlap sign, TCN751 on the wind sign), 46 of 84
  unmatched did, 40 of them on 2 December 2026 (measured with the size sign at 60). A cloud find is hidden in the app unless
  "Show cloud" is ticked, and is not compelling unless ticked by hand. It is never removed.
  One sign alone is not enough: a lone thing drifting with the wind could be a balloon.
- **Cloud by hand.** The "Cloud" tick box beside "Compelling" on a find saves your answer in
  `data/compelling/cloud_labels.json` (yes and no, with the signs the rule showed at the
  time). It wins over the rule either way, including on a find with a flight match, and like
  the compelling labels it is tied to a place in a pass and is never discarded. These labels
  are what the rule's cut-offs should be checked against.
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
- **The exception is a pass ticked "Keep"** (the checkbox beside the day on the map, or
  `spx keep --pass "2026-12-08 S2A"`). The mark is saved in `data/kept.json`, and the scan
  pixels of every listed scene of that pass are saved in `data/cache` (about 120 MB a scene).
  A later scan of a kept pass saves its pixels too. Unticking removes the mark only.
- Nothing deletes stored pictures yet, on purpose: map squares in `data/tiles`, scan pixels in
  `data/cache`. See the roadmap.
- **Hand labels win.** Ticking or unticking "Compelling" on a find in the app is saved in
  `data/compelling/labels.json` (yes and no, with what the rules said at the time). A yes
  puts the find in the folder whatever the rules say; a no moves its folder to
  `data/compelling/_unselected/`. Labels are tied to a place in a pass, not a find number,
  so they survive a rescan. These labels are the start of a training set: do not discard them.
- What counts as compelling is one function, `compelling.reasons`: no flight match, not
  drifting with the wind, and fast, curved, hot, cold, still or seen twice. The labels are
  expected to change as we go.

## Choosing what is on show in the app

One choice, in the left panel, drives both the list and the map: **When** (year, month, day,
and an optional "to" day for a run of days; each can be "all") and **Where** (one of the
satellite's tiles, or all). The boxes list only what has scenes. A "scene" is what you get by
narrowing to one day and one tile; there is no separate scene picker any more (it conflicted
with the date picker that used to sit on the map). The picture is always of one pass, named
at the top left of the map; finds and outlines from the other chosen passes are drawn faint,
and `,` and `.` step through the chosen passes.

## Search areas

Built-in areas are the `AOIS` list in `spx/config.py`. Areas drawn in the app ("Draw a new
search area", then drag a box on the map and name it) are saved in `data/areas.json` and
added to `AOIS` when the program starts. A drawn area cannot take a built-in name. There is
no way to remove one in the app yet; delete its entry from `data/areas.json` by hand.

## What the sea search can and cannot catch (planted-object benchmark)

`bench/inject.py` plants 4,832 synthetic objects into four kept W-72 scenes (three calm, one
rough) and `bench/analyse.py` counts what the search recovers. Run both after any change to
`detect.py`; results go in `data/bench/`, with the 15 December 2026 runs kept beside them
(`before`, `fast`). A planted round spot on open water is the easy case: read the figures as
close to a best case.

As it stands (16 December 2026), calm sea, object 15 times the noise or brighter:
100 to 3,900 m/s all recovered, speed within about 1% and heading within 3 degrees. At 10
times the noise the ordinary search recovers about 80% up to 800 m/s. A single-pixel object
needs about 15 (ordinary) or 20 (fast) times the noise. No false finds in any run.

Three things were changed on the strength of it (15 and 16 December 2026):

- **Rebuild check** (`overlay_match`): each copy is read from where it is. Before, the patch
  could leave the red copy out, which lost objects above about 2,500 m/s flying near a pixel
  axis and three-copy finds with blue missing.
- **Far search** (`far_search`): accepts three copies on a straight line (any colour missing),
  and all four on a smooth bend up to `FAR_BEND` (500 m/s2). Before, 1,000 m/s with a copy
  missing was 0 of 24 and 2,000 m/s bending at 150 m/s2 was 0 of 24; both are now 24 of 24.
- **Rough-sea search** (`clutter_search`, finds marked `clutter`): on a sea full of whitecaps
  the grouping threw every clump out, object included, so the rough scene (7 November 2026,
  T18SWG, about 8,000 specks per colour in 900 km2) recovered 0 to 12% at 100 to 340 m/s at
  any brightness. Sets the grouping rejects are now looked at again: white spots (two or more
  other colours on top) are set aside, the four-copy pattern is looked for directly, and each
  copy must be bright in its own colour only (`purity`, as on land). The rough scene now
  recovers 75 to 100% at 12 times the noise or brighter, with no false finds.

On 16 kept real W-72 scenes the old and new search agree on all 34 earlier finds, and the
rough-sea search adds 7. Looked at one by one: a pair of untracked objects flying side by side
120 m apart (28 October 2026, 36.658, -75.691, 202 and 208 m/s on 302, nearest tracked
aircraft 28 km), which the grouping had thrown out because eight copies in one set cannot be
one object; one faint untracked object (23 October 2026, 36.552, -74.677, 197 m/s on 320);
and four scraps of the 13 October 2026 cloud field, of the kind the cloud label hides. So the
second look also recovers objects flying close together, on calm water too.

The settings fingerprint was NOT changed by these, so scenes searched before 16 December 2026
are not redone unless asked (`spx scan --aoi <area> --redo`). `versions.code` in each result
says which commit searched it.

Still open: a fast object with a copy missing that also bends; anything over about 3,980 m/s
(`far_radius`); the rough-sea search needs all four copies.

## Roadmap

- **Delete stored pictures of empty scenes** (asked for 15 December 2026, not built yet, to
  build trust first). The idea: remove map squares and scan pixels for scenes with no finds,
  since they can always be fetched again from the cloud. It must never touch a pass ticked
  "Keep", the crops around finds, or anything in `data/compelling`. Ask before building it.

## Land mode (`ground=True` in `detect.py`)

It is a toggle: "Search over land" in the app, `--land` / `--sea` on `spx scan`. `LAND_AOIS`
only sets where the toggle starts for each area. A scene searched the other way from its
area's usual setting is saved beside the usual result (`<scene>__<area>__land` or `__sea`),
never over it. Do not change the sea settings (`DetectConfig`) while tuning land mode: the
land settings are the `LAND_*` constants in `detect.py`.

Tuning set (11 December 2026): 16 clear land scenes in Illinois, Georgia, New Mexico and
Pennsylvania, 63 tracked aircraft. Scenes are in `data/cache` as `*__tune-*`, the lists in
`data/land_tuning/`. With `LAND_Z = 4` and `LAND_PURITY = 0.6`: about 22 of 26 jets (250 kt or
more) found, 7 of 37 light aircraft, 2 finds with nobody tracked there (both with a faintest
copy near the threshold). At `LAND_Z = 5`: 20 jets, 4 light, none unexplained. Every find with
purity 0.72 or more at `LAND_Z = 5` was a tracked aircraft; nothing untracked scored above 0.55.
Slow aircraft whose copies overlap fail the purity check (N8578J, N7042A): that is the open gap.

The spot at 39.6813, -105.1431 on the Red Rocks pass (once a candidate) was checked against
five other passes: its bright blue-white spots are in the same pixels on 31 July 2026, so they
are fixed to the ground. A small red-only patch beside it is on 5 August only, with no blue or
green partner within 1 km. Pictures in `data/land_tuning/`.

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

## Ground-subtraction search (`--subtract`, `spx/ground.py`)

An extra search for land mode, off unless asked for: `spx scan --aoi <area> --land --subtract`.
It takes away what the same ground looked like on up to four clear days within 75 days, then
looks for blue, green, red and near-infrared copies in line, brighter OR darker than the
ground. Its finds are added to the normal land finds and marked `subtracted`; the normal finds
are the same with or without it. The app shows them but has no button for it yet.

- Built 27 December 2026 because the normal land search only sees bright spots. It missed two
  fast jets that radar put just west of Luke on 13 April 2026 (FAA report FY26_Q3:r65). This
  search finds both.
- **A dark find is most likely a shadow** (`dark`). The Luke pair are almost certainly the
  jets' shadows: dark in every colour, and off the radar track on the side away from the sun.
  A shadow has no height push, so its measured speed and heading are right as they stand, and
  the by-height table is left out. When the aircraft itself is found too, the gap between the
  two gives its height: 1,235 m for a jet over Los Angeles on 22 August 2018, with the shadow
  within 2 degrees of where the sun puts it. That sum is done by hand, not in the code.
- Tested on 13 windows (20,000 km2, Denver on 5 August 2026 and west Arizona on 13 April 2026)
  with 79 tracked aircraft faster than 35 m/s: this search found 30, the normal one 21, both
  together 31. The cut-offs were set on these same windows, so read that as a best case.
- It also gave 97 finds there with no tracked aircraft matched, 41 of them dark. Some are plainly
  aircraft or shadows the match missed, some are cloud edges, some are chance. Look before
  trusting one, above all in cloud: cloud edges are its main false find.
- Only visible and near-infrared choose the finds (Dave's rule, 27 December 2026: no clean-up of
  the heat bands with other days). The heat reading is the usual one. Over cities it often lands
  on a roof; a `heat_doubtful` reading is no reading.
- It needs at least two clear days; with fewer it adds nothing and `subtracted_days` is empty.
  Reading them makes a scan slower: about 25 s for a 16 km box, 2 minutes for 45 km. A whole
  tile has not been tried and would need roughly 9 GB of memory.

## Checking CADORS reports against flight history (`spx reports`, `spx/reports.py`)

Reads the High and Moderate object reports out of the CADORS map page
(`../cadors-map-site/public/index.html`, or `--site`) and asks whether a tracked aircraft was
there. Separate from the satellite search; it changes no rating and no find. The table goes in
`data/reports/<day>.csv`.

- Three results: "aircraft nearby", "no tracked aircraft fits", "cannot be tested". The first
  does not say the aircraft was the object. The last is used whenever nothing shows that an
  aircraft would have been seen, when the place is a guess, or when the nearby aircraft may be
  the one that made the report. Never read it as "nobody was there".
- Distances are measured from the reporting flight when it is in the history, found by callsign
  or by the fixed address of a Canadian registration. Otherwise from the marker.
- The cut-offs (20 km, 2,000 ft, 5 minutes; 60 km for lights) are choices, not measured.
- History starts between 24 and 27 January 2023. Northern Canada, Labrador and the open
  Atlantic are mostly empty.
- adsb.lol is not asked by this command: on 26 December 2026 it refused automated downloads
  from a cloud machine and pointed to a key (adsb.lol/request). The satellite search still
  tries it first.

## Naming the jet behind an FAA report (`spx jets`, `spx/jets.py`)

`spx jets reports.csv --out named.csv` takes reports with id, utc, lat, lon, pos_km, altitude_ft
and text. It finds which tracked aircraft passed the place at the reported height and heading (15
minutes before to 30 after the logged time), then which of those was seen low at the far airport of
the stated route. The output feeds `spx match`. It changes a time only when the result is "named",
keeps the logged time in `logged_utc`, and drops nothing.

- Measured 27 December 2026 on 91 FAA reports since 2023 (near a satellite pass, or several jets
  reporting one object). Of 67 that give a route, 24 were named and 6 are "likely".
- **FAA times are mostly good.** Half of the 24 were within a minute and 18 within 6. Five were 9.5
  to 21 minutes out: four of them are the Chicago group of 21 April 2026.
- Control: the same reports given a wrong airport at a similar distance. 9 of 123 were still
  named and 11 "likely". So perhaps one name in five is chance; a correction over 10 minutes is
  flagged for checking.
- Aircraft type is not in the history. Only clear mismatches with the callsign are ruled out.
- Each report needs about four to six history files of 26 MB from a volunteer site. Run it on
  chosen reports, not on the whole FAA list.

## Other things to know

- Flight history is tried from adsb.lol, airplanes.live and adsb.fi in turn; any one can
  refuse a file. A find whose lookup failed shows "Not checked", not "Unidentified".
- Scans started before 10 December 2026 used the finder without the curved-track search.
- The W-72 box in `spx/config.py` is approximate, drawn from memory.
- The front page (`README.md`) is deliberately simple. Do not rewrite it for small changes.
