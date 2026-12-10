# Parallax

**Finding aircraft, and things that are not aircraft, in free satellite pictures of the sea
off Virginia Beach, from the colour fringes they leave behind.**

The Sentinel-2 satellites do not take a colour photo in one go. They record blue, then
near-infrared, then green, then red, each a fraction of a second after the last. The sea
surface lines up perfectly in all four. Anything fast or high does not: it shows up as a
separate red copy, green copy and blue copy, a few pixels apart.

Parallax hunts for those copies, lays them back on top of each other to rebuild the object,
and measures its speed and heading from how far apart they landed. Then it checks public
flight-tracking history to see whether a known aircraft was there.

## A detection that matches a flight

![American Airlines 787 detected off Virginia Beach](docs/aal787.png)

**American Airlines flight 787**, a Boeing 777-200ER (N782AN), 16 km off the Virginia Beach
oceanfront on 25 July 2025.

| | Speed | Heading | Height |
|---|---|---|---|
| Measured from the colour copies | **239 m/s (465 kt)** | 291° | 32,800 ft |
| Reported by the aircraft itself | 244 m/s (474 kt) | 268° | 30,000 ft |

The orange frame on the map is the aircraft exactly as the satellite captured it: a red
copy, a green copy and a blue copy, 240 m end to end, in a true-colour picture of the sea.
Bottom left is the same thing enlarged. Beside it is the aircraft rebuilt, with the three
copies laid back on top of each other: one white aircraft shape.

The two speeds agree to within 2%. The headings differ because height also pushes the
copies apart, along the satellite's direction of travel. That is useful: knowing the
aircraft's real speed and direction, the leftover push gives its height from the picture
alone. It comes out at 32,800 ft against 30,000 ft reported.

A second airliner checks out the same way: **American Airlines 1738**, a Boeing 737-800
(N831NN), 84 km south-south-east of Virginia Beach on 17 August 2025. Measured 206 m/s and
36,700 ft; reported 247 m/s and 35,250 ft. (Its measured speed is lower because it was
flying against the height push.)

## A detection that matches nothing

![Unidentified object detected 57 km off Virginia Beach](docs/unidentified.png)

**Two objects, 700 m apart, 57 km east-south-east of Virginia Beach** on 29 August 2025,
both heading west. And a second pair on 25 July 2025, 3.6 km apart and about 70 km
north-east of Virginia Beach, both heading east.

| Date | | Speed | Heading | Nearest tracked aircraft |
|---|---|---|---|---|
| 29 Aug | Object 1 (pictured) | **138 m/s (268 kt)** | 265° | 46 km |
| 29 Aug | Object 2 | **130 m/s (253 kt)** | 268° | 45 km |
| 25 Jul | Object 1 | **265 m/s (515 kt)** | 79° | 49 km |
| 25 Jul | Object 2 | **260 m/s (505 kt)** | 93° | 49 km |

No aircraft was broadcasting its position anywhere near them, although 60 to 90 others were
being tracked in the region at those moments, low and slow ones included. Each object is
only a few pixels across, clean in all four bands. Their height is unknown, so these speeds
are apparent: part of each could be height.

What this does and does not show: real things were in the air, moving in pairs, and not
announcing themselves. The area is next to the Navy's W-72 training range, and military
aircraft often fly without broadcasting, so jets in formation is the ordinary
explanation. Nothing here rules that in or out.

## What has been scanned

As of 10 December 2026, for July and August 2025: 19 scenes of the coastal box (the beach
out to about 50 km) and 37 scenes of a wider box over the offshore training area. Six were
skipped for cloud. The rest gave six objects: the two airliners and the two pairs above.

## How it works

1. **Find scenes.** Search the public Sentinel-2 catalogue for clear passes over the area.
2. **Read only what is needed.** Pull the pixels for the search box straight from the
   cloud-hosted files; no whole-scene downloads, no account.
3. **Find bright spots in each band**, judged against the roughness of the sea around them,
   so sun glint and whitecaps do not count.
4. **Group spots across bands** that sit on a straight line in the order the bands were
   recorded. Ships and boats, whose copies coincide, are set aside.
5. **Rebuild.** Move each band back along the measured offset. A real object gets sharper
   when its copies are overlaid; a wave or cloud edge gets worse, and is dropped.
6. **Follow the line outward** for very fast objects, whose copies can land kilometres apart.
7. **Get the direction right.** The satellite's camera is twelve strips side by side, and
   alternate strips record the bands in opposite order. The scene's geometry file says which
   strip a find is on, so its heading can be turned round where needed.
8. **Look up the flight.** Name the aircraft from public tracking history, or record how far
   away the nearest tracked aircraft was.

## Running it

```bash
uv sync
uv run spx app                                   # the desktop app
uv run spx search --start 2025-07-01 --end 2025-09-01 --max-cloud 15
uv run spx scan                                  # about 30 s a scene; add --cache when tuning
uv run --group dev pytest
```

In the app's map: drag to move, wheel to zoom, arrow keys jump a screen, `,` and `.` step
between satellite passes, `F` switches the selected find's frame between rebuilt and as
captured.

## Limits

- **Speed is apparent.** Real speed and height both spread the copies apart, and one pass
  cannot separate them. Speed across the satellite's track is real; speed along it is mixed
  with height, at about 9.6 m/s per kilometre. With a flight match the two can be split,
  which is how the heights above were worked out.
- **Heights run a little high** (4% and 9% on the two airliners). Aircraft report pressure
  altitude, which reads low in warm air, and the band timings are not yet calibrated.
- **Small things are dots.** Pixels are 10 m. An airliner has a shape; a fighter-sized
  object is a few pixels; anything smaller is one bright pixel with a speed.
- **One look every few days**, mid-morning local time, and only when it is clear.
- **Faint objects are missed.** Planted test objects at 15 times the sea noise are found
  57 times in 60; at 10 times, 42 in 60.
- **No flight match is not proof of anything.** Tracking history only holds aircraft that
  broadcast and were heard.
- A find within about 600 m of a strip edge gets both possible headings.

## Layout

- `spx/detect.py` the finder (numpy and scipy only, no I/O)
- `spx/scan.py` reads the search box from the cloud files and saves finds
- `spx/adsb.py` flight lookup from adsb.lol history files
- `spx/geometry.py` sensor strip, corrected heading and height check from the scene's
  geometry file
- `spx/render.py` as-captured and rebuilt pictures
- `spx/app.py`, `spx/mapview.py`, `spx/tiles.py` the desktop app and its map
- `spx/synth.py` plants synthetic objects with a known speed, for tests
- `data/` scenes, finds, caches. Not in git.

## Data and credits

Contains modified Copernicus Sentinel data (2025), read from Element 84's Earth Search.
Flight history from [adsb.lol](https://adsb.lol) (ODbL). Aircraft details from hexdb.io.
Street map © OpenStreetMap contributors.
