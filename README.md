# Parallax

Finds things in the air in Sentinel-2 satellite pictures off Virginia Beach, using the
colour-copy effect: each band is sensed a fraction of a second apart, so anything fast or
high shows up as separate red, green and blue copies. The finder picks out those copies,
moves them back on top of each other to rebuild the object, and measures its apparent
speed and heading. Aircraft first; then whatever else shows the effect.

```bash
uv sync
uv run spx app                                  # the desktop app
uv run spx search --start 2025-07-01 --end 2025-09-01 --max-cloud 15
uv run spx scan                                 # about 30 s a scene; add --cache when tuning
uv run --group dev pytest
```

- `spx/detect.py` the finder (numpy/scipy only, no I/O)
- `spx/scan.py` reads just the area's pixel window from the public cloud files, saves finds
- `spx/render.py` as-captured and rebuilt pictures
- `spx/app.py` the desktop app (Qt)
- `spx/synth.py` plants a synthetic object with a known speed, for tests
- `data/` scenes list, finds, cache. Not in git.

Data: Sentinel-2 Collection 1 L2A from Element 84 Earth Search (public, no account).

How false finds are kept out:

- A scene is skipped when more than 10% of the scanned window is cloud (measured in the
  window; the catalogue's figure is for the whole 110 km tile).
- Brightness is judged against the noise of the surrounding 640 m, so glint and rough water
  do not throw up spots.
- The copies must match each other once laid on top of each other, and match better than
  they did as captured.
- With one band missing, every remaining copy must be strong.

Known so far (19 scenes, July-August 2025; 16 scanned, 3 skipped for cloud): three finds.
One airliner on 25 July, and a pair of small objects 700 m apart on 29 August, both heading
west at about 135 m/s apparent. Planted synthetic objects at 15 times the noise are found
57 times in 60. Band timings in `config.py` are approximate, and apparent speed mixes real
speed with height.
