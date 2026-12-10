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

Known so far (19 scenes, July-August 2025): one clear airliner; small clouds and sun glint
also show colour copies and are the main false finds. Band timings in `config.py` are
approximate, and apparent speed mixes real speed with height.
