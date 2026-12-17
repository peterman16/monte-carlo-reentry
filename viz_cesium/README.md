# viz_cesium: CesiumJS animation of the breakup sweep

An optional, self-contained web page for a website or a talk. It imports the
`reentry_mc` package, but nothing outside this folder imports it. It doesn't need
`viz_plotly/` either: the scenario constants are copied on purpose.

Two synced views of one reentry:

- **Following the vehicle**: the camera tracks the spacecraft along the nominal trajectory.
- **Over the landing zone**: a fixed camera on the danger area.

Both views show, for "the vehicle breaks up right now", where the hazardous debris
of 30 dispersed flights would land (orange) and the ellipse holding 97% of it
(red). The ellipse morphs smoothly between the 200 computed breakup times. The
last stage is the natural breakup from heating at 72–84 km.

## Use

```
python viz_cesium/export_sweep.py                   # writes viz_cesium/web/sweep_data.js (~4 min)
python -m http.server 8766 --directory viz_cesium/web
```

Then open http://localhost:8766. Press ▶ on the left view and drag the timeline to scrub.
`--frames`, `--n`, `--target LAT LON`, `--dvmag` and `--epoch UTC` change the export;
`--frames 60 --n 10` gives a quick look.

The vehicle stops at its natural breakup, about 78 km up. The model assumes the
vehicle isn't built to survive reentry, so heating breaks it apart at 72–84 km. This
breakup band is illustrative, set in `debris.py`. From then on only its pieces fall,
and the sweep of "what if it broke up earlier" ends there too.

## Sunlight

Both views are lit by the Sun at the flight's real UTC time. The button at the top
right turns this off. With the default burn epoch (2026-12-02 00:00 UTC), the vehicle
flies from dusk over the Gulf into night over the Atlantic. Pick another time with
`--epoch`, for example `--epoch 2026-12-02T15:00:00` for a late-morning reentry. The target
is reached at any epoch, because the export re-aims the burn.

## Cesium ion token (optional)

Without a token the page uses the NaturalEarthII imagery shipped with Cesium. With a
free token from https://ion.cesium.com/tokens it uses:
- Bing satellite imagery
- Cesium World Terrain
- city lights (NASA Black Marble) on the night side, if your ion account has the
  "Earth at Night" asset (ID 3812). Add it to your account from ion's Asset Depot.
  Without it the page skips the city lights.

To add a token, copy `web/config.example.js` to `web/config.js` and paste the token in.
Paste it into `config.js`, not into `config.example.js`: the example is committed,
and `config.js` is gitignored. A token in a web page is public, so for a website make a
token restricted to that site's URL.

For a website, upload the files in `web/`: `index.html`, `app.js`, `style.css`,
`record.js`, the generated `sweep_data.js`, and `config.js` if you use a token. CesiumJS 1.148.1
loads from Cesium's CDN.

The default scenario:
- a 200 m/s burn from a 400 km orbit (twice the `reentry.py` default, for a shorter debris tail)
- arriving on the ascending pass from the Gulf of Mexico
- landing at 31.4°N, 76.4°W: 500 km off St. Augustine, as close to Florida as the
  natural-breakup ellipse allows. Its uprange tip stays about 50 km off the coast.

The model's latitudes are geocentric on a sphere, and Cesium draws them as geodetic
on WGS-84. That puts everything up to about 20 km off the imagery, by the same
amount for every object.

## Video

`record_video.py` records both views and the header as a 1920×1080 H.264 MP4:

```
python -m pip install imageio-ffmpeg                 # once: bundles ffmpeg
python viz_cesium/record_video.py                    # serves the page on port 8770
```

Then open the URL it prints, in Chrome or Edge. By default that's
http://localhost:8770/?record=0.5&fps=30&speed=20&hold=3, which records the second
half of the animation at 30 fps and 20× speed. It stops 3 s after the breakup,
since nothing moves after that.

How it works:
- The page steps the clock one frame at a time and waits for the imagery and terrain to load.
- It draws both views into one picture and posts the raw pixels to the script, which pipes them into ffmpeg.
- The second half takes about 6 minutes and writes `out/breakup_sweep.mp4` (about 44 s of video, 11 MB; gitignored).
- Keep the tab visible while it records: browsers slow down background tabs.

`--from 0` records the whole flight, `--fps` and `--speed` change the pacing, and
`--hold` sets how long the video lingers after the breakup. The
page reads the same settings from its URL, so change the URL to match. The script
exits when the video is written.

## Risk chart

`risk_chart.py` draws the E_c given breakup against time from the same
`web/sweep_data.js`, styled like the video:

```
python viz_cesium/risk_chart.py                      # writes out/ec_given_breakup.png
```

Each dot is one breakup time (its dispersed flights scored against population);
the line is a moving average, since one time has few flights.

## Remove

Delete this folder and its entry in `testpaths` in `pyproject.toml`.
