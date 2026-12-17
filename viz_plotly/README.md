# viz_plotly: interactive globe of a Monte Carlo batch

An optional, self-contained visualization. It imports the `reentry_mc` package
(`monte_carlo`, `risk`, `geo`, `reentry`, `targeting`, and `failure_modes` with
`--failures`), but nothing outside this folder imports it.

## Use

```
pip install -e ".[viz]"                         # once, from the repo root
python viz_plotly/globe.py                       # nominal batch at Point Nemo
python viz_plotly/globe.py --failures            # add the step 3b failure modes
python viz_plotly/globe.py --target 28.5 -81.4 --n 500 --trajectories 50
```

It writes `viz_plotly/out/globe.html` (gitignored): one page with

1. **Impacts on the globe**: an orthographic map you can spin, with impacts colored by
   outcome, sample ground tracks, the 97% containment region and the nominal impact.
   Hover an impact for its sampled inputs.
2. **Trajectories**: a 3D Earth with sample runs from burn to ground, drawn to scale
   (`--exaggeration 5` stretches altitude if you want the descent more visible). Every
   impact is plotted but only `--trajectories` runs per outcome are drawn, so most
   impact points have no trajectory leading to them.

The page inlines plotly.js (about 4.5 MB) so it works offline and can be hosted as a
static file; with `--failures --n 200` the whole page is about 8 MB. `--cdn` loads
plotly.js from the web instead (about 3 MB, almost all data). Drawn trajectories are
thinned to `MAX_POINTS` samples and coordinates rounded to about 100 m to keep it small.
For a report, use the camera icon on each figure to save a PNG.

Trajectories aren't stored by the batch: the sample runs are re-simulated. Run k of
a batch draws only from stream k of `SeedSequence(seed).spawn(n)`, so replaying run k
reproduces it exactly (tested in `test_globe.py`).

## Breakup sweep animation

```
python viz_plotly/breakup_sweep.py                   # 200 m/s burn, landing off Florida
python viz_plotly/breakup_sweep.py --target 32 -74.5 --dvmag 200 --frames 48 --n 30
```

It writes `viz_plotly/out/breakup_sweep.html` (about 6 MB, about 50 s to make).
Each frame is one instant of the nominal reentry, showing:
- the vehicle and the track it has flown
- where the hazardous debris of `--n` dispersed flights would land if it broke up right then (`breakup.run_sweep`)
- the 97% ellipse of that debris, and E_c given a breakup then

The last frame is the natural breakup at 72–84 km. Press Play or drag the slider.

The scenario arrives on the ascending pass from the Gulf of Mexico
(`targeting.target_params(..., ascending=True)`). The default 200 m/s burn is twice
the `reentry.py` default: the entry is steeper, so the debris tail is about 440 km
instead of 1,400 km. The aim point (32°N, 74.5°W) is 370–690 km from the nearest coasts, so the
natural-breakup debris stays at sea.

## Remove

Delete this folder and its entry in `testpaths` in `pyproject.toml`. `plotly` is
in the `viz` extra there too; uninstall it separately if you want
(`pip uninstall plotly`).
