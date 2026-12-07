# viz_plotly: interactive globe of a Monte Carlo batch

An optional, self-contained visualization. It imports the simulation
(`monte_carlo`, `risk`, `geo`, `reentry`, `targeting`, and `failure_modes` with
`--failures`), but nothing outside this folder imports it.

## Use

```
pip install -r viz_plotly/requirements.txt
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

## Remove

Delete this folder. Nothing else refers to it. `plotly` is listed only in
`viz_plotly/requirements.txt`, so uninstall it separately if you want
(`pip uninstall plotly`).
