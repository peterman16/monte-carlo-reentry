"""Chart of E_c given breakup against time, from the sweep the Cesium page draws.

Self-contained and optional, like the rest of viz_cesium/: it reads
web/sweep_data.js (from export_sweep.py) and imports nothing from the simulation.
Each dot is the E_c given a breakup at that instant, from the sweep's dispersed
flights; the line is a moving average, since one instant has few flights.
Styled to match the video: the same dark background and debris orange.

Run from the project root, after export_sweep.py:
    python viz_cesium/risk_chart.py               writes viz_cesium/out/ec_given_breakup.png
    python viz_cesium/risk_chart.py --out FILE
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "web" / "sweep_data.js"
OUT_PATH = HERE / "out" / "ec_given_breakup.png"
WINDOW = 15  # breakup times in the moving average (about 1.6 min of the default 200)

SURFACE, INK, INK_2, GRID = "#0b0e14", "#e8e8e8", "#9aa0aa", "#262b35"
ORANGE = "#e76624"  # dark-mode orange; at least 3:1 against SURFACE


def load_sweep(path: Path) -> dict:
    """The SWEEP object from sweep_data.js (window.SWEEP = {...};)."""
    text = path.read_text(encoding="utf-8")
    return json.loads(text[text.index("{"):text.rindex("}") + 1])


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    """Centered moving average; near the ends it averages the values that exist."""
    kernel = np.ones(window)
    return np.convolve(values, kernel, "same") / np.convolve(np.ones_like(values), kernel, "same")


def draw(sweep: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    meta, frames = sweep["meta"], sweep["frames"]
    t_min = np.array([frame["t"] for frame in frames]) / 60
    ec = np.array([frame["ec"] for frame in frames])
    smooth = moving_average(ec, min(WINDOW, len(ec)))
    exponent = math.floor(math.log10(ec.max())) if ec.max() > 0 else 0
    scale = 10.0 ** exponent
    y_top = 1.1 * max(ec.max(), 1e-30) / scale

    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 15})
    fig, ax = plt.subplots(figsize=(16, 9), dpi=100)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    fig.subplots_adjust(left=0.085, right=0.955, top=0.78, bottom=0.14)

    ax.scatter(t_min, ec / scale, s=64, color=ORANGE, alpha=0.40, linewidths=0, zorder=2)
    ax.plot(t_min, smooth / scale, color=ORANGE, linewidth=3, zorder=3, solid_capstyle="round")
    ax.set_xlim(0, t_min[-1] * 1.03)
    ax.set_ylim(0, y_top)
    ax.set_xlabel("Minutes after the reentry burn", color=INK_2, labelpad=10)
    ax.set_ylabel(f"Expected casualties given breakup (× 10$^{{{exponent}}}$)", color=INK_2, labelpad=12)
    ax.tick_params(colors=INK_2, length=0, pad=8)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)

    # Direct labels at both ends, with the size of the debris footprint there.
    first, last = frames[0], frames[-1]
    i_early = min(12, len(frames) - 1)
    line = dict(arrowstyle="-", color=INK_2, linewidth=1)
    if first["axes_km"]:
        ax.annotate(f"Early breakup: debris spread over\n{first['axes_km'][0]:,} × {first['axes_km'][1]:,} km",
                    xy=(t_min[i_early], smooth[i_early] / scale), xytext=(0.03 * t_min[-1], 0.18 * y_top),
                    color=INK, fontsize=15, arrowprops=line)
    if last["axes_km"]:
        hits = "no populated hits" if last["ec"] == 0 else f"E_c {last['ec']:.1e}"
        ax.annotate(f"Natural breakup at ~80 km:\n{last['axes_km'][0]:,} × {last['axes_km'][1]:,} km, {hits}",
                    xy=(t_min[-1], last["ec"] / scale), xytext=(0.62 * t_min[-1], 0.45 * y_top),
                    color=INK, fontsize=15, arrowprops=line)

    fig.text(0.085, 0.915, "Casualty risk if the vehicle broke up now", color=INK, fontsize=28,
             fontweight="semibold")
    fig.text(0.085, 0.855, f"Each dot: {meta['n_flights']} dispersed flights broken up at that instant, scored "
             f"against world population. Line: moving average of {min(WINDOW, len(ec))} instants.",
             color=INK_2, fontsize=15)
    impact = meta["impact"]
    fig.text(0.085, 0.035, f"{meta['altitude_orbit'] / 1e3:.0f} km orbit, {meta['dvmag_burn']:.0f} m/s deorbit burn, "
             f"aim point {impact['lat']:.1f}°, {impact['lon']:.1f}°. Illustrative fragment catalog: "
             "a learning project, not a real vehicle.", color=INK_2, fontsize=12)

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DATA_PATH, help=f"sweep data (default {DATA_PATH})")
    parser.add_argument("--out", type=Path, default=OUT_PATH, help=f"image to write (default {OUT_PATH})")
    args = parser.parse_args(argv)
    if not args.data.exists():
        print(f"No {args.data}: run viz_cesium/export_sweep.py first")
        return 1
    draw(load_sweep(args.data), args.out)
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
