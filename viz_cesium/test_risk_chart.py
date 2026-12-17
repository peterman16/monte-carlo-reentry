"""Tests for viz_cesium/risk_chart.py: the E_c-against-time chart."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from risk_chart import load_sweep, main, moving_average  # noqa: E402


def test_moving_average_averages_only_the_values_that_exist_at_the_ends():
    np.testing.assert_allclose(moving_average(np.array([3.0, 0.0, 0.0, 0.0, 6.0]), 3), [1.5, 1.0, 0.0, 2.0, 3.0])


def fake_sweep(path):
    frames = [{"t": 60.0 * k, "ec": ec, "axes_km": [3000 - 500 * k, 80 - 10 * k]}
              for k, ec in enumerate([1.5e-4, 1.2e-4, 4e-5, 0.0])]
    meta = {"n_flights": 30, "altitude_orbit": 400e3, "dvmag_burn": 200.0, "impact": {"lat": 31.4, "lon": -76.4}}
    path.write_text("window.SWEEP = " + json.dumps({"meta": meta, "frames": frames}) + ";\n", encoding="utf-8")


def test_load_sweep_reads_the_object_the_page_loads(tmp_path):
    fake_sweep(tmp_path / "sweep_data.js")
    sweep = load_sweep(tmp_path / "sweep_data.js")
    assert [frame["ec"] for frame in sweep["frames"]] == [1.5e-4, 1.2e-4, 4e-5, 0.0]


def test_chart_is_written(tmp_path):
    pytest.importorskip("matplotlib")
    fake_sweep(tmp_path / "sweep_data.js")
    out = tmp_path / "chart.png"
    assert main(["--data", str(tmp_path / "sweep_data.js"), "--out", str(out)]) == 0
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_missing_data_says_what_to_run(tmp_path, capsys):
    assert main(["--data", str(tmp_path / "none.js")]) == 1
    assert "export_sweep.py" in capsys.readouterr().out
