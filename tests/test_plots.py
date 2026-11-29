import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from brent import paths, plots


def test_save_fig_writes_png_at_150_dpi(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "FIGURES", tmp_path)
    plots.setup_style()
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.plot([0, 1], [0, 1])
    out = plots.save_fig(fig, "toy")
    assert out == tmp_path / "toy.png" and out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    from PIL import Image
    assert [round(v) for v in Image.open(out).info["dpi"]] == [150, 150]   # saved at 150 dpi (margins trimmed)


# ---- Plan 3 Task 3: palette, shading, figure builders -------------------------------
import numpy as np
import pandas as pd

from brent import config as C


def _toy_tbl(ids, oos=True):
    """Hand-built long event table with the events.event_table columns (+ actual, var_fc)."""
    rows = []
    for i, ev in enumerate(ids):
        for k in range(-4, 5):
            for m in ("M1", "M2", "M3", "HARX_C_log", "GARCHX_CO", "HAR_h"):
                ms = m in ("M1", "M2", "M3")
                rows.append(dict(event_id=ev, k=k, model=m, holdout=(ev == "hormuz_2026"),
                                 filt_P_H=0.3 + 0.05 * k if ms else np.nan,
                                 oos_pi_H=0.4 if (oos and ms) else np.nan,
                                 qlike=0.5 if oos else np.nan, actual=10.0 + k,
                                 var_fc=9.0 if oos else np.nan, iran_conflict=-4.0, iran_coop=-4.5))
    return pd.DataFrame(rows)


def test_palette_covers_every_model_and_extra_models_are_dashed_base_color():
    for m in ("M1", "M2", "M3", "M3tone", *C.BENCHMARKS_MAIN):
        assert "color" in plots.style_for(m)
    assert plots.style_for("N")["color"] != plots.style_for("H")["color"]
    assert plots.style_for("HARX_CI")["color"] == plots.style_for("HAR_h")["color"]
    assert plots.style_for("HARX_CI")["linestyle"] == "--"
    assert plots.style_for("GARCHX_C")["color"] == plots.style_for("GARCH_t")["color"]
    assert plots.style_for("M3tone")["color"] != plots.style_for("M3")["color"]
    assert plots.style_for("nonsense")["color"] == "grey"


def test_shade_events_skips_out_of_range_and_maps_weekends():
    fig, ax = plt.subplots()
    dates = pd.date_range("2019-01-04", "2019-12-27", freq="W-FRI")
    ax.plot(dates, np.zeros(len(dates)))
    plots.shade_events(ax, C.EVENTS, dates)
    assert len(ax.patches) == 2          # tankers_2019 (Jun 13) and abqaiq_2019 (Sat Sep 14 -> week of Sep 20)


def test_mark_split_only_when_in_range():
    fig, ax = plt.subplots()
    ax.plot(pd.date_range("2025-12-05", periods=5, freq="W-FRI"), np.arange(5))
    plots.mark_split(ax)
    assert len(ax.lines) == 2
    fig, ax = plt.subplots()
    ax.plot(pd.date_range("2019-01-04", periods=5, freq="W-FRI"), np.arange(5))
    plots.mark_split(ax)
    assert len(ax.lines) == 1


def test_cumloss_and_reliability_and_acf_build():
    d = pd.Series(np.arange(5.0), index=pd.date_range("2025-12-05", periods=5, freq="W-FRI"))
    assert plots.cumloss_plot(d.cumsum(), C.EVENTS, "t", "y") is not None
    tab = pd.DataFrame({"bin": [0, 1, 9], "p_mean": [0.1, np.nan, 0.9], "freq": [0.0, np.nan, 1.0], "n": [1, 0, 2]})
    assert plots.reliability_plot(tab, "t") is not None       # empty bin skipped
    assert plots.acf_plot({"M3": np.random.default_rng(405).standard_normal(100)}) is not None
    assert plots.placebo_hist({"in-sample": (np.arange(10.0), 12.0)}, "LR") is not None
    a = pd.Series(np.ones(5), index=d.index)
    assert plots.forecast_vs_actual(a, {"M2": a, "HARX_C": a}, C.EVENTS, "t", "y") is not None


def test_event_window_plot_without_oos_rows_does_not_raise():      # Review focus 4
    fig = plots.event_window_plot("hormuz_2011", _toy_tbl(["hormuz_2011"], oos=False))
    assert len(fig.axes) >= 5
    assert any(plots.NO_OOS_NOTE in t.get_text() for t in fig.axes[1].texts)


def test_event_window_plot_with_oos_rows():
    assert len(plots.event_window_plot("abqaiq_2019", _toy_tbl(["abqaiq_2019"])).axes) >= 5


def test_events_grid_builds_for_twelve_events():
    ids = [e[0] for e in C.EVENTS] + [e[0] for e in C.NON_IRAN_EVENTS]
    fig = plots.events_grid(_toy_tbl(ids))
    assert len([a for a in fig.axes if a.get_visible() and a.has_data()]) == 12
