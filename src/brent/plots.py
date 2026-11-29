"""Shared figure helpers (spec §8.11). Plan 3 adds the evaluation and event plots.

Two rules for every figure in the project:
  - inline in notebooks at 100 dpi (keeps the committed notebooks small);
  - saved to results/figures/<name>.png at 150 dpi (good enough for the report, still small).
"""

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from brent import paths
from brent.weekly import week_ending

SAVE_DPI = 150


def setup_style() -> None:
    """One consistent look: 100-dpi inline figures, light grid, no top/right frame lines."""
    plt.rcParams.update({
        "figure.dpi": 100,
        "axes.grid": True, "grid.alpha": 0.3,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 11, "axes.labelsize": 10, "legend.fontsize": 9,
    })


def save_fig(fig, name: str) -> Path:
    """Save `fig` as results/figures/<name>.png at 150 dpi and return the path."""
    paths.FIGURES.mkdir(parents=True, exist_ok=True)
    out = paths.FIGURES / f"{name}.png"
    fig.savefig(out, dpi=SAVE_DPI, bbox_inches="tight")
    return out


# =====================================================================================
# Palette (Okabe-Ito, colorblind-safe)
# =====================================================================================

COLORS = {
    "N": "#0072B2", "H": "#D55E00",                          # calm / turbulent regime
    "M1": "#7F7F7F", "M2": "#009E73", "M3": "#CC79A7", "M3tone": "#E8BBD3",
    "GARCH_t": "#E69F00", "HAR": "#56B4E9", "HAR_h": "#000000", "RW": "#999933",
    "HARX_C_log": "#0072B2", "GARCHX_CO": "#D55E00",          # notebook 07: final winner, GARCH-X + OVX
}
SPLIT_DATE = pd.Timestamp("2026-01-01")                     # test | holdout boundary
_EVENT_COLOR = "#B22222"


def style_for(model: str) -> dict:
    """Colour, line style and label for a model. HARX_* / GARCHX_* are dashed versions of their base model."""
    if model in COLORS:
        return {"color": COLORS[model], "linestyle": "-", "label": model}
    if model.startswith("HARX_"):
        return {"color": COLORS["HAR_h"], "linestyle": "--", "label": model}
    if model.startswith("GARCHX_"):
        return {"color": COLORS["GARCH_t"], "linestyle": "--", "label": model}
    return {"color": "grey", "linestyle": "-", "label": model}


def shade_events(ax, events, dates) -> None:
    """Shade the Saturday->Friday week of each event that lies inside `dates` (others are skipped).

    `events` items are (id, date, ...) tuples, so both C.EVENTS and C.NON_IRAN_EVENTS work.
    """
    dates = pd.DatetimeIndex(dates)
    for ev in events:
        wk = week_ending(pd.Timestamp(ev[1]))
        if dates.min() <= wk <= dates.max():
            ax.axvspan(wk - pd.Timedelta(days=6), wk, color=_EVENT_COLOR, alpha=0.18, lw=0)


def mark_split(ax) -> None:
    """Vertical line at 2026-01-01 (test | holdout), only if the axis range contains it."""
    lo, hi = ax.get_xlim()
    if lo <= mdates.date2num(SPLIT_DATE) <= hi:
        ax.axvline(SPLIT_DATE, color="black", ls=":", lw=1)


def forecast_vs_actual(actual: pd.Series, forecasts: dict, events, title: str, ylabel: str):
    """Actual series (grey) with one line per model forecast; event weeks shaded."""
    setup_style()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(actual.index, actual.values, color="#444444", lw=1, label="actual")
    for m, f in forecasts.items():
        st = style_for(m)
        ax.plot(f.index, f.values, color=st["color"], ls=st["linestyle"], lw=1.2, label=st["label"])
    shade_events(ax, events, actual.index)
    mark_split(ax)
    ax.set(title=title, ylabel=ylabel)
    ax.legend(ncol=4, loc="upper left")
    return fig


def cumloss_plot(diff: pd.Series, events, title: str, ylabel: str):
    """Cumulative loss difference sum(L_a - L_b); positive = A worse."""
    setup_style()
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(diff.index, diff.values, color="#0072B2", lw=1.3)
    ax.axhline(0, color="black", lw=0.8)
    shade_events(ax, events, diff.index)
    mark_split(ax)
    ax.set(title=title, ylabel=ylabel)
    return fig


def reliability_plot(table: pd.DataFrame, title: str):
    """Reliability diagram (columns p_mean, freq, n): observed frequency against the diagonal; empty bins skipped."""
    setup_style()
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], color="grey", ls="--", lw=1)
    t = table[table["n"] > 0].dropna(subset=["p_mean", "freq"])
    ax.plot(t["p_mean"], t["freq"], "o-", color="#0072B2")
    for _, r in t.iterrows():
        ax.annotate(f"n={int(r['n'])}", (r["p_mean"], r["freq"]), textcoords="offset points",
                    xytext=(4, -10), fontsize=7)
    ax.set(title=title, xlabel="forecast probability", ylabel="observed frequency", xlim=(0, 1), ylim=(0, 1))
    return fig


def acf_plot(series: dict, lags: int = 26):
    """Sample autocorrelation of each series (e.g. standardized residuals) with 95% bands."""
    setup_style()
    fig, axes = plt.subplots(1, len(series), figsize=(4.5 * len(series), 3.2), squeeze=False)
    for ax, (name, x) in zip(axes[0], series.items()):
        x = np.asarray(x, float)
        x = x[~np.isnan(x)]
        x = x - x.mean()
        d = np.sum(x**2)
        ac = [np.sum(x[h:] * x[:len(x) - h]) / d for h in range(1, lags + 1)]
        ax.bar(range(1, lags + 1), ac, color=style_for(name)["color"])
        band = 1.96 / np.sqrt(len(x))
        ax.axhline(band, color="black", ls=":", lw=0.8)
        ax.axhline(-band, color="black", ls=":", lw=0.8)
        ax.set(title=name, xlabel="lag (weeks)", ylabel="autocorrelation")
    return fig


def placebo_hist(panels: dict, xlabel: str):
    """One histogram per entry (placebo stats, actual value): actual as a line, placebo p-value in the title."""
    setup_style()
    fig, axes = plt.subplots(1, len(panels), figsize=(4.5 * len(panels), 3.2), squeeze=False)
    for ax, (name, (stats, actual)) in zip(axes[0], panels.items()):
        stats = np.asarray(stats, float)
        stats = stats[~np.isnan(stats)]
        p = (1 + np.sum(stats >= actual)) / (1 + len(stats))        # share of placebos at least as extreme
        ax.hist(stats, bins=20, color="#999999")
        ax.axvline(actual, color=_EVENT_COLOR, lw=2)
        ax.set(title=f"{name}: placebo p = {p:.3f}", xlabel=xlabel, ylabel="count")
    return fig


# =====================================================================================
# Event figures (spec 7.7)
# =====================================================================================

NO_OOS_NOTE = "no OOS forecast: event in training window"
_EV_MODELS = ("M1", "M2", "M3", "HARX_C_log", "GARCHX_CO", "HAR_h")   # same as events.EVENT_MODELS
_EV_MS = ("M1", "M2", "M3")


def _by_k(tbl, model, col) -> pd.Series:
    """Column `col` of one model indexed by k (sorted); empty if the column is missing."""
    if col not in tbl.columns:
        return pd.Series(dtype=float)
    return tbl[tbl["model"] == model].set_index("k")[col].sort_index()


def _note(ax) -> None:
    ax.text(0.5, 0.5, NO_OOS_NOTE, transform=ax.transAxes, ha="center", va="center", color="grey")


def _line(ax, s, model) -> bool:
    """Plot series s in the model's style; True if it has any data."""
    st = style_for(model)
    ax.plot(s.index, s.values, "o" + ("--" if st["linestyle"] == "--" else "-"), color=st["color"], label=model)
    return bool(s.notna().any())


def event_window_plot(event_id: str, tbl: pd.DataFrame):
    """Five stacked panels around one event; x = weeks from the event week (k = -4..+4).

    Uses columns of events.event_table: filt_P_H, oos_pi_H, qlike, iran_conflict, iran_coop, and the
    extras `actual` (RV of the measure) and `var_fc` (variance forecast).
    """
    setup_style()
    t = tbl[tbl["event_id"] == event_id]
    fig, axes = plt.subplots(5, 1, figsize=(7, 12), sharex=True)
    ks = sorted(t["k"].unique()) if len(t) else list(range(-4, 5))
    hold = len(t) > 0 and bool(t["holdout"].iloc[0])
    # 1: in-sample filtered P(H)
    ax = axes[0]
    for m in _EV_MS:
        _line(ax, _by_k(t, m, "filt_P_H"), m)
    ax.set(title=event_id + (" (holdout, not in the test)" if hold else ""),
           ylabel="in-sample filtered P(H)", ylim=(-0.02, 1.02))
    ax.legend()
    # 2: OOS pi_H at the target week
    ax = axes[1]
    has = False
    for m in _EV_MS:
        has |= _line(ax, _by_k(t, m, "oos_pi_H"), m)
    ax.set(ylabel="P(high vol in week k),\nforecast at end of week k-1", ylim=(-0.02, 1.02))
    if not has:
        _note(ax)
    # 3: actual RV and the variance forecasts, log scale
    ax = axes[2]
    act = _by_k(t, "M3", "actual")
    if act.notna().any():
        ax.fill_between(act.index, act.values, act.min() / 2, color="#d9d9d9", label="actual RV")   # grey area: what happened
    has = False
    for m in _EV_MODELS:
        has |= _line(ax, _by_k(t, m, "var_fc"), m)
    if act.notna().any() or has:
        ax.set_yscale("log")
        ax.legend(fontsize=7, ncol=2)
    ax.set(ylabel="weekly variance (log scale)")
    if not has:
        _note(ax)
    # 4: weekly QLIKE
    ax = axes[3]
    has = False
    for m in _EV_MODELS:
        has |= _line(ax, _by_k(t, m, "qlike"), m)
    ax.set(ylabel="weekly QLIKE")
    ax.legend(fontsize=7, ncol=2) if has else _note(ax)
    # 5: Iran news (same on every model row)
    ax = axes[4]
    base = t[t["model"] == t["model"].iloc[0]].set_index("k").sort_index() if len(t) else t
    for col, c in (("iran_conflict", "#D55E00"), ("iran_coop", "#0072B2")):
        if col in base.columns:
            ax.plot(base.index, base[col].values, "o-", color=c, label=col)
    ax.set(ylabel="Iran news (log share)", xlabel="weeks from the event week (k)")
    ax.legend()
    for a in axes:
        a.axvline(0, color=_EVENT_COLOR, ls=":", lw=1)
        a.set_xticks(ks)
    fig.tight_layout()
    return fig


def events_grid(tbl: pd.DataFrame):
    """4 x 3 small panels, one per event: in-sample filtered P(H) of M1, M2 and M3 against k."""
    setup_style()
    ids = list(dict.fromkeys(tbl["event_id"]))
    fig, axes = plt.subplots(4, 3, figsize=(11, 10), sharex=True, sharey=True)
    for ax, ev in zip(axes.ravel(), ids):
        t = tbl[tbl["event_id"] == ev]
        for m in _EV_MS:
            _line(ax, _by_k(t, m, "filt_P_H"), m)
        ax.axvline(0, color=_EVENT_COLOR, ls=":", lw=1)
        ax.set_title(ev + (" (holdout, not in the test)" if bool(t["holdout"].iloc[0]) else ""), fontsize=8)
    for ax in axes.ravel()[len(ids):]:
        ax.axis("off")
    axes[0, 0].legend(fontsize=7)
    fig.supxlabel("weeks from the event week (k)")
    fig.supylabel("in-sample filtered P(H)")
    fig.tight_layout()
    return fig
