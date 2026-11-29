"""Derived forecasts: a weighted average of two models and rolling Mincer-Zarnowitz recalibration."""

from __future__ import annotations

import numpy as np
import pandas as pd

from brent import config as C
from brent.evaluate import _scored, qlike


def combo_forecasts(fc, a="M3", b="GARCHX_CI", measure=C.MAIN_RV, grid=np.linspace(0, 1, 11), name="COMBO"):
    """w*a + (1-w)*b on their common weeks; w is the grid value with the lowest QLIKE on validation weeks only."""
    v = _scored(fc, measure)
    v = v[v["split"] != "combined"]
    A = v[v["model"] == a]
    B = v[v["model"] == b][["date", "forecast"]].rename(columns={"forecast": "f_b"})
    both = A.merge(B, on="date").sort_values("date")
    val = both[both["split"] == "validation"]
    scores = [qlike(val["y"], w * val["forecast"] + (1 - w) * val["f_b"]).mean() for w in grid]
    w = round(float(grid[int(np.argmin(scores))]), 6)
    rows = both.drop(columns=["f_b", "y"]).copy()
    rows["forecast"] = w * both["forecast"] + (1 - w) * both["f_b"]
    rows["model"], rows["run"], rows["target"] = name, "derived", "var"
    return rows.reset_index(drop=True), w


def mz_recalibrate(fc, model, measure=C.MAIN_RV, min_obs=52):
    """Rescale a model's forecasts with a + b*f, fitted only on pairs whose target date is known at the origin."""
    g = _scored(fc, measure)
    g = g[(g["model"] == model) & (g["split"] != "combined")].sort_values("date").reset_index(drop=True)
    dates, origins = g["date"].to_numpy(), g["origin"].to_numpy()
    y, f = g["y"].to_numpy(float), g["forecast"].to_numpy(float)
    new = np.full(len(g), np.nan)
    for i in range(len(g)):
        past = dates <= origins[i]
        if past.sum() < min_obs:
            continue
        b, a = np.polyfit(f[past], y[past], 1)
        new[i] = a + b * f[i] if a + b * f[i] > 0 else f[i]
    out = g.drop(columns=["y"]).assign(forecast=new, model=f"{model}_mz", run="derived", target="var")
    return out[np.isfinite(new)].reset_index(drop=True)
