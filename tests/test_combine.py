"""Tests for combine.py: the combo weight and the rolling recalibration."""

import numpy as np
import pandas as pd

from brent import combine as K
from conftest import toy_fc


def _two(fc, a, b):
    return fc[fc["model"].isin([a, b]) & (fc["target"] == "var")]


def test_combo_weight_uses_validation_only():
    fc = toy_fc()
    fc = fc[(fc["target"] == "var")]
    # make M3 perfect in validation but terrible later, GARCHX_CI the reverse
    y = fc["actual_rv_hourly"]
    val, late = fc["split"] == "validation", fc["split"] != "validation"
    fc = fc.copy()
    fc.loc[(fc["model"] == "M3") & val, "forecast"] = y[(fc["model"] == "M3") & val]
    fc.loc[(fc["model"] == "M3") & late, "forecast"] = y[(fc["model"] == "M3") & late] * 20
    fc.loc[(fc["model"] == "GARCHX_CI") & late, "forecast"] = y[(fc["model"] == "GARCHX_CI") & late]
    rows, w = K.combo_forecasts(fc)
    assert w == 1.0
    assert set(rows["model"]) == {"COMBO"} and set(rows["run"]) == {"derived"}
    m3 = fc[fc["model"] == "M3"].set_index("date")["forecast"]
    r = rows.set_index("date")["forecast"]
    assert np.allclose(r, m3.reindex(r.index))


def test_combo_is_weighted_average():
    fc = toy_fc()
    rows, w = K.combo_forecasts(fc, grid=np.array([0.5]))
    a = fc[(fc["model"] == "M3") & (fc["target"] == "var")].set_index("date")["forecast"]
    b = fc[(fc["model"] == "GARCHX_CI") & (fc["target"] == "var")].set_index("date")["forecast"]
    r = rows.set_index("date")["forecast"]
    assert w == 0.5 and np.allclose(r, 0.5 * a.reindex(r.index) + 0.5 * b.reindex(r.index))


def test_mz_never_uses_future_pairs():
    fc = toy_fc()
    rows = K.mz_recalibrate(fc, "HAR_h", min_obs=30)
    assert (rows["model"] == "HAR_h_mz").all() and (rows["forecast"] > 0).all()
    # change a far-future actual: earlier recalibrated forecasts must not move
    fc2 = fc.copy()
    late = (fc2["model"] == "HAR_h") & (fc2["date"] >= pd.Timestamp("2024-01-05"))
    fc2.loc[late, "actual_rv_hourly"] *= 50
    rows2 = K.mz_recalibrate(fc2, "HAR_h", min_obs=30)
    cut = rows["date"] < pd.Timestamp("2024-01-05")
    cut2 = rows2["date"] < pd.Timestamp("2024-01-05")
    assert np.allclose(rows.loc[cut, "forecast"], rows2.loc[cut2, "forecast"])


def test_mz_min_obs_drops_early_weeks():
    fc = toy_fc()
    rows = K.mz_recalibrate(fc, "HAR_h", min_obs=52)
    first_target = fc[(fc["model"] == "HAR_h") & (fc["target"] == "var")]["date"].min()
    assert rows["date"].min() > first_target + pd.Timedelta(weeks=52)
