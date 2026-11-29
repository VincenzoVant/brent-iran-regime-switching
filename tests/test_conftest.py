"""Shape checks for the Plan 3 fixture functions in conftest.py (one test per fixture family)."""

import numpy as np
import pandas as pd

from brent import config as C
from conftest import (PANEL_COLS, VALID_MASK, EVENT_TBL_COLS, fit_m2_m3_simulated, fit_simulated_m1,
                      planted_hourly_panel, synthetic_panel, toy_brent_daily_business, toy_brent_move,
                      toy_brent_weekly, toy_event_tbl, toy_event_tbl_all, toy_fc, toy_fc_two_models, toy_filt,
                      toy_panel, toy_panel_full)

SPEC_91 = ["date", "price", "r", "rv", "log_rv", "n_days", "iran_share", "iran_gdelt", "iran_gdelt_geo",
           "gdelt_days", "gpr", "vix", "ovx", "aigpr_iran", "iran_conflict", "iran_coop", "iran_tone",
           "iran_goldstein", "rv_hourly", "log_rv_hourly", "n_hours_week", "rv_gk"]


def test_synthetic_panel_shape_and_positivity():
    p = synthetic_panel()
    assert len(p) == 1140 and p["date"].iloc[0] == pd.Timestamp("2005-01-07")
    assert p["date"].iloc[-1] == pd.Timestamp("2026-11-06") and set(SPEC_91) <= set(p.columns)
    assert list(p.columns) == PANEL_COLS
    early = p["date"] < pd.Timestamp(C.HOURLY_SAMPLE_START)
    assert p.loc[early, "rv_hourly"].isna().all() and p.loc[~early, "rv_hourly"].notna().all()
    for c in ("rv", "rv_hourly", "rv_gk"):
        assert (p[c].dropna() > 0).all()
    assert p["rv"].notna().all() and toy_panel is synthetic_panel and toy_panel_full is synthetic_panel
    assert VALID_MASK(p).sum() == 313
    assert synthetic_panel().equals(p) and not synthetic_panel(seed=1).equals(p)


def test_toy_fc_schema_origin_and_models():
    fc = toy_fc()
    assert (fc["origin"] == fc["date"] - pd.Timedelta(days=7)).all()
    assert fc["date"].min() == pd.Timestamp("2013-01-04") and fc["date"].max() == pd.Timestamp("2026-11-06")
    assert set(fc["run"]) == {"main"} and fc.groupby("split")["date"].nunique().to_dict() == \
        {"validation": 313, "test": 365, "holdout": 45}
    var = fc[fc["target"] == "var"]
    assert set(var["model"]) == {"M1", "M2", "M3", "GARCH_t", "HAR", "HAR_h", "HARX_C", "HARX_CI", "GARCHX_C",
                                 "GARCHX_CI"} and (var["forecast"] > 0).all()
    assert set(fc.loc[fc["model"] == "RW", "target"]) == {"r"}
    assert set(fc.loc[fc["model"] == "M2", "target"]) == {"var", "r", "p_high", "p_exceed"}
    for c in ("actual_rv", "actual_rv_hourly", "actual_rv_gk", "actual_r", "actual_exceed"):
        assert c in fc.columns
    assert not fc.duplicated(["date", "model", "target"]).any()


def test_toy_fc_two_models_both_modes():
    fc = toy_fc_two_models()
    assert set(fc["model"]) == {"A", "B"} and set(fc["target"]) == {"var"}
    ql = lambda g: (g.actual_rv_hourly / g.forecast - np.log(g.actual_rv_hourly / g.forecast) - 1).mean()
    m = fc.groupby(["split", "model"]).apply(ql, include_groups=False)
    assert m["validation", "A"] < m["validation", "B"] and m["test", "A"] > m["test", "B"]
    c = toy_fc_two_models(f_a=2.0, f_b=1.0, rv=2.0)
    assert len(c) == 60 and c["date"].nunique() == 30 and c["date"].min() == pd.Timestamp("2019-01-04")
    assert set(c["split"]) == {"test"} and (c["actual_rv"] == 2.0).all() and (c["actual_rv_hourly"] == 2.0).all()


def test_toy_filt():
    f = toy_filt()
    assert list(f.columns) == ["date", "model", "xi_H"] and set(f["model"]) == {"M2", "M3"}
    assert len(f) == 2 * 1140 and f["xi_H"].between(0, 1).all()


def test_toy_event_tables():
    t = toy_event_tbl()
    assert list(t.columns) == EVENT_TBL_COLS and len(t) == 54 and list(sorted(set(t["k"]))) == list(range(-4, 5))
    assert set(t["model"]) == {"M1", "M2", "M3", "HARX_C_log", "GARCHX_CO", "HAR_h"} and t.loc[t.model == "HAR_h", "filt_P_H"].isna().all()
    assert t["oos_pi_H"].notna().sum() == 27 and not t["holdout"].any()
    n = toy_event_tbl(oos=False)
    assert n["oos_pi_H"].isna().all() and n["qlike"].isna().all()
    a = toy_event_tbl_all()
    assert a["event_id"].nunique() == 12 and set(a.loc[~a["iran"], "event_id"]) == {
        "lehman_2008", "covid_2020", "russia_ukraine_2022"}
    h = a[a.event_id == "hormuz_2026"]
    assert h["holdout"].all() and h["event_week"].iloc[0] == pd.Timestamp("2026-03-06")
    ab = a[a.event_id == "abqaiq_2019"]
    assert ab["event_week"].iloc[0] == pd.Timestamp("2019-09-20")


def test_toy_brent_frames():
    b = toy_brent_weekly().set_index("date")["brent"]
    fri = b[b.index.day_of_week == 4]
    assert list(fri.round(2)) == [100.0, 110.0, 104.5, 106.59]
    assert np.allclose(np.diff(np.log(fri.to_numpy())), np.log([1.10, 0.95, 1.02]), atol=1e-4)
    m = toy_brent_move()
    assert list(m["date"].dt.day) == [2, 3, 6, 7, 8, 9, 10, 13] and list(m["brent"]) == [100, 102, 101, 103, 104,
                                                                                         105, 106, 107]
    d = toy_brent_daily_business()
    assert d["date"].iloc[0] == pd.Timestamp("2019-08-01") and (d["date"].dt.day_of_week < 5).all()
    assert (d["brent"] > 0).all()


def test_planted_hourly_panel_depends_on_lagged_iran():
    p = planted_hourly_panel()
    assert p["rv_hourly"].notna().all() and (p["rv_hourly"] > 0).all()
    x = p["iran_gdelt"].to_numpy()
    assert np.corrcoef(np.log(p["rv_hourly"].to_numpy()[1:]), x[:-1])[0, 1] > 0.3


def test_simulated_fits():
    fit, dsn = fit_simulated_m1(seed=405, n=400)
    assert len(dsn.dates) == 399 and np.isfinite(fit.loglike)
    m2, m3, dsn3, panel = fit_m2_m3_simulated(seed=405)
    assert m3.loglike >= m2.loglike - 1e-6
    from brent import insample as I
    ct = I.coef_table(m3, "M3")
    assert ct.query("var == 'iran_gdelt' and logit == 'N->H'")["coef"].iloc[0] > 0
    assert list(dsn3.dates) == list(pd.DatetimeIndex(panel["date"].iloc[1:]))
