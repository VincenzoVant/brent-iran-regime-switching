"""Tests for evaluate.py: losses, selection, instruments, calibration (Task 1) and inference tests (Task 2)."""

import numpy as np
import pandas as pd
import pytest

from brent import config as C
from brent import evaluate as E
from conftest import VALID_MASK, toy_fc, toy_fc_two_models, toy_panel


# ----------------------------------------------------------------------------- Task 1: losses and helpers

def test_qlike_zero_at_truth_and_exact_value():
    assert np.allclose(E.qlike(np.array([2.0, 3.0]), np.array([2.0, 3.0])), 0)
    assert np.isclose(E.qlike(np.array([2.0]), np.array([1.0]))[0], 1 - np.log(2))   # 0.3068528194


@pytest.mark.parametrize("bad", [0.0, -1.0, np.nan])
def test_qlike_rejects_nonpositive(bad):               # Review focus 2
    with pytest.raises(ValueError, match="1"):
        E.qlike(np.array([1.0, 2.0]), np.array([1.0, bad]))


def test_qlike_error_names_the_count():
    with pytest.raises(ValueError, match="3 "):
        E.qlike(np.array([0.0, -1.0, 2.0, 2.0]), np.array([1.0, 1.0, np.inf, 2.0]))


def test_sq_err():
    assert np.allclose(E.sq_err(np.array([1.0, 3.0]), np.array([2.0, 1.0])), [1.0, 4.0])


def test_loss_table_uses_measure_column_and_family():
    t = E.loss_table(toy_fc(), measure="rv")
    assert set(t["measure"]) == {"rv"} and {"model", "family", "split", "n", "qlike", "rmse"} <= set(t.columns)
    assert (t.query("model == 'HARX_CI'")["family"] == "extra").all()
    assert "RW" not in set(t["model"])                 # RW has no var forecast


def test_loss_table_exact_values_and_n_per_model():
    fc = toy_fc_two_models(f_a=2.0, f_b=1.0, rv=2.0)
    fc = fc[~((fc["model"] == "B") & (fc["date"] < pd.Timestamp("2019-02-01")))]      # B covers fewer weeks
    t = E.loss_table(fc, measure="rv_hourly").set_index("model")
    assert t.loc["A", "n"] == 30 and t.loc["B", "n"] == 26
    assert np.isclose(t.loc["A", "qlike"], 0) and np.isclose(t.loc["B", "qlike"], 1 - np.log(2))
    assert np.isclose(t.loc["B", "rmse"], 1.0) and t.loc["A", "family"] == "robustness"


def test_loss_table_drops_missing_actuals():
    fc = toy_fc()                                       # rv_hourly is NaN before C.HOURLY_SAMPLE_START
    t = E.loss_table(fc, measure="rv_hourly")
    v = t.query("model == 'M3' and split == 'validation'")["n"].iloc[0]
    assert v == len(pd.date_range(C.HOURLY_SAMPLE_START, C.VALID[1], freq="W-FRI"))
    assert t["qlike"].notna().all()


def test_family_labels():
    assert [E.family(m) for m in ("M1", "M2", "M3", "M3tone")] == ["main"] * 4
    assert [E.family(m) for m in ("GARCH_t", "HAR", "RW")] == ["benchmark"] * 3
    assert {E.family(m) for m in ("HAR_h", "HARX_C", "HARX_CI", "GARCHX_C", "GARCHX_CI")} == {"extra"}
    assert E.family("M3_aigpr") == "robustness"


def test_gw_instrument_is_dated_at_origin_and_threshold_from_valid():   # Review focus 1
    panel = toy_panel()        # iran_gdelt = linspace + noise; VALID rows known
    origins = pd.DatetimeIndex(["2019-01-04", "2019-01-11"])
    s = E.gw_instrument(panel, origins)
    thr = np.percentile(panel.loc[VALID_MASK, "iran_gdelt"], 75)
    assert list(s.index) == list(origins)
    assert s.iloc[0] == float(panel.set_index("date").loc["2019-01-04", "iran_gdelt"] > thr)
    panel2 = panel.copy(); panel2.loc[panel2["date"] > "2018-12-28", "iran_gdelt"] += 5
    assert E.gw_instrument(panel2, origins).iloc[0] == 1      # threshold unchanged by post-2018 data
    with pytest.raises(ValueError, match="0.0"):
        E.check_instrument_share(pd.Series([0, 0, 0, 0]))
    assert E.check_instrument_share(pd.Series([0, 1, 1, 0])) == 0.5


def test_highvol_threshold_is_the_forecast_module_function_and_uses_train_only():
    from brent import forecast as F
    assert E.highvol_threshold is F.highvol_threshold
    p = toy_panel(); t0 = E.highvol_threshold(p)
    p.loc[p["date"] > "2012-12-28", "r"] *= 10
    assert E.highvol_threshold(p) == t0 == F.highvol_threshold(p)


def test_cumulative_loss_diff_ends_at_sum():
    a, b = np.array([1., 2, 3]), np.array([0.5, 2.5, 1])
    assert np.isclose(E.cumulative_loss_diff(a, b).iloc[-1], (a - b).sum())
    idx = pd.date_range("2019-01-04", periods=3, freq="W-FRI")
    s = E.cumulative_loss_diff(pd.Series(a, index=idx), pd.Series(b, index=idx))
    assert list(s.index) == list(idx)


def test_brier_exact():
    assert np.isclose(E.brier(np.array([0.9, 0.1, 0.5]), np.array([1, 0, 1])), 0.09)


def test_reliability_table_keeps_empty_bins():           # Review focus 4
    t = E.reliability_table(np.array([0.05, 0.05, 0.95, 0.95, 1.0]), np.array([0, 1, 1, 1, 1]))
    assert len(t) == 10 and t.loc[0, "n"] == 2 and t.loc[0, "freq"] == 0.5
    assert t.loc[9, "n"] == 3 and t.loc[9, "freq"] == 1.0   # p = 1.0 falls in the last bin
    assert t.loc[4, "n"] == 0 and np.isnan(t.loc[4, "freq"])
    assert list(t.columns) == ["bin", "p_mean", "freq", "n"]


def test_sign_hit_rate():
    assert E.sign_hit_rate(np.array([1., -1, 2, -3]), np.array([0.5, 0.5, 1, -1])) == 0.75


def test_ljung_box_white_noise_vs_ar():
    rng = np.random.default_rng(405); e = rng.standard_normal(500)
    assert (E.ljung_box(e)["pvalue"] > 0.01).all() and list(E.ljung_box(e)["lag"]) == [4, 8, 13]
    ar = np.zeros(500)
    for i in range(1, 500): ar[i] = 0.8 * ar[i - 1] + e[i]
    assert (E.ljung_box(ar)["pvalue"] < 1e-10).all()
    assert list(E.ljung_box(e).columns) == ["lag", "stat", "pvalue"]


def test_check_alignment_flags_bad_origin_and_duplicates():
    fc = toy_fc(); E.check_alignment(fc)
    bad = fc.copy(); bad.loc[bad.index[0], "origin"] = bad.loc[bad.index[0], "date"] - pd.Timedelta(days=14)
    with pytest.raises(ValueError, match="origin"): E.check_alignment(bad)
    with pytest.raises(ValueError, match="duplicate"): E.check_alignment(pd.concat([fc, fc.iloc[:1]]))
    wrong = fc.copy(); wrong.loc[wrong.index[0], "split"] = "test"
    with pytest.raises(ValueError, match="split"): E.check_alignment(wrong)


def test_guard_splits(monkeypatch):
    # SPEC_FROZEN is True in the frozen repo (2026-11-27); the guard is tested for both states.
    monkeypatch.setattr(C, "SPEC_FROZEN", False)
    E.guard_splits(["validation"], dev=False)
    with pytest.raises(PermissionError): E.guard_splits(["test"], dev=False)
    with pytest.raises(PermissionError): E.guard_splits(("holdout",), dev=False)
    E.guard_splits(["test", "holdout"], dev=True)
    monkeypatch.setattr(C, "SPEC_FROZEN", True)
    E.guard_splits(["test", "holdout"], dev=False)


def test_available_pairs_skips_missing_models():
    keep, skip = E.available_pairs([("M3", "M2"), ("M3", "HAR_h")], {"M3", "M2"})
    assert keep == [("M3", "M2")] and skip == [("M3", "HAR_h")]


def test_pair_constants_and_families():
    assert len(E.DM_PAIRS) == 11 and len(E.CW_PAIRS) == 3
    assert E.NESTED_DM <= set(E.DM_PAIRS) and set(E.CW_PAIRS) <= E.NESTED_DM
    assert E.pair_family("M3", "M2") == "main"
    assert E.pair_family("M3", "GARCH_t") == "benchmark" and E.pair_family("M3", "HARX_CI") == "extra"
    assert E.pair_family("M3", "M1") == "extra" and E.pair_family("HARX_CI", "HARX_C") == "extra"


def test_pair_frame_uses_common_weeks():                      # coverage ruling: inner join on date
    fc = toy_fc()
    pf = E.pair_frame(fc, "M3", "HAR_h", measure="rv")
    assert list(pf.columns) == ["date", "origin", "split", "y", "f_a", "f_b"]
    short = fc[~((fc["model"] == "HAR_h") & (fc["date"] < pd.Timestamp("2014-09-05")))]
    ps = E.pair_frame(short, "M3", "HAR_h", measure="rv")
    assert ps["date"].min() == pd.Timestamp("2014-09-05") and len(ps) == len(pf) - (
        len(pd.date_range("2013-01-04", "2014-08-29", freq="W-FRI")))
    m3 = fc.query("model == 'M3' and target == 'var'").set_index("date")["forecast"]
    assert np.allclose(ps.set_index("date")["f_a"], m3.loc[ps["date"]])
    ph = E.pair_frame(fc, "M3", "M2", measure="rv_hourly")      # rows with a NaN actual are dropped too
    assert ph["y"].notna().all() and ph["date"].min() == pd.Timestamp(C.HOURLY_SAMPLE_START)


# ----------------------------------------------------------------------------- Task 2: inference tests

D = np.array([1.] * 7 + [-1.] * 3)         # loss differential: mean 0.4, var (ddof 0) 0.84


def test_dm_matches_hand_hln_on_squared_error():
    # y = 0, f_b = 1, f_a = sqrt(2) where D = +1 and 0 where D = -1  =>  sq_err_a - sq_err_b = D
    f_a = np.where(D > 0, np.sqrt(2.0), 0.0); r = E.dm_test(np.zeros(10), f_a, np.ones(10), loss="sqerr")
    assert np.isclose(r["stat"], 1.3093073414, atol=1e-8) and np.isclose(r["pvalue"], 0.2228683501, atol=1e-8)
    assert r["n"] == 10 and np.isclose(r["mean_diff"], 0.4) and r["loss"] == "sqerr"
    # hand version: DM = mean/sqrt(var0/n); HLN = DM*sqrt((n-1)/n); p = 2*t.sf(|HLN|, n-1)


def test_dm_sign_convention_and_qlike():
    y = np.array([1.0, 2.0, 1.5, 3.0, 2.5, 1.0])
    bad, good = y * 2.0, y * np.array([1.1, 0.9, 1.05, 1.0, 0.95, 1.2])
    r = E.dm_test(y, bad, good)                      # A (bad) has the higher loss -> stat > 0
    assert r["stat"] > 0 and r["mean_diff"] > 0 and r["loss"] == "qlike"
    assert np.isclose(r["mean_diff"], (E.qlike(y, bad) - E.qlike(y, good)).mean())
    with pytest.raises(ValueError): E.dm_test(y, bad, good, loss="mae")


def test_dm_identical_forecasts_is_nan_not_error():          # Review focus 3
    f = np.array([1., 2, 3, 4]); r = E.dm_test(np.array([1., 2, 2, 5]), f, f)
    assert np.isnan(r["stat"]) and np.isnan(r["pvalue"]) and r["n"] == 4


def test_dm_too_short_is_nan():
    r = E.dm_test(np.array([1., 2]), np.array([1., 3]), np.array([2., 2]))
    assert np.isnan(r["stat"]) and r["n"] == 2


def test_clark_west_exact_toy_and_positive_when_big_is_right():
    y = np.ones(4); f_small = np.zeros(4); f_big = np.array([1., 2, 1, 2])   # adj series = 2*y*f_big = [2,4,2,4]
    r = E.clark_west(y, f_small, f_big, hac_lags=0)
    assert np.isclose(r["stat"], 6.0) and np.isclose(r["pvalue"], 9.865876e-10, rtol=1e-4) and r["n"] == 4


def test_clark_west_zero_differential_is_nan():              # Review focus 3
    y = np.array([1., 2, 3, 4, 5]); f = np.array([1., 1, 2, 2, 3])
    r = E.clark_west(y, f, f)
    assert np.isnan(r["stat"]) and np.isnan(r["pvalue"]) and r["n"] == 5


def test_gw_constant_instrument_is_unconditional():
    loss_b = np.zeros(10); u = E.giacomini_white(D, loss_b, None)
    assert np.isclose(u["stat"], 1.6) and np.isclose(u["pvalue"], 0.2059032107, atol=1e-8) and u["df"] == 1
    assert u["kind"] == "unconditional" and u["n"] == 10
    assert E.giacomini_white(D, loss_b, pd.DataFrame({"const": np.ones(10)}))["stat"] == pytest.approx(1.6)


def test_gw_conditional_exact():
    d = np.array([1, 1, 1, 1, 1, -1, -1, -1, 1, 1.]); x = pd.DataFrame({"iran_high": [1]*5 + [0]*5})
    r = E.giacomini_white(d, np.zeros(10), x)
    assert np.isclose(r["stat"], 5.2) and r["df"] == 2 and np.isclose(r["pvalue"], 0.0742735782, atol=1e-8)
    assert r["kind"] == "conditional"


def test_gw_zero_differential_is_nan():                       # Review focus 3
    assert np.isnan(E.giacomini_white(np.zeros(5), np.zeros(5), None)["stat"])


def test_gw_constant_instrument_column_is_singular_nan():     # all-ones instrument duplicates the constant
    r = E.giacomini_white(D, np.zeros(10), pd.DataFrame({"iran_high": np.ones(10)}))
    assert np.isnan(r["stat"]) and np.isnan(r["pvalue"]) and r["n"] == 10


def test_pt_exact_toy_and_noise():
    y = np.array([1., 1, -1, -1]); r = E.pesaran_timmermann(y, y)
    assert np.isclose(r["stat"], 2.3094010767, atol=1e-8) and np.isclose(r["pvalue"], 0.0104606677, atol=1e-8)
    rng = np.random.default_rng(405); assert E.pesaran_timmermann(rng.standard_normal(400), rng.standard_normal(400))["pvalue"] > 0.01


def test_pt_degenerate_is_nan():
    r = E.pesaran_timmermann(np.array([1., -1, 2, -2]), np.ones(4))     # forecast sign never changes
    assert np.isnan(r["stat"]) and np.isnan(r["pvalue"]) and r["n"] == 4


def test_mz_recovers_identity_and_exact_line():
    rng = np.random.default_rng(405); f = rng.uniform(1, 3, 2000); y = f + 0.3 * rng.standard_normal(2000)
    r = E.mincer_zarnowitz(y, f); assert abs(r["a"]) < 0.1 and abs(r["b"] - 1) < 0.05 and r["pvalue"] > 0.001
    assert {"a", "b", "se_a", "se_b", "stat", "pvalue", "n"} <= set(r)
    line = E.mincer_zarnowitz(0.5 + 2 * np.array([1., 2, 3, 4]), np.array([1., 2, 3, 4]))
    assert np.isclose(line["a"], 0.5) and np.isclose(line["b"], 2.0)
    assert line["stat"] == np.inf and line["pvalue"] == 0.0


def test_mz_constant_forecast_and_short_sample_do_not_raise():    # Review focus 3
    r = E.mincer_zarnowitz(np.array([1., 2, 3, 4, 5]), np.ones(5)); assert np.isnan(r["stat"]) and r["n"] == 5
    assert "stat" in E.mincer_zarnowitz(np.arange(6.0), np.arange(6.0) + 0.1, hac_lags=4)


def test_mz_45_holdout_weeks_with_4_lags():                     # Review focus 3: short holdout vs HAC lags
    rng = np.random.default_rng(405); f = rng.uniform(1, 3, 45); y = f + 0.5 * rng.standard_normal(45)
    r = E.mincer_zarnowitz(y, f)
    assert r["n"] == 45 and np.isfinite(r["stat"]) and 0 <= r["pvalue"] <= 1


# ----------------------------------------------------------------------------- combined, persistence, MCS, lateness

def test_with_combined_counts_and_guard():
    fc = E.with_combined(toy_fc())
    n = lambda s: ((fc["split"] == s) & (fc["model"] == "M2") & (fc["target"] == "var")).sum()
    assert n("combined") == n("test") + n("holdout") == 365 + 45
    E.check_alignment(fc)
    assert "combined" in set(E.loss_table(fc, measure="rv")["split"])
    E.guard_splits(["combined"], dev=True)
    if not C.SPEC_FROZEN:
        with pytest.raises(PermissionError):
            E.guard_splits(["combined"], dev=False)


def test_persistence_uses_origin_week_and_aligns():
    panel, fc = toy_panel(), toy_fc()
    rows = E.persistence_forecasts(fc, panel)
    E.check_alignment(pd.concat([fc, rows]))
    r = rows.iloc[100]
    p = panel.set_index("date")["rv_hourly"]
    assert r["forecast"] == p[r["origin"]] and r["model"] == "RW_RV"
    t = E.loss_table(pd.concat([fc, rows]))
    assert "RW_RV" in set(t["model"])


def test_mcs_keeps_best_and_drops_bad():
    rng = np.random.default_rng(0)
    base = rng.uniform(1, 2, 300)
    L = pd.DataFrame({"good": base, "same": base + rng.normal(0, 0.05, 300), "bad": base + 1.0})
    out = E.mcs(L, reps=300)
    assert out.set_index("model").loc["good", "in_set"] and not out.set_index("model").loc["bad", "in_set"]
    assert out["pvalue"].is_monotonic_decreasing


def test_mcs_losses_common_weeks_and_lateness():
    fc = toy_fc()
    L = E.mcs_losses(fc, ["M3", "HAR_h"], "test")
    assert L.shape == (365, 2) and L.notna().all().all()
    lt = E.lateness(fc, ["M3", "HAR_h"], "test")
    assert list(lt["model"]) == ["M3", "HAR_h"] and (lt["n"] > 300).all()
    assert lt[["corr_this_week", "corr_last_week"]].abs().max().max() <= 1
