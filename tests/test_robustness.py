"""Tests of robustness.py (Plan 3, Task 9). Fixtures are local (conftest.py belongs to the shared-fixture task)."""

import sys
import types
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from brent import config as C
from brent import design as D
from brent import ms
from brent import robustness as R


# ---------------------------------------------------------------- local fixtures and stand-ins

@pytest.fixture(scope="module", autouse=True)
def fast_search():
    """Keep MS fits cheap in tests (the code reads C.SEARCH_REPS_FIRST at call time)."""
    mp = pytest.MonkeyPatch()
    mp.setattr(C, "SEARCH_REPS_FIRST", 3)
    yield
    mp.undo()


def _evaluate_standin() -> types.ModuleType:
    """Minimal stand-in for brent.evaluate (built in parallel by Tasks 1-2): qlike, dm_test, clark_west."""
    from scipy.stats import t as tdist
    m = types.ModuleType("brent.evaluate")

    def qlike(rv, f):
        rv, f = np.asarray(rv, float), np.asarray(f, float)
        bad = int((~np.isfinite(rv) | ~np.isfinite(f) | (rv <= 0) | (f <= 0)).sum())
        if bad:
            raise ValueError(f"{bad} non-positive or non-finite values in qlike")
        return rv / f - np.log(rv / f) - 1

    def dm_test(y, f_a, f_b, loss="qlike"):
        L = qlike if loss == "qlike" else (lambda y_, f_: (np.asarray(y_) - np.asarray(f_)) ** 2)
        d = L(y, f_a) - L(y, f_b)
        n = len(d)
        v = d.var()
        if n < 3 or not v > 0:
            return {"stat": np.nan, "pvalue": np.nan, "mean_diff": float(d.mean()), "loss": loss, "n": n}
        st = d.mean() / np.sqrt(v / n) * np.sqrt((n - 1) / n)
        return {"stat": float(st), "pvalue": float(2 * tdist.sf(abs(st), n - 1)), "mean_diff": float(d.mean()),
                "loss": loss, "n": n}

    def clark_west(y, f_small, f_big, hac_lags=4):
        y, fs, fb = (np.asarray(a, float) for a in (y, f_small, f_big))
        ft = (y - fs) ** 2 - (y - fb) ** 2 + (fs - fb) ** 2
        v = ft.var(ddof=1)
        if not v > 0:
            return {"stat": np.nan, "pvalue": np.nan, "n": len(ft)}
        st = ft.mean() / np.sqrt(v / len(ft))
        return {"stat": float(st), "pvalue": float(norm.sf(st)), "n": len(ft)}

    m.qlike, m.dm_test, m.clark_west = qlike, dm_test, clark_west
    return m


@pytest.fixture(autouse=True)
def evaluate_module(monkeypatch):
    """Use the real brent.evaluate when it exists, else the local stand-in."""
    try:
        from brent import evaluate  # noqa: F401
    except ImportError:
        monkeypatch.setitem(sys.modules, "brent.evaluate", _evaluate_standin())


def toy_fc_two_models(f_a, f_b, rv):
    """Models A and B, target var, constant forecasts on 30 Fridays from 2019-01-04; actual_rv = actual_rv_hourly = rv."""
    dates = pd.date_range("2019-01-04", periods=30, freq="W-FRI")
    rows = [dict(date=d, origin=d - pd.Timedelta(days=7), split="test", run="main", model=m, target="var",
                 forecast=f, actual_rv=rv, actual_rv_hourly=rv) for m, f in (("A", f_a), ("B", f_b)) for d in dates]
    return pd.DataFrame(rows)


def planted_hourly_panel(sim_panel, seed=405):
    """sim_panel (1140 Fridays) with rv_hourly driven by iran_gdelt(t-1); NaN before C.HOURLY_SAMPLE_START."""
    p = sim_panel(n=1140, seed=seed)
    rng = np.random.default_rng(seed)
    x = p["iran_gdelt"].to_numpy()
    x_lag = np.r_[x[0], x[:-1]]
    rv = np.maximum(3.0 + 0.8 * x_lag + rng.normal(0, 0.2, len(p)), 0.2)     # linear in Iran, as HARX assumes
    rv[p["date"] < pd.Timestamp(C.HOURLY_SAMPLE_START)] = np.nan
    p["rv_hourly"], p["log_rv_hourly"] = rv, np.log(rv)
    return p


@pytest.fixture(scope="module")
def m2m3(sim_panel):
    """M2 and constrained M3 on a simulated panel (Iran raises P(N->H)); the fit ends 50 weeks before the panel."""
    panel = sim_panel(n=400, beta=2.0, seed=405)
    end = panel["date"].iloc[349]
    s = ms.make_specs(False, "constrained")
    d = D.build_design(panel, s["M3"], end)
    m2 = ms.fit_ms(D.build_design(panel, s["M2"], end), s["M2"], None, C.SEARCH_REPS_FIRST, C.N_RESTARTS, 405)
    model3 = ms.make_model(d, s["M3"])
    m3 = ms.fit_ms(d, s["M3"], None, C.SEARCH_REPS_FIRST, C.N_RESTARTS, 405,
                   extra_starts=(ms.nest_start(m2, model3, s["M3"]),))
    return m2, m3, d, panel


# ---------------------------------------------------------------- guards and run builders

def test_guards():                                                   # Review focus 5
    for bad in ("main", "timing"):
        with pytest.raises(ValueError):
            R.guard_run_id(bad)
    R.guard_run_id("aigpr")
    R.guard_oos_targets(pd.date_range("2019-01-04", "2025-12-26", freq="W-FRI"))
    with pytest.raises(ValueError, match="2026"):
        R.guard_oos_targets(pd.date_range("2025-12-19", "2026-01-09", freq="W-FRI"))
    with pytest.raises(ValueError):
        R.guard_oos_targets(pd.date_range("2018-12-28", "2019-01-11", freq="W-FRI"))


def test_shifted_panel_wraps_inside_window_only(sim_panel):          # Review focus 5
    p = sim_panel(n=1140)
    q = R.shifted_panel(p, "iran_gdelt", 60, "iran_placebo")
    w = (p["date"] >= "2005-01-07") & (p["date"] <= "2025-12-26")
    assert (~w).sum() > 0                                            # 2026 rows exist and stay untouched
    assert np.allclose(q.loc[~w, "iran_placebo"], p.loc[~w, "iran_gdelt"])
    assert np.allclose(np.sort(q.loc[w, "iran_placebo"]), np.sort(p.loc[w, "iran_gdelt"]))   # a permutation
    assert (q.loc[w, "iran_placebo"].to_numpy() != p.loc[w, "iran_gdelt"].to_numpy()).any()
    assert np.allclose(q.loc[w, "iran_placebo"].to_numpy(), np.roll(p.loc[w, "iran_gdelt"].to_numpy(), 60))
    assert "iran_placebo" not in p.columns                          # input not mutated
    assert np.allclose(q["iran_gdelt"], p["iran_gdelt"])


def test_placebo_pvalue_exact_and_ties_count():
    assert R.placebo_pvalue(5.0, np.array([1., 2., 6.])) == 0.5
    assert R.placebo_pvalue(5.0, np.array([5., 5.])) == 1.0
    assert R.placebo_pvalue(5.0, np.array([1., 2., 3., 4.])) == 0.2


def test_run_specs_names_and_fields():
    s = {r: R.run_specs(r, phi_switching=True) for r in ("ar_alt", "aigpr", "gdelt_geo", "ovx", "hourly_ctrl",
                                                          "tone", "mshar")}
    assert [x.name for x in s["ar_alt"]] == ["M1_alt", "M2_alt", "M3_alt"]
    assert all(x.phi_switching is False for x in s["ar_alt"])
    assert all(x.phi_switching is True for x in R.run_specs("ar_alt", phi_switching=False))
    assert s["aigpr"][0].iran_vars == ("aigpr_iran",) and s["gdelt_geo"][0].iran_vars == ("iran_gdelt_geo",)
    assert [x.name for x in s["aigpr"]] == ["M3_aigpr"] and [x.name for x in s["gdelt_geo"]] == ["M3_geo"]
    assert s["aigpr"][0].tvtp_vars == ("gpr", "vix", "log_rv", "aigpr_iran") and s["aigpr"][0].iran_only_NH
    assert [x.name for x in s["ovx"]] == ["M2_ovx", "M3_ovx"]
    assert s["ovx"][1].tvtp_vars[:3] == ("gpr", "ovx", "log_rv") and s["ovx"][1].start == C.OVX_START
    assert s["ovx"][0].std_window == C.OVX_STD_WINDOW
    assert [x.name for x in s["hourly_ctrl"]] == ["M2_hctrl", "M3_hctrl"]
    assert s["hourly_ctrl"][0].std_window == C.STANDARDIZE_WINDOW_HOURLY
    assert "log_rv_hourly" in s["hourly_ctrl"][1].tvtp_vars and s["hourly_ctrl"][1].start == C.HOURLY_SAMPLE_START
    assert s["tone"][0].iran_vars == C.IRAN_TONE_VARS and [x.name for x in s["tone"]] == ["M3tone"]
    assert [x.name for x in s["mshar"]] == ["MSHAR_C", "MSHAR_CI"]
    pl = R.run_specs("placebo_3", phi_switching=False)
    assert [x.name for x in pl] == ["M3"] and pl[0].iran_vars == ("iran_placebo",)
    assert all(x.controls_only_NH == C.CONTROLS_ONLY_NH for v in s.values() for x in v)
    with pytest.raises(ValueError):
        R.run_specs("nope", phi_switching=False)


def test_run_specs_with_parents_gives_a_nesting_chain():
    """with_parents=True (OOS runs): every variant model has its nesting parent earlier in the list, on the same
    sample start and z-score window, and the variant specs themselves are unchanged (mshar, the optional E1,
    has no M1-type parent: MSHAR_C starts from scratch)."""
    for run in ("ar_alt", "aigpr", "gdelt_geo", "ovx", "hourly_ctrl", "tone", "mshar", "placebo_7"):
        plain = R.run_specs(run, phi_switching=False)
        full = R.run_specs(run, phi_switching=False, with_parents=True)
        assert full[-len(plain):] == plain                                   # variants unchanged, parents first
        assert len({x.name for x in full}) == len(full)
        for i, spec in enumerate(full):
            if spec.tvtp_vars and spec.kind == "msar":                       # every MS-AR TVTP model has a parent before it
                par = ms.nest_parent(spec, full[:i])
                assert par is not None, f"{run}: {spec.name} has no nesting parent"
                assert par.start == spec.start and par.std_window == spec.std_window
    names = lambda r: [x.name for x in R.run_specs(r, phi_switching=False, with_parents=True)]
    assert names("aigpr") == ["M1_nest", "M2_nest", "M3_aigpr"]
    assert names("placebo_7") == ["M1_nest", "M2_nest", "M3"]
    assert names("hourly_ctrl") == ["M1_hctrl", "M2_hctrl", "M3_hctrl"]
    assert names("ovx") == ["M1_ovx", "M2_ovx", "M3_ovx"]
    m2 = ms.make_specs(False)["M2"]
    assert replace(R.run_specs("tone", False, with_parents=True)[1], name="M2") == m2   # M2_nest = the main M2


def test_nested_pairs_match_run_specs():
    """Each NESTED_PAIRS (big, small) pair: same sample/start and the small model's TVTP vars inside the big one's."""
    specs = {x.name: x for r in ("ar_alt", "aigpr", "gdelt_geo", "ovx", "hourly_ctrl", "tone", "mshar")
             for x in R.run_specs(r, phi_switching=False)}
    specs.update(ms.make_specs(False))
    for big, small in R.NESTED_PAIRS:
        b, s = specs[big], specs[small]
        assert b.start == s.start and b.std_window == s.std_window and set(s.tvtp_vars) < set(b.tvtp_vars)


# ---------------------------------------------------------------- OOS comparison

def test_oos_compare_cw_only_for_nested_pairs():
    fc = toy_fc_two_models(f_a=2.0, f_b=1.0, rv=2.0)
    r = R.oos_compare(fc, [("A", "B")], measure="rv").iloc[0]
    assert not r["nested"] and np.isnan(r["cw_stat"]) and np.isnan(r["cw_pvalue"])
    assert ("M3_ovx", "M2") not in R.NESTED_PAIRS and ("M3_ovx", "M2_ovx") in R.NESTED_PAIRS


def test_oos_compare_exact_gain():
    fc = toy_fc_two_models(f_a=2.0, f_b=1.0, rv=2.0)     # model "A" forecasts the truth, "B" half of it, 30 weeks
    r = R.oos_compare(fc, [("A", "B")], measure="rv").iloc[0]
    assert np.isclose(r["qlike_model"], 0) and np.isclose(r["qlike_ref"], 1 - np.log(2))
    assert np.isclose(r["gain"], 1 - np.log(2)) and r["n"] == 30
    assert list(R.oos_compare(fc, [("A", "B")], measure="rv").columns) == [
        "model", "ref", "n", "nested", "qlike_model", "qlike_ref", "gain", "dm_stat", "dm_pvalue", "cw_stat",
        "cw_pvalue"]


def test_oos_compare_nested_pair_gets_cw_common_weeks_and_window():
    fc = toy_fc_two_models(f_a=2.0, f_b=1.0, rv=2.0)
    rng = np.random.default_rng(405)
    fc["forecast"] = fc["forecast"] * rng.lognormal(0, 0.1, len(fc))
    fc["model"] = fc["model"].map({"A": "M3_ovx", "B": "M2_ovx"})
    fc = fc[~((fc["model"] == "M2_ovx") & (fc["date"] == fc["date"].min()))]     # M2_ovx misses week 1
    r = R.oos_compare(fc, [("M3_ovx", "M2_ovx")], measure="rv_hourly").iloc[0]
    assert r["nested"] and np.isfinite(r["cw_stat"]) and r["n"] == 29             # inner join on date
    r2 = R.oos_compare(fc, [("M3_ovx", "M2_ovx")], measure="rv", targets=("2019-01-04", "2019-03-29")).iloc[0]
    assert r2["n"] == 12
    with pytest.raises(ValueError):
        R.oos_compare(fc, [("M3_ovx", "M2_ovx")], targets=("2019-01-04", "2026-01-09"))


# ---------------------------------------------------------------- HARX gain

def test_harx_gain_matches_manual_ols_and_is_positive_when_iran_matters(sim_panel):
    # Plan 3 wrote this with window 2006-11-24 -> 2012; HOURLY_SAMPLE_START is now 2013-06-07, so the windows move.
    p = planted_hourly_panel(sim_panel)
    w, tg = (C.HOURLY_SAMPLE_START, "2018-12-28"), ("2019-01-04", "2019-12-27")
    cache = {}
    g = R.harx_gain(p, "iran_gdelt", window=w, oos_targets=tg, c_cache=cache)
    X0, y0, _ = D.har_design(p, w[1], "rv_hourly", C.X_CONTROLS, w[0])
    X1, y1, _ = D.har_design(p, w[1], "rv_hourly", C.X_CONTROLS + ("iran_gdelt",), w[0])
    ssr = lambda X, y: float(((y - X @ np.linalg.lstsq(X, y, rcond=None)[0]) ** 2).sum())
    assert np.isclose(g["lr_insample"], len(y0) * np.log(ssr(X0, y0) / ssr(X1, y1)))
    assert g["lr_insample"] > 0 and g["qlike_gain_oos"] > 0
    assert len(cache["fc_C"]) == 52
    # the cached HARX_C forecasts are reused: a second call gives the same numbers
    assert R.harx_gain(p, "iran_gdelt", window=w, oos_targets=tg, c_cache=cache) == pytest.approx(g)


def test_harx_gain_oos_matches_benchmark_forecasts(sim_panel):
    from brent import benchmarks as B
    p = planted_hourly_panel(sim_panel)
    tg = ("2019-01-04", "2019-02-22")
    g = R.harx_gain(p, "iran_gdelt", window=(C.HOURLY_SAMPLE_START, "2018-12-28"), oos_targets=tg)
    P = p.set_index("date")
    qc, qi = [], []
    for s in pd.date_range(*tg, freq="W-FRI"):
        T = s - pd.Timedelta(days=7)
        fc = B.harx_forecast(p, T, "rv_hourly", C.X_CONTROLS, start=C.HOURLY_SAMPLE_START)["var_fc"]
        fi = B.harx_forecast(p, T, "rv_hourly", C.X_CONTROLS + ("iran_gdelt",), start=C.HOURLY_SAMPLE_START)["var_fc"]
        y = P.loc[s, "rv_hourly"]
        qc.append(y / fc - np.log(y / fc) - 1)
        qi.append(y / fi - np.log(y / fi) - 1)
    assert np.isclose(g["qlike_gain_oos"], np.mean(qc) - np.mean(qi))


# ---------------------------------------------------------------- distribution helpers

def test_mixture_helpers_exact():
    mp = pd.DataFrame({"pi_H": [0.5], "m_N": [0.0], "m_H": [0.0], "s2_N": [1.0], "s2_H": [1.0]})
    assert np.isclose(R.mixture_pdf(np.array([0.0]), mp)[0], 0.3989422804)
    assert np.isclose(R.mixture_exceed(1.0, mp), 0.3173105079)
    mp2 = pd.DataFrame({"pi_H": [0.0, 1.0], "m_N": [0.0, 0.0], "m_H": [0.0, 1.0], "s2_N": [1.0, 1.0],
                        "s2_H": [4.0, 4.0]})
    x = np.array([-1.0, 0.5, 2.0])
    assert np.allclose(R.mixture_pdf(x, mp2), 0.5 * norm.pdf(x, 0, 1) + 0.5 * norm.pdf(x, 1, 2))


# ---------------------------------------------------------------- budget planning and status log

def test_plan_oos_queue_cut_order_and_ar_alt_is_kept():
    h = {"ar_alt": 1.0, "hourly_ctrl": 1.0, "aigpr": 1.0, "tone": 1.0, "gdelt_geo": 1.0, "ovx": 1.0, "placebo": 8.0}
    run, skipped = R.plan_oos_queue(h, budget_hours=7.0)
    assert skipped == ["placebo"] and run == ["ar_alt", "hourly_ctrl", "aigpr", "tone", "gdelt_geo", "ovx"]
    run, skipped = R.plan_oos_queue(h, budget_hours=3.0)
    assert run == ["ar_alt", "hourly_ctrl", "aigpr"] and skipped == ["placebo", "tone", "ovx", "gdelt_geo"]
    assert R.plan_oos_queue(h, budget_hours=0.0)[0] == ["ar_alt"]
    assert R.plan_oos_queue(h, budget_hours=100.0) == (list(h), [])


def test_estimate_hours_and_status_log(tmp_path):
    fl = pd.DataFrame({"model": ["M3"] * 3, "seconds": [2.0, 4.0, 3.0]})
    assert np.isclose(R.estimate_hours(fl, ["M3"], n_origins=3600), 3.0)         # median 3 s x 3600 / 3600
    fl2 = pd.concat([fl, pd.DataFrame({"model": ["M2"] * 2, "seconds": [1.0, np.nan]})])
    assert np.isclose(R.estimate_hours(fl2, ["M3", "M2"], n_origins=3600), 4.0)  # skip rows (NaN) ignored
    f = tmp_path / "s.csv"
    R.log_status("aigpr", "cut", "no time", path=f)
    R.log_status("aigpr", "done", "ok", path=f)
    R.log_status("ovx", "in_sample_only", "trimmed", path=f)
    t = pd.read_csv(f)
    assert len(t) == 2 and t.loc[t["check"] == "aigpr", "status"].item() == "done"
    R.log_status("E1", "not run", "optional extension", path=f)            # section 16 of notebook 09
    assert pd.read_csv(f).set_index("check").loc["E1", "status"] == "not run"
    with pytest.raises(ValueError):
        R.log_status("ovx", "maybe", "", path=f)


# ---------------------------------------------------------------- variant fits

def test_variant_row_on_nested_fit(m2m3):
    m2, m3, design, panel = m2m3
    r = R.variant_row("M3", m3, m2, ("iran_gdelt",))
    assert r["df"] == 1 and r["lr_raw"] >= -1e-6 and r["stat"] >= 0 and r["beta_iran_gdelt"] > 0
    assert r["model"] == "M3" and r["parent"] == "M2" and r["n"] == len(design.y)
    assert {"se_iran_gdelt", "z_iran_gdelt", "p_iran_gdelt", "converged", "degenerate", "negative",
            "pvalue", "loglike"} <= set(r)


def test_fit_chain_uses_nesting_start_and_never_loses_loglike(m2m3):
    m2, m3, design, panel = m2m3
    out = R.fit_chain(panel, design.dates[-1], [(m3.spec, "M2")], parents={"M2": m2})
    assert out[m3.spec.name].loglike >= m2.loglike - 1e-6
    assert abs(out["M3"].loglike - m3.loglike) < 1e-6                 # same call as the fixture's M3 fit


def test_fit_chain_parent_from_earlier_entry_and_unknown_parent(m2m3):
    m2, m3, design, panel = m2m3
    s = ms.make_specs(False, "constrained")
    alt = replace(s["M3"], name="M3_x")
    out = R.fit_chain(panel, design.dates[-1], [(s["M2"], None), (alt, "M2")], n_restarts=0)
    assert set(out) == {"M2", "M3_x"} and out["M3_x"].loglike >= out["M2"].loglike - 1e-6
    with pytest.raises(KeyError):
        R.fit_chain(panel, design.dates[-1], [(alt, "nope")], n_restarts=0)
