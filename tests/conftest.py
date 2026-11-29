"""Shared synthetic raw data: the same shapes as data/raw/*.csv, generated with fixed seeds."""

import functools

import numpy as np
import pandas as pd
import pytest

GDELT_VALUES = {"n_events": 100, "articles_all": 1000, "articles_iran_actor": 10, "articles_iran_actor_geo": 12,
                "events_iran_actor": 5, "articles_iran_conflict": 4, "articles_iran_coop": 5,
                "tone_x_articles_iran": -20.0, "articles_iran_tone_n": 10,
                "goldstein_x_articles_iran": 10.0, "articles_iran_goldstein_n": 10}


def _walk(n, seed, start=50.0):
    """Positive random-walk price path."""
    rng = np.random.default_rng(seed)
    return start * np.exp(np.cumsum(rng.normal(0, 0.01, n)))


@pytest.fixture
def synthetic_raw():
    bdays = pd.bdate_range("2004-12-01", "2026-11-06")
    cdays = pd.date_range("2004-12-01", "2026-11-06")
    brent = pd.DataFrame({"date": bdays, "brent": _walk(len(bdays), 0)})
    vix = pd.DataFrame({"date": bdays, "vix": _walk(len(bdays), 2, 15.0)})
    ovx_days = bdays[bdays >= "2007-05-01"]
    ovx = pd.DataFrame({"date": ovx_days, "ovx": _walk(len(ovx_days), 3, 30.0)})
    gpr = pd.DataFrame({"date": cdays, "gprd": 100.0 + np.arange(len(cdays)) % 7})
    months = pd.date_range("2004-01-01", "2026-10-01", freq="MS")
    aigpr = pd.DataFrame({"month": months, "aigpr_iran": 5.0 + np.arange(len(months)) % 3})
    gdays = pd.date_range("2005-01-01", "2026-11-06")
    gdelt = pd.DataFrame({"feed": np.where(gdays < "2013-04-01", "backfile", "daily"), "date": gdays,
                          **GDELT_VALUES})
    idays = pd.bdate_range("2006-11-17", "2026-11-06")
    rng = np.random.default_rng(1)
    o = _walk(len(idays), 4, 60.0)
    c = o * np.exp(rng.normal(0, 0.01, len(idays)))
    intraday = pd.DataFrame({"date": idays, "rv_intraday": rng.uniform(0.5, 3.0, len(idays)), "n_hours": 22,
                             "open": o, "high": np.maximum(o, c) * 1.01, "low": np.minimum(o, c) * 0.99,
                             "close": c})
    return {"brent": brent, "vix": vix, "ovx": ovx, "gpr": gpr, "aigpr": aigpr, "gdelt": gdelt,
            "intraday": intraday}


def _ar1(rng, n, phi=0.8, sd=0.5):
    """AR(1) path started at zero."""
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + rng.normal(0, sd)
    return x


def make_sim_panel(n=400, beta=1.5, phi=(0.3, 0.3), seed=405):
    """Simulated weekly panel with a two-state TVTP Markov chain (state 1 = high vol); plain function."""
    from brent import config as C

    rng = np.random.default_rng(seed)
    dates = pd.date_range("2005-01-07", periods=n, freq="7D")
    reg = {k: _ar1(rng, n) for k in ["gpr", "vix", "iran_gdelt", "iran_conflict", "iran_coop",
                                     "iran_tone", "iran_goldstein"]}
    lam = lambda x: 1.0 / (1.0 + np.exp(-x))
    mu, sig, phi = np.array([0.2, -0.3]), np.array([1.0, 3.0]), np.asarray(phi, float)
    s = np.zeros(n, dtype=int)
    r = np.zeros(n)
    r[0] = mu[0] + sig[0] * rng.normal()
    for t in range(1, n):
        p_nh = lam(-2.2 + beta * reg["iran_gdelt"][t - 1] + 0.3 * reg["gpr"][t - 1])
        p_hn = lam(-1.0 + 0.2 * reg["vix"][t - 1])
        u = rng.uniform()
        s[t] = (u < p_nh) if s[t - 1] == 0 else (u >= p_hn)
        r[t] = mu[s[t]] + phi[s[t]] * r[t - 1] + sig[s[t]] * rng.normal()
    rv = sig[s] ** 2 * rng.chisquare(1, n) + 0.05
    rv_h = 1.1 * rv * rng.lognormal(0, 0.2, n)
    rv_h[dates < pd.Timestamp(C.HOURLY_SAMPLE_START)] = np.nan
    return pd.DataFrame({"date": dates, "r": r, "rv": rv, "log_rv": np.log(rv), "gpr": reg["gpr"],
                         "vix": reg["vix"], "iran_gdelt": reg["iran_gdelt"],
                         "iran_conflict": reg["iran_conflict"], "iran_coop": reg["iran_coop"],
                         "iran_tone": reg["iran_tone"], "iran_goldstein": reg["iran_goldstein"],
                         "aigpr_iran": rng.normal(size=n), "rv_hourly": rv_h,
                         "log_rv_hourly": np.log(rv_h)})


@pytest.fixture(scope="session")
def sim_panel():
    """Factory for a simulated weekly panel with a two-state TVTP Markov chain (state 1 = high vol)."""
    return make_sim_panel


# =====================================================================================
# Plan 3 fixtures (evaluation, events, robustness). Plain functions: tests import them with
# `from conftest import synthetic_panel, toy_fc, ...`. Seeded with np.random.default_rng(405)
# unless a `seed` argument is given. No `.shift(`: lags use index arithmetic or np slicing.
# =====================================================================================

WEEK = pd.Timedelta(days=7)
PANEL_COLS = ["date", "price", "r", "rv", "log_rv", "n_days", "iran_share", "iran_gdelt", "iran_gdelt_geo",
              "gdelt_days", "gdelt_filled", "gpr", "vix", "ovx", "aigpr_iran", "iran_conflict", "iran_coop",
              "iran_tone", "iran_goldstein", "rv_hourly", "log_rv_hourly", "n_hours_week", "rv_gk"]
FC_MS = ("M1", "M2", "M3")
FC_VAR_ONLY = ("GARCH_t", "HAR", "HAR_h", "HARX_C", "HARX_CI", "GARCHX_C", "GARCHX_CI")


def _split_of(dates) -> np.ndarray:
    """validation / test / holdout by target date (config windows), as in oos._split."""
    from brent import config as C
    d = pd.DatetimeIndex(dates)
    return np.where(d <= pd.Timestamp(C.VALID[1]), "validation",
                    np.where(d <= pd.Timestamp(C.TEST[1]), "test", "holdout"))


def synthetic_panel(seed=405) -> pd.DataFrame:
    """1,140 Fridays 2005-01-07 -> 2026-11-06 with every spec §9.1 column (+ gdelt_filled, as the real panel).

    iran_gdelt = linear trend (linspace) + AR(1) noise, so post-2018 values sit mostly above the 2013-2018
    75th percentile. rv, rv_hourly, rv_gk > 0; rv_hourly, log_rv_hourly, n_hours_week and rv_gk are NaN
    before C.HOURLY_SAMPLE_START; ovx is NaN before C.OVX_START.
    """
    from brent import config as C
    rng = np.random.default_rng(seed)
    dates = pd.date_range(C.SAMPLE_START, C.FREEZE_DATE, freq="W-FRI")
    n = len(dates)
    h = 1.5 + _ar1(rng, n, 0.9, 0.3)                       # log-volatility with clustering
    rv = np.exp(h + 0.3 * rng.standard_normal(n))
    r = np.sqrt(rv) * rng.standard_normal(n)
    iran = np.linspace(-4.5, -3.0, n) + _ar1(rng, n, 0.8, 0.2)
    hourly = dates >= pd.Timestamp(C.HOURLY_SAMPLE_START)
    rv_h = np.where(hourly, 1.05 * rv * rng.lognormal(0, 0.2, n), np.nan)
    rv_gk = np.where(hourly, 0.95 * rv * rng.lognormal(0, 0.25, n), np.nan)
    ovx = np.log(30.0) + _ar1(rng, n, 0.9, 0.05)
    ovx[dates < pd.Timestamp(C.OVX_START)] = np.nan
    p = pd.DataFrame({
        "date": dates, "price": 50.0 * np.exp(np.cumsum(r) / 100), "r": r, "rv": rv, "log_rv": np.log(rv),
        "n_days": 5, "iran_share": np.exp(iran), "iran_gdelt": iran,
        "iran_gdelt_geo": iran + 0.1 + 0.05 * rng.standard_normal(n), "gdelt_days": 7, "gdelt_filled": 0,
        "gpr": 4.6 + _ar1(rng, n, 0.8, 0.1), "vix": np.log(15.0) + _ar1(rng, n, 0.9, 0.05), "ovx": ovx,
        "aigpr_iran": 2.0 + _ar1(rng, n, 0.9, 0.1),
        "iran_conflict": iran - 1.5 + 0.1 * rng.standard_normal(n),
        "iran_coop": iran - 0.3 + 0.1 * rng.standard_normal(n),
        "iran_tone": -2.0 + _ar1(rng, n, 0.7, 0.3), "iran_goldstein": 0.5 + _ar1(rng, n, 0.7, 0.3),
        "rv_hourly": rv_h, "log_rv_hourly": np.log(rv_h), "n_hours_week": np.where(hourly, 110.0, np.nan),
        "rv_gk": rv_gk})
    return p[PANEL_COLS]


toy_panel = toy_panel_full = synthetic_panel


def VALID_MASK(panel: pd.DataFrame) -> pd.Series:
    """Boolean mask of the panel rows inside C.VALID (usable directly as `panel.loc[VALID_MASK, col]`)."""
    from brent import config as C
    d = pd.to_datetime(panel["date"])
    return (d >= pd.Timestamp(C.VALID[0])) & (d <= pd.Timestamp(C.VALID[1]))


def _actuals(panel: pd.DataFrame) -> pd.DataFrame:
    """actual_* columns keyed by date, built exactly as oos.load_forecasts builds them."""
    from brent import forecast
    thr = forecast.highvol_threshold(panel)
    act = pd.DataFrame({"date": pd.to_datetime(panel["date"])})
    for col in ("rv", "rv_hourly", "rv_gk", "r"):
        act[f"actual_{col}"] = panel[col].to_numpy()
    act["actual_exceed"] = (panel["r"].abs() > thr).astype(float).where(panel["r"].notna()).to_numpy()
    return act


def toy_fc(seed=405) -> pd.DataFrame:
    """Spec §9.2 long-format forecasts (run "main") for targets 2013-01-04 -> 2026-11-06, with actual_* columns.

    M1, M2, M3: var, r, p_high, p_exceed; GARCH_t, HAR, HAR_h, HARX_C, HARX_CI, GARCHX_C, GARCHX_CI: var;
    RW: r. var = rv_hourly (rv where NaN) at the target x lognormal(0, 0.3), so always > 0.
    """
    from brent import config as C
    panel = synthetic_panel(seed)
    rng = np.random.default_rng(seed)
    P = panel.set_index("date")
    targets = pd.date_range(C.VALID[0], C.FREEZE_DATE, freq="W-FRI")
    level = P["rv_hourly"].fillna(P["rv"]).reindex(targets).to_numpy()
    n = len(targets)
    base = pd.DataFrame({"date": targets, "origin": targets - WEEK, "split": _split_of(targets), "run": "main"})
    parts = []
    for m in FC_MS + FC_VAR_ONLY + ("RW",):
        vals = {}
        if m == "RW":
            vals["r"] = np.zeros(n)
        else:
            vals["var"] = level * rng.lognormal(0, 0.3, n)
        if m in FC_MS:
            vals["r"] = rng.normal(0, 0.5, n)
            vals["p_high"] = rng.uniform(0, 1, n)
            vals["p_exceed"] = rng.uniform(0, 0.5, n)
        for tgt, v in vals.items():
            parts.append(base.assign(model=m, target=tgt, forecast=v))
    fc = pd.concat(parts, ignore_index=True)
    return fc.merge(_actuals(panel), on="date", how="left")


toy_fc_full = toy_fc


def toy_fc_two_models(f_a=None, f_b=None, rv=None) -> pd.DataFrame:
    """Two models A and B (target "var") in the spec §9.2 format with actual_* columns.

    Default: targets 2013-01-04 -> 2025-12-26; A has the lower QLIKE in validation and the higher in test,
    B the reverse (A = 1.1 x RV, B = 1.6 x RV in validation; swapped in test).
    With f_a, f_b, rv given: exactly 30 Fridays from 2019-01-04, split "test", constant forecasts and
    actual_rv = actual_rv_hourly = actual_rv_gk = rv.
    """
    from brent import config as C
    if f_a is not None or f_b is not None or rv is not None:
        if f_a is None or f_b is None or rv is None:
            raise ValueError("give all of f_a, f_b and rv, or none of them")
        dates = pd.date_range("2019-01-04", periods=30, freq="W-FRI")
        fa, fb, act = np.full(30, float(f_a)), np.full(30, float(f_b)), np.full(30, float(rv))
        split = np.full(30, "test")
    else:
        dates = pd.date_range(C.VALID[0], C.TEST[1], freq="W-FRI")
        rng = np.random.default_rng(405)
        act = rng.lognormal(1.0, 0.5, len(dates))
        split = _split_of(dates)
        val = split == "validation"
        fa = act * np.where(val, 1.1, 1.6)
        fb = act * np.where(val, 1.6, 1.1)
    base = pd.DataFrame({"date": dates, "origin": dates - WEEK, "split": split, "run": "main", "target": "var",
                         "actual_rv": act, "actual_rv_hourly": act, "actual_rv_gk": act, "actual_r": 0.0,
                         "actual_exceed": 0.0})
    out = pd.concat([base.assign(model="A", forecast=fa), base.assign(model="B", forecast=fb)], ignore_index=True)
    return out[["date", "origin", "split", "run", "model", "target", "forecast", "actual_rv", "actual_rv_hourly",
                "actual_rv_gk", "actual_r", "actual_exceed"]]


def toy_filt() -> pd.DataFrame:
    """In-sample filtered P(H): columns date, model, xi_H; models M2 and M3; every Friday 2005-01-07 -> 2026-11-06."""
    from brent import config as C
    rng = np.random.default_rng(405)
    dates = pd.date_range(C.SAMPLE_START, C.FREEZE_DATE, freq="W-FRI")
    parts = [pd.DataFrame({"date": dates, "model": m, "xi_H": 1 / (1 + np.exp(-_ar1(rng, len(dates), 0.9, 0.8)))})
             for m in ("M2", "M3")]
    return pd.concat(parts, ignore_index=True)


EVENT_TBL_COLS = ["event_id", "iran", "label", "event_date", "event_week", "k", "week", "split", "holdout",
                  "model", "filt_P_H", "oos_pi_H", "qlike", "measure", "iran_conflict", "iran_coop"]


def _event_split(weeks) -> np.ndarray:
    """train / validation / test / holdout by week (config windows)."""
    from brent import config as C
    d = pd.DatetimeIndex(weeks)
    return np.where(d <= pd.Timestamp(C.TRAIN[1]), "train", _split_of(d))


def toy_event_tbl(event_id="hormuz_2011", oos=True) -> pd.DataFrame:
    """Hand-built frame with exactly the events.event_table columns for one event (k = -4..+4; the six event models).

    Does not import brent.events. filt_P_H and oos_pi_H only for M1-M3; oos=False leaves oos_pi_H and qlike NaN.
    holdout = event_week > C.TEST[1] on every row; iran = event not in C.NON_IRAN_EVENTS.
    """
    from brent import config as C
    info = {e[0]: (e[1], e[2], True) for e in C.EVENTS}
    info.update({e[0]: (e[1], e[0], False) for e in C.NON_IRAN_EVENTS})
    date_s, label, iran = info[event_id]
    ev_date = pd.Timestamp(date_s)
    ev_week = ev_date + pd.Timedelta(days=(4 - ev_date.weekday()) % 7)
    rng = np.random.default_rng(405 + sum(map(ord, event_id)))
    ks = np.arange(-4, 5)
    weeks = ev_week + ks * WEEK
    conflict = -6.0 + 0.3 * rng.standard_normal(len(ks)) + 0.8 * (ks >= 0)
    coop = -4.0 + 0.3 * rng.standard_normal(len(ks))
    parts = []
    for m in ("M1", "M2", "M3", "HARX_C_log", "GARCHX_CO", "HAR_h"):
        ms_model = m in ("M1", "M2", "M3")
        nan = np.full(len(ks), np.nan)
        parts.append(pd.DataFrame({
            "event_id": event_id, "iran": iran, "label": label, "event_date": ev_date, "event_week": ev_week,
            "k": ks, "week": weeks, "split": _event_split(weeks), "holdout": bool(ev_week > pd.Timestamp(C.TEST[1])),
            "model": m, "filt_P_H": rng.uniform(0, 1, len(ks)) if ms_model else nan,
            "oos_pi_H": rng.uniform(0, 1, len(ks)) if (ms_model and oos) else nan,
            "qlike": rng.gamma(2.0, 0.2, len(ks)) if oos else nan, "measure": C.MAIN_RV,
            "iran_conflict": conflict, "iran_coop": coop}))
    return pd.concat(parts, ignore_index=True)[EVENT_TBL_COLS]


def toy_event_tbl_all() -> pd.DataFrame:
    """toy_event_tbl for the 9 Iran and 3 non-Iran events; OOS columns filled only from 2013 on (as real data)."""
    from brent import config as C
    ids = [e[0] for e in C.EVENTS] + [e[0] for e in C.NON_IRAN_EVENTS]
    parts = []
    for i in ids:
        t = toy_event_tbl(i, oos=True)
        pre = t["week"] < pd.Timestamp(C.VALID[0])
        t.loc[pre, ["oos_pi_H", "qlike"]] = np.nan
        parts.append(t)
    return pd.concat(parts, ignore_index=True)


def toy_brent_weekly() -> pd.DataFrame:
    """Daily Brent (date, brent) on business days 2019-12-23 -> 2020-01-17.

    Closes stay at the previous Friday's level Monday-Thursday and move on Fridays:
    2019-12-27 = 100, 2020-01-03 = 110, 2020-01-10 = 104.5, 2020-01-17 = 106.59
    (weekly log changes ln 1.10, ln 0.95, ln 1.02; the first week is flat at 100).
    """
    days = pd.bdate_range("2019-12-23", "2020-01-17")
    fri = {pd.Timestamp("2019-12-27"): 100.0, pd.Timestamp("2020-01-03"): 110.0,
           pd.Timestamp("2020-01-10"): 104.5, pd.Timestamp("2020-01-17"): 106.59}
    closes, last = [], 100.0
    for d in days:
        if d in fri:
            last = fri[d]
        closes.append(last)
    return pd.DataFrame({"date": days, "brent": closes})


def toy_brent_move() -> pd.DataFrame:
    """Business days 2020-01-02 -> 2020-01-13 (Jan 2, 3, 6, 7, 8, 9, 10, 13) with closes 100, 102, 101, 103,
    104, 105, 106, 107."""
    days = pd.bdate_range("2020-01-02", "2020-01-13")
    return pd.DataFrame({"date": days, "brent": [100.0, 102, 101, 103, 104, 105, 106, 107]})


def toy_brent_daily_business() -> pd.DataFrame:
    """Random-walk Brent closes on business days 2019-08-01 -> 2026-12-01."""
    days = pd.bdate_range("2019-08-01", "2026-12-01")
    return pd.DataFrame({"date": days, "brent": _walk(len(days), 405, 60.0)})


def planted_hourly_panel(seed=405) -> pd.DataFrame:
    """synthetic_panel with rv_hourly (and log_rv_hourly) regenerated on EVERY week (no NaN), positive, and
    driven by iran_gdelt(t-1): rv_hourly(t) = exp(0.8 + 0.6 z(t-1) + 0.25 e(t)), z = iran_gdelt minus its
    linear trend, standardized. So a HAR-X with Iran beats one without in any window, e.g. 2006-11-24 -> 2013.
    """
    p = synthetic_panel(seed)
    rng = np.random.default_rng(seed + 1)
    x = p["iran_gdelt"].to_numpy()
    t = np.arange(len(x))
    dev = x - np.polyval(np.polyfit(t, x, 1), t)
    z = (dev - dev.mean()) / dev.std()
    z_lag = np.concatenate([[0.0], z[:-1]])                # value of week t-1 at row t
    rv_h = np.exp(0.8 + 0.6 * z_lag + 0.25 * rng.standard_normal(len(x)))
    p["rv_hourly"] = rv_h
    p["log_rv_hourly"] = np.log(rv_h)
    return p


@functools.lru_cache(maxsize=None)
def _fit_m1_cached(seed, n):
    from brent import config as C, design as D, ms
    panel = make_sim_panel(n=n, seed=seed)
    spec = ms.make_specs(bool(C.PHI_SWITCHING))["M1"]
    dsn = D.build_design(panel, spec, panel["date"].iloc[-1])
    return ms.fit_ms(dsn, spec, None, 5, 0, seed), dsn


def fit_simulated_m1(seed=405, n=400):
    """(MSFit, Design) of M1 (phi as C.PHI_SWITCHING) on make_sim_panel(n, seed=seed); search_reps=5, cached."""
    return _fit_m1_cached(seed, n)


@functools.lru_cache(maxsize=None)
def _fit_m2_m3_cached(seed):
    from brent import design as D, ms
    panel = make_sim_panel(n=400, beta=1.5, seed=seed)
    specs = ms.make_specs(False, "constrained")
    end = panel["date"].iloc[-1]
    d2 = D.build_design(panel, specs["M2"], end)
    m2 = ms.fit_ms(d2, specs["M2"], None, 5, 0, seed)
    d3 = D.build_design(panel, specs["M3"], end)
    start = ms.nest_start(m2, ms.make_model(d3, specs["M3"]), specs["M3"])
    m3 = ms.fit_ms(d3, specs["M3"], None, 5, 0, seed, extra_starts=(start,))
    return m2, m3, d3, panel


def fit_m2_m3_simulated(seed=405):
    """(m2, m3, design, panel): M2 and constrained M3 (Iran only in N->H, shared phi) fitted on
    make_sim_panel(400, beta=1.5, seed=seed), where Iran raises P(N->H), so the fitted beta > 0.
    M3 starts from M2 (nest_start). search_reps=5, n_restarts=0 for speed; fits are cached, the panel is a copy.
    """
    m2, m3, d3, panel = _fit_m2_m3_cached(seed)
    return m2, m3, d3, panel.copy()
