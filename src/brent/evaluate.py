"""Forecast evaluation (spec §7.6, §8.10): losses, model selection, instruments, calibration and inference tests.

Conventions
- Forecast frames are `oos.load_forecasts(run, with_actuals=True)` frames (spec §9.2, long format). Only
  rows with `target == "var"` are scored against an RV measure, via the column `actual_<measure>`.
- Rows whose actual is NaN (e.g. `rv_hourly` before C.HOURLY_SAMPLE_START) are dropped before scoring, and
  every table reports `n`, the number of weeks actually scored.
- Coverage: the hourly benchmarks (HAR_h, HARX_*, GARCHX_*) start later than the MS models
  (`oos.first_origin`). Every comparison of two or more models uses their COMMON weeks (inner join on date):
  see `pair_frame`.
- The inference tests take plain arrays and return dicts with `stat`, `pvalue`, `n` (+ coefficients), so
  tables are built by stacking dicts. A degenerate input (identical forecasts, constant forecast, zero loss
  differential, too few weeks) gives NaN `stat` and `pvalue`, never an exception or inf (except the
  documented MZ noise-free case).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2, norm
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import diebold_mariano_test

from brent import config as C
from brent.forecast import highvol_threshold  # noqa: F401  (re-export: the single implementation)

NAN = float("nan")

# --- Model families and the comparison pairs (spec §7.6) ---
MAIN_MODELS = ("M1", "M2", "M3", "M3tone")
BENCHMARK_MODELS = ("GARCH_t", "HAR", "RW")
EXTRA_MODELS = ("HAR_h", "HARX_C", "HARX_CI", "GARCHX_C", "GARCHX_CI")

# (A, B): DM statistic > 0 means A has the higher loss (B is better)
DM_PAIRS = [("M3", "M2"), ("M3", "M1"), ("M3", "GARCH_t"), ("M3", "HAR"), ("M3", "HAR_h"), ("M3", "HARX_CI"),
            ("M3", "GARCHX_CI"), ("HARX_CI", "HARX_C"), ("GARCHX_CI", "GARCHX_C"), ("HARX_C", "HAR_h"),
            ("GARCHX_C", "GARCH_t")]
# (big, small): Clark-West on squared error, nested pairs only
CW_PAIRS = [("M3", "M2"), ("HARX_CI", "HARX_C"), ("GARCHX_CI", "GARCHX_C")]
# DM pairs where B is nested in A (DM is then conservative; spec §14 item 7)
NESTED_DM = {("M3", "M2"), ("M3", "M1"), ("HARX_CI", "HARX_C"), ("GARCHX_CI", "GARCHX_C"),
             ("HARX_C", "HAR_h"), ("GARCHX_C", "GARCH_t")}


def family(model: str) -> str:
    """Table label: `main` (M1-M3, M3tone), `benchmark` (GARCH_t, HAR, RW), `extra` (HAR_h, HARX_*, GARCHX_*),
    `robustness` for anything else."""
    if model in MAIN_MODELS:
        return "main"
    if model in BENCHMARK_MODELS:
        return "benchmark"
    if model in EXTRA_MODELS:
        return "extra"
    return "robustness"


def pair_family(a: str, b: str) -> str:
    """Family of a comparison row: `main` for M3 vs M2, `extra` for the other nested pairs, else family(B)."""
    if (a, b) == ("M3", "M2"):
        return "main"
    if (a, b) in NESTED_DM:
        return "extra"
    return family(b)


def available_pairs(pairs, models) -> tuple[list, list]:
    """Split `pairs` into (kept, skipped): a pair is skipped if either model is not in `models`."""
    models = set(models)
    kept = [p for p in pairs if p[0] in models and p[1] in models]
    skipped = [p for p in pairs if not (p[0] in models and p[1] in models)]
    return kept, skipped


# =====================================================================================
# Losses
# =====================================================================================

def qlike(rv, f) -> np.ndarray:
    """QLIKE loss RV/f - ln(RV/f) - 1 (Patton 2011); 0 when f = RV.

    Raises ValueError (with the count) if any rv or f is <= 0 or non-finite: a floored or missing variance
    would otherwise give inf or NaN that silently poisons a mean.
    """
    rv, f = np.asarray(rv, float), np.asarray(f, float)
    bad = ~(np.isfinite(rv) & np.isfinite(f) & (rv > 0) & (f > 0))
    if bad.any():
        raise ValueError(f"qlike: {int(bad.sum())} non-positive or non-finite value(s) in rv or f "
                         f"(of {bad.size})")
    x = rv / f
    return x - np.log(x) - 1.0


def sq_err(y, f) -> np.ndarray:
    """Squared error (y - f)^2."""
    return (np.asarray(y, float) - np.asarray(f, float)) ** 2


def _scored(fc: pd.DataFrame, measure: str) -> pd.DataFrame:
    """Variance rows with a finite actual of `measure`, plus column `y` = that actual."""
    col = f"actual_{measure}"
    if col not in fc.columns:
        raise KeyError(f"column '{col}' is missing: load the forecasts with with_actuals=True")
    v = fc[fc["target"] == "var"].copy()
    v["y"] = v[col].astype(float)
    return v[np.isfinite(v["y"])]


def loss_table(fc: pd.DataFrame, measure: str = C.MAIN_RV, split_col: str = "split") -> pd.DataFrame:
    """Mean QLIKE and RMSE per model x split for the `var` forecasts scored against `actual_<measure>`.

    Columns: model, family, split, measure, n, qlike, rmse. n = weeks scored for that model (models with a
    later first origin have a smaller n; for a like-for-like comparison of two models use `pair_frame`).
    Weeks whose actual is NaN are dropped.
    """
    v = _scored(fc, measure)
    rows = []
    for (m, s), g in v.groupby(["model", split_col], sort=False):
        rows.append(dict(model=m, family=family(m), split=s, measure=measure, n=len(g),
                         qlike=float(qlike(g["y"], g["forecast"]).mean()),
                         rmse=float(np.sqrt(sq_err(g["y"], g["forecast"]).mean()))))
    order = {"validation": 0, "test": 1, "holdout": 2, "combined": 3}
    out = pd.DataFrame(rows, columns=["model", "family", "split", "measure", "n", "qlike", "rmse"])
    return out.sort_values("split", key=lambda s: s.map(order).fillna(9), kind="stable").reset_index(drop=True)


def pair_frame(fc: pd.DataFrame, model_a: str, model_b: str, measure: str = C.MAIN_RV,
               target: str = "var") -> pd.DataFrame:
    """Common weeks of two models (inner join on date) with a finite actual.

    Columns date, origin, split, y, f_a, f_b, sorted by date. For target "var" y = actual_<measure>;
    for other targets y = actual_r (target "r") or actual_exceed (p_high, p_exceed).
    """
    ycol = {"var": f"actual_{measure}", "r": "actual_r"}.get(target, "actual_exceed")
    sub = fc[fc["target"] == target]
    a = sub[sub["model"] == model_a][["date", "origin", "split", ycol, "forecast"]]
    b = sub[sub["model"] == model_b][["date", "forecast"]]
    out = a.merge(b, on="date", how="inner", suffixes=("_a", "_b"), validate="one_to_one")
    out = out.rename(columns={ycol: "y", "forecast_a": "f_a", "forecast_b": "f_b"})
    out = out[np.isfinite(out["y"].astype(float))]
    return out[["date", "origin", "split", "y", "f_a", "f_b"]].sort_values("date").reset_index(drop=True)


def _in_window(dates, window) -> np.ndarray:
    """Boolean mask of dates inside [window[0], window[1]]."""
    d = pd.to_datetime(dates)
    return np.asarray((d >= pd.Timestamp(window[0])) & (d <= pd.Timestamp(window[1])))


# =====================================================================================
# Instruments, thresholds, guards
# =====================================================================================

def gw_instrument(panel: pd.DataFrame, origins) -> pd.Series:
    """1{iran_gdelt(origin) > C.GW_IRAN_PCTL-th percentile of iran_gdelt on C.GW_WINDOW}, indexed by origin.

    Dated at the ORIGIN t (it conditions the forecast of week t+1). The threshold uses only C.GW_WINDOW
    (2013-2018, the daily-feed era), so later data never move it.
    """
    P = panel.copy()
    P.index = pd.DatetimeIndex(pd.to_datetime(P["date"]))
    win = P.loc[pd.Timestamp(C.GW_WINDOW[0]):pd.Timestamp(C.GW_WINDOW[1]), C.IRAN_VAR]
    thr = float(np.percentile(win.to_numpy(float), C.GW_IRAN_PCTL))
    origins = pd.DatetimeIndex(pd.to_datetime(origins))
    missing = origins.difference(P.index)
    if len(missing):
        raise ValueError(f"{len(missing)} origin(s) not in the panel, first {missing[0].date()}")
    vals = (P.loc[origins, C.IRAN_VAR].to_numpy(float) > thr).astype(float)
    return pd.Series(vals, index=origins, name="iran_high")


def check_instrument_share(instr: pd.Series, lo: float = 0.10, hi: float = 0.90) -> float:
    """Share of 1s in the instrument; raises ValueError (with the share) if outside [lo, hi] (spec §14 item 6)."""
    share = float(np.mean(np.asarray(instr, float)))
    if not lo <= share <= hi:
        raise ValueError(f"GW instrument share of 1s = {share:.3f} is outside [{lo}, {hi}]: stop and report")
    return share


def check_alignment(fc: pd.DataFrame) -> None:
    """Raise ValueError if any origin != date - 7 days, a (date, model, target) row is duplicated, or a split
    label disagrees with the target date and the config windows."""
    d, o = pd.to_datetime(fc["date"]), pd.to_datetime(fc["origin"])
    bad = d - o != pd.Timedelta(days=7)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} row(s) with origin != date - 7 days, first date "
                         f"{d[bad].iloc[0].date()}")
    dup = fc[fc["split"] != "combined"].duplicated(["date", "model", "target"])
    if dup.any():
        raise ValueError(f"{int(dup.sum())} duplicate (date, model, target) row(s)")
    expect = np.select([_in_window(d, C.VALID), _in_window(d, C.TEST), _in_window(d, C.HOLDOUT)],
                       ["validation", "test", "holdout"], default="outside")
    got = fc["split"].to_numpy()
    late = np.isin(expect, ["test", "holdout"]) & (got == "combined")      # combined = test + holdout rows
    wrong = (expect != got) & ~late
    if wrong.any():
        raise ValueError(f"{int(wrong.sum())} row(s) whose split disagrees with the date and the config "
                         f"windows, first date {d[wrong].iloc[0].date()}")


def guard_splits(splits, dev: bool) -> None:
    """Raise PermissionError if test/holdout metrics are requested before the spec is frozen (unless dev)."""
    late = [s for s in splits if s in ("test", "holdout", "combined")]
    if late and not C.SPEC_FROZEN and not dev:
        raise PermissionError(f"splits {late} need config.SPEC_FROZEN = True (or DEV mode on fake forecasts)")


# =====================================================================================
# Calibration and descriptive scores
# =====================================================================================

def cumulative_loss_diff(loss_a, loss_b) -> pd.Series:
    """Running sum of loss_a - loss_b (keeps the index if Series are given); ends at the total difference."""
    if isinstance(loss_a, pd.Series):
        diff = loss_a - (loss_b.to_numpy() if isinstance(loss_b, pd.Series) else np.asarray(loss_b))
    else:
        diff = pd.Series(np.asarray(loss_a, float) - np.asarray(loss_b, float))
    return diff.cumsum()


def brier(p, event) -> float:
    """Brier score mean((p - event)^2)."""
    return float(np.mean((np.asarray(p, float) - np.asarray(event, float)) ** 2))


def reliability_table(p, event, n_bins: int = 10) -> pd.DataFrame:
    """Calibration table: bins [0, 0.1), ..., [0.9, 1.0] (p = 1 in the last bin); empty bins kept with NaN.

    Columns bin (0..n_bins-1), p_mean (mean forecast in the bin), freq (event frequency), n.
    """
    p, e = np.asarray(p, float), np.asarray(event, float)
    ok = np.isfinite(p) & np.isfinite(e)
    p, e = p[ok], e[ok]
    idx = np.clip(np.floor(p * n_bins).astype(int), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        rows.append(dict(bin=b, p_mean=float(p[m].mean()) if m.any() else NAN,
                         freq=float(e[m].mean()) if m.any() else NAN, n=int(m.sum())))
    return pd.DataFrame(rows, columns=["bin", "p_mean", "freq", "n"])


def sign_hit_rate(y, f) -> float:
    """Share of weeks where the sign of the forecast (> 0) matches the sign of the outcome (> 0)."""
    y, f = np.asarray(y, float), np.asarray(f, float)
    return float(np.mean((y > 0) == (f > 0)))


def ljung_box(errors, lags=(4, 8, 13)) -> pd.DataFrame:
    """Ljung-Box Q of the forecast errors at each lag (statsmodels acorr_ljungbox); columns lag, stat, pvalue."""
    e = np.asarray(errors, float)
    e = e[np.isfinite(e)]
    lb = acorr_ljungbox(e, lags=list(lags))
    return pd.DataFrame({"lag": list(lags), "stat": lb["lb_stat"].to_numpy(float),
                         "pvalue": lb["lb_pvalue"].to_numpy(float)})


# =====================================================================================
# Inference tests
# =====================================================================================

def _nan_result(n: int, **extra) -> dict:
    """Result dict for a degenerate input."""
    return dict(stat=NAN, pvalue=NAN, n=int(n), **extra)


def dm_test(y, f_a, f_b, loss: str = "qlike") -> dict:
    """Diebold-Mariano test with the Harvey-Leybourne-Newbold correction (lags=0, horizon=1).

    loss "qlike" (primary) or "sqerr". Sign: stat > 0 means A has the higher loss (B is better);
    mean_diff = mean(L_a - L_b). Two-sided p from t(n-1).
    Wraps statsmodels `diebold_mariano_test` through its custom-loss callable (the two loss series are
    passed as "forecasts" with an identity criterion). With lags=0 the library uses the variance with
    ddof 0, DM = mean/sqrt(var0/n), HLN = DM*sqrt((n-1)/n) at h = 1 and p = 2 t.sf(|HLN|, n-1), which is
    the hand formula of the tests. NaN stat/p when n < 3 or the differential has zero variance.
    """
    if loss not in ("qlike", "sqerr"):
        raise ValueError(f"loss must be 'qlike' or 'sqerr', not '{loss}'")
    fn = qlike if loss == "qlike" else sq_err
    la, lb = fn(y, f_a), fn(y, f_b)
    d = la - lb
    n = len(d)
    out = dict(mean_diff=float(d.mean()) if n else NAN, loss=loss)
    if n < 3 or not np.var(d) > 0:
        return _nan_result(n, **out)
    r = diebold_mariano_test(np.zeros(n), la, lb, lags=0, criterion=lambda _y, f: np.asarray(f, float),
                             harvey_adj=True, horizon=1)
    return dict(stat=float(r.statistic), pvalue=float(r.pvalue), n=n, **out)


def clark_west(y, f_small, f_big, hac_lags: int = 4) -> dict:
    """Clark-West (2007) adjusted-MSPE test for nested models; one-sided (H1: the big model is better).

    f_t = (y - f_small)^2 - (y - f_big)^2 + (f_small - f_big)^2; t-stat of its mean from OLS on a constant
    with Newey-West `hac_lags` (no small-sample correction); p = norm.sf(stat). NaN when f_t has zero
    variance (e.g. identical forecasts) or n < 3.
    """
    y, fs, fb = (np.asarray(a, float) for a in (y, f_small, f_big))
    adj = (y - fs) ** 2 - (y - fb) ** 2 + (fs - fb) ** 2
    n = len(adj)
    out = dict(mean_adj=float(adj.mean()) if n else NAN)
    if n < 3 or not np.var(adj) > 0:
        return _nan_result(n, **out)
    res = sm.OLS(adj, np.ones(n)).fit(cov_type="HAC", cov_kwds={"maxlags": int(hac_lags), "use_correction": False})
    se = float(res.bse[0])
    if not (np.isfinite(se) and se > 0):
        return _nan_result(n, **out)
    stat = float(res.params[0]) / se
    return dict(stat=stat, pvalue=float(norm.sf(stat)), n=n, **out)


def giacomini_white(loss_a, loss_b, instruments: pd.DataFrame | None) -> dict:
    """Giacomini-White (2006) test of equal conditional predictive ability, one-step horizon.

    Delta_t = L_a - L_b; h_t = constant + the instrument columns (a column named "const" is the constant
    itself and is not added twice); Z_t = h_t Delta_t; stat = n Zbar' Omega^-1 Zbar with
    Omega = mean(Z_t Z_t'); chi2(q), q = number of columns of h. kind = "unconditional" when h is the
    constant only, else "conditional". NaN when Omega is singular (zero differential, an instrument that
    duplicates the constant) or n <= q.
    """
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    n = len(d)
    cols = [] if instruments is None else [c for c in instruments.columns if c != "const"]
    h = np.ones((n, 1))
    if cols:
        h = np.column_stack([h, np.asarray(instruments[cols], float)])
    q = h.shape[1]
    out = dict(df=q, kind="conditional" if cols else "unconditional")
    if n <= q:
        return _nan_result(n, **out)
    Z = h * d[:, None]
    zbar = Z.mean(axis=0)
    omega = Z.T @ Z / n
    if np.linalg.matrix_rank(omega) < q:
        return _nan_result(n, **out)
    stat = float(n * zbar @ np.linalg.solve(omega, zbar))
    return dict(stat=stat, pvalue=float(chi2.sf(stat, q)), n=n, **out)


def mincer_zarnowitz(y, f, hac_lags: int = C.MZ_HAC_LAGS) -> dict:
    """Mincer-Zarnowitz regression y = a + b f + e with Newey-West SEs; joint Wald test of (a, b) = (0, 1), chi2(2).

    Keys a, b, se_a, se_b, stat, pvalue, n. Constant f (or n < 3): all NaN. Noise-free line (residuals
    exactly zero, so the covariance is zero/singular): stat = inf, pvalue = 0.0 unless (a, b) = (0, 1).
    """
    y, f = np.asarray(y, float), np.asarray(f, float)
    n = len(y)
    nan = dict(a=NAN, b=NAN, se_a=NAN, se_b=NAN)
    if n < 3 or not np.ptp(f) > 0:
        return _nan_result(n, **nan)
    X = sm.add_constant(f, has_constant="add")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": int(hac_lags)})
    a, b = (float(v) for v in res.params)
    cov = np.asarray(res.cov_params(), float)
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    coefs = dict(a=a, b=b, se_a=float(se[0]), se_b=float(se[1]))
    dev = np.array([a, b - 1.0])
    scale = max(1.0, float(np.abs(y).max()))
    if np.allclose(res.resid, 0, atol=1e-10 * scale) or np.linalg.matrix_rank(cov) < 2:
        hit = np.allclose(dev, 0, atol=1e-10)
        return dict(stat=0.0 if hit else float("inf"), pvalue=1.0 if hit else 0.0, n=n, **coefs)
    stat = float(dev @ np.linalg.solve(cov, dev))
    return dict(stat=stat, pvalue=float(chi2.sf(stat, 2)), n=n, **coefs)


def pesaran_timmermann(y, f) -> dict:
    """Pesaran-Timmermann (1992) test of directional accuracy (signs as > 0); right-tailed normal p.

    P = hit rate, P* = Py Pf + (1-Py)(1-Pf), var(P) = P*(1-P*)/n,
    var(P*) = (2Py-1)^2 Pf(1-Pf)/n + (2Pf-1)^2 Py(1-Py)/n + 4 Py Pf (1-Py)(1-Pf)/n^2,
    stat = (P - P*)/sqrt(var(P) - var(P*)); NaN if the denominator is <= 0 (e.g. a constant sign).
    Keys also include hit_rate.
    """
    y, f = np.asarray(y, float) > 0, np.asarray(f, float) > 0
    n = len(y)
    if n == 0:
        return _nan_result(0, hit_rate=NAN)
    p_hat = float(np.mean(y == f))
    py, pf = float(y.mean()), float(f.mean())
    p_star = py * pf + (1 - py) * (1 - pf)
    v_p = p_star * (1 - p_star) / n
    v_star = ((2 * py - 1) ** 2 * pf * (1 - pf) / n + (2 * pf - 1) ** 2 * py * (1 - py) / n
              + 4 * py * pf * (1 - py) * (1 - pf) / n**2)
    den = v_p - v_star
    if not den > 1e-15:
        return _nan_result(n, hit_rate=p_hat)
    stat = (p_hat - p_star) / np.sqrt(den)
    return dict(stat=float(stat), pvalue=float(norm.sf(stat)), n=n, hit_rate=p_hat)


# =====================================================================================
# Combined split, persistence baseline, Model Confidence Set, lateness
# =====================================================================================

def with_combined(fc: pd.DataFrame) -> pd.DataFrame:
    """fc plus a copy of every test and holdout row with split = "combined"."""
    fc = fc[fc["split"] != "combined"]
    late = fc[fc["split"].isin(["test", "holdout"])].assign(split="combined")
    return pd.concat([fc, late], ignore_index=True)


def persistence_forecasts(fc: pd.DataFrame, panel: pd.DataFrame, measure: str = C.MAIN_RV) -> pd.DataFrame:
    """Model "RW_RV" (next week = this week): the forecast is `measure` in the origin week, on the M2 weeks."""
    base = fc[(fc["model"] == "M2") & (fc["target"] == "var") & (fc["split"] != "combined")].copy()
    last = pd.Series(panel[measure].to_numpy(float), index=pd.to_datetime(panel["date"]))
    base["forecast"] = last.reindex(pd.to_datetime(base["origin"])).to_numpy()
    base["model"], base["run"], base["target"] = "RW_RV", "main", "var"
    return base[np.isfinite(base["forecast"]) & (base["forecast"] > 0)].reset_index(drop=True)


def mcs_losses(fc: pd.DataFrame, models, split: str, measure: str = C.MAIN_RV) -> pd.DataFrame:
    """QLIKE loss per week (rows) and model (columns), on the weeks common to all `models`."""
    v = _scored(fc, measure)
    v = v[(v["split"] == split) & v["model"].isin(list(models))]
    f = v.pivot(index="date", columns="model", values="forecast")[list(models)].dropna()
    y = v.drop_duplicates("date").set_index("date")["y"].loc[f.index]
    return pd.DataFrame({m: qlike(y, f[m]) for m in f.columns}, index=f.index)


def mcs(losses: pd.DataFrame, alpha: float = 0.10, reps: int = 2000, block: int = 4, seed: int = 0) -> pd.DataFrame:
    """Model Confidence Set (Hansen, Lunde & Nason 2011), T-max statistic, block bootstrap.

    Returns model, pvalue, in_set (pvalue >= alpha), sorted by pvalue (best first).
    """
    from arch.bootstrap import MCS
    m = MCS(losses, size=alpha, reps=reps, block_size=block, method="max", bootstrap="moving block", seed=seed)
    m.compute()
    p = m.pvalues["Pvalue"]
    out = pd.DataFrame({"model": p.index, "pvalue": p.to_numpy(float)})
    out["in_set"] = out["pvalue"] >= alpha
    return out.sort_values("pvalue", ascending=False, kind="stable").reset_index(drop=True)


def lateness(fc: pd.DataFrame, models, split: str, measure: str = C.MAIN_RV) -> pd.DataFrame:
    """Per model: corr of log forecast with log actual this week and with log actual last week (the origin week)."""
    v = _scored(fc, measure)
    actual = v.drop_duplicates("date").set_index("date")["y"]
    rows = []
    for m in models:
        g = v[(v["model"] == m) & (v["split"] == split)].copy()
        g["prev"] = actual.reindex(pd.to_datetime(g["origin"])).to_numpy()
        g = g[np.isfinite(g["prev"]) & (g["prev"] > 0) & (g["forecast"] > 0)]
        lf = np.log(g["forecast"].to_numpy(float))
        rows.append(dict(model=m, corr_this_week=float(np.corrcoef(lf, np.log(g["y"]))[0, 1]),
                         corr_last_week=float(np.corrcoef(lf, np.log(g["prev"]))[0, 1]), n=len(g)))
    return pd.DataFrame(rows, columns=["model", "corr_this_week", "corr_last_week", "n"])
