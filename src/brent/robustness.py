"""Robustness checks (spec §7.8): run builders, variant fits, OOS comparisons, placebo and budget helpers.

`run_specs` is the single place that defines every robustness model name. A robustness run never writes over
a main-run file (`guard_run_id`) and never reaches the 2026 holdout (`guard_oos_targets`). Placebo shifts wrap
inside 2005-2025 only (`shifted_panel`). `brent.evaluate` is imported inside the functions that need it.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from brent import benchmarks as B
from brent import config as C
from brent import design as D
from brent import insample
from brent import ms
from brent import paths

WEEK = pd.Timedelta(days=7)
RESERVED_RUNS = {"main", "timing"}

# (big, small): each variant adds Iran variables to the M2-type model on the SAME sample (Clark-West applies)
NESTED_PAIRS = {("M3_alt", "M2_alt"), ("M3_aigpr", "M2"), ("M3_geo", "M2"), ("M3tone", "M2"),
                ("M3_ovx", "M2_ovx"), ("M3_hctrl", "M2_hctrl"), ("MSHAR_CI", "MSHAR_C")}

# overnight OOS queue (spec §7.8 item 11) and the order in which runs are cut when time is short [plan call]
RUN_ORDER = ["ar_alt", "hourly_ctrl", "aigpr", "tone", "gdelt_geo", "ovx", "placebo"]
CUT_ORDER = ["placebo", "tone", "ovx", "gdelt_geo", "aigpr", "hourly_ctrl"]
# final statuses, plus "not run" (a check that never started; notebook 09 section 16 fills these in)
STATUSES = ("done", "cut", "in_sample_only", "failed", "not run")


# ---------------------------------------------------------------- guards

def guard_run_id(run_id: str) -> None:
    """Refuse the main-run ids, so a robustness run can never overwrite a main-run file."""
    if run_id in RESERVED_RUNS:
        raise ValueError(f"run_id '{run_id}' is reserved for the main runs ({sorted(RESERVED_RUNS)})")


def guard_oos_targets(targets: pd.DatetimeIndex) -> None:
    """Raise if any target date lies outside C.ROBUST_OOS_TARGETS (robustness never touches the 2026 holdout)."""
    t = pd.DatetimeIndex(pd.to_datetime(targets))
    lo, hi = pd.Timestamp(C.ROBUST_OOS_TARGETS[0]), pd.Timestamp(C.ROBUST_OOS_TARGETS[1])
    bad = t[(t < lo) | (t > hi)]
    if len(bad):
        raise ValueError(f"{len(bad)} OOS targets outside {lo.date()}..{hi.date()} "
                         f"(first {bad.min().date()}, last {bad.max().date()})")


# ---------------------------------------------------------------- model names of every robustness run

def run_specs(run: str, phi_switching: bool, variant: str = C.M3_VARIANT,
              with_parents: bool = False) -> list[ms.MSSpec]:
    """Specs of a robustness run (the `model` names of forecasts_<run>.csv); `phi_switching` = the frozen phi.

    ar_alt flips phi; ovx and hourly_ctrl change the controls, sample start and z-score window; placebo_<k>
    is M3 on the column `iran_placebo` (see shifted_panel). Controls stay N->H only via ms.make_specs.

    with_parents=True (every OOS run, and the in-sample chains that do not reuse the main ladder) puts the
    nesting parents first, so each variant model starts from the smaller model it nests (M1 -> M2 -> variant).
    A first fit from scratch at 2018-12-28 otherwise lands at a degenerate optimum (team ruling 2026-11-27):
    - aigpr, gdelt_geo, tone, placebo_<k>: `M1_nest`, `M2_nest` (the main M1 and M2);
    - hourly_ctrl, ovx: `M1_hctrl` / `M1_ovx` (M1 on the run's own sample start and z-score window);
    - ar_alt and mshar already are complete chains. The parents are starting points only, never compared.
    `oos.run_oos` finds each parent with `ms.nest_parent`, so the order of the list is the fitting order.
    """
    base = ms.make_specs(phi_switching, variant)
    m3 = base["M3"]
    nest = [replace(base["M1"], name="M1_nest"), replace(base["M2"], name="M2_nest")]
    if run == "ar_alt":
        alt = ms.make_specs(not phi_switching, variant)
        return [replace(alt[k], name=f"{k}_alt") for k in ("M1", "M2", "M3")]
    if run in ("aigpr", "gdelt_geo", "tone") or run.startswith("placebo_"):
        if run == "aigpr":
            out = [ms.with_iran(m3, ("aigpr_iran",), "M3_aigpr")]
        elif run == "gdelt_geo":
            out = [ms.with_iran(m3, ("iran_gdelt_geo",), "M3_geo")]
        elif run == "tone":
            out = [ms.with_iran(m3, tuple(C.IRAN_TONE_VARS), "M3tone")]
        else:
            out = [ms.with_iran(m3, ("iran_placebo",), "M3")]
        return nest + out if with_parents else out
    if run in ("ovx", "hourly_ctrl"):
        if run == "ovx":
            tag, controls, window, start = "ovx", ("gpr", "ovx", "log_rv"), C.OVX_STD_WINDOW, C.OVX_START
        else:
            tag, controls = "hctrl", tuple(C.TVTP_CONTROLS_HOURLY)
            window, start = C.STANDARDIZE_WINDOW_HOURLY, C.HOURLY_SAMPLE_START
        s = ms.make_specs(phi_switching, variant, controls=controls)
        keys = ("M1", "M2", "M3") if with_parents else ("M2", "M3")
        return [replace(s[k], name=f"{k}_{tag}", std_window=tuple(window), start=start) for k in keys]
    if run == "mshar":
        return list(ms.make_mshar_specs(variant).values())
    raise ValueError(f"unknown robustness run '{run}'")


def shifted_panel(panel: pd.DataFrame, col: str, k: int, name: str,
                  window=("2005-01-07", "2025-12-26")) -> pd.DataFrame:
    """Copy of `panel` with column `name` = `col` rolled by k weeks inside `window`, original values outside."""
    out = panel.copy()
    s = pd.Series(out[col].to_numpy(), index=pd.DatetimeIndex(pd.to_datetime(out["date"])))
    out[name] = insample.circular_shift(s, int(k), window).to_numpy()
    return out


# ---------------------------------------------------------------- in-sample variant fits

def fit_chain(panel, end, chain: list[tuple[ms.MSSpec, str | None]], seed: int = C.SEED,
              parents: dict[str, ms.MSFit] | None = None, n_restarts: int = C.N_RESTARTS) -> dict[str, ms.MSFit]:
    """Fit specs in order; each one gets a fresh search plus a nesting start from its parent.

    A parent name is looked up in `parents` (fits made elsewhere, e.g. insample.fit_ladder), then among
    earlier chain entries; parent None = no extra start. Raises KeyError for an unknown parent.
    """
    parents = dict(parents or {})
    out: dict[str, ms.MSFit] = {}
    for spec, parent in chain:
        design = D.build_design(panel, spec, end)
        model = ms.make_model(design, spec)
        extra = ()
        if parent is not None:
            pfit = parents[parent] if parent in parents else out.get(parent)
            if pfit is None:
                raise KeyError(f"parent '{parent}' of '{spec.name}' is neither in `parents` nor earlier in the chain")
            extra = (ms.nest_start(pfit, model, spec),)
        out[spec.name] = ms.fit_ms(design, spec, start_params=None, extra_starts=extra,
                                   search_reps=C.SEARCH_REPS_FIRST, n_restarts=n_restarts, seed=seed)
    return out


def variant_row(name: str, fit: ms.MSFit, parent: ms.MSFit, beta_vars: tuple[str, ...]) -> dict:
    """One table row: LR vs the parent (lr_raw, stat, df, pvalue, negative) and the N->H beta of each var."""
    lr = insample.lr_test(parent, fit)
    row = {"model": name, "parent": parent.spec.name, "n": int(len(fit.model.endog)), "loglike": float(fit.loglike),
           "df": lr["df"], "lr_raw": lr["lr_raw"], "stat": lr["stat"], "pvalue": lr["pvalue"],
           "negative": lr["negative"]}
    ct = insample.coef_table(fit, name)
    for v in beta_vars:
        hit = ct[(ct["var"] == v) & (ct["logit"] == "N->H")]
        if len(hit) != 1:
            raise KeyError(f"'{v}' is not an N->H transition variable of '{name}'")
        h = hit.iloc[0]
        row.update({f"beta_{v}": float(h["coef"]), f"se_{v}": float(h["se"]), f"z_{v}": float(h["z"]),
                    f"p_{v}": float(h["p"])})
    row.update(converged=bool(fit.converged), degenerate=bool(fit.degenerate))
    return row


# ---------------------------------------------------------------- OOS comparison

def oos_compare(fc: pd.DataFrame, pairs: list[tuple[str, str]], measure: str = C.MAIN_RV,
                targets=C.ROBUST_OOS_TARGETS) -> pd.DataFrame:
    """QLIKE gain of `model` over `ref` (gain = qlike_ref - qlike_model, positive = model better) per pair.

    Variance forecasts (target "var") inside `targets` (checked by guard_oos_targets), scored against
    actual_<measure> on the weeks both models have (inner join on date). DM on QLIKE (dm_stat > 0 = model has
    the higher loss); Clark-West on squared error (ref = small, model = big) only for pairs in NESTED_PAIRS.
    """
    from brent import evaluate as E

    guard_oos_targets(pd.date_range(targets[0], targets[1], freq="W-FRI"))
    lo, hi = pd.Timestamp(targets[0]), pd.Timestamp(targets[1])
    f = fc[fc["target"] == "var"].copy()
    f["date"] = pd.to_datetime(f["date"])
    f = f[(f["date"] >= lo) & (f["date"] <= hi)]
    act = f"actual_{measure}"
    rows = []
    for model, ref in pairs:
        a = f.loc[f["model"] == model, ["date", "forecast", act]]
        b = f.loc[f["model"] == ref, ["date", "forecast"]]
        j = a.merge(b, on="date", suffixes=("_m", "_r")).dropna().sort_values("date")
        y, fm, fr = (j[c].to_numpy(dtype=float) for c in (act, "forecast_m", "forecast_r"))
        nested = (model, ref) in NESTED_PAIRS
        nan = float("nan")
        if len(j):
            qm, qr = float(E.qlike(y, fm).mean()), float(E.qlike(y, fr).mean())
            dm = E.dm_test(y, fm, fr, loss="qlike")
            cw = E.clark_west(y, fr, fm) if nested else {"stat": nan, "pvalue": nan}
        else:
            qm = qr = nan
            dm = cw = {"stat": nan, "pvalue": nan}
        rows.append({"model": model, "ref": ref, "n": int(len(j)), "nested": nested, "qlike_model": qm,
                     "qlike_ref": qr, "gain": qr - qm, "dm_stat": dm["stat"], "dm_pvalue": dm["pvalue"],
                     "cw_stat": cw["stat"], "cw_pvalue": cw["pvalue"]})
    return pd.DataFrame(rows, columns=["model", "ref", "n", "nested", "qlike_model", "qlike_ref", "gain", "dm_stat",
                                       "dm_pvalue", "cw_stat", "cw_pvalue"])


# ---------------------------------------------------------------- placebo helpers

def placebo_pvalue(actual: float, placebo: np.ndarray) -> float:
    """(1 + #{placebo >= actual}) / (B + 1); ties count against the actual."""
    p = np.asarray(placebo, dtype=float)
    return float((1 + int(np.sum(p >= actual))) / (len(p) + 1))


def _ssr(X: pd.DataFrame, y: pd.Series) -> float:
    """Sum of squared OLS residuals."""
    b = np.linalg.lstsq(X.to_numpy(), y.to_numpy(), rcond=None)[0]
    return float(((y.to_numpy() - X.to_numpy() @ b) ** 2).sum())


def _harx_oos(panel, x_vars, oos_targets) -> pd.Series:
    """HARX one-week-ahead variance forecasts of rv_hourly, one OLS per target (origin = target - 7 days)."""
    tg = pd.date_range(oos_targets[0], oos_targets[1], freq="W-FRI")
    return pd.Series([B.harx_forecast(panel, s - WEEK, "rv_hourly", tuple(x_vars), start=C.HOURLY_SAMPLE_START)
                      ["var_fc"] for s in tg], index=tg)


def harx_gain(panel, iran_col: str, window: tuple[str, str], oos_targets: tuple[str, str],
              c_cache: dict | None = None) -> dict:
    """HARX_CI vs HARX_C with Iran column `iran_col`: in-sample LR gain and OOS QLIKE gain vs rv_hourly.

    lr_insample = n ln(SSR_C / SSR_CI) on design.har_design rows from window[0] to window[1];
    qlike_gain_oos = mean QLIKE(HARX_C) - mean QLIKE(HARX_CI) over `oos_targets` (positive = Iran helps).
    HARX_C does not use Iran, so its SSR and forecasts are stored in `c_cache` on the first call and reused.
    """
    from brent import evaluate as E

    xc = tuple(C.X_CONTROLS)
    key = (tuple(window), tuple(oos_targets))
    if c_cache is None or c_cache.get("key") != key:
        X0, y0, _ = D.har_design(panel, window[1], "rv_hourly", xc, window[0])
        fresh = {"key": key, "ssr_C": _ssr(X0, y0), "n": int(len(y0)), "fc_C": _harx_oos(panel, xc, oos_targets)}
        if c_cache is None:
            c_cache = fresh
        else:
            c_cache.clear()
            c_cache.update(fresh)
    X1, y1, _ = D.har_design(panel, window[1], "rv_hourly", xc + (iran_col,), window[0])
    ssr_ci = _ssr(X1, y1)
    fc_ci = _harx_oos(panel, xc + (iran_col,), oos_targets)
    P = pd.Series(panel["rv_hourly"].to_numpy(), index=pd.DatetimeIndex(pd.to_datetime(panel["date"])))
    y = P.loc[fc_ci.index].to_numpy(dtype=float)
    gain = float(E.qlike(y, c_cache["fc_C"].to_numpy()).mean() - E.qlike(y, fc_ci.to_numpy()).mean())
    return {"lr_insample": float(c_cache["n"] * np.log(c_cache["ssr_C"] / ssr_ci)), "qlike_gain_oos": gain,
            "n_insample": c_cache["n"], "n_oos": int(len(y)), "ssr_C": c_cache["ssr_C"], "ssr_CI": ssr_ci}


# ---------------------------------------------------------------- distribution check (#4)

def _mix_cols(mp: pd.DataFrame):
    """Arrays (pi_H, m_N, m_H, sd_N, sd_H) as column vectors."""
    g = lambda c: mp[c].to_numpy(dtype=float)[:, None]
    return g("pi_H"), g("m_N"), g("m_H"), np.sqrt(g("s2_N")), np.sqrt(g("s2_H"))


def mixture_pdf(x, mp: pd.DataFrame) -> np.ndarray:
    """Average one-step predictive density (1/T) sum_t sum_i pi_i(t|t-1) N(x; m_i(t), s2_i) at each x."""
    x = np.atleast_1d(np.asarray(x, dtype=float))[None, :]
    pi, mn, mh, sn, sh = _mix_cols(mp)
    return ((1 - pi) * norm.pdf(x, mn, sn) + pi * norm.pdf(x, mh, sh)).mean(axis=0)


def mixture_exceed(thr: float, mp: pd.DataFrame) -> float:
    """Model P(|r| > thr): mean over weeks of sum_i pi_i P(|r| > thr | regime i)."""
    pi, mn, mh, sn, sh = _mix_cols(mp)
    ex = lambda m, s: norm.sf((thr - m) / s) + norm.cdf((-thr - m) / s)
    return float(((1 - pi) * ex(mn, sn) + pi * ex(mh, sh)).mean())


# ---------------------------------------------------------------- time budget and status log

def estimate_hours(fitlog_main: pd.DataFrame, models: list[str], n_origins: int = 365) -> float:
    """Hours for an OOS run: sum over models of the median seconds per origin in the main fitlog x n_origins.

    Rows without seconds (skipped benchmarks) are ignored. The median understates restart weeks (add a margin).
    """
    fl = fitlog_main[fitlog_main["model"].isin(models)].dropna(subset=["seconds"])
    missing = sorted(set(models) - set(fl["model"]))
    if missing:
        raise ValueError(f"no fitlog seconds for {missing}")
    return float(fl.groupby("model")["seconds"].median().sum() * n_origins / 3600)


def plan_oos_queue(hours: dict[str, float], budget_hours: float) -> tuple[list[str], list[str]]:
    """(run, skipped): RUN_ORDER names in `hours`, dropping CUT_ORDER names until the total fits the budget.

    ar_alt is never dropped, so it can stay over budget on its own.
    """
    unknown = sorted(set(hours) - set(RUN_ORDER))
    if unknown:
        raise ValueError(f"unknown OOS runs {unknown}; known: {RUN_ORDER}")
    run = [r for r in RUN_ORDER if r in hours]
    skipped = []
    for c in CUT_ORDER:
        if sum(hours[r] for r in run) <= budget_hours:
            break
        if c in run:
            run.remove(c)
            skipped.append(c)
    return run, skipped


def log_status(check: str, status: str, note: str, path: Path | None = None) -> None:
    """Upsert one row (check, status, note) of results/tables/rob_status.csv; status in STATUSES
    (done, cut, in_sample_only, failed, not run)."""
    if status not in STATUSES:
        raise ValueError(f"status '{status}' not in {STATUSES}")
    path = paths.TABLES / "rob_status.csv" if path is None else Path(path)
    cols = ["check", "status", "note"]
    t = pd.read_csv(path, dtype=str, keep_default_na=False) if path.exists() else pd.DataFrame(columns=cols)
    t = t[t["check"] != check]
    t = pd.concat([t, pd.DataFrame([[check, status, note]], columns=cols)], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    t[cols].to_csv(path, index=False)
