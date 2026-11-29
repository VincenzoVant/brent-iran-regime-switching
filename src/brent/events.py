"""Event table and factual market checks for the Iran events (spec 7.7, plan 3 task 4).

`event_table` lines up, for each event, the weeks k = -4..+4 around the event week (the Saturday->Friday
week that contains the event, via `weekly.week_ending`) with: the in-sample filtered P(H), the out-of-sample
forecasts that TARGET each week, the QLIKE of the variance forecast, and the Iran news variables.
The Brent helpers (`weekly_change_rank`, `peak_after`, `reaction_day`, `move`) only check dates and
market moves; they compare nothing against claims of any earlier pitch.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from brent import config as C
from brent import evaluate as E
from brent import weekly

WEEK = pd.Timedelta(days=7)
EVENT_MODELS = ("M1", "M2", "M3", "HARX_C_log", "GARCHX_CO", "HAR_h")   # regime models, final winner, GARCH-X + OVX, HAR
MS_MODELS = ("M1", "M2", "M3")                                          # the only ones with P(H)
TABLE_COLS = ["event_id", "iran", "label", "event_date", "event_week", "k", "week", "split", "holdout", "model",
              "filt_P_H", "oos_pi_H", "qlike", "measure", "iran_conflict", "iran_coop", "actual", "var_fc"]


def _qlike(actual: float, f: float) -> float:
    """One week's QLIKE via `evaluate.qlike` (the single implementation); NaN instead of raising when either
    input is missing or not positive (event windows often run into weeks without a forecast)."""
    if not (np.isfinite(actual) and np.isfinite(f)) or actual <= 0 or f <= 0:
        return np.nan
    return float(E.qlike(actual, f))


def _split_of(week: pd.Timestamp) -> str:
    """train / validation / test / holdout by the week's date."""
    if week <= pd.Timestamp(C.TRAIN[1]):
        return "train"
    if week <= pd.Timestamp(C.VALID[1]):
        return "validation"
    return "test" if week <= pd.Timestamp(C.TEST[1]) else "holdout"


def _indexed(df: pd.DataFrame) -> pd.DataFrame:
    """Frame indexed by a datetime `date` (accepts `date` as a column or already as the index)."""
    out = df.copy()
    if "date" in out.columns:
        out["date"] = pd.to_datetime(out["date"])
        out = out.set_index("date")
    return out


def event_table(events, panel, fc, filt, k: int = 4, measure: str = C.MAIN_RV) -> pd.DataFrame:
    """Long table: one row per event x k (-k..+k) x model in EVENT_MODELS.

    events: tuples (id, date, label, ...). panel: weekly panel (`date`, `r`, `rv*`, iran_conflict, iran_coop).
    fc: forecasts (`date` = target week, `model`, `target`, `forecast`). filt: `date, model, xi_H`.
    Weeks outside the panel are dropped; anything missing is NaN. `holdout` = event week after C.TEST[1].
    Extra columns `actual` (measure RV of the week) and `var_fc` (variance forecast) feed the event plots.
    """
    pn = _indexed(panel)
    fc = fc.copy()
    fc["date"] = pd.to_datetime(fc["date"])
    p_high = fc[fc["target"] == "p_high"].set_index(["model", "date"])["forecast"]
    var = fc[fc["target"] == "var"].set_index(["model", "date"])["forecast"]
    ft = filt.copy()
    ft["date"] = pd.to_datetime(ft["date"])
    xi = ft.set_index(["model", "date"])["xi_H"]
    non_iran = {e[0] for e in C.NON_IRAN_EVENTS}
    rows = []
    for ev in events:
        eid, edate = ev[0], pd.Timestamp(ev[1])
        label = ev[2] if len(ev) > 2 else ""
        ew = weekly.week_ending(edate)
        for j in range(-k, k + 1):
            wk = ew + j * WEEK
            if wk not in pn.index:                                   # before the panel start or past its end
                continue
            actual = pn.at[wk, measure] if measure in pn.columns else np.nan
            for m in EVENT_MODELS:
                is_ms = m in MS_MODELS
                f_var = var.get((m, wk), np.nan)
                rows.append({
                    "event_id": eid, "iran": eid not in non_iran, "label": label, "event_date": edate,
                    "event_week": ew, "k": j, "week": wk, "split": _split_of(wk),
                    "holdout": bool(ew > pd.Timestamp(C.TEST[1])), "model": m,
                    "filt_P_H": xi.get((m, wk), np.nan) if is_ms else np.nan,
                    "oos_pi_H": p_high.get((m, wk), np.nan) if is_ms else np.nan,
                    "qlike": _qlike(actual, f_var), "measure": measure,
                    "iran_conflict": pn.at[wk, "iran_conflict"] if "iran_conflict" in pn.columns else np.nan,
                    "iran_coop": pn.at[wk, "iran_coop"] if "iran_coop" in pn.columns else np.nan,
                    "actual": actual, "var_fc": f_var})
    return pd.DataFrame(rows, columns=TABLE_COLS)


# =====================================================================================
# Brent market checks (daily spot closes)
# =====================================================================================

def _sorted(brent_daily: pd.DataFrame) -> pd.DataFrame:
    """Daily closes sorted by date with a datetime `date` column."""
    b = brent_daily.copy()
    b["date"] = pd.to_datetime(b["date"])
    return b.sort_values("date").reset_index(drop=True)


def weekly_change_rank(brent_daily: pd.DataFrame, week_end, how: str = "log") -> dict:
    """Friday-to-Friday change of the week ending `week_end` and its rank among all changes since 1987-05-22.

    how = "log" (100 x ln ratio, the panel's r) or "pct". Rank 1 = largest gain. Uses weekly.weekly_brent so
    the week rules are the panel's.
    """
    weeks = weekly.fridays(start="1987-05-22", end=C.FREEZE_DATE)
    wb = weekly.weekly_brent(_sorted(brent_daily), weeks)
    ch = wb["r"] if how == "log" else 100 * (np.exp(wb["r"] / 100) - 1)
    ch = ch.dropna()
    we = pd.Timestamp(week_end)
    c = ch.get(we, np.nan)
    rank = int((ch > c).sum() + 1) if np.isfinite(c) else np.nan
    return {"change": float(c), "rank": rank, "n": int(len(ch))}


def peak_after(brent_daily: pd.DataFrame, start, end) -> dict:
    """Highest daily close between start and end (inclusive) and its date."""
    b = _sorted(brent_daily)
    w = b[(b["date"] >= pd.Timestamp(start)) & (b["date"] <= pd.Timestamp(end))]
    i = w["brent"].idxmax()
    return {"peak": float(w.at[i, "brent"]), "date": w.at[i, "date"]}


def reaction_day(brent_daily: pd.DataFrame, date) -> pd.Timestamp:
    """First trading day on or after `date` (a Saturday event reacts on Monday)."""
    b = _sorted(brent_daily)
    return b.loc[b["date"] >= pd.Timestamp(date), "date"].iloc[0]


def move(brent_daily: pd.DataFrame, date, after_days: int) -> float:
    """Percent move vs the last close strictly before `date`.

    after_days = 0: the first close on or after `date` (the reaction day).
    after_days = n: the close n trading days after the reaction day.
    """
    b = _sorted(brent_daily)
    d = pd.Timestamp(date)
    before, after = b.loc[b["date"] < d, "brent"], np.flatnonzero(b["date"] >= d)
    if len(before) == 0 or len(after) == 0 or after[0] + after_days >= len(b):
        return np.nan                                              # no data on one side of the date
    base, pos = before.iloc[-1], int(after[0]) + after_days
    return float(100 * (b["brent"].iloc[pos] / base - 1))


def fact_check_table(brent_daily: pd.DataFrame, intraday_daily: pd.DataFrame | None, events) -> pd.DataFrame:
    """Factual checks, one row each: columns check, instrument, date, value, detail.

    (a) spot close 2026-02-27, the spot peak close after it; the Dukascopy CFD intraday high over the same
        window as its own row (never mixed with spot);
    (b) the week ending 2026-03-06: change, rank, n;
    (c) for every event: reaction day, reaction move and the 5-trading-day move.
    """
    spot = "FRED spot"
    rows = []
    b = _sorted(brent_daily)
    t0, end = pd.Timestamp("2026-02-27"), pd.Timestamp(C.FREEZE_DATE)
    close0 = b.loc[b["date"] == t0, "brent"]
    rows.append({"check": "close_2026-02-27", "instrument": spot, "date": t0,
                 "value": float(close0.iloc[0]) if len(close0) else np.nan, "detail": ""})
    pk = peak_after(b, t0 + pd.Timedelta(days=1), end)
    rows.append({"check": "peak_close_after", "instrument": spot, "date": pk["date"], "value": pk["peak"],
                 "detail": f"window {(t0 + pd.Timedelta(days=1)).date()} to {end.date()}"})
    if intraday_daily is not None:
        idd = intraday_daily.copy()
        idd["date"] = pd.to_datetime(idd["date"])
        w = idd[(idd["date"] > t0) & (idd["date"] <= end)]
        if len(w):
            i = w["high"].idxmax()
            rows.append({"check": "intraday_high_after", "instrument": "Dukascopy CFD", "date": w.at[i, "date"],
                         "value": float(w.at[i, "high"]), "detail": "same window as the spot peak"})
    wk = weekly_change_rank(b, "2026-03-06")
    rows.append({"check": "week_2026-03-06_change", "instrument": spot, "date": pd.Timestamp("2026-03-06"),
                 "value": wk["change"], "detail": f"log % change; rank {wk['rank']} of {wk['n']} (1 = largest gain)"})
    for ev in events:
        d = pd.Timestamp(ev[1])
        has_rd = (b["date"] >= d).any()
        rd = reaction_day(b, d) if has_rd else pd.NaT
        rows.append({"check": "reaction_move", "instrument": spot, "date": d, "value": move(b, d, 0),
                     "detail": f"{ev[0]}: reaction day {rd.date() if has_rd else "n/a"}"})
        rows.append({"check": "move_5d", "instrument": spot, "date": d, "value": move(b, d, 5),
                     "detail": f"{ev[0]}: 5 trading days after {rd.date() if has_rd else "n/a"}"})
    return pd.DataFrame(rows, columns=["check", "instrument", "date", "value", "detail"])
