"""Tests for events.py (event table, weekly change rank, reaction moves). Fixtures are local to this file."""
import numpy as np
import pandas as pd
import pytest

from brent import config as C
from brent import events as EV

WEEKS = pd.date_range("2005-01-07", "2026-11-06", freq="W-FRI")


def toy_panel_full():
    rng = np.random.default_rng(405)
    n = len(WEEKS)
    return pd.DataFrame({"date": WEEKS, "r": rng.standard_normal(n), "rv": rng.uniform(1, 20, n),
                         "rv_hourly": rng.uniform(1, 20, n), "iran_conflict": rng.normal(-4, 1, n),
                         "iran_coop": rng.normal(-4.5, 1, n)})


def toy_fc_full():
    rng = np.random.default_rng(1)
    d = pd.date_range("2013-01-04", "2026-11-06", freq="W-FRI")
    rows = []
    for m in ("M1", "M2", "M3"):
        rows.append(pd.DataFrame({"date": d, "model": m, "target": "p_high", "forecast": rng.uniform(0, 1, len(d))}))
    for m in ("M1", "M2", "M3", "HARX_C_log", "GARCHX_CO", "HAR_h"):
        rows.append(pd.DataFrame({"date": d, "model": m, "target": "var", "forecast": rng.uniform(2, 15, len(d))}))
    f = pd.concat(rows, ignore_index=True)
    f["origin"] = f["date"] - pd.Timedelta(days=7)
    return f


def toy_filt():
    rng = np.random.default_rng(2)
    return pd.concat([pd.DataFrame({"date": WEEKS, "model": m, "xi_H": rng.uniform(0, 1, len(WEEKS))})
                      for m in ("M1", "M2", "M3")], ignore_index=True)


def _daily(dates, closes):
    return pd.DataFrame({"date": pd.to_datetime(dates), "brent": closes})


def toy_brent_weekly():
    # Friday closes 100, 110, 104.5, 106.59 (changes +10%, -5%, +2%)
    return _daily(["2019-12-27", "2020-01-03", "2020-01-10", "2020-01-17"], [100, 110, 104.5, 106.59])


def toy_brent_move():
    d = pd.bdate_range("2020-01-02", "2020-01-17")
    c = {"2020-01-02": 99, "2020-01-03": 102, "2020-01-06": 101, "2020-01-07": 103, "2020-01-08": 104,
         "2020-01-09": 105, "2020-01-10": 106, "2020-01-13": 107, "2020-01-14": 108, "2020-01-15": 109,
         "2020-01-16": 110, "2020-01-17": 111}
    return _daily(d, [c[x.strftime("%Y-%m-%d")] for x in d])


def toy_brent_daily_business():
    d = pd.bdate_range("2019-09-01", "2026-03-31")
    return _daily(d, 80 + np.arange(len(d)) * 0.01)


def test_event_week_mapping_and_offsets():                       # Review focus 1
    t = EV.event_table(C.EVENTS, toy_panel_full(), toy_fc_full(), toy_filt(), k=4)
    a = t[(t.event_id == "abqaiq_2019") & (t.model == "M2")].sort_values("k")
    assert a["event_week"].iloc[0] == pd.Timestamp("2019-09-20") and list(a["k"]) == list(range(-4, 5))
    assert a.loc[a.k == 0, "week"].iloc[0] == pd.Timestamp("2019-09-20")
    row = a.loc[a.k == 0].iloc[0]                                 # oos_pi_H at k=0 is the forecast TARGETING that week
    fc = toy_fc_full()
    assert row["oos_pi_H"] == fc[(fc.model == "M2") & (fc.target == "p_high") & (fc.date == pd.Timestamp("2019-09-20"))]["forecast"].iloc[0]
    assert row["split"] == "test" and row["iran"] and not row["holdout"]


def test_training_window_event_has_no_oos_but_keeps_actual_columns():       # Review focus 4
    t = EV.event_table(C.EVENTS, toy_panel_full(), toy_fc_full(), toy_filt(), k=4)
    h = t[(t.event_id == "hormuz_2011") & (t.model == "M3")]
    assert h["oos_pi_H"].isna().all() and h["qlike"].isna().all() and h["iran_conflict"].notna().all()
    assert h["filt_P_H"].notna().all()


def test_2026_event_is_flagged_holdout_and_window_stops_at_panel_end():
    t = EV.event_table(C.EVENTS, toy_panel_full(), toy_fc_full(), toy_filt(), k=4)
    h = t[t.event_id == "hormuz_2026"]
    assert h["holdout"].all() and h["event_week"].iloc[0] == pd.Timestamp("2026-03-06")
    assert t[t.event_id == "abqaiq_2019"]["holdout"].eq(False).all()
    short = toy_panel_full().query("date <= '2026-03-13'")           # panel ends 1 week after the event
    t2 = EV.event_table(C.EVENTS, short, toy_fc_full(), toy_filt(), k=4)
    assert t2[t2.event_id == "hormuz_2026"]["k"].max() == 1


def test_non_iran_events_are_included_with_iran_false():
    ev = C.EVENTS + [(i, d, i, "") for i, d in C.NON_IRAN_EVENTS]
    t = EV.event_table(ev, toy_panel_full(), toy_fc_full(), toy_filt(), k=4)
    assert set(t.loc[~t.iran, "event_id"]) == {"lehman_2008", "covid_2020", "russia_ukraine_2022"}


def test_qlike_matches_formula():
    t = EV.event_table(C.EVENTS, toy_panel_full(), toy_fc_full(), toy_filt(), k=0)
    r = t[(t.event_id == "abqaiq_2019") & (t.model == "HAR_h")].iloc[0]
    x = r["actual"] / r["var_fc"]
    assert np.isclose(r["qlike"], x - np.log(x) - 1)


def test_weekly_change_rank_and_peak():
    b = toy_brent_weekly()
    r = EV.weekly_change_rank(b, "2020-01-03")
    assert r["rank"] == 1 and r["n"] == 3
    assert EV.weekly_change_rank(b, "2020-01-10")["rank"] == 3
    assert EV.peak_after(b, "2020-01-03", "2020-01-17")["date"] == pd.Timestamp("2020-01-03")


def test_move_reaction_semantics():
    b = toy_brent_move()
    assert np.isclose(EV.move(b, "2020-01-04", 0), 100 * (101 / 102 - 1))      # Saturday: base Fri Jan 3, reaction Mon Jan 6
    assert np.isclose(EV.move(b, "2020-01-04", 5), 100 * (107 / 102 - 1))      # 5 trading days after Jan 6 = Jan 13
    assert np.isclose(EV.move(b, "2020-01-08", 0), 100 * (104 / 103 - 1))      # weekday: base Jan 7, reaction Jan 8
    assert EV.reaction_day(b, "2020-01-04") == pd.Timestamp("2020-01-06")


@pytest.mark.parametrize("d", ["2019-09-14", "2024-04-13", "2026-02-28"])   # all Saturdays
def test_saturday_events_react_on_monday(d):
    b = toy_brent_daily_business()
    assert pd.Timestamp(d).weekday() == 5
    assert EV.reaction_day(b, d) == pd.Timestamp(d) + pd.Timedelta(days=2)


def test_fact_check_table_without_intraday():
    b = toy_brent_daily_business()
    t = EV.fact_check_table(b, None, C.EVENTS)
    assert not (t["instrument"] == "Dukascopy CFD").any()
    assert {"reaction_move", "move_5d"} <= set(t["check"])
    assert (t["check"] == "reaction_move").sum() == len(C.EVENTS)


def test_fact_check_table_labels_intraday_separately():
    b = toy_brent_daily_business()
    intra = pd.DataFrame({"date": pd.bdate_range("2026-02-27", "2026-04-30"), "high": 120.0})
    t = EV.fact_check_table(b, intra, C.EVENTS)
    d = t[t["instrument"] == "Dukascopy CFD"]
    assert len(d) == 1 and d["value"].iloc[0] == 120.0


def test_event_table_has_the_six_models_and_p_high_only_for_regime_models():
    t = EV.event_table(C.EVENTS, toy_panel_full(), toy_fc_full(), toy_filt(), k=0)
    assert set(t["model"]) == set(EV.EVENT_MODELS) == {"M1", "M2", "M3", "HARX_C_log", "GARCHX_CO", "HAR_h"}
    late = t[t.event_id == "abqaiq_2019"].set_index("model")
    assert late.loc[list(EV.MS_MODELS), "oos_pi_H"].notna().all()
    assert late.loc[["HARX_C_log", "GARCHX_CO", "HAR_h"], ["filt_P_H", "oos_pi_H"]].isna().all().all()
