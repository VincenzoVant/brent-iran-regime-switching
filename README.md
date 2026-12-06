# Brent × Iran Regime-Switching

MGTF 405 Business Forecasting, Group 7 final project (due Mon Dec 7, 2026).

We model weekly Brent oil volatility with a **two-regime Markov-switching model**: a calm regime and a turbulent regime, where the chance of switching can depend on news. The news is the share of GDELT news articles about events where Iran is one of the actors, next to general geopolitical risk (GPR) and stock-market fear (VIX). In the report the two regimes are called normal and high-volatility, 2019-2025 is the evaluation period, and the Iran variable is Iran-related news intensity. Three research questions:

- **RQ1.** Does Brent switch between a calm and a turbulent regime? (notebook 03)
- **RQ2.** Does Iran news push Brent from calm into turbulent, in sample? (notebook 04, checked in 09)
- **RQ3.** Does Iran news improve out-of-sample volatility forecasts, and which model forecasts best? (notebooks 05 to 07)

## Headline findings

- **Two regimes exist (RQ1).** The bootstrap test against one regime gives p = 0.005. The two regimes differ in volatility, and the carry-over of last week's return is the same in both.
- **Iran news adds little (RQ2).** On 2005-2025 the Iran effect is +0.22 (p = 0.44) and the likelihood-ratio test of M3 vs M2 gives p = 0.49. General risk matters more: the controls are jointly significant (p = 0.023) and GPR is significant on its own (p = 0.014).
- **Iran news does not forecast better (RQ3).** M3 (with Iran news) vs M2 (without): QLIKE loss 0.380 vs 0.386 on the 2019-2025 evaluation period. Tests are not significant (Diebold-Mariano p = 0.72); the Clark-West test is borderline (p = 0.050).
- **Simple linear models forecast better than the regime models.** The best original model is GARCH-X (QLIKE 0.237; 0.236 with Iran news, a negligible gain). The "next week = this week" baseline (0.257) beats every regime model. The best model on 2019-2025 is a log HAR-X with GPR and VIX, without Iran news (QLIKE 0.206). It was picked on that period, and it falls to rank 18 of 32 in the 2026 holdout.
- **No model anticipated the shocks.** Around the Iran events, most did not cause turbulence, and for the October 2024, June 2025 and 2026 shocks, no model's turbulence probability rose before the event week. It jumps a week later. In the 2026 holdout every working model does worse, the linear ones most. GARCH-X with OVX (oil volatility index) is the most consistent model across the evaluation period and the holdout.
- **Known limit.** The log versions of M2 and M3 gave degenerate fits in some periods. We report this and do not refit.

The full write-up with all numbers is in [`docs/findings.md`](docs/findings.md).

## Setup

Uses [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync          # creates .venv and installs the `brent` package
uv run pytest -q # all tests should pass before any notebook work
```

In VS Code or Jupyter, choose the kernel `.venv/bin/python`. Code lives in `src/brent/` (`config.py` holds every constant and decision). Notebooks are in `notebooks/`.

## Data notes

- **Notebook 01 is the only one that uses the internet.** By default it uses the frozen files already in `data/raw/` and prints `skip` for every download. All other notebooks run offline.
- **Re-downloading GDELT** needs a Google Cloud project id in a git-ignored `.env` file: `BRENT_GCP_PROJECT=<id>`. Never commit it. Install the extra libraries with `uv sync --group gdelt --group intraday`.
- **Dukascopy intraday files** (`data/raw/brent_intraday_daily.csv`, `brent_intraday_removed.csv`) are git-ignored. Notebook 01, section 5, recreates them (a few minutes, no account needed; `uv sync --group intraday`). The committed `data/processed/weekly_panel.csv` already holds the weekly hourly columns, so later notebooks do not need this step.
- All data stops at Fri Nov 6, 2026 (the freeze date).

## Run order

Every notebook runs top to bottom with **Restart, then Run All**, in order 01 to 09. No environment variables are needed. Run times below are for a fresh clone (saved results are reused).

| # | Notebook | What it does or answers | Run time | Main outputs |
|---|---|---|---|---|
| 01 | `01_fetch_data` | Gets and checks all raw data (FRED, GPR, GDELT, Dukascopy) | seconds (frozen files) | `data/raw/*.csv`, `manifest.csv` |
| 02 | `02_weekly_panel` | Builds one weekly table (Saturday to Friday weeks) | under 1 min | `data/processed/weekly_panel.csv` |
| 03 | `03_rq1_regimes` | RQ1: are there two regimes? Fixes the carry-over (φ) decision | under 1 min (bootstrap reused; 1-3 min with `FORCE_BOOT = True`) | `results/tables/rq1_*.csv`, `results/frozen/rq1_decision.json` |
| 04 | `04_rq2_explain` | RQ2: does Iran news move the switching chance, in sample? | about 1 min | `results/tables/rq2_*.csv`, `results/fits/insample_filtered_2005_2026.csv` |
| 05 | `05_oos_forecasts` | Expanding-window forecasts, 723 weekly origins | under 1 min (loads the saved forecasts; a full refit with `FORCE_OOS = True` takes about 6 min) | `results/forecasts/forecasts_main.csv`, `results/fits/params_main.csv` |
| 06 | `06_evaluation` | RQ3: ranks the models, tests Iran news, diagnostics, stressed weeks | under 1 min | `results/tables/vol_*.csv`, `best_original.csv`, `results/figures/compare_*.png` |
| 07 | `07_finetuning` | Log models, OVX, model average, recalibration; settings tuned on 2013-2018 only; best model picked on 2019-2025 | **about 20 min on a fresh clone** (checkpoints are not in git, so it refits the 15 new models); seconds once checkpoints exist | `results/forecasts/forecasts_tuned.csv`, `results/tables/ft_*.csv`, `final_winner.csv` |
| 08 | `08_events` | Nine Iran events and three non-Iran events, with six models | under 1 min | `results/tables/event_table.csv`, `results/figures/event_*.png` |
| 09 | `09_robustness` | Does the RQ2 answer survive other choices (placebos, other indices, tone, distribution)? Also the hand-off numbers | under 1 min (reloads its saved long jobs); about 2 h if they are redone (`FORCE_*` flags) | `results/tables/rob_*.csv`, `placebo*`, `handoff*` |

Notes on long runs:

- **Notebook 07 is the only slow one on a fresh clone.** It saves progress after every week in `results/checkpoints/` (git-ignored) and resumes from it. Without checkpoints it refits all 723 weeks (about 20 min) and rewrites `forecasts_tuned.csv`. A checkpoint is ignored if a setting changed (the settings hash no longer matches).
- Notebook 05 loads the committed `forecasts_main.csv` and refits only with `FORCE_OOS = True` (about 6 min, also resumable from checkpoints).
- Notebook 09 reloads its saved long jobs (in-sample placebo about 20 min, HARX placebo 2-3 min, out-of-sample runs about 1.5 h). It redoes one only if its saved file is missing or its `FORCE_*` flag is `True`.
- Settings are frozen in `src/brent/config.py` (and `results/frozen/`). Do not change them: the saved forecasts depend on them.

## Where results live

- `results/tables/`: every table as CSV.
- `results/figures/`: every figure as PNG.
- `results/forecasts/`: saved out-of-sample forecasts (notebooks 05 and 07).
- `results/fits/`: saved model parameters and fit logs.
- `results/frozen/`: decisions locked before testing (regime decision, spec fingerprints, z-score statistics).
- `results/checkpoints/`: resume files (git-ignored).

## More documentation

- [`docs/findings.md`](docs/findings.md): the full findings write-up.
- [`docs/superpowers/specs/`](docs/superpowers/specs/): the design spec, including its change log.
