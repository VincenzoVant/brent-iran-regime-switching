# Findings: Brent × Iran regime switching

This file collects all our findings in one place: what we found, why we made each choice, which models forecast best and how accurate they are. Every number comes from a saved table in `results/tables/` or from the saved output of a notebook (see section 14).

**Terms used in the final report.** Test (2019-2025) = evaluation period. Calm / turbulent = normal / high-volatility regime. Iran news = Iran-related news intensity (the GDELT Iran share). Final winner = preferred specification (log HAR-X), picked on the evaluation period, so its test ranking is model-comparison evidence, not an untouched test. 2026 is the untouched holdout.

---

## 1. Summary

We model weekly Brent oil volatility with a two-regime Markov-switching model: a **calm** regime and a **turbulent** regime. The chance of switching from calm to turbulent can depend on general risk (GPR, VIX, last week's volatility) and on Iran news. Iran news is the share of GDELT news articles about events where Iran is one of the actors. We test this in sample on 2005-2025 and out of sample with one-week-ahead forecasts on 2019-2025 (the evaluation period, called test below) and 2026 (holdout).

**The three answers:**

- **RQ1. Yes.** Brent switches between a calm and a turbulent regime (bootstrap p = 0.005, on 2005-2018). The regimes differ mainly in variance: turbulent variance is about four times calm variance.
- **RQ2. No.** Iran news does not significantly raise the chance of turning turbulent once GPR, VIX and last week's volatility are in the model (Iran β = +0.22, p = 0.44; LR test M3 vs M2 p = 0.49). General geopolitical risk (GPR) does (p = 0.014).
- **RQ3. No.** Iran news does not significantly improve out-of-sample volatility forecasts (M3 vs M2 QLIKE 0.380 vs 0.386, Diebold-Mariano p = 0.72). Clark-West is borderline (p = 0.050 on test).

**Best model.** Simple linear models forecast better than the regime models. The best original model is GARCH-X (test QLIKE 0.236). The final winner after fine-tuning is **log HAR-X with GPR and VIX, without Iran news (HARX_C_log)**, test QLIKE 0.206. It does not hold up in the 2026 holdout (rank 18 of 32). The most consistent model across all periods is **GARCH-X + OVX** (rank 3, 4 and 3 of 32 in test, holdout and combined).

---

## 2. Data and setup

| Item | What we use |
|---|---|
| Weeks | Saturday-to-Friday weeks, named after the Friday. Jan 7, 2005 to Nov 6, 2026 (1,140 weeks). A Saturday event counts in the next week. |
| Brent return `r` | Weekly log change of the FRED Brent spot price, in %. Mean 0.08, SD 5.38. |
| Main target: hourly realized variance `rv_hourly` | Sum of squared hourly returns (Dukascopy) over the week, in %². Used from June 7, 2013 (earlier hourly data is unreliable). 701 weeks. |
| Other variance measures | `rv` = sum of squared daily returns; `rv_gk` = Garman-Klass range estimator. Used as checks. |
| Iran news `iran_gdelt` | Log of (GDELT articles about events with Iran as an actor / all GDELT articles), per week. Conflict and cooperation shares are used in M3tone. One empty week (June 2025 GDELT outage) carries the previous week forward. |
| Controls | GPR (geopolitical risk index), VIX (stock-market fear), last week's log variance. OVX (oil-volatility index, from May 2007) in notebook 07. All in logs. |
| Scaling | z-scores using 2005-2012 means and SDs only (no look-ahead). Every variable enters with a one-week lag. |

**Windows**

| Window | Dates | Weeks | Role |
|---|---|---|---|
| TRAIN | 2005-2012 | 417 | z-score statistics; first fits |
| VALID | 2013-2018 | 313 | tune settings only (hourly models have 291 weeks) |
| TEST | 2019-2025 | 365 | **headline** out-of-sample evaluation and model choice |
| HOLDOUT | 2026 (to Nov 6) | 45 | final check, never used for any choice |
| Combined | 2019-2026 | 410 | test + holdout; added after seeing results, never the headline |

**Forecasting design.** Expanding window, one week ahead. Each week every model is refitted on all data up to that week and forecasts next week's variance. That gives 723 weekly forecast origins (313 validation + 410 test and holdout). Regime models use **filtered** probabilities (past data only), never smoothed ones.

---

## 3. Models

**Regime models (two-regime Markov-switching AR(1) on weekly returns)**

| Model | What it is |
|---|---|
| M1 | Two regimes with different mean and variance, one shared AR coefficient φ, constant switching probabilities. |
| M2 | M1, plus GPR, VIX and last week's log variance moving the calm → turbulent switching chance (time-varying transition probabilities, TVTP). |
| M3 | M2 plus Iran news in the calm → turbulent switch. **M3 vs M2 is the Iran-news test.** |
| M3tone | M2 plus Iran conflict news and Iran cooperation news (separately). |

**Linear benchmarks (forecast the variance directly)**

| Model | What it is |
|---|---|
| RW_RV | Persistence: "next week's variance = this week's". Not fitted. |
| HAR | Regression of variance on its last week, last 4 weeks and last 13 weeks (daily RV). |
| HAR_h | HAR on hourly RV. |
| HARX_C / HARX_CI | HAR_h plus GPR and VIX (C), plus Iran news (CI). |
| GARCH_t | GARCH(1,1) with Student-t errors on weekly returns. |
| GARCHX_C / GARCHX_CI | GARCH plus last week's hourly RV, GPR and VIX in the variance equation (C), plus Iran news (CI). |

**Notebook 07 additions (32 models in total)**

| Model | What it is |
|---|---|
| `*_log` | Log versions: HAR family on log variance (HAR_log, HAR_h_log, HARX_C_log, HARX_CI_log), regime models on log variance (M1_log, M2_log, M3_log), EGARCH (GARCH on log variance). |
| `*O` (e.g. GARCHX_CO) | The X model plus OVX. |
| HAR_hd | HAR_h plus last week's last-trading-day variance. |
| COMBO | 30% M3 + 70% GARCH-X (weight tuned on validation). |
| `*_mz` | Mincer-Zarnowitz recalibration: each forecast is corrected with a rolling regression of past actuals on past forecasts. |

---

## 4. Key decisions and why

| Decision | Why | Effect |
|---|---|---|
| Two regimes, one shared φ | Notebook 03: LR test of equal φ in both regimes gives p = 0.846. | Simpler model, nothing lost. |
| Controls and Iran news act only on calm → turbulent | Turbulent spells are short and few. Letting news move the way back caused near-separation (coefficients running off to huge values). The research question is about pushing the market *into* turbulence. | Stable fits. All turbulent → calm slopes are exactly 0. |
| TVTP slopes capped at ±50 | Stops blow-ups in the weekly refits. | Fits stay bounded; weeks at the cap are logged. The constant is not capped (see the log-model limitation). |
| Spec frozen after validation | Settings were checked on 2013-2018 (all fits converged, 0 degenerate) and then locked with a fingerprint. | No setting was tuned on test or holdout. |
| Hourly RV as the main target | It measures weekly variance much more precisely than daily data. | Linear models start in June 2013 and need at least 52 weeks of hourly data before they forecast. |
| QLIKE as the main loss | Standard for variance forecasts. It stays fair when the "true" variance is measured with noise, and a few huge weeks do not dominate it the way they dominate RMSE. | All rankings use QLIKE; RMSE is shown next to it. |
| One headline test fixed in advance | We ran 297 tests (DM, CW, GW). About 15 would look significant by chance at 5%. | Headline = M3 vs M2, QLIKE, hourly RV, test period (p = 0.72). Everything else is supporting. |
| Test is the headline; holdout is a check; combined added later | The test period is long (365 weeks). 2026 is short (45 weeks) and dominated by one shock. Combined was added after seeing results. | Combined is never the headline, e.g. CW = 0.050 test (borderline), 0.044 combined. Because the best model is picked on the test period, test rankings are not an untouched final test; 2026 is. |
| Best model chosen on test with a Model Confidence Set, checked on holdout | Validation only tunes settings. | No model is picked on 2013-2018. |
| HAR and HARX_CI QLIKE treated as broken | A safety floor leaves a few forecasts almost zero (smallest 0.001 and 0.014). QLIKE punishes near-zero forecasts enormously (one week is 53% of HAR's loss). | Left out of the ranking figure, kept in all tables. Read them on RMSE. The log versions fix this. |
| Log regime models: degenerate fits reported, not refitted | M3_log is degenerate in 210 weeks (every week from Oct 2022), M2_log in 85 weeks (2025-26). The switching constant blew up; the cap covers only slopes. | Reported as a limitation. M3_log results, including its Iran result, are not relied on. |
| Always add OVX to GARCH-X | No cost in 2019-2025, significant gain in 2026. | Recommendation, not a tuned choice. |
| "Switch to GARCH-X + OVX when P(turbulent) > 0.5" | Thought of after seeing 2026. It would have hurt in 2019-2025; OVX helped only in one shock. | Further work, not a result. |
| Event dates fixed before any estimation | Avoids picking events that fit the story. | 9 Iran events and 3 non-Iran events, all in `config.py`. |

---

## 5. RQ1: are there two regimes? (notebook 03)

M1 on 2005-2018 (729 weeks):

| | Calm (N) | Turbulent (H) |
|---|---|---|
| Mean weekly return | +0.42% | −1.76% |
| Weekly variance (%²) | 12.8 (SD 3.6%) | 53.2 (SD 7.3%) |
| Expected stay | about 61 weeks | about 15 weeks |
| Weeks (filtered P(H) > 0.5) | 618 | 111 |
| AR coefficient φ | 0.045 | 0.023 |

| Test | Result |
|---|---|
| Two regimes vs one: LR | 105.6, **bootstrap p = 0.005** (199 simulations, the smallest p possible) |
| BIC | 4,236 (two) vs 4,309 (one); lower is better |
| Means equal? | LR p = 0.006 (2005-2018); p = 0.039 (2005-2025); p = 0.11 (2005-2026) |
| φ equal? | p = 0.846 (2005-2018) → one shared φ; p = 0.15 (2005-2025); p = 0.10 (2005-2026) |

On 2005-2025 two regimes still win clearly (LR 232, BIC 6,471 vs 6,667). The bootstrap was not rerun there.

**What it means.** Brent has a calm regime and a turbulent regime. The difference is mainly the size of the swings, plus a lower mean when turbulent (turbulent spells are mostly falling-price periods). P(turbulent) is high in 2008-09, the 2014-16 oil glut, late 2018, COVID 2020, 2022-23 and 2026. Weekly returns have no memory (φ near 0) in either regime. P(turbulent) should be read as **the probability of a high-variance period**, not as an "Iran crisis" label: at the two Iran events in 2005-2018 it was only 0.03.

---

## 6. RQ2: does Iran news push Brent into turbulence? (notebook 04, in sample)

All four models were fitted on 2005-2025 (1,094 weeks). All converged, none is degenerate, and the largest coefficient is about 4.4 (far from the cap).

**Calm → turbulent coefficients in M3** (z-scores, one-week lag):

| Variable | Coefficient | p |
|---|---|---|
| GPR | +0.63 | **0.014** |
| VIX | +0.72 | 0.12 |
| Last week's log variance | +0.44 | 0.48 |
| **Iran news** | **+0.22** | **0.44** |

**Likelihood-ratio tests** (LR = twice the gain in log-likelihood from adding variables):

| Test | LR | df | p |
|---|---|---|---|
| M2 vs M1 (GPR, VIX, volatility) | 9.50 | 3 | **0.023** |
| **M3 vs M2 (Iran news)** | **0.47** | 1 | **0.49** |
| M3tone vs M2 (conflict + cooperation) | 0.78 | 2 | 0.68 |

- BIC prefers M1 (6,466 < 6,477 < 6,484). AIC slightly prefers M2.
- M3tone: conflict +0.35 (p = 0.48), cooperation −0.18 (p = 0.77); Wald test of equal effects p = 0.63. The two shares correlate 0.81.
- **With 2026 included (supplement):** Iran β = +0.36, p = 0.18; LR p = 0.19. GPR p = 0.004. Still no significant Iran effect.
- **Cross-check with linear models (2013-2025):** in HAR-X the Iran coefficient has p = 0.34 (F-test p = 0.14), and adjusted R² moves only from 0.352 to 0.354. In GARCH-X the Iran weight is estimated at exactly 0 (LR p = 0.5). GPR and VIX together do help (HAR-X F-test p < 0.001, mainly VIX; GARCH-X LR p < 0.0001, mainly last week's hourly RV).

**What it means.** General geopolitical risk predicts the switch into turbulence. Iran news adds nothing significant on top. The point estimate is positive (odds × 1.25 per SD), but the 95% range (× 0.71 to × 2.19) includes "no effect". This is "no evidence of an effect", not proof of none. Iran news raises the switching chance most in a few very large Iran weeks (June-July 2025, Jan 2020), too few to matter over 20 years.

---

## 7. RQ3: does Iran news help out of sample? (notebook 06)

The headline comparison is M3 (with Iran) vs M2 (without), QLIKE on hourly RV.

| | Test 2019-2025 (365) | Holdout 2026 (45) | Combined (410) |
|---|---|---|---|
| QLIKE M2 | 0.386 | 0.398 | 0.387 |
| QLIKE M3 | 0.380 | 0.385 | 0.381 |
| M3 better by | 1.5% | 3.1% | 1.7% |
| Diebold-Mariano p (QLIKE) | **0.72** | 0.22 | 0.65 |
| Clark-West p (one-sided, squared error) | **0.050** | 0.28 | 0.044 |
| Giacomini-White p, all weeks | 0.72 | 0.22 | 0.65 |
| Giacomini-White p, high-Iran-news weeks | 0.51 | 0.41 | 0.41 |

**Iran news in the other model families**

| Pair (with vs without Iran) | Test | Holdout | Combined |
|---|---|---|---|
| GARCH-X: DM p | 0.017 (Iran better by 0.0001) | 0.78 | 0.017 |
| GARCH-X: CW p | 0.055 | 0.68 | 0.056 |
| HAR-X: DM p | 0.082 (Iran worse, floor problem) | 0.12 | 0.083 |
| HAR-X: CW p | 0.20 | 0.11 | 0.077 |
| Log HAR-X: DM p (notebook 07) | 0.045 (Iran slightly worse) | 0.22 | 0.56 |
| M3_log vs M2_log: DM p (notebook 07) | 0.0004 (Iran better) | 0.0005 (Iran **worse**) | 0.0009 |

**What it means.** M3 is slightly better than M2 in every window, but the pre-declared test is far from significant (p = 0.72). Clark-West M3 vs M2 is **borderline: p = 0.050 on test**, 0.044 combined (combined was added after seeing results, so it is not the headline). The GARCH-X Iran gain passes the 5% line, but it is 0.0001, so it is practically zero and it vanishes in 2026. The only large log-model Iran effect flips sign in 2026 and comes from degenerate fits. **Iran news gives no robust improvement in any model family.** M2 and M3 differ in only a few big weeks: the cumulative M2 − M3 loss ends at +2.7 after 410 weeks, mostly from early 2022.

---

## 8. Which model forecasts best?

### 8.1 The original 11 models (notebook 06), hourly RV

| Model | QLIKE test | QLIKE holdout | QLIKE combined | RMSE test | RMSE holdout |
|---|---|---|---|---|---|
| GARCHX_CI | **0.2364** | 0.390 | **0.253** | 72.5 | 124.8 |
| GARCHX_C | 0.2365 | 0.390 | 0.253 | 72.6 | 124.8 |
| RW_RV (persistence) | 0.257 | 0.370 | 0.269 | 78.6 | 145.6 |
| HARX_C | 0.286 | 0.389 | 0.297 | 71.5 | 113.1 |
| HAR_h | 0.306 | 0.485 | 0.326 | 74.1 | 116.5 |
| GARCH_t | 0.320 | 0.396 | 0.329 | 72.6 | 107.6 |
| M1 | 0.337 | 0.438 | 0.348 | 74.1 | 112.3 |
| M3 | 0.380 | 0.385 | 0.381 | 76.1 | 111.0 |
| M2 | 0.386 | 0.398 | 0.387 | 76.0 | 111.2 |
| HARX_CI | 4.37 (broken) | 0.318 | 3.93 | 71.4 | 112.3 |
| HAR | 1,977 (broken) | 0.920 | 1,760 | 419.4 | 118.6 |

- **Best original model: GARCHX_CI** (MCS p = 1.00), tied with GARCHX_C. The Iran term adds almost nothing; the GARCH-X design is what wins.
- **Persistence beats all three regime models.** Only the GARCH-X models beat persistence, and not significantly (DM p = 0.36). HAR_h vs persistence p = 0.40.
- **Model Confidence Set** (10% level): in test only HAR is dropped (p = 0.086). The other 10 stay, including M1-M3 (p = 0.15). In the holdout all 11 stay.
- **One-on-one (DM, test):** GARCH-X beats M3 (p < 0.001); persistence beats M3 (p = 0.008). M3 vs GARCH_t p = 0.085, vs HAR_h p = 0.19, vs M1 p = 0.26. GARCHX_C beats GARCH_t (p = 0.0004). In 2026 GARCH-X vs M3 p = 0.94.
- **Other variance measures:** on daily RV and Garman-Klass RV, GARCH-X is again best in test (0.474 and 0.251). On daily RV in 2026, M3 has the lowest QLIKE (0.562).

### 8.2 Calibration, lateness, error patterns

**Mincer-Zarnowitz** (regress actual variance on the forecast; a good forecast has intercept 0 and slope 1; p tests both together):

| Model | Slope test | p test | Slope holdout |
|---|---|---|---|
| M1 | 1.10 | 0.80 | 0.75 |
| M2 | 0.78 | 0.72 | 0.90 |
| M3 | 0.77 | 0.74 | 0.91 |
| GARCH_t | 0.73 | 0.60 | 1.06 |
| HARX_C | 0.70 | 0.0008 | 0.57 |
| GARCHX_CI | 0.59 | < 0.001 | 0.29 |
| HAR_h | 0.59 | < 0.001 | 0.43 |
| RW_RV | 0.50 | < 0.001 | 0.18 |
| COMBO (nb 07) | 0.76 | 0.063 | 0.43 |

The regime models and GARCH_t are calibrated (not rejected). The fast linear models overshoot: a slope below 1 means their high forecasts are too high, because after a spike they expect high variance to last longer than it does. GARCH-X still wins on QLIKE because it rarely forecasts far too low.

**Lateness** (correlation of the forecast with this week's vs last week's actual variance, test):

| Model | With this week | With last week |
|---|---|---|
| GARCHX_CI | 0.73 | 0.92 |
| RW_RV | 0.71 | 1.00 |
| HARX_C | 0.68 | 0.81 |
| HAR_h | 0.67 | 0.88 |
| M2 | 0.54 | 0.66 |
| M3 | 0.53 | 0.66 |
| M1 | 0.53 | 0.63 |

Every model tracks last week better than this week: **all forecasts are about one week late**. GARCH-X matches this week only a little better than persistence (0.73 vs 0.71). The regime models have the smallest gap, but they match this week worst, because their forecasts jump between two levels. Adding OVX does not change this (GARCH-X + OVX: 0.73 vs 0.92).

**Error patterns (Ljung-Box at 13 weeks):** in test every model's errors are autocorrelated (p about 0). The regime models have the strongest pattern (statistic about 230). Among the working models, GARCH-X and HAR-X have the weakest (about 100-108). In 2026 no pattern is detected (45 weeks are too few).

### 8.3 Stressed weeks (notebook 06, section G)

| Set (weeks) | Best two (mean QLIKE) | Regime models' ranks (of 9) | M3 vs M2 |
|---|---|---|---|
| Test, known in advance (37) | persistence 0.67, HARX_C 0.71 | 7, 8, 9 | M3 better, p = 0.091 |
| Test, after the fact (37) | HARX_C 0.89, GARCH-X 1.03 | 6, 7, 8 | M3 better, p = 0.066 |
| Combined, known in advance (41) | GARCH_t 0.38, persistence 0.45 | 7, 8, 9 | M3 better, p = 0.037 |
| Combined, after the fact (41) | HARX_C 1.09, persistence 1.11 | 6, 7, 8 | M3 better, p = 0.062 |

"Known in advance" = the weeks after a top-10% volatility week (a fair forecasting test). "After the fact" = the most volatile weeks themselves. The regime models are in the bottom half in every set. Persistence is first or second in three of the four sets (fourth in the test after-the-fact set). Only HAR_h beats M3 at 5% (p = 0.019, test known in advance). M3 beats M2 in all four sets (p 0.037-0.091). This is a hint only: the tests are small and were added after the main evaluation.

**Crisis episodes (mean QLIKE, 18-19 weeks each):** COVID 2020: persistence 1.12, HAR-X 1.17-1.18, GARCH-X 1.25, M3 2.27. Russia-Ukraine 2022: HAR-X 0.19-0.20, persistence 0.24, GARCH-X 0.26, M3 0.47. Hormuz 2026: HARX_CI 0.47, persistence 0.53, M3 0.59, GARCH-X 0.65.

### 8.4 Fine-tuning and the final winner (notebook 07)

All 32 models, hourly RV, QLIKE (rank of 32 in brackets):

| Model | Test | Holdout | Combined | RMSE test |
|---|---|---|---|---|
| **HARX_C_log (final winner)** | **0.206 (1)** | 0.427 (18) | 0.230 (2) | 67.4 |
| HARX_CI_log | 0.208 (2) | 0.397 (14) | 0.228 (1) | 67.5 |
| **GARCHX_CO (GARCH-X + OVX)** | 0.236 (3) | **0.363 (4)** | 0.250 (3) | 71.4 |
| GARCHX_CI (best original) | 0.236 (5) | 0.390 (11) | 0.253 (5) | 72.5 |
| HAR_h_log | 0.240 (7) | 0.460 (22) | 0.264 (7) | 68.1 |
| COMBO (30% M3 + 70% GARCH-X) | 0.256 (10) | 0.364 (6) | 0.268 (8) | 67.5 |
| RW_RV | 0.257 (11) | 0.370 (7) | 0.269 (9) | 78.6 |
| M3_log (degenerate fits) | 0.307 (19) | 0.411 (17) | 0.319 (15) | 73.6 |
| M3 | 0.380 (26) | 0.385 (9) | 0.381 (25) | 76.1 |
| HARX_CO (broken floor) | 0.454 (28) | 0.310 (2) | 0.438 (28) | 72.8 |
| HARX_CIO (broken floor) | 17.8 (30) | 0.279 (1) | 15.9 (30) | 73.0 |

**Final winner: HARX_C_log** (log HAR-X with GPR and VIX, no Iran news).
- Test QLIKE 0.206, 13% lower than GARCH-X. It significantly beats GARCH-X (DM p = 0.009) and M3 (p < 0.001).
- Combined: 2nd of 32; vs GARCH-X p = 0.07.
- **Caveat:** the 2026 holdout does not confirm it. It ranks 18th of 32 (0.427); vs GARCH-X p = 0.59, vs M3 p = 0.72.
- **The Model Confidence Set keeps all 32 models** (even HAR, p = 0.16), so the ranking is a guide, not a proof.

**GARCH-X + OVX is the most consistent model:** 3rd / 4th / 3rd. It ties GARCH-X in test (0.2358 vs 0.2365, p = 0.72) and is **significantly better in 2026 (0.363 vs 0.390, p = 0.008)**.

**COMBO** is far better than M3 alone (0.256 vs 0.380, p < 0.001), a bit worse than GARCH-X in test (p = 0.014), and better than both in 2026 (not significant). It has lower RMSE (67.5 vs 72.5) and better calibration (slope 0.76 vs 0.59). The validation weight curve is U-shaped (GARCH-X alone 0.131, M3 alone 0.159, best mix 0.123), so M3 carries information GARCH-X lacks.

**What did not help QLIKE:**
- EGARCH: worse than GARCH (EGARCHX_CI 0.287 vs 0.236, p = 0.04); about 1.0-1.2 in 2026.
- The last-day term (HAR_hd): QLIKE 151 from near-zero forecasts.
- Recalibration (`_mz`): slopes move towards 1 and RMSE falls (GARCH-X 72.5 → 68.2), but QLIKE gets worse (0.236 → 0.256, p = 0.18), because the corrected forecasts are too low more often.
- HAR-X + OVX: worse in test (0.454) from the floor problem, though best in 2026 (0.279 and 0.310; not significant).

**What did help:** log versions fix HAR's floor problem (HAR 1,977 → 0.285; HARX_CI 4.37 → 0.208), and log HAR-X beats HAR-X (0.206 vs 0.286, p < 0.001). The log regime models have lower test QLIKE than their originals (only M3_log significantly: 0.307 vs 0.380, p = 0.014), but M3_log's fits are degenerate from Oct 2022, so this gain is not reliable.

---

## 9. How accurate are the forecasts, in plain terms?

- **QLIKE** compares forecast and actual as a ratio: QLIKE = RV/f − ln(RV/f) − 1. It is 0 for a perfect forecast and grows fast when the forecast is too low. For a feel: a single week scores about 0.2 if the forecast is twice the actual, or if the actual is about 1.75 times the forecast; about 0.38 if the actual is about 2.15 times the forecast. Weekly variance is very noisy, so even the best model is often far off in a single week.
- **RMSE** is in variance units (%² per week). In 2019-2025 it is about 64-79 for the working models, against a mean weekly hourly variance of about 33. A few huge weeks (COVID 2020, March 2022, March 2026) drive RMSE, which is why it is not the main loss.
- **The best models mostly capture "volatility is persistent".** GARCH-X does not significantly beat "next week = this week" (p = 0.36). Most of the skill is persistence plus a little from VIX and GPR.
- **Calibration:** the regime models are consistent with unbiasedness (MZ not rejected, slopes 0.77-1.10). The linear models overshoot (slopes 0.50-0.70), and in 2026 much more (0.18-0.57).
- **About one week late.** No model sees a shock coming; all react the week after.
- **Weekly returns are unpredictable, as expected.** The regime models' return forecasts do not beat "next week's return = 0": RMSE ratio 1.00-1.02, direction right 50-53% of the time, Pesaran-Timmermann test never significant (p ≥ 0.18). This is a confirmation we wanted to show, not a weakness.
- **P(turbulent) is the probability of a high-variance period, as intended.** As a forecast of a single big move it does worse than always using the base rate (Brier 0.14-0.22 vs 0.116 in test). The models' own big-move probability is only a little better than the base rate (Brier 0.108-0.114 vs 0.116). P(turbulent) rises in the big episodes (2020, 2022, 2026) and stays high for weeks after, which is what a regime probability should do. This confirms RQ1 rather than exposing a flaw.
- **2026 is harder for every working model.** Big moves happen in 42% of 2026 weeks, against 13% in test. All 27 working models of the 32 have a higher QLIKE in the holdout than in test. (The 5 floor-broken HAR models look "better" only because their bad weeks were in test.) RMSE is higher for every model except the broken HAR. The linear models lose the most (GARCH-X 0.236 → 0.390, HAR_h 0.306 → 0.485, HARX_C_log 0.206 → 0.427; EGARCH worst at about 1.0-1.2). M2 and M3 lose the least (M3 0.380 → 0.385, M2 0.386 → 0.398).

---

## 10. Iran events (notebook 08)

Nine Iran events and three non-Iran events, with dates fixed before any estimation. Six models: M1, M2, M3, HARX_C_log (final winner), GARCHX_CO (GARCH-X + OVX), HAR_h.

**P(turbulent) in the event week**

| Event | In sample, M1 / M2 / M3 | Out of sample, M3: event week → week after |
|---|---|---|
| Hormuz threat 2011 | 0.02 / 0.02 / 0.01 | (training years, no forecast) |
| JCPOA exit 2018 | 0.02 / 0.02 / 0.02 | 0.20 → 0.12 |
| Tanker attacks 2019 | 0.04 / 0.03 / 0.03 | 0.86 → 0.66 (capped refits) |
| Abqaiq 2019 | 0.03 / 0.02 / 0.02 | 0.86 → 0.86 (capped refits) |
| Soleimani 2020 | 0.01 / 0.00 / 0.00 | 0.00 → 0.00 |
| Iran-Israel Apr 2024 | 0.05 / 0.07 / 0.06 | 0.06 → 0.22 |
| Iran-Israel Oct 2024 | 0.45 / 0.55 / 0.47 | 0.15 → 0.56 |
| Israel-Iran war Jun 2025 | 0.29 / 0.62 / 0.59 | 0.10 → 0.53 |
| Hormuz 2026 (holdout) | 1.00 / 1.00 / 1.00 | 0.07 → 0.90 |

- **Most Iran events did not cause turbulence.** Only Oct 2024, June 2025 and Hormuz 2026 did.
- **No model foresaw any shock.** For the recent events (Oct 2024, June 2025, Hormuz 2026) forecast P(turbulent) is low in the event week and jumps a week later. For JCPOA 2018 and the 2019 attacks, M2 and M3 already had a high P(turbulent) before the event week. That is not foresight: it was high for weeks around those dates, because those refits had slopes at the ±50 cap, so these values are less reliable.

**Mean QLIKE around the 7 Iran events of 2018-2025** (descriptive only):

| | M3 | M2 | GARCH-X + OVX | HAR_h | Final winner | M1 |
|---|---|---|---|---|---|---|
| Event week | **0.69** | 0.72 | 1.14 | 1.28 | 1.32 | 1.61 |
| Weeks 0 to +4 | 0.43 | 0.47 | 0.43 | 0.45 | **0.41** | 0.51 |

- The regime models do best in the event week, mainly because of Abqaiq (M3 3.26, linear models 5.9-7.1). Their forecasts were already high going in because of the capped refits, not because of foresight.
- Over weeks 0 to +4 the final winner is best: once the shock is known, the fast linear models catch up.
- **Hormuz 2026:** GARCH-X + OVX is best in the event week (1.47). Over weeks 0 to +4 M3 is best (1.73) and the final winner falls to 5th (2.50).
- M3 beats M2 in 5 of the 8 Iran event weeks with forecasts (7 of 10 counting COVID and Russia-Ukraine).

**Brent price checks (FRED spot):** close $71.32 on Feb 27, 2026; peak close $138.21 on Apr 7, 2026. The week to Mar 6, 2026 rose **+29.4%** (log change), **the largest weekly gain since 1987** (rank 1 of 2,041 weeks in the FRED series). Five-day moves after other events: Abqaiq +5.6% (after +11.7% on the day), June 2025 +11.1%, Oct 2024 +8.1%, Soleimani −0.4%, April 2024 −6.3%. For comparison: COVID −38.6%, Russia-Ukraine +16.2%.

**What it means.** Most Iran events move Brent by a few percent and do not start a turbulent regime. With 7 + 1 events this is a description, not a test.

---

## 11. Robustness (notebook 09)

18 checks done, 1 cut, 1 not run (`rob_status.csv`). In-sample checks use 2005-2025. Out-of-sample checks use the 365 test weeks. "Gain" = QLIKE of the reference minus QLIKE of the model (positive = model better).

| Check | Result | Conclusion |
|---|---|---|
| Placebo, in sample (Iran series shifted in time, 200 shifts) | placebo p = 0.617 | The real Iran series fits no better than shifted copies. |
| Placebo, out of sample (20 shifts) | placebo p = 0.476 | Same out of sample. |
| Placebo for HAR-X (200 shifts) | p = 0.149 in sample, 0.955 out of sample | Same for the linear model. |
| Hourly volatility as the control | Iran β +0.43 (p = 0.20), LR p = 0.16; OOS gain −0.016, DM p = 0.017 | No in-sample effect. Iran makes forecasts **significantly worse** here. |
| OVX as an extra control (from 2007, 972 weeks) | β +0.015 (p = 0.95), LR p = 0.95; OOS gain −0.012, DM p = 0.005 | No effect. Iran makes forecasts **significantly worse** here. |
| AI-based Iran GPR instead of GDELT | β −0.17 (p = 0.55), LR p = 0.54; OOS gain +0.004, DM p = 0.92 | Another Iran measure gives the same null. |
| GDELT Iran including events located in Iran | β +0.25 (p = 0.36), LR p = 0.41; OOS gain +0.013, DM p = 0.74 | Same null. |
| Tone variables | Tone level LR p = 0.029; Goldstein LR p = 0.45; OOS (M3tone vs M2) DM p = 0.74 | The tone result is likely spurious: the tone series has GDELT step breaks. |
| φ allowed to switch | β +0.21 (p = 0.46), LR p = 0.50; OOS M3_alt vs M2_alt CW p = 0.065 | The φ choice does not drive the result. |
| Iran news in the mean | θ −0.04 (p = 0.68) | No effect on average returns. |
| Post-2013 GDELT dummy | Iran β +0.51 (p = 0.090), LR p = 0.13 | Larger, but still not significant. |
| Tails (share of weeks beyond the 90/95/99% training thresholds) | 99%: actual 1.7%, M1 2.3%, one normal 0.9% | The two-regime mixture is closer to the actual tails than one normal at all three levels, but not exact: it gives too few weeks beyond 90% (M3 9.2% vs 10.6% actual) and slightly too many beyond 99%. At 99% one normal gives far too few. |
| Student-t regimes | cut | Stated as a limitation. |
| E1 extension | not run | Optional. |

**Conclusion.** The RQ2 and RQ3 answers survive every check. No other Iran measure, control set or specification gives a significant positive Iran effect. In two out-of-sample checks Iran news even makes forecasts significantly worse.

---

## 12. Why the results make sense

- **Volatility persistence dominates.** Next week's volatility is mostly this week's: persistence beats every regime model, and GARCH-X does not significantly beat it. Models that update every week with last week's volatility win. This is a well-known feature of financial volatility.
- **Regime models react late by construction.** A two-regime model needs several high weeks before the filtered probability flips, and then it forecasts one of two levels. That makes it calibrated on average but slow, steppy and late out of turbulence (strongest error autocorrelation, worst match with this week).
- **Markets price Iran risk continuously.** Iran tension is an old, known risk. Most of it is in prices (and in GPR and VIX) before a GDELT count moves. Only true surprises (Abqaiq, Hormuz 2026) move volatility, and a news count cannot see a surprise before it happens.
- **The news share is a noisy measure.** It counts articles, not their importance for oil supply. Many Iran stories (talks, sanctions, statements) have no oil impact. The conflict and cooperation shares correlate 0.92 and 0.97 with the total, so they add little new information.
- **Too few big Iran events.** Turbulent spells start only a few times in 20 years, and only three Iran events coincide with a turbulent spell. That is too little data for a precise switching coefficient, which fits the wide confidence range for β.
- **General risk beats country-specific news.** GPR already includes Iran tension along with other conflicts, so Iran news adds little on top.
- **Forward-looking data helps only in surprises.** OVX is the market's own expectation of oil volatility. It helps when a shock arrives (2026) and adds nothing in normal weeks, where past volatility already says it all.
- **2026 is one extreme shock.** The largest weekly Brent gain since 1987 sits in a 45-week holdout. Rankings there are noisy, and the fast linear models overshoot after the spike.
- **Two-level forecasts.** M1–M3 model weekly returns, so their variance forecast moves between only two levels. That is a structural handicap against HAR and GARCH, which track volatility continuously. The Iran conclusion does not depend on this, because Iran news also adds nothing in the HAR-X and GARCH-X families.
- **Weekend timing.** The largest shocks (Abqaiq 2019 and the 2026 strikes) fell on a Saturday. Forecasts are made at the Friday close, so that news could not enter the forecast before the shock week.

---

## 13. Limitations and further work

**Limitations**
- **Degenerate log regime models.** M3_log (210 weeks from Oct 2022) and M2_log (85 weeks in 2025-26) broke down after the lock; the cap covers only slopes, not the constant. Reported, not refitted. Their gains and their Iran result are not reliable.
- **Capped weekly refits from 2017 to early 2020.** Many M2/M3 refits in these years had slopes at ±50, so their P(turbulent) forecasts in 2018-2019 are less reliable. This drives the Abqaiq event-week result.
- **Floor problem.** HAR, HARX_CI, HARX_CO, HARX_CIO and HAR_hd have near-zero forecasts that break QLIKE. Read them on RMSE.
- **Low power.** The holdout has 45 weeks, the stressed sets about 40, the episodes 18-19 and the events 7 + 1. The MCS keeps all 32 models. Rankings are a guide, not proof.
- **Many tests.** 297 out-of-sample tests, none adjusted. Only the pre-declared headline counts as the answer.
- **Hourly data from June 2013 only,** so the linear models train on a shorter sample than the regime models.
- **GDELT measurement.** A feed change in 2013, a filled outage week in June 2025, and step breaks in tone.
- **Student-t regimes were not fitted** (cut).
- **Local optima.** The Markov-switching likelihood can have several local maxima. Each model's first fit screens 30 random starts, optimizes the best with BFGS and adds 3 perturbed restarts; weekly refits warm-start from the previous week, with 3 perturbed restarts every 13 weeks and whenever a sanity check fails. No global optimizer was used.

**Further work**
- Switch from the best normal-period model to GARCH-X + OVX when M3's P(turbulent) > 0.5. This was thought of after seeing 2026, and it would have hurt in 2019-2025, so it is an idea, not a result.
- Cap or regularise the switching constant so the log regime models stay well-behaved.
- Use an Iran measure tied to oil supply (shipping, Hormuz, production news) instead of all Iran events.
- Daily models, where surprise news has more room to show.
- Re-estimate the regime models with a global optimizer such as simulated annealing (Goffe, Ferrier and Rogers, 1994) to confirm the multistart estimates reach the global maximum.

---

## 14. Where each number comes from

| Result | Notebook | File (in `results/tables/` unless stated) |
|---|---|---|
| Data summary statistics | 02 | `data_summary.csv` |
| RQ1 M1 parameters, LR, bootstrap, φ and μ tests | 03 | `rq1_params_M1.csv`, `rq1_tests.csv`, `rq1_bootstrap_draws.csv` |
| RQ1 on 2005-2025 and 2005-2026 | 04 | `rq1_tests_2005_2025.csv`, `rq1_tests_2026.csv` |
| RQ2 coefficients, LR tests, fit summary | 04 | `rq2_coefficients.csv`, `rq2_lr_tests.csv`, `rq2_fit_summary.csv`, `rq2_m3tone.csv` |
| RQ2 with 2026 | 04 | `rq2_*_2026.csv` |
| HAR-X and GARCH-X in sample | 04 | `harx_insample.csv`, `harx_ftest.csv`, `garchx_insample.csv` |
| Losses (QLIKE, RMSE), all measures and windows | 06 | `vol_losses.csv` |
| Diebold-Mariano tests | 06 | `vol_dm.csv` |
| Clark-West, Giacomini-White | 06 | `vol_cw_gw.csv` |
| Model Confidence Set, best original model | 06 | `vol_mcs.csv`, `best_original.csv` |
| Mincer-Zarnowitz, Ljung-Box, lateness | 06 | `vol_mz.csv`, `ljung_box.csv`, `lateness.csv` |
| Crisis episodes, stressed weeks | 06 | `vol_episodes.csv`, `vol_stress.csv` |
| Return forecasts, P(turbulent) and big-move scores | 06 | `ret_eval.csv`, `phigh_eval.csv` |
| All 32 models' losses | 07 | `ft_losses.csv` |
| Improvements vs originals, log models, Iran in logs | 07 | `ft_part1_dm.csv`, `ft_part2_dm.csv`, `ft_part2_iran.csv` |
| Recalibration and COMBO calibration, lateness | 07 | `ft_part1_mz.csv`, `ft_part1_lateness.csv` |
| COMBO weight curve | 07 | `ft_combo_weight_curve.csv` |
| Fit failures and degenerate weeks | 07 | `ft_fit_counts.csv` |
| MCS of 32, final winner, winner tests | 07 | `ft_mcs.csv`, `final_winner.csv`, `ft_winner_dm.csv` |
| Capped refits by week | 05 | `results/fits/fitlog_main.csv` (column `at_cap`) |
| Event-week probabilities and losses | 08 | `event_table.csv` |
| Brent price facts | 08 | `deck_fact_checks.csv` |
| Robustness status and results | 09 | `rob_status.csv`, `rob_*.csv`, `placebo_insample.csv`, `placebo_oos.csv`, `placebo_harx.csv` |
| Hand-off numbers | 09 | `handoff_numbers.csv` |

---

## Glossary of statistics

- **QLIKE:** loss for variance forecasts, RV/f − ln(RV/f) − 1. Zero when the forecast equals the actual; it punishes forecasts that are too low most. Lower is better.
- **RMSE:** root mean squared error, the typical size of the miss in variance units (%²). Lower is better.
- **LR (likelihood-ratio) test:** does adding variables raise the fit (log-likelihood) by more than chance would? p below 0.05 = significant.
- **Bootstrap p:** p-value from simulating data under the simpler model (one regime) and counting how often the test statistic is as large as the real one. Used because the usual LR p is not valid for "one vs two regimes".
- **DM (Diebold-Mariano):** tests whether two models' average losses differ.
- **CW (Clark-West):** a one-sided test for nested models (M3 contains M2). It corrects for the noise the extra variable adds, so it finds small gains more easily than DM.
- **GW (Giacomini-White):** tests whether one model forecasts better, either over all weeks or in certain weeks, such as high-Iran-news weeks.
- **MCS (Model Confidence Set):** the set of models that cannot be told apart from the best at the 10% level, testing all models at once.
- **MZ (Mincer-Zarnowitz):** regress the actual on the forecast; an unbiased forecast has intercept 0 and slope 1.
- **Ljung-Box:** tests whether forecast errors are correlated over time (a pattern the model missed).
- **Brier score:** mean squared error of a probability forecast. Lower is better.
- **Significant:** p < 0.05. Values near 0.05 are called borderline.
