# Model development document

> **New to finance?** Read the [plain-English report](plain_english_report.md) first. It explains the whole project in everyday words, and its [key](plain_english_report.md#the-key) explains the abbreviations.
>
> **Quick key:** PD = chance of default · LGD = share of the debt lost · EAD = amount owed · ECL = money set aside for expected losses · IRB = the bank rulebook's capital formula · EC = our own capital estimate · AUC = how well a model ranks risk (0.5 guessing, 1 perfect) · ρ = how much borrowers fail together · VaR 99.9% = the loss beaten in 1 year out of 1,000.

US residential mortgages, Freddie Mac Single-Family Loan-Level Dataset (sample files).

This document records how each model was built: data, design, mathematics, results and limitations. It grows phase by phase. This version covers **Phase 3: PD, LGD and EAD**, **Phase 3b: expected credit loss (ECL)**, **Phase 4: the Merton structural model**, **Phase 5: Vasicek and Basel IRB capital**, **Phase 6: the multivariate Gaussian copula**, **Phase 7: portfolio loss, VaR, ES and economic capital**, **Phase 8: stress testing** and the **adopted ECL** after the Phase 8 decisions (§25). The validation of every model is in the separate [model_validation.md](model_validation.md); the results on one page are in [findings.md](findings.md).

The worked material (charts, the 12-point learning sections and the code walkthrough) is in:
- [notebooks/02_pd_model.ipynb](../notebooks/02_pd_model.ipynb)
- [notebooks/03_lgd_ead_model.ipynb](../notebooks/03_lgd_ead_model.ipynb)
- [notebooks/03b_ecl.ipynb](../notebooks/03b_ecl.ipynb)
- [notebooks/04_merton.ipynb](../notebooks/04_merton.ipynb)
- [notebooks/05_vasicek_irb.ipynb](../notebooks/05_vasicek_irb.ipynb)
- [notebooks/06_gaussian_copula.ipynb](../notebooks/06_gaussian_copula.ipynb)
- [notebooks/07_portfolio_capital.ipynb](../notebooks/07_portfolio_capital.ipynb)
- [notebooks/08_stress_validation.ipynb](../notebooks/08_stress_validation.ipynb)

To rebuild every number by hand, follow [walkthroughs/phase3_pd_lgd_ead.md](walkthroughs/phase3_pd_lgd_ead.md) , [walkthroughs/phase3b_ecl.md](walkthroughs/phase3b_ecl.md), [walkthroughs/phase4_merton.md](walkthroughs/phase4_merton.md), [walkthroughs/phase5_vasicek_irb.md](walkthroughs/phase5_vasicek_irb.md), [walkthroughs/phase6_gaussian_copula.md](walkthroughs/phase6_gaussian_copula.md), [walkthroughs/phase7_portfolio_capital.md](walkthroughs/phase7_portfolio_capital.md) and [walkthroughs/phase8_stress_validation.md](walkthroughs/phase8_stress_validation.md).

Nothing here claims regulatory compliance. It is an educational, professional-grade framework.

| Run | Time | Writes |
|---|---|---|
| `python -m src.models.pd_model` | ~2 min | PD logit + XGBoost, `data/outputs/phase3/pd_*` |
| `python -m src.models.pd_macro_check` | ~1 min | unemployment specification comparison |
| `python -m src.models.lgd_model` | ~1 min | LGD fractional logit, `lgd_*` |
| `python -m src.models.ead_model` | ~1 min | EAD check, `ead_*` |
| `python -m src.data.reporting_snapshot` | ~2 min | status at Dec 2019 of loans that defaulted earlier and are still open |
| `python -m src.models.ecl` | ~35 s | calibration, scenarios, staging, ECL, backtest: `data/outputs/phase3b/` |
| `python -m src.data.merton_data` | ~1 min | SEC filings, daily prices, DGS1 and Baa/Aaa spreads → `data/raw/merton/` |
| `python -m src.models.merton` | ~10 s | Merton case study: `data/outputs/phase4/` |
| `python -m src.models.capital` | ~25 s | ρ estimation, IRB capital, loss distribution: `data/outputs/phase5/` |
| `python -m src.models.copula` | ~2 min | regional Σ, copula checks, loss with regional factors: `data/outputs/phase6/` |
| `python -m src.portfolio.loss_engine` | ~12 min | loss engine, VaR/ES/EC by view, 10M-draw precision run, loan-level run, Euler allocation: `data/outputs/phase7/` |
| `python -c "from src.data.reporting_snapshot import build; [build(r) for r in range(201212, 201913, 100)]"` | ~2 min per year | Dec 2012–2019 status of earlier defaults (needed by the E4/E5 validation) |
| `python -m src.portfolio.stress_testing` | ~1 min | 2007 backtest, scenarios, factor route, reverse stress: `data/outputs/phase8/stress_*` |
| `python -m src.validation.run_validation` | ~2.5 min | PD by year, PSI, E4/E5/E6, two-stage LGD, Vasicek PIT, independent benchmark: `data/outputs/phase8/validation_*` |
| `python -m src.models.ecl_adopted` | ~30 s | ECL with the approved S3 (lateness decay) and S4 (re-performing flag): `data/outputs/phase9/ecl_adopted*` |

---

## 1. Data and samples (from Phase 2)

| Item | Choice | Ref |
|---|---|---|
| Development vintages | 2005–2010 (covers the 2008 crisis) | D1 |
| Out-of-time (OOT) vintages | 2011–2012, never used in fitting | D1 |
| Default | first month 90+ days past due outside forbearance/disaster months, or a credit-event exit (zero-balance 02/03/09/15) | D3 |
| PD rows | every loan performing on 31 December; target = default within 12 months; prepayment is a competing exit (0) | D4 |
| Macro | FRED state unemployment (lag 1 month), state house-price index (lag 1 quarter) | D5 |
| LGD sample | resolved defaults: losses with a published figure, plus cures at LGD 0; codes 16 and 96 excluded | D6, A1 |
| Train / test | development loans split 70/30 by a hash of the loan ID: all snapshots of a loan stay on one side | — |
| Missing inputs | never filled in. Rows lacking a required input are excluded and counted | — |

| Model | Train | Test | OOT | Excluded (missing input) |
|---|---|---|---|---|
| PD | 1,006,237 | 432,266 | 650,292 | 10,153 (0.5%) |
| LGD | 14,412 | 6,250 | 1,562 | 96 |
| EAD check | 27,457 development and 2,201 OOT defaults within 12 months of a snapshot | | | |

---

## 2. PD: probability of default within 12 months

### 2.1 Problem and purpose
Each loan needs its own probability of defaulting in the next year. It feeds:
- expected loss (ECL = PD × LGD × EAD);
- IRB capital;
- IFRS 9 staging;
- pricing and early warning.

A portfolio average cannot tell a 780-FICO borrower at 40% LTV from a 620-FICO borrower who is underwater and 60 days late.

### 2.2 Model
**Primary model: logistic regression.**
$$PD = \frac{1}{1 + e^{-z}}, \qquad z = \beta_0 + \sum_k \beta_k x_k.$$
- **Fitting.** Maximum likelihood: maximise $\ell(\beta) = \sum_i [y_i \ln p_i + (1-y_i)\ln(1-p_i)]$.
- **Solver.** Newton's method, $\beta \leftarrow \beta + (X^\top W X)^{-1} X^\top (y - p)$ with $W = \mathrm{diag}\,p_i(1-p_i)$. It converged in 10 iterations.
- **Standard errors.** $\sqrt{\mathrm{diag}(X^\top W X)^{-1}}$.
- **Average calibration.** The score equation $X^\top(y-p)=0$, with an intercept, forces the mean fitted PD to equal the training default rate (1.89% = 1.89%).

**Challenger: XGBoost.**
- 23 raw inputs; 274 trees of depth 5, chosen by early stopping on a 15% validation slice of training loans.
- Monotone constraints: PD increases with LTV, DTI, recent lates and rising unemployment, and decreases with FICO and rising house prices.
- Explained with SHAP (TreeExplainer, 20,000 test rows).

### 2.3 Variables (logistic model)
Each term is the raw variable, capped, or a hinge $\max(x-k,0)$, so coefficients read in the variable's own units.

| Group | Terms |
|---|---|
| Borrower / loan at origination | FICO (capped 580–820); DTI (0 when not available) + `dti_missing`; `rate_spread` = note rate − median rate of loans with the same first-payment month (capped ±3); log original balance; single borrower; first-time buyer; occupancy; purpose; property type; HARP |
| Equity now | estimated current LTV = 100 × UPB ÷ (origination value × HPI_t ÷ HPI_orig), capped 0–200, hinges at 80 and 120 |
| Seasoning | loan age (capped 240), hinge at 36 months |
| Behaviour | 30 / 60 days late now; 90+ but in forbearance; number of late months in the last 12 (1, 2–3, 4+); in forbearance; ever modified |
| Macro | 12-month change in state unemployment (pp, capped ±10); 12-month change in state house prices (capped ±30%) |

Channel is excluded: "third party" exists only before 2008, so it would act as a vintage marker rather than a risk driver.

### 2.4 Design decision: unemployment enters as its 12-month change (decision P1)
The first fit used the unemployment **level**, and its coefficient came out **negative** (−0.046).
- The level and house-price change are correlated at −0.59.
- The level stays high after a recession, when the surviving loans are stronger.
- A stress test shocks unemployment up, so this sign would make a recession *lower* PD.

`pd_macro_check.py` refits five specifications on identical rows:

| Specification | UR coef | HPI coef | AIC | Test AUC | OOT AUC | OOT mean PD |
|---|---|---|---|---|---|---|
| UR level (first fit) | −0.046 | −6.43 | 130,335 | 0.8969 | 0.8770 | 0.60% |
| UR level, no HPI | +0.027 | — | 132,313 | 0.8917 | 0.8695 | 0.71% |
| No UR | — | −5.90 | 130,444 | 0.8967 | 0.8762 | 0.58% |
| **UR 12-month change (chosen)** | **+0.106** | **−4.39** | **130,141** | **0.8979** | **0.8816** | **0.58%** |
| UR level + change | −0.062 / +0.124 | −4.85 | 129,949 | 0.8982 | 0.8827 | 0.61% |

The change has the expected sign and a lower AIC, and it ranks better in and out of time. The level-plus-change version fits marginally better but keeps the wrong-signed level, so it was rejected.

### 2.5 Results (logistic model)
Main coefficients (full table: `pd_logit_coefficients.csv`):

| Term | Coef | Odds ratio | Reading |
|---|---|---|---|
| FICO | −0.0064 | 0.994 / point | 100 points lower → odds ×1.9 |
| Current LTV | +0.0258 (+0.0086 above 80, −0.0340 above 120) | | Slope steepens above 80%. It flattens above 120%, where most loans are HARP refinances |
| DTI | +0.0175 | 1.018 | |
| `dti_missing` | +0.727 | 2.07 | HARP loans have no DTI, by design |
| Rate spread | +0.376 | 1.46 / pp | Priced as riskier at origination |
| UR 12m change | +0.106 | 1.11 / pp | |
| HPI 12m change | −4.39 | | 10% fall → odds ×1.55 |
| 30 / 60 days late now | +1.47 / +3.40 | 4.4 / 30.0 | Strongest drivers |
| Late in 1 / 2–3 / 4+ of last 12 months | +1.47 / +1.73 / +1.50 | | |
| Single borrower | +0.478 | 1.61 | |
| Cash-out / no-cash-out refinance | +0.351 / +0.216 | 1.42 / 1.24 | |
| HARP | −0.449 | 0.64 | |

Pre-specified terms that turned out insignificant (ever modified, investor, PUD, first-time buyer) are kept. Dropping them on p-values would bias the rest.

| Model | Sample | AUC | Gini | KS | Mean PD | Default rate | Brier |
|---|---|---|---|---|---|---|---|
| Logistic | train | 0.8960 | 0.792 | 0.630 | 1.89% | 1.89% | 0.0150 |
| Logistic | test | 0.8979 | 0.796 | 0.635 | 1.90% | 1.90% | 0.0150 |
| Logistic | OOT | 0.8816 | 0.763 | 0.624 | 0.58% | 0.34% | 0.0030 |
| XGBoost | test | 0.9049 | 0.810 | 0.645 | 1.91% | 1.90% | 0.0147 |
| XGBoost | OOT | 0.9037 | 0.807 | 0.650 | 0.50% | 0.34% | 0.0029 |

**Calibration (test).**
- **On average:** right.
- **Low bands:** the logistic curve is too steep. It over-predicts the five safest deciles by 1.5–1.9× (for example 0.29% vs 0.15%) and under-predicts slightly at the top (2.1% vs 2.5% in decile 9).
- **XGBoost:** tracks the diagonal more closely.
- **Binomial tests:** they reject in most bands. With 43,000 loans per band and correlated defaults, the test is over-powered. Phase 8 applies a correlation-adjusted test.

**By snapshot year (test).** The model follows the crisis cycle, one year late:
- 2008: 3.2% predicted vs 4.1% observed;
- 2009: 3.7% vs 3.2%.

This is the cost of lagged macro inputs.

**Out of time.**
- **Over-prediction:** about 1.7× on average (0.58% vs 0.34%), with PSI train → OOT = 0.59, a major shift.
- **Cause:** post-crisis underwriting made a given FICO/LTV/DTI profile safer, and the model cannot see underwriting standards.
- **Ranking:** holds (AUC 0.88).
- **2020:** both models predict about 2.5× the observed rate. An unemployment spike with forbearance and rising house prices did not produce defaults.

**SHAP (XGBoost).** Inputs ranked by mean |SHAP|:
1. current LTV (0.62)
2. late months in the last 12 (0.57)
3. FICO (0.50)
4. single borrower (0.28)
5. house-price change (0.24)

This is the same story as the logistic model. The challenger's dependence plots show an **LTV step at 80%**, which the logistic hinges do not capture, and a FICO effect steepest between 690 and 730. Both are possible refinements.

### 2.6 Manual reconstruction
Three real test loans at the 10th, 50th and 99th PD percentiles (`pd_manual_examples.csv`) are rebuilt term by term in notebook 02 §6:

| Loan | PD by hand | Model |
|---|---|---|
| F09Q30028689 (2018) | 0.1384% | 0.1384% |
| F09Q20110445 (2009) | 0.5919% | 0.5919% |
| F05Q10390985 (2008) | 10.554% | 10.554% |

`test_pd_manual_examples_rebuild_by_hand` asserts this arithmetic. The walkthrough rebuilds loan F05Q10000744's December 2009 PD (2.09%) from the raw files.

### 2.7 Limitations
1. OOT over-prediction and PSI 0.59 mean the model needs recalibration before ECL use (decision P2).
2. The logistic curve is slightly too steep (safest deciles over-predicted).
3. Lagged macro inputs mean turning points are caught a year late.
4. The model cannot see forbearance or policy support (2020).
5. It is a behavioural model: much of the Gini comes from recent delinquency, so an application model would rank far worse.
6. Repeated snapshots and the shared economy make standard errors and binomial p-values optimistic.
7. Conforming Freddie Mac loans only.

---

## 3. LGD: loss given default

### 3.1 Problem and purpose
The share of exposure finally lost after recoveries, costs and time. It ranges from 0 (cure, or ample equity) to well over half (uninsured, underwater, hard-to-sell property).

### 3.2 Target: economic LGD
$$LGD_{econ} = 1 - \frac{1 - L}{(1 + r/1200)^{m}}$$
- $L$ is the accounting loss ÷ EAD (Freddie Mac's loss identity, reconciled in Phase 2);
- $r$ is the note rate;
- $m$ is the months from default to resolution.

Cures stay at 0. Mean LGD on losses rises from 51.4% (accounting) to 56.7% (economic). For fitting only, values are capped to [0, 1] (A4):

| | Train | Test | OOT |
|---|---|---|---|
| capped from above 1 | 741 | 318 | 23 |
| capped from below 0 | 53 | 19 | 12 |

### 3.3 Model: fractional logit (Papke & Wooldridge 1996)
- **Mean equation.** $E[LGD\mid x] = \Lambda(x^\top\beta)$, estimated by maximising the Bernoulli quasi-likelihood with a fractional $y$.
- **Why it works.** The score $\sum_i (y_i - \Lambda_i)x_i = 0$ is correct whenever the mean is correct, so $\beta$ is consistent with no distributional assumption.
- **Standard errors.** Robust (HC0 sandwich).
- **Implementation.** A GLM with binomial family and logit link.
- **Why not beta regression.** It is optional in the spec. 41% of outcomes sit exactly at 0 or 1, where the beta density is undefined, so it would need an arbitrary squeeze of the data. The fractional logit handles the boundaries natively.

### 3.4 Variables
| Term | Meaning |
|---|---|
| `ltv_default` (+ hinge at 100) | 100 × EAD ÷ (origination value × HPI_default ÷ HPI_orig), capped 0–200 |
| `mi_pct` | mortgage-insurance coverage % |
| `log_ead` | log exposure at default |
| `fico` | FICO, capped 580–820 |
| `hpi_chg_12m` | state house-price change over the year before default, capped ±30% |
| occupancy, purpose, property type, region (base: Northeast), HARP | 0/1 flags |

### 3.5 Results
| Term | Coef | Reading |
|---|---|---|
| LTV at default | +0.0378 (−0.0315 above 100) | 10 points → odds ×1.46. Nearly flat once underwater |
| MI % | −0.0238 | 25% cover → odds ×0.55 |
| log EAD | −0.603 | doubling the balance → odds ×0.66 (fixed costs) |
| HPI change | −4.72 | 10% fall → odds ×1.6 |
| Investor / manufactured housing / condo | +0.70 / +0.59 / +0.19 | ×2.0 / ×1.8 / ×1.2 |
| West / South (vs Northeast) | −0.84 / −0.45 | judicial-foreclosure timelines in the Northeast |
| FICO | −0.0009 | significant but tiny |

| Sample | n | Mean observed | Mean predicted | MAE | R² |
|---|---|---|---|---|---|
| Train | 14,412 | 36.56% | 36.56% | 0.251 | 0.232 |
| Test | 6,250 | 37.19% | 36.86% | 0.251 | 0.230 |
| OOT | 1,562 | 18.88% | 22.05% | 0.170 | 0.291 |
| OOT, default years ≤ 2017 (P3) | 1,138 | 22.79% | 25.95% | 0.184 | 0.288 |

**Bimodal outcome.**
- 36% of resolved defaults are cures at exactly 0, and losses spread around 57%.
- Loan-level R² is therefore modest, but test deciles sit on the diagonal from 10% to 68%.
- The model gives the right *average* per segment, which is what ECL uses.

**By default year.** The model tracks the cycle:
- observed 49% (2008) and 43% (2009) with 21–31% cures;
- falling to about 10% by 2020 as house prices recovered and cures rose above 75%.

**Resolution bias (decision P3).**
- Unresolved share: under 8% of defaults up to 2017 are still open. It rises to 12% (2018), 51% (2024) and 91% (2026).
- Bias: resolved recent defaults are the quick ones, mostly cures, so observed LGD for recent years is biased down.
- Effect: this explains part of the OOT over-prediction (×1.17), alongside a genuine rise in cures (52% OOT vs 35% in training).
- **P3 applied:** on OOT default years ≤ 2017 (under 10% unresolved) the over-prediction is still ×1.14 (25.9% vs 22.8%). So resolution bias explains only a small part; most of the gap is the real post-crisis rise in cures. The LGD is left uncalibrated, which is conservative (decision E9).

### 3.6 Manual reconstruction
**Accounting to economic LGD.** Loan F07Q20448681: accounting 15.11%, 24 months to resolution at 6.75%. The economic LGD is
$$1 - 0.84887 / 1.14410 = 25.80\%.$$

**Model predictions.** Three test loans at the 10th, 50th and 90th predicted percentiles:

| Loan | Resolution | LGD by hand | Model | Actual (economic) |
|---|---|---|---|---|
| F07Q20448681 | loss | 15.540% | 15.540% | 25.8% |
| F08Q10368265 | cured | 35.894% | 35.894% | 0 |
| F07Q20322503 | cured | 59.377% | 59.377% | 0 |

`test_lgd_manual_examples_rebuild_by_hand` asserts this.

### 3.7 Limitations
1. One curve for a two-humped outcome. A two-stage model, P(cure) × severity, is the standard refinement.
2. Resolution bias in recent default years.
3. Re-performing loan sales (code 16) are excluded. They are a large group: 852 of the 2009 defaults.
4. Losses are Freddie Mac's own and already net of MI.
5. Discounting at the note rate is a convention.
6. Downturn LGD (Basel) is not yet produced. The 2008–09 level (43–49%) is well above the long-run mean (37%).

---

## 4. EAD: exposure at default

### 4.1 Model
A mortgage is fully drawn and has no undrawn limit, so there is no CCF (per spec):
$$EAD(t) = \max(\text{UPB}_t,\, 0).$$

For projections (lifetime ECL) the annuity schedule gives the balance after $k$ payments:
$$P = \frac{B\,i}{1-(1+i)^{-n}}, \qquad B_k = B(1+i)^k - P\,\frac{(1+i)^k - 1}{i}, \qquad i = r/1200.$$

Guards:
- $n \le 0$ (at or past maturity) leaves the balance unchanged;
- $k$ is capped at $n$, so a balance can never go negative;
- at a zero rate, $B_k = B - kP$.

### 4.2 Check against realised EAD
Realised EAD is the balance in the default month. When the default *is* the exit month (balance already 0), the balance removed at exit is used: 617 development and 90 OOT rows.

| Sample | n | Realised ÷ balance (total) | Median | Share above balance | Realised ÷ scheduled (total) | R² balance / scheduled |
|---|---|---|---|---|---|---|
| Development | 27,457 | 0.9933 | 0.994 | 0.7% | 1.003 | 0.9982 / 0.9985 |
| OOT | 2,201 | 0.9911 | 0.993 | 0.95% | 1.006 | 0.9993 / 0.9995 |

What the comparison shows:
- **Today's balance:** over-states EAD by about 0.7%, a small conservative bias.
- **The schedule:** under-states it by about 0.3–0.6%, because payments stop before the schedule runs.
- **Truth:** between the two.

Two development rows have no remaining term in the raw file. The schedule skips them and they are counted.

### 4.3 Manual reconstruction
Three current loans defaulting 3, 7 and 11 months after the snapshot (notebook 03 §B6). The hand $P$ and $B_k$ equal `scheduled_balance` to the cent.

The textbook test case: $100,000 at 6% over 360 months gives a payment of $599.55, and $98,772.00 remains after 12 payments.

### 4.4 Limitations
- Fixed-rate loans only.
- Partial prepayments belong in the lifetime-ECL survival curve.
- Unpaid interest, fees and servicer advances show up in LGD, not EAD.
- Capitalisation through modification is visible only after the fact.

---

## 5. Tests (Phase 3)

`tests/test_models_phase3.py` has 15 tests. Synthetic data is labelled as such.

| Area | Tests |
|---|---|
| PD | design caps and hinges by hand; `predict_pd` = logistic formula, in [0, 1] at extreme z; `fit_logit` recovers known coefficients from simulated data; loan-level split deterministic and keeps a loan together |
| LGD | `economic_lgd` hand values (incl. cures stay 0); `predict_lgd` strictly in (0, 1); fractional logit recovers known mean coefficients from simulated beta draws |
| EAD | EAD ≥ 0; annuity payment and balance hand values (599.55; 98,772.00; zero rate); past maturity and over-long horizon never negative |
| Metrics | AUC, Gini, KS, Brier on a 4-loan hand example; PSI 0 for identical, > 0.1 after a shift; calibration table accounts for every row |
| Manual reconstruction | the documented PD and LGD examples rebuilt by plain arithmetic from the saved coefficients |

Full suite: **46 passed** (31 earlier + 15 new).

---

## 6. Phase 3 decisions (approved)

All five were approved as recommended.

| # | Issue | Options | Decision |
|---|---|---|---|
| P1 | Unemployment level had the wrong sign | (a) 12-month change (b) level (c) drop unemployment | **(a)**: right sign, best AIC/AUC of the valid options |
| P2 | PD over-predicts OOT ×1.7, PSI 0.59 | (a) keep the model as validated and add a documented calibration layer in the ECL step: intercept shift fitted on OOT snapshot years 2011–2016, checked on 2017–2024 (b) refit on 2005–2012 (loses the OOT test) (c) leave as is | **(a)**: keeps an honest OOT result and fixes levels where they are used |
| P3 | LGD resolution bias in recent default years | (a) report and evaluate LGD only for default years with < 10% unresolved (≤ 2017) (b) keep all years with a caveat (c) model time-to-resolution | **(a)** |
| P4 | LGD is bimodal | (a) keep the fractional logit as primary (spec) and add a two-stage cure × severity challenger in Phase 8 (b) switch to two-stage now (c) no change | **(a)** |
| P5 | ECL (12-month/lifetime, scenarios, staging, CECL) is in scope but not named in the 9 phases | (a) Phase 3b, straight after this approval: it only needs PD/LGD/EAD (b) inside Phase 7 | **(a)**: it closes the PD/LGD/EAD loop, and P2's calibration belongs there |

---

## 7. Phase 3b: expected credit loss (ECL)

Code: `src/data/reporting_snapshot.py`, `src/models/ecl.py`. Outputs: `data/outputs/phase3b/`. Learning sections and charts: notebook 03b. Hand rebuild: [walkthroughs/phase3b_ecl.md](walkthroughs/phase3b_ecl.md).

This is an indicative IFRS 9 / CECL-style calculation. It does **not** claim compliance with either standard.

### 7.1 Problem and purpose
A bank must hold a provision today for losses it expects on loans it already holds.
- **IFRS 9** (most of the world): 12-month ECL for performing loans (Stage 1); lifetime ECL once credit risk has increased significantly (Stage 2) or the loan is in default (Stage 3).
- **CECL** (US GAAP): lifetime ECL for every loan from day one.

Both need forward-looking, probability-weighted scenarios and discounting. PD × LGD × EAD for one year is not enough.

### 7.2 Mathematics
For loan $i$ and future year $k = 1, \dots, T_i$ (to maturity, at most 30):

| Quantity | Formula |
|---|---|
| Survival to the end of year $k$ | $S_k = S_{k-1}(1 - PD_k)(1 - c)$, $S_0 = 1$, $c$ = annual prepayment rate (15%) |
| Marginal PD (default in year $k$, seen today) | $m_k = S_{k-1}\,PD_k$ |
| Discount factor (mid-year, note rate $r$) | $DF_k = (1 + r/1200)^{-(12k - 6)}$ |
| 12-month ECL | $m_1\,LGD_1\,EAD_1\,DF_1$ |
| Lifetime ECL | $\sum_k m_k\,LGD_k\,EAD_k\,DF_k$ |
| Lifetime PD | $\sum_k m_k$ |
| Scenario weighting | $ECL = \sum_s w_s\,ECL_s$, with $w$ = 0.6 base / 0.2 upside / 0.2 downside |
| Stage 3 | $ECL = LGD \times EAD$ (already in default, so PD = 1, no discounting) |

**Variables.**
- $PD_k$: the Phase 3 logit, calibrated (7.3), with the inputs projected to year $k$.
- $LGD_k$: the Phase 3 fractional logit. $LTV_{default}$ = 100 × scheduled balance ÷ (house value grown at the scenario HPI path to mid-year $k$).
- $EAD_k$: the annuity-scheduled balance at the start of year $k$.

**Why weight ECLs and not inputs.** Loss is convex in the economy. On this portfolio the probability-weighted lifetime ECL is $21.67M, while the ECL of the single weighted-average path is $19.82M (+9%).

### 7.3 PD calibration layer (decision P2)
$PD^{cal} = \Lambda(z + \delta)$ for vintages ≥ 2011. δ is chosen (by root-finding) so that the mean calibrated PD equals the observed default rate on the OOT snapshot years 2011–2016. The model's ranking is unchanged.

| Window | Rows | Observed | Logit | Calibrated |
|---|---|---|---|---|
| Fit 2011–2016 | 400,959 | 0.365% | 0.669% | 0.365% |
| Check 2017–2024 | 249,333 | 0.294% | 0.440% | 0.244% |

δ = **−0.6617** (odds ×0.516). The 2005–2010 vintages are left as validated, with no shift.

By year: 2017–2019 is close (0.27%/0.23%/0.22% vs 0.29%/0.26%/0.26%). 2020 is over-predicted (0.58% vs 0.40%: COVID forbearance). 2021–2024 is under-predicted by about half, because house prices rose 18% and pushed modelled PDs down further than real defaults fell. **The shift is not stable over time** (decision E6).

### 7.4 Scenarios
Built from national FRED history, 1991–2018 (unemployment, annual change in pp; FHFA house-price index, annual % change). There are 3 forecast years, then a reversion to the long-run mean.

| Scenario | Weight | Unemployment change, years 1–3 | House prices, years 1–3 |
|---|---|---|---|
| Base | 0.6 | long-run mean −0.09 pp each year | +3.47% each year |
| Upside | 0.2 | −0.6 pp (favourable quartile) | +5.41% |
| Downside | 0.2 | the actual 2008–10 path: +2.3, +2.6, −0.6 | −7.16%, −5.19%, −1.85% |

The scenarios apply nationally, to every state (decision E8).

**Projection rules (year $k \ge 2$):**
- age +12 a year;
- LTV from the scheduled balance and the projected house value;
- macro inputs = the previous year's scenario change (the model uses them lagged);
- delinquency, lateness and forbearance flags set to 0, because a surviving loan is assumed current.

**Year 1 uses the loan's actual inputs.** Its macro inputs are last year's actuals, so the year-1 PD is identical in every scenario. The year-1 LGD still varies, through the house-price path.

### 7.5 Staging
Reporting date: **31 December 2019** (decision E1). Rules are applied in priority order, and the first match is the reason recorded:

| Rule | Stage | Loans |
|---|---|---|
| In default at the reporting date (90+ DPD outside forbearance), read from the raw monthly file | 3 | 766 (747 scored; 19 lack inputs) |
| Previously defaulted, now re-performing | 2 | 3,989 |
| 30+ days late | 2 | 726 |
| In forbearance | 2 | 3 |
| Ever modified | 2 | 183 |
| PD ≥ 2× its initial PD **and** ≥ +0.5 pp | 2 | 726 |
| Otherwise | 1 | 66,123 |

**Initial PD** is a proxy: the loan's PD at its first year-end snapshot. Origination PDs were not stored.

**Why `reporting_snapshot.py` exists.** The PD table drops a loan after its first default (A1), but the bank still holds every loan that has not exited. 4,844 loans had defaulted before Dec 2019 and were still open. The first engine version put all 4,844 in Stage 3, giving $240M of ECL, 98% of the total. Reading their December 2019 status from the raw files shows that 766 are still in default and 4,078 are paying again.

### 7.6 Results (31 Dec 2019)

| | Loans | EAD | ECL | Coverage |
|---|---|---|---|---|
| Stage 1 (12-month) | 66,123 | $8,090M | $2.73M | 0.034% |
| Stage 2 (lifetime) | 5,627 | $825M | $12.23M | 1.48% |
| Stage 3 (LGD × EAD) | 747 | $122M | $19.66M | 16.1% |
| **IFRS 9 total** | 72,497 | $9,037M | **$34.63M** | **0.383%** |
| CECL (lifetime for all, discounted) | | | $41.33M | 0.457% |
| CECL (undiscounted) | | | $43.41M | 0.480% |

Stage 3 loans have an average current LTV of 57%, so their LGD averages 17%.

| Performing book | 12-month ECL | Lifetime ECL | Lifetime PD |
|---|---|---|---|
| Base | $10.65M | $17.66M | 1.74% |
| Upside | $9.75M | $15.24M | 1.64% |
| Downside | $16.81M | $40.13M | 2.46% |
| **Probability-weighted** | **$11.70M** | **$21.67M** | 1.86% |

**Prepayment sensitivity** (IFRS 9 total): 8% → $35.54M; 15% → $34.63M; 25% → $33.74M. Lifetime PD: 2.45% / 1.86% / 1.43%. Faster prepayment shortens the life, so there is less time to default.

### 7.7 Manual reconstruction
- **Synthetic 2-borrower example (labelled).** A: 12-month 388.21, lifetime 1,678.69. B: 1,884.09 and 3,473.57. Done by hand in the walkthrough, and asserted by `test_hand_example_matches_engine`.
- **Real loan F12Q40419884** (Stage 1, median EAD).
  - Year 1: PD 0.0989%, LGD 8.11%, EAD $100,459.68, DF 0.982065, giving ECL $7.92.
  - Year 2: survival 0.84916, PD 0.0954%, LGD 7.80%, EAD $97,609.29, giving ECL $5.84.
  - Base lifetime $31.90; weighted 12-month **$8.80** (the IFRS 9 provision); weighted lifetime $38.38 (CECL).
- **Saved paths.** `ecl_manual_paths.csv` holds every year for three loans (Stage 1, 30+ days late, re-performing). `test_manual_paths_rebuild_lifetime_ecl` rebuilds each row and each total.

### 7.8 Backtest: 2020, one year after the reporting date

| Group | Expected defaults | Realised | Expected without calibration |
|---|---|---|---|
| Stage 1 | 158.2 | 150 | 215.8 |
| Stage 2, never defaulted | 113.8 | 119 | 131.0 |
| Stage 2, re-performing | 224.9 | **299** | 234.7 |

- The calibration helps where it applies (Stage 1).
- Re-performing loans re-default about a third more often than predicted. The PD model never saw a loan with an earlier default (decision E5).
- **Loss:** expected 12-month undiscounted loss on never-defaulted loans is $5.03M. Realised losses so far are $1.67M, but only 175 of the 269 defaults are resolved. Rising house prices in 2020–21 also cut severities. The comparison is therefore indicative only.

### 7.9 Limitations
1. **Year-2 cliff.** Survivors are reset to current, so a loan 60 days late today has a high year-1 PD and a near-normal PD from year 2. This understates Stage 2 lifetime ECL (E4).
2. **Re-performing loans** are under-predicted (E5).
3. **Calibration drift.** The calibration shift is not stable over time (E6).
4. **Year-1 PD** does not respond to scenarios, because its macro inputs are lagged.
5. **National scenarios** miss regional crises (E8).
6. **Prepayment** is a constant 15%, with no rate incentive or burnout (E3).
7. **LGD** over-predicts out of time ×1.14 and is not calibrated (E9).
8. **No management overlays, no undrawn commitments, no collateral costs** beyond what the LGD data contain.
9. **Initial PD** for SICR is a first-snapshot proxy.

### 7.10 Banking applications
- Provisioning: IFRS 9 stage allocation and CECL reserve.
- Forecasting the P&L impact of scenarios.
- Stress testing, with the same engine and a severe path (Phase 7).
- Risk appetite: coverage by segment.
- Pricing: lifetime expected loss as a cost of credit.

---

## 8. Tests (Phase 3b)

`tests/test_ecl.py` has 11 tests:

| Test | Checks |
|---|---|
| `test_hand_example_matches_engine` | engine = plain loop on the labelled 2-borrower example; 388.21 by hand |
| `test_survival_and_marginal_pd` | survival and marginal PD hand values; survival decreasing |
| `test_reconciliation_identities` | lifetime = Σ years; 12-month = year 1; lifetime ≥ 12-month; nothing after maturity; PD 0 → ECL 0; discounting only lowers |
| `test_scenario_weighting_is_linear_in_ecl_not_in_inputs` | Σ w·ECL ≠ ECL(Σ w·input) |
| `test_discount_factors_by_hand` | 1.01^−6, 1.01^−18 |
| `test_calibrate_intercept_hits_the_target_and_keeps_ranking` | mean matches, ranking unchanged, re-calibration gives 0 |
| `test_path_for_uses_scenario_then_long_run` | scenario years then long-run mean |
| `test_staging_rules_and_priority` | each rule and its order; PD doubled but < +0.5 pp stays Stage 1 |
| `test_portfolio_ecl_reconciles` | stages add to the total; each stage = sum of its loans; Stage 1 = 12-month, Stage 2 = lifetime; weighting loan by loan; PD and LGD in [0, 1] |
| `test_manual_paths_rebuild_lifetime_ecl` | each saved row = m × LGD × EAD × DF; rows add to the loan's ECL; survival recursion |
| `test_calibration_output_hits_fit_window` | saved δ reproduces the fit-window rate |

Full suite: **57 passed**.

---

## 9. Phase 3b decisions (approved)

All nine were approved as recommended.

| # | Issue | Options | Recommendation |
|---|---|---|---|
| E1 | Reporting date | (a) 31 Dec 2019: pre-COVID, with a clean 2020 backtest (b) 31 Dec 2024: latest data, no backtest year, 91% of recent defaults unresolved | **(a)**, with (b) available by changing `ecl.reporting_date` |
| E2 | Scenario weights and severity | (a) 60/20/20, downside = the actual 2008–10 path (b) 40/30/30 (c) a harsher downside | **(a)**; Phase 7 adds severe stress separately |
| E3 | Prepayment | (a) a constant 15% with an 8–25% sensitivity (b) model prepayment on rate incentive | **(a)** now; (b) is a large separate model |
| E4 | Year-2 cliff for late loans | (a) document only (b) decay lateness over 2–3 years (c) a roll-rate / transition-matrix model for Stage 2 | **(b)** in Phase 8 as a challenger; (a) for now |
| E5 | Re-performing loans under-predicted (299 vs 225) | (a) a documented overlay ×1.33 on re-performing PDs (b) a separate re-default model (c) a "previously defaulted" flag in the PD model | **(a)** now, with (c) tested in Phase 8 |
| E6 | Calibration shift unstable after 2020 | (a) annual re-estimation, monitored in Phase 8 (b) a time-varying shift | **(a)** |
| E7 | Staging thresholds; modified loans stay Stage 2 permanently | (a) keep 2× and +0.5 pp, no cure period (b) add a 12-month probation cure | **(a)**, documented |
| E8 | National scenarios for every state | (a) keep (b) state-level scenarios scaled by historical beta | **(a)**; note it understates regional crises |
| E9 | LGD over-predicts OOT ×1.14 | (a) leave it (conservative) (b) calibrate it like PD | **(a)** |

---

## 10. Phase 4: Merton structural model (separate case study)

Code: `src/data/merton_data.py` (raw downloads), `src/models/merton.py`. Outputs: `data/outputs/phase4/`. Learning sections and charts: notebook 04. Hand rebuild: [walkthroughs/phase4_merton.md](walkthroughs/phase4_merton.md).

This is a case study on listed companies, separate from the mortgage models. It feeds Phase 5 conceptually: Vasicek and Basel IRB are a Merton model for many borrowers who share one factor.

### 10.1 Problem and purpose
Corporate defaults are rare and every firm is different, so default rates cannot simply be counted. A listed firm's share price is a continuous market view of its prospects. Merton (1974) treats equity as a call option on the firm's assets, so option pricing turns the share price into a distance to default and a PD.

### 10.2 Model
| Element | Formula |
|---|---|
| Equity = call on assets | $E = V N(d_1) - D e^{-rT} N(d_2)$, $d_{1,2} = [\ln(V/D) + (r \pm \sigma_V^2/2)T]/(\sigma_V\sqrt T)$ |
| Volatility link (Itô) | $\sigma_E E = N(d_1)\,\sigma_V V$ |
| Distance to default | $DD = d_2$ (risk-neutral); physical DD uses the asset drift $\mu$ in place of $r$ |
| PD | $N(-DD)$ |
| Credit spread | $s = -\frac1T\ln[N(d_2) + \frac{V}{De^{-rT}}N(-d_1)]$ |

**Two solvers.**
- **Two-equation (primary).** Newton's method with the analytic Jacobian, started at $V_0 = E + De^{-rT}$, $\sigma_0 = \sigma_E E/V_0$. Steps are halved if they would make $V \le E$ or $\sigma \le 0$.
- **Iterative (KMV / Vassalou–Xing).** Back out daily $V_t$ over the past year for a trial $\sigma_V$, re-estimate $\sigma_V$ from the $V_t$ path, and repeat to a fixed point. It also gives the drift $\mu$.

### 10.3 Data
| Input | Source | Rule |
|---|---|---|
| Shares outstanding | SEC EDGAR XBRL company facts, `dei:EntityCommonStockSharesOutstanding` (cover page) | latest **filed** by the date |
| Price | yfinance daily `Close` (split-adjusted; converted back to the share-count basis) | at the date |
| σ_E | yfinance `Adj Close` (dividend-adjusted) | last 252 daily log returns × √252 |
| Current and total liabilities | SEC `LiabilitiesCurrent`; `Liabilities` if tagged, else `LiabilitiesAndStockholdersEquity` − equity (incl. NCI where tagged) | **first-filed** value; balance sheet used only from 3 months after its date |
| Default point | KMV convention | $D$ = current + 0.5 × long-term liabilities |
| r | FRED DGS1, 1-year Treasury | at the date |
| T | | 1 year |

The raw files are saved unmodified, with a manifest. All sources are public and need no registration. **Data issues:** two cover-page share counts of 0 (AT&T 10-K 2010, Royal Caribbean 10-K 2011). They were dropped and recorded, and the previous count was used.

**Company selection (decision M1).** The five companies are MSFT, T, BA, DAL and RCL: a range of leverage and of 2020 stress. Each needs a classified balance sheet and a single share class.

| Rejected | Reason |
|---|---|
| Carnival | the cover count is Carnival Corp only, half of a dual-listed company |
| Ford | finance arm, unclassified balance sheet |
| PulteGroup, Lennar | unclassified balance sheets |
| American Airlines | Yahoo's pre-2013 "AAL" prices are US Airways', while the SEC filings are AMR's |

None of the five defaulted.

**Coverage.** Quarter-ends from 2009/10 (when XBRL starts) to 2024: 302 company-dates.

### 10.4 Results
**Hypothetical companies (synthetic, $m):**

| | E | σ_E | D | V | σ_V | DD | PD | Newton steps |
|---|---|---|---|---|---|---|---|---|
| Alpha (safe) | 600 | 25% | 400 | 984.3 | 15.2% | 6.10 | 0.0000% | 1 |
| Beta (middle) | 200 | 50% | 500 | 680.1 | 14.8% | 2.27 | 1.15% | 3 |
| Gamma (distressed) | 40 | 80% | 300 | 325.8 | 11.2% | 1.04 | 15.0% | 5 |

**Listed companies, 2009–2024:**

| Company | Median DD | Lowest DD (date) | Peak PD | Median leverage D/V |
|---|---|---|---|---|
| Microsoft | 9.8 | 6.3 (Dec 2020) | 0.0% | 13% |
| AT&T | 8.5 | 3.4 (Sep 2009) | 0.0% | 42% |
| Boeing | 5.1 | 1.2 (Sep 2020) | 11.6% | 48% |
| Delta | 3.8 | 1.2 (Dec 2020) | 11.3% | 61% |
| Royal Caribbean | 4.3 | 0.7 (Dec 2020) | 23.5% | 40% |

**Findings:**
- **2020.** Boeing, Delta and Royal Caribbean all fall to DD ≈ 1 or below. Royal Caribbean drops from 6.4 to 1.3 in a single quarter.
- **Methods.** The two-equation and iterative DDs correlate at 0.994 (median gap +0.13). They differ most when volatility jumps within the year. Newton took at most 5 iterations, the KMV iteration at most 10.
- **Credit-spread puzzle.** The model spread is 0.00% at the median for every firm, against a Baa market spread of 1.4–3.9%. It becomes material only in 2020 (Royal Caribbean 7.4%). This is the known failure of the basic model; DD is more useful as a ranking and early-warning measure than as a price.
- **Default point.** At end-2020, current-liabilities-only versus all-liabilities moves DD by about 1.7–1.8 for Microsoft and AT&T and by 0.2–0.6 for the distressed firms. The broad ordering holds, though Boeing and Delta swap places.

### 10.5 Manual reconstruction
- **Beta:** one Newton step by hand in notebook 04 §6 and the walkthrough, matching `merton_newton_trace.csv`.
- **Delta, 31 Dec 2020,** rebuilt from the raw files:
  - inputs: E $25.643bn (637.7M shares × $40.21); σ_E 81.7%; D $47.722bn from the 30 Sep 2020 10-Q; r 0.10%;
  - results: V $72.60bn, σ_V 30.85%, DD 1.209, PD 11.3%.

### 10.6 Limitations
1. $N(-DD)$ understates PDs at high DD. Practice maps DD to empirical default rates, which needs a default database.
2. No default backtest, because no defaulter is in the free data.
3. The default point is a convention, and total liabilities include non-debt items.
4. Default only at $T$; no jumps; constant volatility.
5. The physical drift from one year of returns is very noisy, so risk-neutral PD is primary.
6. XBRL data starts in 2009, so the 2008 crisis is mostly missed.
7. Market-based PDs are procyclical.
8. The 1-year Treasury yield is used as if continuously compounded.

---

## 11. Tests (Phase 4)

`tests/test_merton.py` has 16 tests:

| Test | Checks |
|---|---|
| `test_equity_is_black_scholes_call` | textbook value 10.4506 |
| `test_equity_bounds` | intrinsic value ≤ E ≤ V |
| `test_two_equation_recovers_known_assets` (4 cases) | SYNTHETIC round trip, including a firm below its debt |
| `test_newton_converges_quadratically` | residual falls every step, at most 8 steps, superlinear |
| `test_solver_rejects_impossible_inputs` | E = 0 raises |
| `test_invert_equity_round_trip_vectorised` | 50 asset values back out exactly |
| `test_iterative_method_recovers_asset_volatility` | SYNTHETIC GBM: fixed point exact; σ_V within 3 sd of the truth |
| `test_credit_measures_and_boundaries` | PD = N(−DD); risky debt identity; PD → 0 / 1 at extremes; PD in [0, 1]; spread ≥ 0; DD rises with V and falls with σ |
| `test_split_factor_and_equity_use_latest_filed_count` | split handling; nothing used before it is filed |
| `test_hypothetical_beta_by_hand` | the walkthrough numbers |
| `test_case_study_outputs_reconcile` | default point formula; solved V and σ_V reproduce E and σ_E at all 302 dates; balance sheets ≥ 3 months old; PD in [0, 1] |
| `test_hypothetical_outputs_match_config`, `test_data_issues_are_recorded_not_repaired` | outputs match config; issues logged |

**One test was corrected during development, and it is recorded here.** The first version expected the KMV iteration to reproduce the realised volatility of the simulated asset path, then the true volatility. Neither holds on one finite year: the iteration finds a fixed point (22.0% against a true 25%, within sampling error).

The test now checks:
- the fixed point exactly;
- closeness to the truth within 3 standard deviations;
- asset value within 5%. A first bound of 1% failed because the simulated firm ended below its debt, where V is sensitive to σ.

Full suite: **73 passed**.

---

## 12. Phase 4 decisions (approved)

All five were approved as recommended.

| # | Issue | Options | Recommendation |
|---|---|---|---|
| M1 | Which 5 companies | (a) MSFT, T, BA, DAL, RCL as selected (b) swap in a homebuilder (PulteGroup) with a debt-based default point, to link to the mortgage theme (c) you name them | **(a)**: clean data and a wide range |
| M2 | Default point | (a) current + 0.5 × long-term liabilities (KMV) (b) total liabilities (c) interest-bearing debt only (tags inconsistent across firms) | **(a)**, with (b) and current-only shown as sensitivity |
| M3 | Primary solver | (a) two-equation (textbook, matches the manual example) (b) iterative KMV | **(a)**, with (b) reported alongside |
| M4 | PD measure | (a) risk-neutral N(−DD), reported as a ranking (b) physical PD with estimated drift (c) map DD to empirical default rates (needs external data) | **(a)**; state clearly that it is not calibrated |
| M5 | No defaulter in the sample | (a) accept, and document it as a study of how DD moves (b) you supply price and filing data for a defaulted firm (e.g. Hertz 2020) from a source you have access to | **(a)**, unless you have such data |

---

## 13. Phase 5: Vasicek one-factor model and Basel IRB capital

Code: `src/models/vasicek.py` (distribution, estimators, carried over and re-validated per D8), `src/models/capital.py` (Phase 5 run). Outputs: `data/outputs/phase5/`. Learning sections and charts: notebook 05. Hand rebuild: [walkthroughs/phase5_vasicek_irb.md](walkthroughs/phase5_vasicek_irb.md).

This is indicative and educational, with no regulatory compliance claim.

### 13.1 Problem and purpose
Provisions cover expected loss. Capital must cover a bad year. How bad depends on how defaults move together.
- **Vasicek** gives the distribution of a large portfolio's default rate from two numbers: PD and the asset correlation ρ.
- **Basel IRB** sets capital at that distribution's 99.9% point minus EL, loan by loan.

### 13.2 Model
| Element | Formula |
|---|---|
| Latent asset value | $X_i = \sqrt\rho Z + \sqrt{1-\rho}\varepsilon_i$; default if $X_i < N^{-1}(PD_i)$ |
| Conditional PD | $p_i(z) = N\big((N^{-1}(PD_i) - \sqrt\rho z)/\sqrt{1-\rho}\big)$, with $E[p_i(Z)] = PD_i$ |
| Default-rate distribution (large pool) | $P(X \le x) = N\big((\sqrt{1-\rho}N^{-1}(x) - N^{-1}(PD))/\sqrt\rho\big)$ |
| Quantile | $x_\alpha = N\big((N^{-1}(PD) + \sqrt\rho N^{-1}(\alpha))/\sqrt{1-\rho}\big)$ |
| IRB capital (retail) | $K = LGD\,(x_{0.999} - PD)$; $RWA = 12.5 K\,EAD$; $EL = PD \cdot LGD \cdot EAD$ |
| Defaulted exposures | $K = \max(0, LGD_{downturn} - LGD_{best})$ |
| Portfolio invariance | $\sum_i EAD_i LGD_i p_i(z^*) = \sum_i EAD_i (K_i + EL_i)$, $z^* = N^{-1}(0.001)$ |

### 13.3 Asset correlation from history
The data are national annual cohort default rates from Phase 2, all vintages 1999–2026. Each year's rate = loans performing on 1 January that default during the year ÷ those performing loans.

| Data | Probit MLE | Moments | Binomial MLE |
|---|---|---|---|
| Approved definition, 2000–2019 (known at reporting date) | ρ 4.77%, PD 1.02% | 6.11% | **4.76%** |
| Approved, 2000–2025 | 4.35% | 6.37% | 4.35% |
| Strict (forbearance counts), 2000–2019 | 4.66% | 6.00% | 4.66% |
| Strict, 2000–2025 | 5.27% | 7.61% | 5.27% |
| Regions 2000–2019 (binomial) | Midwest 4.0%, Northeast 3.9%, South 4.4%, **West 8.2%** | | |

**Bootstrap.** A 3-year moving-block bootstrap (2,000 draws) gives a 90% interval for ρ of 1.2%–6.6%.

**Persistence.** The lag-1 autocorrelation of the probit default rates is **0.81**, so bad years are not independent draws.

**How rare was 2009 (3.14%)?**
- Under the fitted model: a 1-in-94-year event.
- Under Basel ρ = 0.15: 1-in-17.
- The 99.9% default rate is 4.6% under the fitted ρ and 11.2% under Basel's.

**Interpretation.**
- History supports a ρ of about 4–5% for this national prime pool, well below Basel's 15%.
- That is not evidence that 15% is wrong: there is one cycle, strong persistence, national diversification and a prime-only population. It is the reason supervisors fix ρ.

### 13.4 IRB inputs for the 31 Dec 2019 book
| Input | Choice | Value |
|---|---|---|
| Loans | Phase 3b performing book (71,750 incl. re-performing) + 747 scored defaulted loans | reconciles with Phase 3b: same loans, PD difference 0 |
| PD | Phase 3 calibrated PIT PD, **odds × 2.250** = long-run (2000–19) ÷ recent (2017–19) national default rate; floor 0.05% | EAD-weighted 1.52% (PIT 0.82%) |
| LGD | Phase 3 LGD model with house values **−13.6%** (cumulative national fall 2008–10) and HPI change **−7.2%** (2008); floor 5% | EAD-weighted 17.7% (best estimate 9.7%) |
| EAD | current balance | $9.04bn incl. defaulted |
| ρ, α | 0.15, 99.9% | |

### 13.5 Results
| Variant | Capital | RWA | Risk weight |
|---|---|---|---|
| **Primary** (TTC PD, downturn LGD, ρ 0.15, floors) | **$173.1M** (performing $156.6M, defaulted $16.5M) | **$2.16bn** | **23.9%** |
| Point-in-time PD | $117.4M | $1.47bn | 16.2% |
| Best-estimate LGD | $100.9M | $1.26bn | 14.0% |
| Estimated ρ 4.8% | $78.2M | $0.98bn | 10.8% |
| No floors | $172.7M | $2.16bn | 23.9% |

- **Concentration.** Loans with PD < 1% hold 79% of performing EAD and 37% of its capital. The 2,572 loans with PD ≥ 5% hold 4% of EAD and 25% of capital, with risk weights above 100%.
- **EL vs provisions.** Regulatory EL is **$56.3M**, against IFRS 9 provisions of $34.6M and CECL of $41.3M. Under the Basel EL-vs-provisions rule the $21.7M shortfall would be deducted from capital. The gap comes from the TTC PD and the downturn LGD.

### 13.6 Loss distribution and reconciliation
- **Analytic tail.** The 99.9% loss of the performing book is $193,271,234, equal to Σ(K + EL) to within 5×10⁻⁸ dollars.
- **Mean.** E[L] by quadrature is $36,672,949 = Σ EL.
- **Monte Carlo.** Errors of the 99.9% quantile, by number of factor draws: −6.7% (10³), −1.0% (10⁴), +2.3% (10⁵), −0.25% (10⁶). The 10⁵ draw is further off than the 10⁴ draw: tail quantiles converge noisily.

### 13.7 Manual reconstruction
- **Synthetic loans A/B/C:** risk weights 6.0% / 31.3% / 115.3%, worked by hand.
- **Real loan F12Q40419884:**
  - PD: 0.0989% (PIT) → 0.2223% (TTC);
  - downturn LGD 14.77%, built term by term from the Phase 3b LGD score;
  - worst-case PD 3.69%, K 0.513%;
  - capital $515.28, RWA $6,441.

### 13.8 Limitations
1. ρ is estimated from one cycle, with persistence the model ignores.
2. A normal, single-period, single-factor model: no fat tails, no multi-year recessions, no regional factors.
3. An infinitely granular portfolio is assumed.
4. A portfolio-level TTC scalar, not grade-level calibration.
5. Downturn LGD is a uniform national shock.
6. LGD is fixed given default.
7. Vintage composition affects the default-rate series.
8. No margin of conservatism, output floor or supervisory approval.

---

## 14. Tests (Phase 5)

`tests/test_capital.py` has 13 new tests. The 13 carried-over tests in `tests/test_vasicek.py` (distribution, Basel quantile, estimators, bootstrap, cohort rates) also pass, which re-validates the earlier code.

| Area | Tests |
|---|---|
| Vasicek boundaries | ρ → 0 (constant rate = PD) and ρ → 1 (all or nothing); PD → 0 / 1; quantiles in (0,1) and increasing |
| Conditional PD | falls with z; E[p(Z)] = PD by quadrature |
| Large-pool limit (Monte Carlo) | finite-pool quantile error shrinks as n grows: 50 → 500 → 50,000 loans |
| IRB | hand value K = 0.025066 (risk weight 31.3%); K ≥ 0; K → 0 as PD → 1; linear in LGD; increasing in ρ; defaulted K |
| TTC scaling | odds exactly × m, ranking kept |
| Portfolio loss | 99.9% loss = Σ(K + EL) and E[L] = Σ EL on a synthetic heterogeneous book; L(z) decreasing |
| Monte Carlo convergence | the quantile converges to the analytic value |
| Real outputs | book = Phase 3b book; capital = Σ loans; RWA = 12.5 K; floors hold; identities hold; 10⁶-draw MC within 1%; ρ estimates valid and the three estimators within 3 points of each other |

Full suite: **86 passed**.

---

## 15. Phase 5 decisions (approved)

| # | Issue | Options | Recommendation |
|---|---|---|---|
| V1 | Asset correlation for capital | (a) Basel 0.15 (b) estimated 4.8% (c) estimated, with a margin of conservatism (e.g. the bootstrap 95th percentile, 6.6%) | **(a)** for regulatory capital; carry the estimate into Phase 7 economic capital as a sensitivity |
| V2 | PD for capital | (a) PIT PD scaled to long-run by one portfolio scalar (×2.25 odds) (b) PIT PD as is (c) grade-level long-run calibration | **(a)**; (c) is the bank standard, but needs a rating-grade master scale the project does not have |
| V3 | Downturn LGD | (a) LGD model under the cumulative 2008–10 national house-price fall (−13.6%) (b) observed 2008–09 LGD ÷ long-run mean as a scalar (≈1.2–1.3×) (c) state-level downturn | **(a)**: consistent with the model and explainable |
| V4 | Defaulted loans | (a) K = max(0, downturn − best-estimate LGD) (b) exclude | **(a)** |
| V5 | ρ estimation window | (a) 2000–2019, as known at the reporting date (b) 2000–2025 | **(a)**; (b) shown |

---

## 16. Phase 6: the multivariate Gaussian copula (regional factors)

Code: `src/models/copula.py`. Outputs: `data/outputs/phase6/`. Learning sections and charts: notebook 06. Hand rebuild: [walkthroughs/phase6_gaussian_copula.md](walkthroughs/phase6_gaussian_copula.md).

This is indicative and educational, with no regulatory compliance claim.

### 16.1 Problem and purpose
Phase 5's one factor treats every region's bad year as the same event, so a geographically spread book gets no credit for diversification. A **multi-factor Gaussian copula** gives each Census region its own economy, with the regions joined by a correlation matrix Σ:
- each loan keeps its PD (the margin);
- the copula alone decides how defaults cluster.

### 16.2 Model
| Element | Formula |
|---|---|
| Regional factors | $Y = LZ \sim N(0, \Sigma)$, $LL^\top = \Sigma$ (Cholesky), $Z \sim N(0, I_4)$ |
| Borrower | $X_i = \sqrt{\rho_r}Y_r + \sqrt{1-\rho_r}\varepsilon_i$; default if $X_i < N^{-1}(PD_i)$ |
| Asset correlation, regions $r, s$ | $\sqrt{\rho_r\rho_s}\,\Sigma_{rs}$ |
| Joint default; default correlation | $N_2(N^{-1}(PD_i), N^{-1}(PD_j); a)$; $(N_2 - PD_iPD_j)/\sqrt{PD_i(1-PD_i)PD_j(1-PD_j)}$ |
| Estimation | $y_{rt} = N^{-1}(DR_{rt})$: $\rho_r = s_r^2/(1+s_r^2)$, $PD_r = N(\bar y_r\sqrt{1-\rho_r})$, $\Sigma = \text{corr}(y)$ |
| Implied factor | $\hat Y_{rt} = (N^{-1}(PD_r) - \sqrt{1-\rho_r}\,y_{rt})/\sqrt{\rho_r}$ |
| Book loss | $L = \sum_r L_r(Y_r)$, $L_r(y) = \sum_{i\in r} EAD_i LGD_i p_i(y)$ (large pool within each region) |
| Bounds | $E[L] = \sum EL$ for any Σ; $q_\alpha \le \sum_r L_r(N^{-1}(1-\alpha))$ = the one-factor value |
| Tail dependence | $\lambda_L = \lim_{q\to0} N_2(N^{-1}q, N^{-1}q; r)/q = 0$ for $r < 1$ |

### 16.3 Estimates (approved definition, 2000–2019)
| Region | ρ_r (probit) | PD_r | Phase 5 binomial ρ |
|---|---|---|---|
| Northeast | 4.00% | 0.92% | 3.94% |
| Midwest | 4.02% | 0.99% | 3.99% |
| South | 4.46% | 1.12% | 4.41% |
| West | 8.18% | 0.96% | 8.19% |

**Σ (probit levels).**
- Off-diagonals run from 0.927 (Northeast–South) to **0.973** (Midwest–South).
- The first eigenvalue carries **96.2%** of the variance.
- The smallest eigenvalue is 0.023, so Σ is positive definite, but its condition number is 170: it is close to singular.

**Sensitivities.**
- Year-on-year changes: 0.862–0.942.
- 2000–2025: similar to 2000–2019.
- Bootstrap, 3-year blocks with regions resampled together, 1,000 draws: the 5th percentiles of the entries are 0.65–0.90 and the 95th percentiles 0.97–0.99. No resampled matrix needed a positive-definite repair.

**Consistency.** The average pair correlation implied by the regions, weighted by loans at risk, is 4.87%, against the national one-factor estimate of 4.77%.

**Implied 2009 factors.** NE −2.19, MW −2.21, S −2.27, W −2.31: all four regions had a 1-in-70 to 1-in-95-year draw in the same year.

### 16.4 Copula checks (200,000 draws)
| Check | Result |
|---|---|
| Σ is a valid correlation matrix | symmetric, unit diagonal, entries in [−1, 1], positive definite |
| Cholesky | $\max|LL^\top - \Sigma| = 1.1\times10^{-16}$ |
| Simulated factor correlations vs Σ | max error 0.0003 |
| Uniform margins (Kolmogorov–Smirnov) | p-values 0.10–0.51 |
| Kendall τ, most correlated pair (r = 0.973) | sample 0.8515 vs $\frac{2}{\pi}\arcsin r$ = 0.8507 |
| Spearman | sample 0.9702 vs $\frac{6}{\pi}\arcsin(r/2)$ = 0.9700 |
| Tail ratio $P(U_2\le q \mid U_1 \le q)$, r = 0.973 | 0.84 / 0.75 / 0.69 at q = 10% / 1% / 0.1%, falling to 0.40 at $10^{-12}$; Monte Carlo within sampling error |

### 16.5 Loss of the 31 Dec 2019 book with regional factors
**Inputs.** The Phase 5 primary IRB inputs (TTC PD, downturn LGD, EAD), for the 71,750 performing loans:

| Region | Loans | EAD |
|---|---|---|
| Northeast | 13,234 | $1.86bn |
| Midwest | 18,640 | $1.79bn |
| South | 23,537 | $2.72bn |
| West | 16,339 | $2.55bn |

**Method.**
- $10^6$ factor draws, shared by every variant (common random numbers).
- 95% confidence intervals for the quantiles from order statistics.

**Results.** Expected loss is $36.67M in every row.

| Variant | 99.9% loss | Unexpected loss | vs one factor |
|---|---|---|---|
| One factor, ρ 0.15 (Phase 5) | $193.27M closed form; MC $192.11M (CI 190.12–193.81) | $156.6M | — |
| **Regions, ρ_r 0.15, estimated Σ (primary)** | **$186.48M** (CI 185.01–188.55) | **$149.8M** | **−4.3%** (−3.6% against the one-factor MC on the same draws) |
| Regions, Σ from year-on-year changes | $181.51M | $144.8M | −7.5% |
| Regions, Σ 2000–2025 | $186.07M | $149.4M | −4.6% |
| Regions independent (Σ = I) | $99.65M | $63.0M | −60% |
| One factor, estimated national ρ 4.77% | $98.03M | $61.4M | — |
| Regions, estimated ρ_r and Σ | $95.03M | $58.4M | −4.9% against the line above |

**Precision.**
- **Bootstrap of Σ:** diversification benefit 2.1% / 4.3% / 12.1% at the 5th / 50th / 95th percentiles; 99.9% loss $174M–$190M.
- **Monte Carlo:** the relative standard deviation of the 99.9% quantile is 15% / 6.2% / 1.3% / 0.26% at $10^3$ / $10^4$ / $10^5$ / $10^6$ draws.
- **Grid interpolation:** relative error at most $1.3\times10^{-6}$.

**2009 replay.** The implied 2009 factors applied to the December 2019 book give a loss of $117.9M (3.2 × EL). Loan F12Q40419884's PD rises from 0.22% to 1.71%.

**Interpretation.**
- US mortgage regions moved almost as one in 2000–2019, so regional diversification is worth only about 4% of unexpected loss. The year-on-year Σ raises that to 7.5%.
- Assuming independent regions would understate unexpected loss by 60% (the total 99.9% loss by 48%).
- The level of the tail is set by the loading ρ (0.15 vs 4–8%). Σ only trims it.

### 16.6 Manual reconstruction
- **Synthetic, 3 borrowers in 2 regions:**
  - Cholesky of [[1, .6], [.6, 1]];
  - the scenario Z = (−1.5, 0.5), in which only B defaults;
  - joint default probability 0.195% (same region) vs 0.095% (different regions).
- **Real:**
  - one Σ entry, and the regional ρ's, in a spreadsheet;
  - the 4 × 4 Cholesky by hand;
  - Scenario Z = (−3.09, 0, 0, 0) → $180.07M, against $193.27M comonotone;
  - the 2009 West implied factor −2.305, and the loan's conditional PD 1.71%.

### 16.7 Limitations
1. Gaussian copula: no tail dependence. A t copula is outside the spec.
2. Σ comes from 20 overlapping, trending annual observations, dominated by 2008–11. The level-vs-change choice moves the benefit from 4% to 7.5%.
3. Correlation is constant; in reality it rises in crises.
4. Four regions are coarse: state and MSA shocks are averaged away.
5. One loading per region, and a large pool within each region. Idiosyncratic defaults, granularity and LGD risk come in Phase 7.
6. One period, normal factors.
7. Indicative only: Pillar 1 recognises no such diversification.

---

## 17. Tests (Phase 6)

`tests/test_copula.py` has 15 tests.

| Area | Tests |
|---|---|
| Correlation checks | valid / asymmetric / non-unit diagonal / legal entries but negative eigenvalue |
| Cholesky | lower triangular, positive diagonal, $LL^\top = \Sigma$, the 2 × 2 hand form; refuses non-symmetric, non-positive-definite and singular matrices |
| Repair | Higham nearest correlation: valid, nearby, idempotent, leaves a valid matrix alone |
| Copula | simulated Σ within 0.01; uniform margins (KS); Kendall and Spearman closed forms; joint default probability and default correlation vs simulation; agreement with Phase 5's `default_correlation` |
| Tail | tail ratio decreasing towards 0; independence case = q; Monte Carlo within 4 SE |
| Estimation | recovers known ρ_r, PD_r, Σ from simulated large-pool rates; implied factors invert exactly |
| Loss | Σ → 1 gives Phase 5's closed form; quantile increasing in correlation; E[L] independent of Σ; grid interpolation < 10⁻⁴; order-statistic CI coverage |
| Real outputs | Σ valid and its Cholesky; the sensitivity Σ's valid; regional ρ = Phase 5 binomial ± 0.002; implied national pair correlation within 0.005 of Phase 5's; one-factor CI covers $193.27M; E[L] constant; every q ≤ comonotone; primary < one factor; Σ = I lowest; 71,750 loans in 4 regions; MC convergence; bootstrap bounds |

Full suite: **101 passed**.

---

## 18. Phase 6 decisions (approved)

| # | Issue | Options | Recommendation |
|---|---|---|---|
| C1 | Factors | (a) 4 Census regions (b) 9 Census divisions (c) states | **(a)**: 20 years support 6 correlations, not 36 or 1,000+; regional series already exist |
| C2 | Σ estimator | (a) correlation of probit default-rate levels (the MLE under the model) (b) of year-on-year changes (c) shrink towards one factor | **(a)** primary, consistent with how ρ was estimated; **(b)** carried as a sensitivity (benefit 7.5% vs 4.3%) |
| C3 | Loadings | (a) 0.15 in every region (as V1) (b) estimated ρ_r (4.0–8.2%) (c) estimated ρ_r rescaled so the average pair correlation is 0.15 (keeps the West ≈ 2× the others) | **(a)** primary for Phase 7, so that differences from Phase 5 come only from Σ; **(b)** as the economic sensitivity |
| C4 | What Phase 7 inherits | (a) primary Σ and loadings, with the one-factor model as benchmark and (b)/(C2b) as sensitivities (b) one factor only | **(a)** |

---

## 19. Phase 7: portfolio loss, VaR, ES and economic capital

Code: `src/portfolio/loss_engine.py`. Outputs: `data/outputs/phase7/`. Learning sections and charts: notebook 07. Hand rebuild: [walkthroughs/phase7_portfolio_capital.md](walkthroughs/phase7_portfolio_capital.md).

This is indicative and educational, with no regulatory compliance claim.

### 19.1 Problem and purpose
Phase 5 gave Basel's capital from a closed form, and Phase 6 gave the loss quantile of a large pool with regional factors. Phase 7 builds the **full one-year loss distribution** of the 31 Dec 2019 performing book (71,750 loans, EAD $8.915bn). From it, it reads:
- VaR and expected shortfall at 99%, 99.9% and 99.97%;
- **economic capital** EC = VaR(99.9%) − EL;
- each loan's and segment's share of that capital (Euler allocation).

It also measures what Basel assumes away (granularity) and what the regulatory inputs add (TTC PD, downturn LGD, ρ = 0.15) against an economic view.

### 19.2 Model
**Loss.** L = Σᵢ EADᵢ · LGDᵢ · 1{defaultᵢ}. Loan i in region r defaults if √ρ_r Y_r + √(1 − ρ_r) εᵢ < N⁻¹(PDᵢ), where Y = L_Σ Z are Phase 6's regional factors and the εᵢ are independent N(0, 1).

**Two engines.**

| Engine | How a scenario's loss is computed | Draws | Use |
|---|---|---|---|
| Factor (large pool) | L = Σ_r L_r(Y_r), from each region's conditional-loss curve L_r(y) = Σ EAD·LGD·p(y) on a 3,201-point grid | 1M per view; **10M precision run** | every view; headline; loan allocation |
| Loan level | every loan draws its own εᵢ (float32, chunks of 250 years); a segment matrix W (loans × segments) of EAD·LGD gives segment losses | 200k (regions), 100k (one factor) | granularity; segment allocation; a check on the factor engine |

**Risk measures.**
- VaR(α) is the inverse-CDF quantile: the ⌈nα⌉-th smallest loss.
- ES(α) is the mean of the n(1 − α) largest losses.
- The VaR CI comes from order statistics (the count below the true quantile is Binomial(n, α)). The ES standard error is the sd of the tail draws / √(tail size).

**Allocation.** A part's Euler (ES) contribution is its average loss over the ES tail scenarios, E[L_j | L in the tail]. The contributions add up to ES exactly. EC_j = contribution − EL_j.
- **By segment:** from the loan-level run.
- **By loan:** from the factor-engine tail, using each loan's conditional PD p_i(Y_r), averaged over the tail. That average is the loan's **tail PD**.

**LGD linked to the factor (sensitivity).** The regional house-price change is regressed on the implied factor, H_r = a_r + b_r Y_r (2000–2019). Phase 3's LGD model is then re-evaluated with:
- the house value moved by (1 + H)^0.5;
- hpi_chg_12m = H;
- everything else at the loan's values.

At H = g = 3.4701% (the ECL base scenario) it returns lgd_best exactly (max difference 1 × 10⁻¹⁶).

**Views** (all on the same million factor draws, seed + 1, which are Phase 6's draws): primary (regions, ρ = 0.15, TTC PD, downturn LGD); one factor; Σ from changes (C2b); estimated ρ_r (C3b); one factor with national estimated ρ = 4.8% (V1); PIT PD; best-estimate LGD fixed; linked LGD; economic (PIT PD, estimated ρ_r, linked LGD).

### 19.3 Results
**Headline** (EL $36.67M; IRB capital for the performing book $156.60M):

| Measure | Value | Source |
|---|---|---|
| VaR 99.9% | **$187.61M** (95% CI 186.97–188.14) | factor engine, 10M years |
| **EC = VaR − EL** | **$150.94M**, −3.6% vs IRB | |
| ES 99.9% | $219.21M (se 0.33) | |
| ES-based EC | $182.54M | |
| VaR 99.97% | $224.83M: EC $188.16M (+25%) | |
| One-factor VaR 99.9% | $192.85M (CI 192.28–193.50), against the closed form of $193.27M | factor engine, 10M years |
| Loan-level VaR 99.9% | $191.28M (CI 187.97–195.07); ES $224.17M (se 2.6) | loan level, 200k years |

**Views** (1M years; EC = VaR 99.9% − EL):

| View | EL ($M) | EC ($M) | vs IRB |
|---|---|---|---|
| Primary | 36.67 | 149.81 | −4.3% |
| One factor | 36.67 | 155.44 | −0.7% |
| Σ from year-on-year changes | 36.67 | 144.84 | −7.5% |
| Estimated ρ_r | 36.67 | 58.36 | −63% |
| One factor, national ρ 4.8% | 36.67 | 61.35 | −61% |
| PIT PD | 20.28 | 96.11 | −39% |
| Best-estimate LGD (fixed) | 19.90 | 80.79 | −48% |
| Linked LGD | 21.93 | 135.29 | −14% |
| Economic view | 11.74 | 35.91 | −77% |

The loadings dominate: Σ, granularity and the copula only trim the tail. The regulatory inputs (TTC PD, downturn LGD, ρ = 0.15) are each conservative by design. Together they make IRB capital about 4× the economic view.

**Granularity** (paired, same factor draws):
- Loan level vs large pool: −0.3% on VaR and +0.1% on ES with regions; +0.002% on VaR with one factor.
- The effective number of loans is 47,921, and the largest loan is 0.0076% of EAD.
- For contrast, a synthetic 50-loan pool gives +26.6% on ES.

**Loan-level reconciliation:**
- defaults average 938.83 a year, against Σ PD = 938.33;
- the loss averages $36.69M, against EL $36.67M;
- segment losses add up to the total in every year (max relative difference 4 × 10⁻⁷, float32).

**Allocation (ES 99.9%, loan level; ES-EC total $187.49M):**

| Region | ES-EC ($M) | EC share | IRB share | EAD share |
|---|---|---|---|---|
| Northeast | 57.08 | 30.4% | 30.9% | 20.8% |
| Midwest | 51.72 | 27.6% | 27.0% | 20.1% |
| South | 56.01 | 29.9% | 30.0% | 30.5% |
| West | 22.69 | 12.1% | 12.1% | 28.6% |

- **By PD band:** loans with PD > 2% are 9.5% of EAD but take 40% of EC (42% of IRB). Loans with PD < 0.25% are 28.7% of EAD and 5.7% of EC.
- **By loan:** the contributions sum to $218,847,878, against the factor ES of $218,847,982. The correlation with IRB capital is 0.9988.

**Loan F12Q40419884:**
- tail PD 4.544% (against 3.69% at the 99.9% point);
- ES contribution $674.33; ES-EC $641.34;
- about $527 on the VaR-EC scale, against IRB's $515;
- linked LGD at the 1-in-1,000 West economy (H = −10.1%): 15.26%, against its fixed downturn LGD of 14.77%.

**House-price link:**

| Region | a | b | corr | H at z* |
|---|---|---|---|---|
| Northeast | 0.0372 | 0.0359 | 0.666 | −7.4% |
| Midwest | 0.0242 | 0.0282 | 0.783 | −6.3% |
| South | 0.0373 | 0.0329 | 0.656 | −6.4% |
| West | 0.0517 | 0.0495 | 0.567 | −10.1% |

A one-year lag fits better (correlation 0.75–0.84).

### 19.4 Monte Carlo precision
- **The million-draw primary VaR.** It is $186.48M, Phase 6's headline, reproduced on the same draws to 10⁻⁴. That is 0.6% below the 10M-draw value and just below its 95% interval (Phase 6's own repeat runs averaged about $187.9M). The precision run supersedes it as the headline.
- **The loan-level VaR interval** narrows from ±16% at 1,000 years to ±1.9% at 200,000 (`loan_level_convergence.csv`).
- **The 99.97% tail.** At 1M draws ES 99.97% rests on 300 scenarios; at 200k draws, on 60.

### 19.5 Manual reconstruction
The walkthrough rebuilds:
- the exact 3-loan distribution (EL 34, VaR95 140, ES95 161.45, P(all three) 1.28% vs 0.60% if independent), by quadrature in 25–121 spreadsheet rows;
- a 20-year sample (VaR90 100, ES90 150, Euler 100/30/20);
- the real loan's conditional and tail PD, ES contribution and linked LGD;
- the order-statistic ranks for both CIs.

`test_var_es_and_euler_by_hand` and `test_exact_small_portfolio` assert the synthetic numbers.

### 19.6 Limitations
1. Gaussian copula: no tail dependence, constant correlation. The 99.97% and ES figures are the most exposed.
2. ρ = 0.15 is a regulatory choice. The data's 4–8% would cut EC by about 60%, and the data cannot settle which is right.
3. One year, static book: no amortisation, prepayment or new lending, and no multi-year downturn.
4. Fixed downturn LGD in the primary run applies in good years too. The linked sensitivity rests on 20 points per region and leaves out residual house-price noise.
5. Monte Carlo error: loan-level 99.9% VaR ±1.9%; ES 99.97% on 60 scenarios at loan level.
6. Performing book only: defaulted loans ($16.5M of IRB capital) and the EL-versus-provisions shortfall are outside the simulation.
7. Loan-level allocation uses the factor-level tail and ignores each loan's own small effect on the tail. The segment allocation from the loan-level run agrees to within simulation error.
8. Indicative only: no model-risk margin, no cross-risk diversification, and no confidence level calibrated to a target rating.

---

## 20. Tests (Phase 7)

`tests/test_loss_engine.py` has 13 tests.

| Area | Tests |
|---|---|
| Risk measures (synthetic) | normal VaR/ES closed forms; the 20-year example by hand (VaR 100, ES 150, Euler 100/30/20); Euler contributions add up to ES for any split |
| Exact small portfolio (synthetic) | pattern probabilities sum to 1, reproduce each PD and EL; VaR definition; joint default above independence |
| Loan-level engine (synthetic) | reproduces the exact binomial-mixture quantile; granularity paired on ES: > 15% at 50 loans, largest of the three, < 2% at 5,000; regional run reconciles mean defaults, EL, segment sums, factor correlation |
| LGD link (synthetic + real) | returns lgd_best exactly at H = g; LGD falls as house prices rise; the regression recovers a known line |
| Real outputs | factor engine = Phase 6 headline on the same draws (rel 10⁻⁴); one-factor CI covers $193.27M; fixed-LGD views have EL = regulatory EL; ES ≥ VaR; VaR increasing in α; loan-level reconciliation; granularity < 2%; CI narrows with draws; allocations add up (10⁻⁶ / 10⁻⁵); tail PD ≥ PD for > 99% of loans; precision run within 0.3% of the closed form and EC within 0.4% of IRB; primary < one factor |

Full suite: **114 passed**.

**Changes made while building, disclosed:**
- The granularity test was first an unpaired comparison of the loan-level VaR with the closed form. It failed (0.034 vs 0.039) because factor noise at 60,000 draws exceeds the effect. It was redesigned as a paired ES comparison on the same draws. The expected result (granularity shrinks with pool size) is unchanged.
- VaR switched to the inverse-CDF definition, so that code and hand definition agree. The Phase 6 reproduction test therefore compares at rel 10⁻⁴, not exactly.
- A test filter for the fixed-LGD views missed "Point-in-time" (it searched for "PIT"). The filter was fixed; no result changed.

---

## 21. Phase 7 decisions (approved)

| # | Issue | Options | Recommendation |
|---|---|---|---|
| K1 | Headline EC basis | (a) factor engine, 10M years, with granularity measured as ≈ 0 (b) loan-level engine, 200k years (c) Phase 5 closed form | **(a)**: ±0.3% CI against ±1.9%, and the paired test shows the large-pool error is inside noise; (b) is kept as the check |
| K2 | LGD in EC | (a) fixed downturn LGD primary, linked LGD as sensitivity (b) linked LGD primary (c) fixed best estimate | **(a)**: comparable with IRB; the link rests on 20 points per region and is looser than the data's own noise |
| K3 | Confidence level | (a) 99.9% primary, 99.97% reported (b) 99.97% primary | **(a)**: matches IRB; 99.97% (+25%) shown for risk appetite |
| K4 | Capital measure and allocation | (a) EC = VaR − EL headline; allocation by ES Euler, rescaled to VaR-EC (b) ES-based EC throughout | **(a)**: VaR-EC compares directly with IRB; ES-Euler is stable and additive |
| K5 | What Phase 8 inherits | (a) the factor engine for stressed distributions (conditioned on factor paths, e.g. a 2009 replay), the loan-level engine as a check, the views as sensitivities (b) the loan-level engine only | **(a)** |

---

## 22. Phase 8: stress testing

Validation of every model, including the stress test, is in [model_validation.md](model_validation.md). This section records how the stress test was built.

### 22.1 Problem and purpose
Capital at 99.9% describes a distribution. A stress test tells a story: "if 2008 happened again, starting from today's book, what would we lose, year by year, and could we absorb it?" The reverse stress asks how bad things must get before allowance plus capital is gone.

### 22.2 Design
**Book.** The 31 Dec 2019 performing book: 71,750 loans, EAD $8.915bn.

**Horizon and accounting.** 3 years, static book, undiscounted losses, no new lending.

**Macro route.** The Phase 3b projection (`ecl.project` + `ecl.ecl_paths`) is generalised in two ways:
- per-loan state paths (a 2-D array of years);
- a switchable PD lag.

With the default arguments it reproduces Phase 3b exactly, and a test checks this. The scenarios:

| Scenario | Unemployment change (pp) | House-price change | Prepayment |
|---|---|---|---|
| Baseline | long-run national −0.09 every year | +3.47% every year | 15% |
| Adverse | national 2008, 2009, 2010 in every state (= Phase 3b downside) | national 2008–10 | 16.56% (observed 2008–10) |
| Severe | each state's own 2008–10 path | each state's own (California −22.7%, −7.2%, −1.6%) | 16.56% |

**PD lag.** The PD model uses last year's macro change. Lag 1 is primary, so the shock reaches PDs in year 2. Lag 0 is the immediate-shock sensitivity. LGD always uses the year's own house-price change.

**2007 backtest.** The 37,989 PD test-split loans performing at December 2007, run through the actual 2008–10 state paths and compared with observed defaults.

**Backtest-calibrated stress.** Year-k PDs are multiplied by observed / projected from the backtest (1.246, 2.115, 2.008) and capped at 1.

**Factor route.** The Phase 6 implied regional factors (2009 mean −2.24) are applied to the static book through the Vasicek conditional PD:
- **one year:** 2007–2011 one at a time;
- **three years:** a 2008–10 replay with survival.

It is run with regulatory and economic inputs, and with fixed or house-price-linked LGD.

**Reverse stress.** The target is the IFRS 9 performing allowance plus IRB capital = $171.56M.
- **Macro:** the multiple k of each severe shock's distance from the long run (house prices floored at −50% a year).
- **Factor:** the one-factor y.

Code: `src/portfolio/stress_testing.py`.

### 22.3 Results
**The 2007 backtest:**

| Year | Observed | Projected | + actual lateness | Model on actual inputs |
|---|---|---|---|---|
| 2008 | 1.85% | 1.48% | 1.48% | 1.48% |
| 2009 | 4.71% | 2.23% | 3.88% | 3.60% |
| 2010 | 4.62% | 2.30% | 4.78% | 4.92% |

- **Cumulative.** 4.76% projected against 9.06% observed.
- **Cause.** Resetting survivors to current explains about two-thirds of the 2009 gap and all of 2010; the remainder is model error at the peak.
- **Consequence.** The projection is not fit for stress use as built (validation finding F-01).

**Losses on the 2019 book (3 years):**

| Scenario | Year 1 | Year 2 | Year 3 | Total |
|---|---|---|---|---|
| Baseline | $10.91M | $2.49M | $1.74M | **$15.15M** |
| Adverse | $17.22M | $10.33M | $7.57M | **$35.12M** |
| Severe | $18.26M | $15.06M | $9.82M | **$43.15M** |
| Adverse, calibrated | $21.43M | $21.61M | $14.59M | **$57.63M** |
| Severe, calibrated | $22.72M | $31.50M | $18.48M | **$72.70M** |

- **Immediate-shock sensitivity (lag 0):** about +25% (severe $54.0M).
- **Factor replay 2008–10:**
  - $83.89M with TTC PD, the data's regional ρ and linked LGD, within 15% of the calibrated severe figure;
  - $121.65M with downturn LGD;
  - $171.96M with regulatory inputs, about the capacity.
- **One-year factor route, 2009:** $117.9M regulatory, $31.9M economic.
- **Concentration.** Re-performing loans are 6.9% of EAD but 43.5% of the severe loss (9.2% cumulative default against 1.3%).
- **By region.** Severe costs the South $15.1M and the West $8.9M, against $10.8M and $3.6M in adverse: the state paths hit the Sun Belt.

**Reverse stress:**
- **Macro:** k = 1.95. Exposure-weighted, that is house prices −20% then −15% and unemployment +5.2 then +5.0 points. The curve is convex: k = 1 costs $43M, k = 2 costs $184M.
- **Factor:** y = −2.878 with regulatory inputs (p = 0.2%, 1-in-500), and −5.552 with economic inputs. The 2009 mean factor was −2.243.

### 22.4 Manual reconstruction
**Loan F12Q40419884, severe scenario:**

| Year | Log-odds | PD | LGD | Marginal | Loss |
|---|---|---|---|---|---|
| 1 | z₁ = −6.9177 | 0.0989% | 26.18% | | $26.02 |
| 2 | Δz = +1.7097, of which house prices +1.118 | 0.5443% | 17.01% | 0.4537% | $75.35 |
| 3 | | 0.2792% | 14.03% | 0.1931% | $25.65 |

The total is $127.01, against $19.06 in the baseline.

**Other hand calculations in the walkthrough:**
- the backtest decomposition;
- reverse-stress interpolation;
- the 2008 calibration test (binomial z = 11.6; large-pool Vasicek p 0.052 vs exact 0.054);
- the PIT return periods (1-in-94, 1-in-17);
- the E5 sum identity (4,338 = 4,338);
- a synthetic decay example.

### 22.5 Limitations
1. Survivors are reset to current, and there is no delinquency roll-forward. The backtest shows this halves crisis defaults. The calibration overlay is crude: one ratio per year, from one crisis and a different book.
2. Lagged PD: the year-1 shock barely moves PDs.
3. One crisis. Every severe number is anchored to 2008–10.
4. Static book, no new lending, undiscounted losses, no earnings to absorb losses.
5. The factor route uses the large-pool approximation and Phase 6's implied factors, which are themselves estimates.

---

## 23. Tests (Phase 8)

`tests/test_stress_validation.py` has 13 tests.

| Area | Tests |
|---|---|
| Calibration statistics (synthetic) | `vasicek_pvalues`: reduces to the binomial as ρ → 0, widens with ρ, upper and lower tails complement, matches simulation; `traffic_light` zones and boundaries |
| Estimators (synthetic) | `offset_shift` equals `ecl.calibrate_intercept`; `decay_mle` recovers a known λ; `residual_rho` recovers a known ρ; PIT/KS accepts data from the model |
| Stress machinery | `scenario_paths` (baseline, national, state lookup, unknown state → national, k scaling, floor); `project` reproduces Phase 3b `ecl_12m_base` and `ecl_life_base` for 3,000 loans, broadcasts 2-D paths, and handles lag 0; `lateness_logit` is 0 for current loans; `factor_replay` equals a hand Vasicek calculation |
| Real stress outputs | baseline < adverse < severe < calibrated; year sums = totals; national state-history rows = `ecl.national_history`; year-1 mean PD equal across uncalibrated scenarios (lag 1); reverse curve increasing, k = 0 ≈ baseline, k brackets the capacity, regulatory factor breaks first; backtest identities (year 1 identical, actual lateness raises years 2–3, two routes to the observed count agree); replay ordering regulatory > downturn > linked |
| Real validation outputs | valid zones; Vasicek p > binomial p in the binomial tail; adjusting never makes a zone stricter; 0 < ρ_res < ρ_est; PSI ≥ 0; flag predictions equal observed over the fit years; λ in [0, 1.5]; independent < regions < one factor; normal approximation within 5% of simulation; PIT values in (0, 1); regulatory q999 > estimated |

Full suite: **127 passed**.

**Changes made while building, disclosed:**
- **Code bug: `traffic_light`.** A p-value of 0.05 computed in floating point was classed yellow. Fixed with a 1e-12 tolerance.
- **Code bug: `stress_decay`.** The observed column used all loans in each snapshot, not the backtest book (2009 showed 4.02% instead of 4.71%). Fixed.
- **Test expectation: continuity point.** It moved from ρ = 1e-6 to 1e-10. The real mixture differs from the binomial by 0.15% at 1e-6, so the expectation was too tight; the property tested is unchanged.
- **Test expectation: Vasicek p ≥ binomial p.** It holds only in the binomial tail (p < 0.05). Near the centre the skewed mixture sits below the binomial (2013 out of time: 0.38 vs 0.47).
- **Test expectation: year-1 equality.** The check excludes "calibrated" scenarios, whose year-1 PDs are scaled by 1.246 by design.

---

## 24. Phase 8 decisions (approved)

| # | Issue | Options | Recommendation |
|---|---|---|---|
| S1 | Severe stress headline | (a) backtest-calibrated $72.7M, with the factor replay $83.9M as benchmark and as-built $43.1M disclosed (b) as-built $43.1M (c) factor replay only | **(a)**: as built fails its backtest by half; two routes (which share the book and the PD/LGD inputs) give $73–84M |
| S2 | PD lag in stress | (a) lag 1 primary (as estimated), lag 0 as sensitivity (b) lag 0 primary | **(a)**: consistent with the model; the +25% sensitivity is always reported |
| S3 | E4, Stage 2 lateness | (a) adopt decay λ = 0.77 in the ECL engine (Stage 2 +31%) (b) a documented +31% Stage 2 overlay (c) a roll-rate / transition-matrix model (new work) | **(a)** now: estimated and tested out of time; (c) as future remediation |
| S4 | E5, re-performing loans | (a) replace the ×1.33 overlay with the flag γ = 0.42, re-estimated annually (b) keep the overlay | **(a)**: same accuracy, model-based, with an annual trigger |
| S5 | E6, post-2020 calibration | (a) keep the 2019 reporting date as validated; re-estimate δ before any post-2020 use (b) a time-varying shift now | **(a)** |
| S6 | P4, LGD form | (a) keep the fractional logit, two-stage as diagnostic (b) switch to two-stage | **(a)**: R² gain 0.004 / 0.015 |
| S7 | Calibration test standard | (a) Vasicek traffic light with the residual ρ, plus out-of-time evidence and the monitoring triggers in model_validation.md §13 (b) binomial (c) unconditional ρ | **(a)**: the binomial rejects any non-average year; unconditional ρ is too lenient for a PIT model |
| S8 | Phase 9 scope | (a) README, model_development, model_validation, findings.md, notebooks tidy, a 10–15 slide deck (b) also a single executive summary notebook | **(a)** per spec |

---

## 25. Adopted ECL (Phase 9: decisions S3 and S4 applied)

### 25.1 What changed
Two approved Phase 8 decisions change the ECL engine's PDs in projection year k. Write z_ik for the Phase 3b log-odds (actual payment record in year 1, reset to current afterwards):

$$\text{logit}\,PD^{adopted}_{ik} = z_{ik} + \mathbb 1[k\ge2]\,\lambda^{k-1} z^{late}_i + \gamma\,\mathbb 1[\text{previously defaulted}_i]$$

| Term | Meaning | Value |
|---|---|---|
| λ (S3, E4b) | share of the payment record's log-odds that survives each year | 0.768 (se 0.011), fitted 2011–14, tested 2015–17 |
| z^late | log-odds the loan's actual record adds in year 1: z(actual) − z(reset to current) | per loan |
| γ (S4, E5c) | log-odds shift for re-performing loans, every year | 0.422 (se 0.020), fitted 2012–16, tested 2017–19 |

**Unchanged:**
- **Staging.** Decay leaves the 12-month PD alone, and every re-performing loan is already Stage 2.
- **Stage 3.**
- **Scenarios, prepayment, LGD, EAD and discounting.**

The ×1.33 overlay (E5a) had been documented in Phase 3b but never applied to the reported ECL, so S4 adds to the as-built figure rather than replacing an applied overlay.

Code: `src/models/ecl_adopted.py`. The as-built Phase 3b outputs are kept unchanged in `data/outputs/phase3b/`.

### 25.2 Results (31 Dec 2019)

| Variant | Stage 1 | Stage 2 | Stage 3 | IFRS 9 total | Coverage | CECL (discounted) |
|---|---|---|---|---|---|---|
| As built (Phase 3b) | $2.73M | $12.23M | $19.66M | $34.63M | 0.383% | $41.33M |
| Flag only (S4) | $2.73M | $15.49M | $19.66M | $37.88M | | $44.59M |
| Decay only (S3) | $2.73M | $15.97M | $19.66M | $38.36M | | $45.26M |
| **Adopted (S3 + S4)** | **$2.73M** | **$19.70M** | **$19.66M** | **$42.09M** | **0.466%** | **$49.00M** |

- **Stage 2 rises 61%.** Re-performing loans go from $9.63M to $16.05M, other Stage 2 loans from $2.60M to $3.66M.
- **The performing allowance** rises from $14.97M to $22.43M.
- **The two effects compound.** Together they add $7.47M, more than the sum of the separate effects ($6.99M): both shift log-odds, and late re-performing loans get both shifts.
- **EL vs provisions.** Against regulatory EL ($56.3M), the shortfall that Basel would deduct falls from $21.7M to $14.2M.

### 25.3 Effect on earlier results (not re-run)

**Reverse stress.**
- Phase 8 used the as-built allowance. With the adopted allowance the capacity becomes $22.43M + $156.60M = $179.03M.
- Interpolating the Phase 8 macro curve, the breaking multiple moves from k = 1.95 to about 1.97–1.99.

**Stress, IRB capital and EC.** These use the PD model directly, not the ECL engine, so they are unchanged.
- The re-performing flag would also raise them where re-performing loans appear: they are 6.9% of EAD and 43.5% of severe loss.
- Applying it there is a further decision, not part of S4.

### 25.4 Manual reconstruction
Synthetic loan (labelled): z = −5.0 every year, z^late = +2.0, re-performing.

| Year | Decay only | Decay + flag |
|---|---|---|
| 1 | logit −5.0, PD 0.669% | −4.578, 1.017% |
| 2 | −5.0 + 0.768 × 2 = −3.464, PD 3.04% | −3.042, 4.56% |
| 3 | −5.0 + 0.768² × 2 = −3.821, PD 2.14% | −3.399, 3.23% |

`test_adjusted_pd_by_hand` asserts this.

### 25.5 Tests (Phase 9)

`tests/test_ecl_adopted.py` has 2 tests:
1. **The PD adjustment by hand** (synthetic): with no adjustment it is the identity; decay leaves year 1 alone and applies λ^{k−1}; the flag applies to re-performing loans only; the two combine additively in log-odds.
2. **Reconciliation:**
   - the as-built variant reproduces Phase 3b loan by loan (max difference 7 × 10⁻¹²) and its IFRS 9 and both CECL totals;
   - Stage 1 and Stage 3 are identical in every variant;
   - Stage 2 is the sum of its two parts;
   - adopted > each single change > as built;
   - the flag leaves non-re-performing loans unchanged;
   - decay-only Stage 2 equals the Phase 8 validation figure.

Full suite: **129 passed**.

**Disclosed.** The new hand test found a rounding error in the Phase 8 walkthrough: the synthetic decay PD is 3.035%, which was written as 3.03% instead of 3.04%. The walkthrough was corrected; the test was not loosened.

### 25.6 Limitation
λ and γ were estimated separately. The decay fit included re-performing loans without the flag, so part of their excess risk may sit in λ and be counted twice for late re-performing loans. The single-change rows bound the effect. A joint re-estimate is the remediation (validation finding F-21).
