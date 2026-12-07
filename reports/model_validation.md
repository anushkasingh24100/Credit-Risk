# Model validation report

> **New to finance?** Read the [plain-English report](plain_english_report.md) first. It explains the whole project in everyday words, and its [key](plain_english_report.md#the-key) explains the abbreviations.
>
> **Quick key:** PD = chance of default · LGD = share of the debt lost · EAD = amount owed · ECL = money set aside for expected losses · IRB = the bank rulebook's capital formula · EC = our own capital estimate · AUC = how well a model ranks risk (0.5 guessing, 1 perfect) · ρ = how much borrowers fail together · VaR 99.9% = the loss beaten in 1 year out of 1,000.

US residential mortgages, Freddie Mac Single-Family Loan-Level Dataset (sample files). Development vintages 2005–2010, out-of-time vintages 2011–2012, reporting date 31 December 2019.

This report applies the structure of SR 11-7 / OCC 2011-12 (*Supervisory Guidance on Model Risk Management*) to every model in the framework:
- **conceptual soundness**;
- **outcomes analysis** (backtesting);
- **benchmarking** against challengers;
- **ongoing monitoring**.

Each model gets a rating and a list of use conditions. All findings are collected in one register (§12) with a severity, a remediation and a status.

**Read this first: independence.** SR 11-7 requires validation by people who did not build the model. Here the builder validates the build. The tests are real and the findings are reported without softening, but this is a **self-assessment**, not an independent validation (finding F-09). Nothing here claims regulatory compliance or approval.

The evidence comes from:
- [notebooks/08_stress_validation.ipynb](../notebooks/08_stress_validation.ipynb) (Phase 8);
- the development record in [model_development.md](model_development.md) (Phases 3–7);
- the outputs in `data/outputs/phase8/` (`validation_*.csv`, `validation_run.json`, `stress_*.csv`, `stress_run.json`).

To redo the tests by hand, see [walkthroughs/phase8_stress_validation.md](walkthroughs/phase8_stress_validation.md).

| Run | Time | Writes |
|---|---|---|
| `python -m src.validation.run_validation` | ~2.5 min | `validation_*` in `data/outputs/phase8/` |
| `python -m src.portfolio.stress_testing` | ~1 min | `stress_*` in `data/outputs/phase8/` |

---

## 1. Summary

| Model | Purpose | Rating | Main conditions |
|---|---|---|---|
| PD logit | 12-month PD for ECL, IRB, stress | **Fit for use with conditions** | Use only with the calibration shift δ; re-estimate δ before any post-2020 reporting date; re-performing loans need the flag or overlay |
| PD XGBoost | Challenger | **Benchmark only** | Not for production: it is ahead by only 0.01–0.03 AUC and is harder to explain |
| LGD fractional logit | Best-estimate and downturn LGD | **Fit for use** | Over-predicts out of time ×1.14 (conservative); evaluate only on resolved years |
| EAD = balance | Exposure | **Fit for use** | Over-states by about 0.7% (conservative) |
| ECL engine (IFRS 9 / CECL) | Provisions | **Fit for use with conditions** | Use the adopted version (lateness decay S3 + re-performing flag S4: IFRS 9 $42.1M against $34.6M as built); re-estimate λ and γ annually |
| Merton | Separate case study | **Restricted use** | Ranking and early warning only; PD not calibrated; no default backtest |
| Vasicek / IRB | Regulatory-style capital | **Fit for use (conservative)** | ρ = 0.15 is rejected by the data as a description and kept as a prudent rule; one-year model ignores serial correlation |
| Gaussian copula (regions) | Diversification, EC | **Fit for use as a sensitivity** | No tail dependence; Σ from 20 years |
| Portfolio loss engine | VaR, ES, EC, allocation | **Fit for use** | Monte Carlo precision verified; inherits all input-model findings |
| Stress testing (macro route) | 3-year scenario losses | **Not fit for use as built; fit with the backtest overlay** | Projection understates a 2008-type crisis by half; use the recalibrated figures with the factor replay as benchmark |

**Five findings matter most:**
1. **F-01.** The stress projection fails its own backtest. From the December 2007 book it projects 4.76% cumulative defaults over 2008–10; 9.06% happened.
2. **F-02.** Resetting survivors to current understates Stage 2 lifetime ECL by about 31%. Remediated in Phase 9 (decay applied).
3. **F-03.** PD calibration drifts after 2020. The monitoring trigger fires every year from 2020, and out-of-time 2021–22 calibration is red.
4. **F-04.** Re-performing loans are under-predicted by 25–35%. Remediated in the ECL in Phase 9 (flag applied).
5. **F-08.** The choice of asset correlation is the capital model: correlation is about 97% of unexpected loss, and the data (4.8%) and the rule (15%) differ threefold.

---

## 2. Scope and approach

**Models.** These are the ten rows of §1. Phase 4 (Merton) uses listed-company data and is reviewed separately in §7.

**What was tested, and on what.**

| Evidence | Sample | Truly out of sample? |
|---|---|---|
| PD test split | 30% of development loans, held out by loan, 2005–2024 snapshots | By loan, not by time |
| PD out of time | 2011–2012 vintages, 2011–2024 snapshots | **Yes** |
| 2020 ECL backtest | Dec 2019 book, 2020 outcomes | **Partly**: PD training included 2019–2024 snapshots (F-22). Refitted without them: 277 expected vs 269 |
| 2007 stress backtest | Dec 2007 test-split book, 2008–10 outcomes | By loan; the PD model saw other loans in those years |
| Re-performing (E5) | 2012–2016 fit, 2017–2019 test | Test years: **yes** |
| Lateness decay (E4) | 2011–2014 fit, 2015–2017 test | Test years: **yes** |
| Vasicek PIT | National default rates 2000–2019 | In sample: ρ is estimated on the same years |

**Tests in code.** The suite has 127 passing tests. 13 are Phase 8's (`tests/test_stress_validation.py`): synthetic checks of every statistic, plus reconciliations of the real outputs. Test-expectation changes are disclosed in §11.

---

## 3. PD model (logistic, with XGBoost challenger)

### 3.1 Conceptual soundness
- **Design.** A behavioural 12-month PD logit on annual December snapshots, using:
  - loan inputs: FICO, current LTV with hinges at 80 and 120, DTI, rate spread, occupancy, purpose;
  - payment record: delinquency now and in the last 12 months;
  - macro inputs: state unemployment change and house-price change.

  Every sign is economically right after decision P1 (unemployment as a 12-month change).
- **Strengths.**
  - Pre-specified variables were kept even when insignificant (no p-value hacking).
  - The test split and out-of-time samples were held out from the start.
  - Every coefficient is explainable.
- **Weaknesses.**
  - The macro inputs are lagged one year, so turning points arrive late and a year-1 stress PD does not respond (F-06).
  - The model cannot see underwriting standards or forbearance.
  - It has no flag for previous default (F-04).
  - The logistic curve is too steep at the safe end: the five safest deciles are over-predicted 1.5–1.9× (F-11).

### 3.2 Outcomes analysis
**Discrimination.** AUC is 0.80–0.94 in every snapshot year of both the test split and the out-of-time sample (`validation_pd_by_year.csv`). It is 0.898 overall on the test split and 0.882 out of time. Ranking is the model's strength and it does not decay.

**Calibration by year.** The ordinary binomial test is over-powered on tens of thousands of correlated loans: on the test split it is red in 2007 and 2008, and out of time it is red in every year from 2021. The correct test integrates the binomial over the systemic factor. With the *residual* correlation the PD model leaves unexplained (ρ_res = 0.0055, against 0.048 for raw default rates):

| Sample, years | Binomial | Vasicek, ρ_res | Comment |
|---|---|---|---|
| Test split 2005–2019 | red 2007–08, yellow 2016 | **all green** | 2008 p = 0.054; misses of −20% and −22% at the crisis start |
| Test split 2020–2024 | yellow 2021–23 | green, yellow 2022 | |
| Out of time 2011–2020 | yellow 2014, 2016 | **all green** | after the δ calibration layer; 2020 over-predicted (0.58% vs 0.40%) but green |
| Out of time 2021–2022 | red | **red** | predicted 0.09–0.11% vs observed 0.27–0.33% |
| Out of time 2023–2024 | red | yellow | |

ρ_res is fitted on the same 2005–2019 years it tests, so the in-sample greens are flattered. The out-of-time reds are not.

**2020 backtest** (Phase 3b):
- Stage 1: 158 expected vs 150 observed;
- Stage 2, never defaulted: 114 vs 119;
- Stage 2, re-performing: **225 vs 299** (F-04).

### 3.3 Benchmarking
- **XGBoost** is ahead by 0.01–0.03 AUC in nearly every year, and its SHAP drivers match the logit's: LTV, recent lateness, FICO. It also shows an LTV step at 80% that the hinges miss. The gap is too small to justify a less transparent model.
- **Independent defaults.** Not a PD benchmark, but it shows calibration tests *must* allow for correlation (§3.2).

### 3.4 Ongoing monitoring
- **PSI, 2005–10 development vs the 2019 book** (`validation_psi.csv`):
  - PD score 1.66, LTV 2.59, loan age 9.3, macro inputs 6–11: all "major shift";
  - FICO 0.21 and DTI 0.22: "some shift".

  The 2019 book is seasoned (age 99 months vs 21) and low-LTV (37% vs 69%), so the model is used far outside its development range (F-05). Ranking still holds (2019 AUC 0.80–0.87), and the level is re-calibrated by δ.
- **E6 calibration shift**, re-estimated each year (`validation_calibration_shift.csv`):
  - 2011–2019: stays within ±0.2 of the approved −0.662 (no trigger);
  - 2020–2024: −1.10, +0.54, +0.46, −0.03, +0.08. The trigger (|Δ| > 2 se and > ln 1.25) fires every year (F-03).

**Rating: fit for use with conditions.** See §1.

---

## 4. LGD model (fractional logit, with two-stage challenger)

### 4.1 Conceptual soundness
- **Target.** Economic LGD (losses discounted at the note rate).
- **Drivers.** LTV at default, mortgage insurance (MI), balance, house-price change, property type and region; every sign is right.
- **Data rule.** Resolution bias is handled by evaluating only default years with under 10% unresolved (P3).
- **Known weakness.** The outcome is bimodal: 36% cures at exactly zero, and losses cluster around 57%. One curve fits the segment mean, not the individual (F-14).

### 4.2 Outcomes analysis
| Sample | Observed | Predicted | R² |
|---|---|---|---|
| Test | 37.19% | 36.86% | 0.230 |
| Out of time, default years ≤ 2017 | 22.79% | 25.95% | 0.288 |

- Out of time it over-predicts ×1.14 because cures rose after the crisis. That is conservative and left uncalibrated (E9, F-15).
- Test-decile means sit on the diagonal from 10% to 68%.

### 4.3 Benchmarking: two-stage P(loss > 0) × severity (P4)
| Sample | Fractional logit R² | Two-stage R² |
|---|---|---|
| Test | 0.2296 | 0.2336 |
| Out of time | 0.2884 | 0.3030 |

- The stage-1 AUC (cure vs loss) is 0.72–0.81, so that split is where the signal is.
- The gain is marginal and does not justify a switch. The challenger is kept as a diagnostic (`validation_lgd_challenger.csv`, `_bands.csv`).

**Rating: fit for use.**

---

## 5. EAD

- **Design.** Balance at default, and the annuity schedule for projections. There is no CCF because mortgages are fully drawn.
- **Outcomes.**
  - Realised ÷ today's balance is 0.993 (development) and 0.991 (out of time), so today's balance over-states EAD by about 0.7% (conservative).
  - Realised ÷ scheduled is 1.003–1.006.
  - R² is above 0.998.
- **Limitations.** Fixed-rate loans only. Advances and fees appear in LGD, not EAD (F-16).

**Rating: fit for use.**

---

## 6. ECL engine (IFRS 9 conceptual, CECL indicative)

### 6.1 Conceptual soundness
- **Design.**
  - Three scenarios weighted 60/20/20;
  - staging on 2× PD or +0.5 pp, 30 days late, or modification;
  - survival with 15% prepayment;
  - a calibration layer δ;
  - discounting at the note rate.
- **Assumptions under challenge:**
  - lateness is reset in year 2 (E4);
  - there is no re-default flag (E5);
  - scenarios are national (E8);
  - prepayment is constant (E3).

### 6.2 Outcomes analysis
**2020 backtest.** See §3.2. Loss realisation is still incomplete.

**E4(b), lateness decay** (`validation_decay.csv`).
- Model: logit PD_k = z_k^reset + λ^{k−1} z_late. Maximum likelihood gives λ = 0.768 (se 0.011).
- Test books 2015–17, loans late at the reporting date:

| Horizon | Observed | Reset | Decay |
|---|---|---|---|
| Year 2 | 5.82% | 0.58% | 3.40% |
| Year 3 | 4.36% | 0.55% | 2.01% |

- The reset understates these loans' default rates about tenfold. Decay closes about half the gap.
- Impact (`validation_ecl_decay_impact.csv`): Stage 2 lifetime ECL goes from $12.23M to **$15.97M (+31%)**, and the performing allowance from $14.97M to $18.70M (+25%) (F-02).

**E5(c), previously-defaulted flag** (`validation_reperforming.csv`).
- Fitted on 2012–16: γ = 0.422 (odds ×1.53, se 0.020).
- Test years (observed / flag / ×1.33 overlay / model alone):
  - 2017: 671 / 575 / 581 / 439;
  - 2018: 507 / 439 / 442 / 334;
  - 2019: 299 / 298 / 298 / 225.
- The flag and the overlay perform alike. Under-prediction grows with time since cure (observed/model rises from 1.08 to 1.5), so a fixed γ will need annual re-estimation (F-04).

### 6.3 Benchmarking
- **CECL.** $41.33M discounted against IFRS 9 $34.63M; the gap is consistent with lifetime vs 12-month horizons.
- **Regulatory EL.** $56.3M, consistent with TTC PD and downturn LGD.
- **Stress.** The ECL downside scenario equals the adverse stress (national 2008–10 path). The state-level severe stress adds 23% (F-10).

**Rating: fit for use with conditions.** Decisions S3 and S4 were approved and applied in Phase 9 (`src/models/ecl_adopted.py`, model_development.md §25). Results:
- Stage 2 goes from $12.23M to $19.70M;
- the IFRS 9 total goes from $34.63M to **$42.09M**;
- CECL goes from $41.33M to $49.00M.

The as-built figures are kept for traceability.

---

## 7. Merton structural model (separate case study)

- **Conceptual soundness.** The textbook two-equation solver and the KMV iteration agree (correlation 0.994). The default point (current + ½ long-term liabilities) is a convention, tested with alternatives.
- **Outcomes.**
  - There is no defaulter in the free data, so there is no PD backtest.
  - The 2020 distress of Boeing, Delta and Royal Caribbean is picked up: DD fell to about 1.
  - The model spread is about 0 against Baa spreads of 1.4–3.9%: the known credit-spread puzzle.
- **Benchmarking.** Directionally consistent with market spreads; risk-neutral N(−DD) is not a calibrated PD.

**Rating: restricted use.** Ranking and early warning only (F-12).

---

## 8. Vasicek one-factor model and IRB capital

### 8.1 Conceptual soundness
- **Basis.** The Basel ASRF formula, with:
  - TTC PD (PIT scaled ×2.25 odds);
  - downturn LGD (2008–10 house-price path);
  - ρ = 0.15;
  - maturity and floors per spec.
- **Reconciliation.** The analytic 99.9% loss reconciles to Σ(K + EL) to 5×10⁻⁸.

### 8.2 Outcomes analysis
**PIT test, national default rates 2000–2019** (`validation_vasicek_pit.csv`):

| ρ | KS statistic | KS p | 99.9% default rate | Worst year (3.14%) return period |
|---|---|---|---|---|
| 0.0476 (estimated) | 0.177 | 0.50 | 4.6% | 1-in-94 |
| 0.15 (regulatory) | 0.362 | **0.007** | 11.2% | 1-in-17 |

- No year exceeds either model's 99% quantile.
- The regulatory ρ is rejected *as a description*: it implies a distribution far wider than the data. It is a prudent rule, not an estimate (F-08).
- **Serial correlation.** The lag-1 autocorrelation of probit default rates is **0.81**. Bad years come in runs (2008–11). The one-year model treats years as independent, so it understates multi-year losses (F-07). The 3-year stress test is the mitigant.

### 8.3 Benchmarking
| Model | VaR 99.9% | UL (VaR − EL) |
|---|---|---|
| Independent defaults (ρ = 0) | $40.53M | $3.9M |
| Regions (primary) | $187.61M | $150.9M |
| One factor | $192.85M | $156.2M |
| Estimated ρ, one factor | $98.0M | $61.4M |

Correlation is about 97% of unexpected loss, so the choice of ρ *is* the capital model.

**Would IRB have covered 2009?**
- One-year route: the 2009 factor replay on the 2019 book costs $117.9M (regulatory inputs), inside the $156.6M of capital.
- Three-year route: 2008–10 with regulatory inputs costs $172.0M, which roughly exhausts allowance plus capital ($171.6M).

**Rating: fit for use (conservative).**

---

## 9. Gaussian copula and the portfolio loss engine

**Copula.**
- **Checks.** Σ is positive definite; the Cholesky error is 10⁻¹⁶; simulated correlations are within 0.0003; margins are uniform (KS p 0.10–0.51); Kendall and Spearman match their closed forms.
- **Limitations.** There is no tail dependence (by construction), and Σ comes from 20 trending observations dominated by 2008–11. The diversification benefit ranges from 2% to 12% under bootstrap (F-13).

**Loss engine.**
- **Precision.** 10M-draw VaR $187.61M (95% CI 186.97–188.14), and the closed form is reproduced to within 0.2%.
- **Granularity.** Measured at −0.3% / +0.1% by paired runs.
- **Reconciliation.** Loan-level defaults and losses reconcile to Σ PD and EL. Euler contributions sum to ES.
- **Remaining risk.** Monte Carlo error on 99.97% and ES (F-18).

**Rating: copula fit for use as a sensitivity and for EC; engine fit for use.**

---

## 10. Stress testing

### 10.1 Conceptual soundness
- **Macro route.** The Phase 3 PD and LGD models are run forward for 3 years with survival, prepayment and amortisation on the 2019 book. Three scenarios:
  - baseline: long run;
  - adverse: national 2008–10 path;
  - severe: each state's own 2008–10 path.
- **Factor route.** Phase 6's implied regional factors for 2008–10 are applied to the static book. It uses no macro scenario for defaults, which makes it a useful second opinion. It is not fully independent: it shares the book and the PD and LGD inputs.
- **Reverse stress.** Both routes are solved for the loss that exhausts allowance plus IRB capital ($171.56M).

### 10.2 Outcomes analysis: the 2007 backtest
The 37,989 test-split loans performing at December 2007 are run through the actual 2008–10 state paths (`stress_backtest_2007.csv`):

| Year | Observed | Projected | + actual lateness | Model on actual inputs |
|---|---|---|---|---|
| 2008 | 1.85% | 1.48% | 1.48% | 1.48% |
| 2009 | 4.71% | 2.23% | 3.88% | 3.60% |
| 2010 | 4.62% | 2.30% | 4.78% | 4.92% |

- The 3-year cumulative default is 4.76% projected against 9.06% observed (F-01).
- Lateness reset explains two-thirds of the 2009 gap and all of 2010.
- Decay (E4) does not fix it (2009: 2.64%), because it cannot create new crisis delinquency.
- The residual 2009 gap is model error at the peak.

### 10.3 Results and benchmarking (2019 book, 3 years, undiscounted)
| Scenario | Loss |
|---|---|
| Baseline | $15.15M |
| Adverse | $35.12M |
| Severe (as built) | $43.15M |
| Severe, immediate-shock sensitivity (no lag) | $54.0M |
| Adverse, backtest-calibrated (year-k PDs × 1.246 / 2.115 / 2.008) | $57.63M |
| **Severe, backtest-calibrated** | **$72.70M** |
| Factor replay 2008–10 (TTC PD, data ρ_r, linked LGD) | $83.89M |
| Factor replay 2008–10 (downturn LGD) | $121.65M |
| Factor replay 2008–10 (regulatory inputs) | $171.96M |

- **Agreement.** The recalibrated macro route and the factor replay agree within about 15%. This is partial corroboration, because the two share the book and the PD and LGD inputs.
- **Concentration.** Re-performing loans are 6.9% of exposure but 43.5% of the severe loss.
- **Reverse stress.**
  - Macro: k = 1.95 × the severe shocks.
  - Factor: y = −2.88 with regulatory inputs (1-in-500), −5.55 with economic inputs.

**Rating: not fit for use as built.** Fit for use with the backtest-calibrated overlay, reported alongside the factor replay. A delinquency roll-forward model is the remediation.

---

## 11. Validation of the validation: defects and test changes

These were found and fixed during Phase 8 and are disclosed rather than hidden:

| Item | What happened | Effect |
|---|---|---|
| `traffic_light` boundary | A p-value of exactly 0.05 (floating point 0.0499999…) was classed yellow | Code bug, fixed with a 1e-12 tolerance; a test covers it |
| `stress_decay` observed rate | Used all loans in the snapshot, not the backtest book (2009 showed 4.02% instead of 4.71%) | Code bug, fixed; the observed column now matches `stress_backtest_2007.csv` |
| `load_book` merge | Referenced non-existent `pd`/`lgd` columns | Fixed to `pd_irb`/`lgd_irb` before any result was produced |
| Test: Vasicek → binomial continuity | Expected agreement at ρ = 1e-6; the real mixture differs by 0.15% there | Tolerance point moved to ρ = 1e-10. The property is unchanged; the original expectation was too tight |
| Test: Vasicek p ≥ binomial p | Holds only in the binomial tail; near the centre the skewed mixture sits below (2013 OOT: 0.38 vs 0.47) | Assertion restricted to p < 0.05, the region where the test is used |
| Test: year-1 losses equal across PD lags | Not true for "calibrated" scenarios (year-1 multiplier 1.246) | Calibrated scenarios excluded from that identity |
| `ecl.project` generalisation | Extended to per-loan paths and a switchable lag | Test confirms the defaults reproduce Phase 3b exactly |
| Phase 8 walkthrough rounding (found in Phase 9) | The synthetic decay PD 3.035% was written as 3.03% | Walkthrough corrected to 3.04%; the new test asserts 0.03035 |

---

## 12. Findings register

Severity:
- **High**: material misstatement in a primary use; must be remediated or overlaid before use.
- **Medium**: weakness that limits use or needs monitoring.
- **Low**: minor or conservative.

Status reflects the Phase 8 decisions S1–S8, all approved. "Implemented" means applied in the code and outputs.

| ID | Model | Finding | Severity | Evidence | Remediation | Status |
|---|---|---|---|---|---|---|
| F-01 | Stress | Projection understates a 2008-type crisis by half (cumulative 4.76% vs 9.06%) | **High** | 2007 backtest | Use the backtest-calibrated overlay (severe $72.7M) with the factor replay ($83.9M) as benchmark; build a delinquency roll-rate model | Approved (S1); roll-rate model open |
| F-02 | ECL | Lateness reset understates Stage 2 lifetime ECL by about 31% | **High** | E4 test: 5.82% observed vs 0.58% reset | Adopt decay λ = 0.77; roll-rate model longer term | **Implemented** (S3, Phase 9) |
| F-03 | PD / ECL | Calibration shift unstable after 2020; OOT 2021–22 red | **High** for post-2020 use; none at the 2019 reporting date | E6 triggers 2020–24 | Re-estimate δ before any post-2020 reporting date; keep annual E6 monitoring | Approved (S5) |
| F-04 | PD / ECL | Re-performing loans under-predicted 25–35%; grows with time since cure | Medium | 2020 backtest 299 vs 225; E5 tests | Replace the ×1.33 overlay with the flag γ, re-estimated annually | **Implemented** in ECL (S4, Phase 9); not applied to stress or capital |
| F-05 | PD | Major population shift (PSI 1.7–11); used outside development range | Medium | PSI | Monitor PSI and AUC; redevelop on post-2010 vintages when resolved data allow | Monitoring |
| F-06 | PD / stress | Lagged macro inputs: year-1 PD ignores a shock; turning points a year late | Medium | 2008 under-prediction; lag-0 sensitivity +25% | Report the immediate-shock sensitivity with every stress run | Approved (S2) |
| F-07 | Vasicek | One-year model ignores serial correlation (0.81) | Medium | PIT autocorrelation | Pair one-year capital with the 3-year stress | Mitigated |
| F-08 | Vasicek / EC | Capital is driven by the choice of ρ (97% of UL); ρ = 0.15 rejected as a description (KS p 0.007) | Medium | PIT, independent benchmark | Keep 0.15 as a prudent rule; report the estimated-ρ view alongside | Documented |
| F-09 | All | Validation is self-review, not independent | Medium | Governance | Independent review before any real use | Open |
| F-10 | ECL | National scenarios understate regional crises (state severe +23% vs national adverse) | Medium | Stress results | Consider state-level ECL scenarios (E8b) | Open |
| F-11 | PD | Logistic curve too steep at low PD (safest deciles ×1.5–1.9) | Low | Phase 3 calibration | Conservative at low PD; XGBoost or spline refinement if needed | Documented |
| F-12 | Merton | No default backtest; PD uncalibrated; spread puzzle | Medium (use limitation) | Phase 4 | Ranking and early warning only | Documented |
| F-13 | Copula | No tail dependence; Σ from 20 trending years | Medium | Phase 6 bootstrap | Use as a sensitivity; a t copula is outside the spec | Documented |
| F-14 | LGD | Bimodal outcome; two-stage gain marginal (R² +0.004 / +0.015) | Low | P4 challenger | Keep the fractional logit; keep the challenger as a diagnostic | Approved (S6) |
| F-15 | LGD | OOT over-prediction ×1.14; resolution bias in recent years | Low (conservative) | Phase 3 | Leave uncalibrated (E9); evaluate on resolved years only | Documented |
| F-16 | EAD | Balance over-states realised EAD by 0.7% | Low (conservative) | Phase 3 | None | Closed |
| F-17 | ECL / stress | Constant prepayment | Low | Sensitivity 8–25% moves ECL ±3% | Prepayment model if rates become a stress driver | Documented |
| F-18 | Loss engine | Monte Carlo error on 99.97% and ES | Low | CIs reported | Report CIs; the 10M-draw run is the headline | Closed |
| F-19 | Validation | Residual-ρ test fitted and tested on the same years | Low | §3.2 | Re-estimate ρ_res on a rolling window; rely on OOT for evidence | Documented |
| F-20 | Validation code | `traffic_light` boundary and `stress_decay` sample bugs | Low | §11 | Fixed; tests added | Closed |
| F-21 | ECL | λ (decay) and γ (flag) were estimated separately; decay was fitted with re-performing loans unflagged, so late re-performers may be partly double-counted | Low–Medium | Combined effect $7.47M vs $6.99M for the sum of the parts | Re-estimate λ and γ jointly | Open |
| F-22 | PD / LGD | Look-ahead: the PD logit was trained on snapshots up to 2024, after the December 2019 reporting date (7% of training rows, 2.5% of defaults). LGD training also includes defaults resolved after 2019 | Low | `src/validation/pd_lookahead_check.py`: refitted to 2018, expected 2020 defaults 277 vs 272 (269 happened), re-performing 231 vs 225 (299 happened), AUC unchanged at 0.897, one-year expected loss +2.3%. LGD effect not tested | Use a strict cut-off at the next re-fit | Open |

---

## 13. Monitoring plan

| Metric | Frequency | Trigger | Action |
|---|---|---|---|
| E6 calibration shift | Annual | \|Δδ\| > 2 se and > ln 1.25 | Re-estimate δ; review ECL |
| Traffic light, residual ρ | Annual, by sample | Red; or yellow two years running | Recalibration review |
| AUC by year | Annual | < 0.75 | Redevelopment review |
| PSI (score and key inputs) | Annual | Score PSI rises further (already > 0.25) | Document; check calibration |
| Re-performing observed / flag | Annual | Outside ±15% | Re-estimate γ |
| Late-loan year-2 default vs decay | Annual | Outside ±30% | Re-estimate λ |
| LGD observed vs predicted (resolved years) | Annual | Ratio < 0.8 or > 1.2 | Recalibrate LGD |
| Stress backtest (when a new downturn occurs) | Event | Cumulative ratio outside 0.8–1.25 | Revise overlay |

---

## 14. Conclusion

- **The component models are sound for their stated purposes.** PD ranks well everywhere, LGD and EAD err on the conservative side, and the capital engines reconcile to their closed forms.
- **The weaknesses are in the dynamics:**
  - what happens to a late loan after year 1 (F-02);
  - what happens in the second and third year of a crisis (F-01);
  - how calibration moves with the regime (F-03).

  Each has a quantified overlay now and a modelling remediation later.
- **Capital is dominated by one parameter, ρ.** It is set by rule, not by the data.

This is a self-assessment (F-09).
