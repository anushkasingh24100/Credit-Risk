# Phase 8 walkthrough: redo the stress test and the validation tests by hand

> **New to finance?** Read the [plain-English report](../plain_english_report.md) first. It explains the whole project in everyday words, and its [key](../plain_english_report.md#the-key) explains the abbreviations.

This guide assumes the Phase 3 walkthrough (the PD logit and LGD model), the Phase 3b walkthrough (the ECL projection and survival), and the Phase 5–7 walkthroughs (Vasicek, the regional factors, VaR). It has nine parts:

1. one real loan through the baseline and severe scenarios, year by year;
2. the 2007 backtest and where its gap comes from;
3. reverse stress;
4. a calibration test by hand, binomial and correlated;
5. the residual correlation;
6. the previously-defaulted flag (E5) and lateness decay (E4);
7. the Vasicek PIT test and the "would IRB have covered 2009?" arithmetic;
8. the independent-defaults benchmark and PSI;
9. checks you can do.

Python reproduces every number. The code is in `src/portfolio/stress_testing.py`, `src/validation/model_validation.py` and `src/validation/run_validation.py`. The outputs are in `data/outputs/phase8/`. Parts 6b and 8b use small **synthetic** illustrations (labelled); everything else is real data. Nothing here is a claim of regulatory compliance.

---

## Step 0: vocabulary

| Term | Meaning |
|---|---|
| **Scenario** | A path of state unemployment changes U (percentage points, Dec to Dec) and state house-price changes H (fraction, Q4 to Q4), one value per projection year |
| **Baseline / adverse / severe** | Long-run national averages (U = −0.086, H = +3.47%) / the national 2008–10 path in every state / each state's own 2008–10 path |
| **PD lag** | The PD model was estimated with *last* year's macro change. With lag 1, year k's PD uses the year k−1 shock, so year 1 uses today's observed values |
| **Survival S_k** | The probability that a loan is still on the book, performing, at the end of year k |
| **Marginal default m_k** | The probability, seen from today, that the loan defaults in year k: m_k = S_{k−1} × PD_k |
| **Backtest** | Run the projection from a past date with the paths that actually happened, and compare with what actually defaulted |
| **Traffic light** | Green if the p-value of "too many defaults" is above 5%, yellow between 0.1% and 5%, red below 0.1% |
| **Residual correlation ρ_res** | The default correlation left after the PD model's macro inputs have explained what they can |
| **PIT** | Probability integral transform: push each observation through the model's CDF; a correct model gives uniform values |
| **PSI** | Population stability index: Σ (a − e) ln(a / e) over bins, with a = actual share, e = expected (development) share |

Excel: `NORM.S.INV`, `NORM.S.DIST(x,TRUE)`, `EXP`, `LN`, `SQRT`, `BINOM.DIST`, `SUMPRODUCT`.

---

## Step 1: one loan, three years of 2008

**The loan.** F12Q40419884: California, 2012 vintage, FICO 808. At 31 Dec 2019 the balance is $100,459.68 at 3.625% with 276 months left, and the current LTV is 26.28%.

**1a. The paths.** Run `scenario_paths(["CA"], name, ...)`:

| Year | Baseline U | Baseline H | Severe U (California 2008, 09, 10) | Severe H |
|---|---|---|---|---|
| 1 | −0.086 | +3.47% | +3.5 | −22.74% |
| 2 | −0.086 | +3.47% | +3.0 | −7.23% |
| 3 | −0.086 | +3.47% | −0.1 | −1.59% |

**1b. Year-1 PD.** With lag 1, year 1 uses today's inputs. Rebuild the Phase 3 logit (the Phase 3 walkthrough lists every β):
- log-odds z₁ = −6.9177, including the 2011+ vintage shift δ = −0.6617;
- PD₁ = 1 / (1 + e^{6.9177}) = **0.0989%**.

The PD is the same in every scenario: the shock only reaches the PD in year 2.

**1c. Year-1 LGD.** The LGD *does* use the year's own house-price change:
1. House value today = 100,459.68 / 0.26280 = $382,271.
2. Default happens on average mid-year, so the value at default = 382,271 × (1 + H₁)^0.5. In the severe case that is 382,271 × 0.7726^0.5 = $336,005.
3. The LTV at default is 100,459.68 / 336,005 = 29.90%.
4. The LGD model gives **26.18%** (8.11% in the baseline, where the house has gained value).

**1d. Year-1 loss.** S₀ = 1, so m₁ = PD₁ = 0.000989.

Loss₁ = m₁ × LGD₁ × EAD₁ = 0.000989 × 0.26183 × 100,459.68 = **$26.02** (baseline: 0.000989 × 0.08112 × 100,459.68 = $8.06).

**1e. Year-2 PD.** Five inputs move. The table gives each one's change times its β:

| Term | Today | Year 2 | Change | β | β × change |
|---|---|---|---|---|---|
| current LTV | 26.280 | 33.051 | +6.772 | 0.025822 | +0.1749 |
| loan age | 84 | 96 | +12 | 0.004733 | +0.0568 |
| age above 36 months | 48 | 60 | +12 | −0.002666 | −0.0320 |
| unemployment change | −0.20 | +3.50 | +3.70 | 0.105894 | +0.3918 |
| house-price change | +0.0274 | −0.2274 | −0.2549 | −4.387638 | +1.1182 |
| **total** | | | | | **+1.7097** |

- The year-2 LTV: the scheduled balance after 12 payments is $97,609.29, and the house is now worth 382,271 × 0.7726 = $295,345. So 100 × 97,609.29 / 295,345 = 33.05%.
- Lateness inputs are reset to "current" for k ≥ 2 (they were already zero for this loan).
- z₂ = −6.9177 + 1.7097 = −5.2080, so **PD₂ = 1 / (1 + e^{5.2080}) = 0.5443%**. That is 5.5 times year 1, and the house-price term contributes two-thirds of the rise.

**1f. Survival.** Prepayment c = 16.56% (the 2007 book's observed 2008–10 rate):
- S₁ = (1 − 0.000989)(1 − 0.1656) = 0.83357;
- m₂ = S₁ × PD₂ = 0.83357 × 0.005443 = **0.4537%**;
- S₂ = 0.83357 × (1 − 0.005443) × 0.8344 = 0.69174.

**1g. Years 2 and 3.**

| Year | PD | LGD | EAD | m_k | Loss |
|---|---|---|---|---|---|
| 1 | 0.0989% | 26.18% | 100,459.68 | 0.0989% | $26.02 |
| 2 | 0.5443% | 17.01% | 97,609.29 | 0.4537% | $75.35 |
| 3 | 0.2792% | 14.03% | 94,653.84 | 0.1931% | $25.65 |
| **Total** | | | | | **$127.01** |

- Year 3 is lower: the year-2 shocks (U +3.0, H −7.2%) are milder than year 1's, and a third of the book has prepaid.
- The baseline total is $8.06 + $6.17 + $4.83 = $19.06. The severe scenario multiplies this loan's three-year loss by 6.7.
- For scale: the loan's one-year regulatory EL is $32.99 and its IRB capital is $515.28.

**1h. The book.** Add up every loan: baseline **$15.15M**, adverse **$35.12M**, severe **$43.15M** over three years (`stress_results.csv`). Removing the lag (the shock hits the PD in year 1) raises the severe loss to $54.0M.

---

## Step 2: the 2007 backtest

**The question.** Can this machinery reproduce the crisis it is meant to simulate? Take the 37,989 PD test-split loans performing at December 2007. Feed them the actual 2008–10 state paths, exactly as in Step 1. Compare with observed defaults (`stress_backtest_2007.csv`):

| Year | Observed | Projected (as built) | Projected + actual lateness | Model on that December's actual inputs |
|---|---|---|---|---|
| 2008 | 1.848% | 1.483% | 1.483% | 1.483% |
| 2009 | 4.714% | 2.229% | 3.882% | 3.603% |
| 2010 | 4.623% | 2.302% | 4.780% | 4.919% |

**2a. Decompose the 2009 gap.**
- Total gap: 4.714 − 2.229 = 2.485 points.
- Putting back the lateness that actually built up by December 2008 closes 3.882 − 2.229 = 1.653 points, which is 1.653 / 2.485 = **67%**.
- The rest (4.714 − 3.882 = 0.83 points) is model error at the crisis peak. Even with every input right, the model says 3.60% against 4.71%.

**2b. Decompose 2010.** The gap is 2.321 points and the lateness closes 2.478 of them (107%), so lateness explains all of it.

**2c. Cumulatively.** Over three years the projection gives 4.76% cumulative default against 9.06% observed. It understates the crisis by about half.

**2d. The recalibration overlay.** The year-k ratio observed / projected:
- year 1: 1.848 / 1.483 = **1.246**;
- year 2: 4.714 / 2.229 = **2.115**;
- year 3: 4.623 / 2.302 = **2.008**.

Multiply every loan's year-k PD by that ratio and rerun the survival arithmetic. Severe becomes **$72.70M** and adverse $57.63M. For the loan in Step 1: PD₂ = 0.5443% × 2.115 = 1.151%.

**2e. Why the lateness matters.** The projection sets survivors to "current" from year 2. In a crisis, loans that are 30–60 days late at December 2008 are exactly the 2009 defaults. The E4 decay challenger (Step 6b) keeps *old* lateness alive but cannot create the *new* lateness a crisis generates, so it reaches only 2.64% in 2009.

---

## Step 3: reverse stress

**3a. Capacity.** The loss the bank can absorb is the IFRS 9 performing allowance plus the IRB capital: $14.97M + $156.60M = **$171.56M**.

**3b. Macro route.** Scale every severe shock's distance from the long run by k:

U = −0.086 + k × (U_severe − (−0.086)),  H = 0.0347 + k × (H_severe − 0.0347), with house prices floored at −50% a year.

Rerun the book for several k values (`stress_reverse_macro.csv`):

| k | 0 | 0.5 | 1.0 | 1.5 | 2.0 | 3.0 |
|---|---|---|---|---|---|---|
| 3-year loss ($M) | 15.0 | 23.5 | 43.1 | 90.0 | 184.0 | 437.0 |

- The capacity lies between k = 1.5 and k = 2. Interpolating linearly: 1.5 + 0.5 × (171.56 − 89.98) / (184.00 − 89.98) = 1.934.
- The root-finder gives **k = 1.950**. It is a little higher because the curve is convex: LTVs cross 100%, and PD and LGD both jump.
- At k = 1.95, weighted by exposure, house prices fall 20% then 15%, and unemployment rises 5.2 then 5.0 points.

**3c. Factor route.** Solve Σ EAD_i × LGD_i × N((N⁻¹(PD_i) − √ρ y) / √(1 − ρ)) = $171.56M for y:
- with regulatory inputs (TTC PD, ρ = 0.15, downturn LGD): y = −2.878, a probability of N(−2.878) = 0.20%, so 1-in-500;
- with the data's own inputs (ρ 4–8% by region, linked LGD): y = −5.552, probability 1.4 × 10⁻⁸;
- for comparison, the 2009 mean regional factor was −2.243.

---

## Step 4: a calibration test by hand (the 2008 test-split cohort)

**Inputs.** At December 2008, n = 48,441 test-split loans have a mean calibrated PD of p = 3.2161%. D = 2,007 of them (4.143%) defaulted in 2009.

**4a. Binomial.**
- Expected defaults: n p = 48,441 × 0.032161 = 1,557.9.
- Standard deviation: √(n p (1 − p)) = √(1,557.9 × 0.96784) = 38.83.
- z = (2,007 − 1,557.9) / 38.83 = **11.57**. p-value ≈ 0, so **red**.

**4b. Correlated (Vasicek mixture).** Given the factor z, each loan defaults with probability p(z) = N((N⁻¹(p) − √ρ z) / √(1 − ρ)). With n this large the default *rate* given z is essentially p(z) itself. So "D ≥ 2,007" means "the factor was at least as bad as the z* where p(z*) = 4.143%":

z* = (N⁻¹(p) − √(1 − ρ) N⁻¹(0.04143)) / √ρ, and the p-value ≈ N(z*).

- N⁻¹(0.032161) = −1.84996 and N⁻¹(0.041432) = −1.73433.
- With the unconditional ρ = 0.04765: z* = (−1.84996 + 0.97589 × 1.73433) / 0.21829 = **−0.721**. N(−0.721) = **0.235**, so green. The exact integral gives 0.236.
- With the residual ρ = 0.00549: z* = (−1.84996 + 0.99725 × 1.73433) / 0.07412 = **−1.625**. N(−1.625) = **0.052**, so green, just. The exact integral (`vasicek_pvalues`: 4,001 grid points of binomial tails) gives 0.054.

**4c. Exact version in Excel.**
1. Column z from −6 to 6 in steps of 0.01; weight = `NORM.S.DIST(z,FALSE)*0.01`.
2. p(z) as above.
3. Tail = `1-BINOM.DIST(2006, 48441, p(z), TRUE)`.
4. p-value = `SUMPRODUCT(weight, tail)`.

---

## Step 5: the residual correlation

The PD model already uses the macro data, so most of each year's systemic swing is predicted. What it fails to predict should still be correlated across loans, but much less.

**5a. One year's contribution.** Treat year t's observed rate DR_t as a draw from a Vasicek distribution centred on the model's prediction PD̂_t. Its density is

f(DR; PD̂, ρ) = √((1 − ρ)/ρ) × exp(½ N⁻¹(DR)² − (√(1 − ρ) N⁻¹(DR) − N⁻¹(PD̂))² / (2ρ)).

**5b. The fit.** Maximise Σ_t ln f(DR_t; PD̂_t, ρ) over ρ, using the test-split years 2005–2019. That gives **ρ_res = 0.0055**, against 0.0476 for raw default rates. The macro inputs explain about 1 − 0.0055/0.0476 ≈ 89% of the systemic variance.

**5c. The result.** With ρ_res every test-split year from 2005 to 2019 is green. Out-of-time 2021–22 are red (p-value < 0.001) and 2023 is yellow. ρ_res is fitted on the same years it then tests, which flatters the in-sample result.

---

## Step 6: the two ECL challengers

### 6a. E5(c): a previously-defaulted flag

**The model.** logit PD = z_model + γ × 1[previously defaulted]. The PD model's own log-odds z are held fixed as an offset, so only γ is estimated.

**The fit.** Newton's method on the score Σ_flagged (y − p) and the information Σ p(1 − p), over the re-performing loans in the 2012–2016 books. It gives γ = **0.4223** (se 0.0200), odds × e^{0.4223} = **1.525**.

**Check 1: the sum.** At the maximum-likelihood γ, predicted defaults equal observed defaults over the fit years:
- flag predictions: 1,163.5 + 981.5 + 810.1 + 743.1 + 639.7 = **4,337.9**;
- observed: 999 + 939 + 841 + 815 + 744 = **4,338**.

**Check 2: odds against probability.** An odds multiplier of 1.525 is not a 1.525 PD multiplier when PDs are large. In 2012 the flag lifts predicted defaults from 922.3 to 1,163.5, a ratio of only 1.26.

**Out of time** (observed / flag / ×1.33 overlay / model alone):

| Year | Observed | Flag | Overlay | Model |
|---|---|---|---|---|
| 2017 | 671 | 575 | 581 | 439 |
| 2018 | 507 | 439 | 442 | 334 |
| 2019 | 299 | 298 | 298 | 225 |

### 6b. E4(b): lateness decay

**Lateness log-odds.** For each loan, z_late = z(with its actual 30-day record and days late) − z(record reset to current). This is `lateness_logit`.

**The model.** In projection year k:

logit PD_k = z_k^reset + λ^{k−1} × z_late,

so λ = 1 means lateness never fades, and λ = 0 is Phase 3b's reset.

**Illustration (SYNTHETIC numbers).** Take a loan with z_reset = −5.0 every year and z_late = +2.0:
- year 2 under reset: PD = 1/(1 + e^{5}) = 0.67%;
- year 2 under decay: z = −5.0 + 0.768 × 2.0 = −3.464, so PD = **3.04%**;
- year 3 under decay: z = −5.0 + 0.768² × 2.0 = −3.821, so PD = **2.14%**.

**The fit.** Maximum likelihood over the 2011–2014 books, with year-2 and year-3 outcomes, gives λ = **0.768** (se 0.011).

**The test** (2015–2017 books), loans late at the reporting date:

| Horizon | Observed | Reset | Decay | Model on actual inputs |
|---|---|---|---|---|
| Year 2 | 5.82% | 0.58% | 3.40% | 4.56% |
| Year 3 | 4.36% | 0.55% | 2.01% | 3.74% |

**The impact on ECL.** Stage 2 lifetime ECL rises from $12.23M to **$15.97M (+31%)**. Stage 1 is unchanged, because its 12-month ECL only uses year 1. The performing allowance rises from $14.97M to $18.70M (+25%).

---

## Step 7: the Vasicek PIT test, and would IRB have covered 2009?

**Inputs.** The long-run PD is 1.0192% and the national default rates run from 2000 to 2019.

**7a. PIT of the worst year.** The 2009 rate DR = 3.1374%. With ρ = 0.0476:
- N⁻¹(0.031374) = −1.86097 and N⁻¹(0.010192) = −2.31921;
- u = N((√(1 − ρ) N⁻¹(DR) − N⁻¹(PD)) / √ρ) = N((0.97589 × −1.86097 + 2.31921) / 0.21828) = N(2.3049) = 0.98941;
- return period = 1 / (1 − 0.98941) = **1-in-94 years**.

With ρ = 0.15: u = N((0.92195 × −1.86097 + 2.31921) / 0.38730) = N(1.5582) = 0.94040, so **1-in-17 years**.

**7b. The 99.9% default rates.** DR₉₉.₉ = N((N⁻¹(PD) + √ρ × 3.0902) / √(1 − ρ)):
- ρ = 0.0476: N((−2.31921 + 0.21828 × 3.0902) / 0.97589) = N(−1.6853) = **4.60%**;
- ρ = 0.15: N((−2.31921 + 0.38730 × 3.0902) / 0.92195) = N(−1.2174) = **11.17%**, which is 3.6 times the worst year on record.

**7c. The KS test.** Compute u_t for all 20 years, sort them, and compare with the uniform CDF. The largest gap D is 0.177 with the estimated ρ (p = 0.50) and 0.362 with ρ = 0.15 (p = 0.007). With ρ = 0.15 every u_t crowds near the middle, because the distribution is too wide for the data.

**7d. Serial correlation.** The lag-1 autocorrelation of N⁻¹(DR_t) is 0.81, so bad years come in runs.

---

## Step 8: the independent-defaults benchmark and PSI

### 8a. Independent defaults (ρ = 0)

- EL = Σ EAD × LGD × PD = **$36.67M** (regulatory inputs).
- Variance = Σ (EAD × LGD)² × PD × (1 − PD), so sd = **$1.26M**.
- Normal approximation: VaR₉₉.₉ ≈ 36.67 + 3.0902 × 1.259 = **$40.56M**. A 20,000-draw simulation gives $40.53M.
- With correlation: $192.85M (one factor) and $187.61M (regions).
- So correlation accounts for about (187.61 − 40.53) / (187.61 − 36.67) = **97%** of the unexpected loss.

### 8b. PSI (SYNTHETIC two-bin illustration, then the real result)

Development shares e = (0.6, 0.4), current shares a = (0.3, 0.7):
- PSI = (0.3 − 0.6) ln(0.3/0.6) + (0.7 − 0.4) ln(0.7/0.4) = 0.208 + 0.168 = **0.376**;
- that is above 0.25, so "major shift" (0.10–0.25 is "some shift").

The real result uses 10 development-decile bins (`validation_psi.csv`):

| Variable | PSI | Development mean | 2019 mean |
|---|---|---|---|
| PD score | 1.66 | 2.35% | 0.45% |
| current LTV | 2.59 | 69.4 | 37.0 |
| loan age | 9.30 | 21 | 99 |
| FICO | 0.21 | 733 | 756 |

---

## Step 9: checks you can do

| Check | Expected |
|---|---|
| Step 1 total with the baseline paths | $19.06 for the loan |
| `ecl.project` with default arguments against Phase 3b's `ecl_12m_base` / `ecl_life_base` | identical (a test) |
| Severe year-1 loss, calibrated / uncalibrated | 22.72 / 18.26 = 1.244: the 1.246 ratio, slightly reduced because scaled PDs are capped at 100% |
| Flag predictions over 2012–16 | equal observed (4,338) |
| Large-pool approximation of the 2008 p-value | within 0.003 of the exact integral |
| ρ → 0 in `vasicek_pvalues` | the binomial p-value (a test, ρ = 1e-10) |
| Reverse k | loss_3y(1.95) = $171.56M, between the k = 1.5 and k = 2 losses |
| Independent VaR | normal approximation within 5% of the simulation |

**Tests.** `tests/test_stress_validation.py` (13 tests) covers these. The full suite has 127 passing.
