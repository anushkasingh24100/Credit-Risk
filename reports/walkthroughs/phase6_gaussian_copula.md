# Phase 6 walkthrough: redo the multivariate Gaussian copula by hand

> **New to finance?** Read the [plain-English report](../plain_english_report.md) first. It explains the whole project in everyday words, and its [key](../plain_english_report.md#the-key) explains the abbreviations.

This guide assumes only the Phase 5 walkthrough: Vasicek's conditional PD, IRB capital, and loan F12Q40419884. It has five parts:

1. estimate the regional correlation matrix Σ in a spreadsheet;
2. factorise it (Cholesky) by hand;
3. simulate one scenario for three made-up borrowers, then for the real book;
4. replay 2009 as a scenario;
5. read a Monte Carlo quantile and its confidence interval.

Python reproduces every number. The code is in `src/models/copula.py` and the outputs are in `data/outputs/phase6/`. Nothing here is a claim of regulatory compliance.

---

## Step 0: vocabulary

| Term | Meaning |
|---|---|
| **Factor Y_r** | Region r's economy that year: one standard normal number per region. Negative is bad |
| **Σ (Sigma)** | 4 × 4 correlation matrix of the four regional factors |
| **Cholesky factor L** | Lower-triangular matrix with L Lᵀ = Σ. It turns independent draws Z into correlated factors Y = L Z |
| **Loading ρ_r** | Within-region asset correlation: how much a borrower depends on their region's economy. 0.15 in the primary case |
| **Gaussian copula** | The dependence structure of a multivariate normal, separated from the margins. Each borrower keeps its own PD |
| **Comonotone** | All regions have their bad year together: Σ = all ones. This is Phase 5's one-factor model |
| **Diversification benefit** | 1 − (unexpected loss with Σ) / (unexpected loss with Σ = all ones) |

Excel: `NORM.S.INV`, `NORM.S.DIST(x,TRUE)`, `CORREL`, `VAR.P`, `SQRT`, `MMULT`.

---

## Step 1: Σ from 20 years of regional default rates

**1a. Data.** `data/outputs/phase6/regional_default_rates.csv` (from `default_rates_annual.parquet`, approved definition) has four columns, Northeast, Midwest, South and West, for 2000–2019. For example, 2009 reads 2.515%, 2.703%, 3.228% and 3.969%.

**1b. Probits.** In four new columns, y = `NORM.S.INV(rate)`. Midwest 2009: N⁻¹(0.02703) = −1.926.

**1c. Loadings and PDs** (exactly Phase 5's probit MLE, one region at a time). For each probit column take the mean ȳ and `VAR.P` s²:

| Region | ȳ | s² | ρ_r = s²/(1+s²) | PD_r = N(ȳ√(1−ρ_r)) | Phase 5 binomial MLE |
|---|---|---|---|---|---|
| Northeast | −2.40451 | 0.04167 | **4.00%** | 0.924% | 3.94% |
| Midwest | −2.37852 | 0.04190 | **4.02%** | 0.990% | 3.99% |
| South | −2.33740 | 0.04662 | **4.46%** | 1.116% | 4.41% |
| West | −2.44255 | 0.08914 | **8.18%** | 0.963% | 8.19% |

**1d. Σ.** `CORREL` of each pair of probit columns:

| | Northeast | Midwest | South | West |
|---|---|---|---|---|
| Northeast | 1 | 0.9531 | 0.9273 | 0.9445 |
| Midwest | 0.9531 | 1 | **0.9726** | 0.9536 |
| South | 0.9273 | 0.9726 | 1 | 0.9413 |
| West | 0.9445 | 0.9536 | 0.9413 | 1 |

**Why CORREL of the probits is Σ.** Each region's probit rate is y_r = a_r − b_r Y_r with b_r > 0 (Step 4 of notebook 06). A correlation does not change under shifting and scaling, and the two minus signs cancel. So corr(y_r, y_s) = corr(Y_r, Y_s).

**1e. Sensitivity.** `CORREL` of the year-on-year *changes* of the probits gives 0.862–0.942. Levels share a slow common trend; changes measure co-movement from year to year. File: `copula_sigma_differences.csv`.

**1f. Consistency with Phase 5.** The average correlation between two random borrowers is Σ_r Σ_s w_r w_s √(ρ_r ρ_s) Σ_rs. The weights w are each region's share of loans at risk over 2000–2019: NE 15.9%, MW 26.2%, S 33.5%, W 24.3%. The result is **4.87%**, against Phase 5's national estimate of 4.77%: the regional and national models agree.

---

## Step 2: the Cholesky factor by hand

Fill L row by row. The rule: each entry is "what Σ needs, minus what earlier columns already gave, divided by the diagonal above it". The diagonal is whatever is left to make each row's squares add to 1.

| Row | Column 1 | Column 2 | Column 3 | Column 4 |
|---|---|---|---|---|
| NE | **1** | 0 | 0 | 0 |
| MW | 0.9531 | √(1 − 0.9531²) = **0.3025** | 0 | 0 |
| S | 0.9273 | (0.9726 − 0.9273 × 0.9531) / 0.3025 = **0.2933** | √(1 − 0.9273² − 0.2933²) = **0.2323** | 0 |
| W | 0.9445 | (0.9536 − 0.9445 × 0.9531) / 0.3025 = **0.1763** | (0.9413 − 0.9445 × 0.9273 − 0.1763 × 0.2933) / 0.2323 = **0.0588** | √(1 − 0.9445² − 0.1763² − 0.0588²) = **0.2709** |

(Carrying 4 decimals moves the third column by about 0.0004. The file `copula_cholesky.csv` has full precision.)

**Check.** `MMULT(L, TRANSPOSE(L))` gives back Σ.

**Reading L.** Column 1 is large in every row: each region's factor is mostly the same first draw Z₁, a national shock. Its own draws add only 0.23–0.30.

---

## Step 3a: one scenario for three hypothetical borrowers (SYNTHETIC)

Two regions with Σ₁₂ = 0.6, and loadings 0.15 (√0.15 = 0.3873, √0.85 = 0.9220).

1. Cholesky: L = [[1, 0], [0.6, 0.8]].
2. Draw Z = (−1.5, +0.5). Then Y₁ = −1.5 and Y₂ = 0.6 × (−1.5) + 0.8 × 0.5 = **−0.5**.
3. Borrowers, with X = 0.3873 Y_r + 0.9220 ε. Default if X < N⁻¹(PD):

| Borrower | Region | PD | N⁻¹(PD) | ε | X | Defaults? | Conditional PD given Y_r |
|---|---|---|---|---|---|---|---|
| A | 1 | 2% | −2.0537 | +0.3 | −0.3044 | no | 5.51% |
| B | 1 | 5% | −1.6449 | −1.2 | −1.6873 | **yes** | 12.43% |
| C | 2 | 3% | −1.8808 | −1.6 | −1.6688 | no | 3.36% |

**Pairs.**

| Pair | Asset correlation | P(both default) | If independent | Default correlation |
|---|---|---|---|---|
| A, B (same region) | 0.15 | 0.195% | 0.100% | 3.1% |
| A, C (different regions) | 0.15 × 0.6 = 0.09 | 0.095% | 0.060% | 1.5% |

P(both) is the bivariate normal CDF N₂(N⁻¹(PD_A), N⁻¹(PD_B); r). Excel has no built-in for it. Either use `cp.joint_default_prob` or simulate: 100,000 rows of two correlated normals built from `NORM.S.INV(RAND())` with the 2 × 2 Cholesky.

All of these numbers are in `copula_hand_examples.csv` and `copula_run.json` → `hand_pairs`.

## Step 3b: one scenario for the real book

`copula_loss_grid_regulatory.csv` holds each region's loss L_r(y) (loadings 0.15, Phase 5 IRB inputs) at 3,201 values of y. Look up, or linearly interpolate, y.

**Scenario 1: Z = (−3.0902, 0, 0, 0).** The national shock alone is at its 1-in-1,000 level. Y = L Z is the first column of L × (−3.0902):

| | NE | MW | S | W | Total |
|---|---|---|---|---|---|
| Y | −3.090 | −2.945 | −2.866 | −2.919 | |
| Loss ($M) | 60.85 | 47.13 | 51.73 | 20.35 | **180.07** |

**Comonotone case: every Y_r = −3.0902.** NE 60.85 + MW 51.31 + S 58.50 + W 22.61 = **$193.27M**. This is Phase 5's Σ(K + EL) exactly, because Σ = all ones *is* the one-factor model.

The two cases differ by $13M because in Scenario 1 the other regions are a little less extreme than the Northeast. That gap, averaged over all bad scenarios, is the diversification benefit.

---

## Step 4: replay 2009

**4a. Implied factor.** Invert the probit line for the West in 2009:

Y = (N⁻¹(PD_W) − √(1 − ρ_W) × N⁻¹(DR_W,2009)) / √ρ_W
  = (−2.34046 − √0.91815 × (−1.75428)) / √0.08185
  = (−2.34046 + 1.68095) / 0.28609
  = **−2.305**

The other regions: NE −2.190, MW −2.209, S −2.265 (`copula_implied_factors.csv`). All four were at a 1-in-70 to 1-in-95-year level in the same year.

**4b. Loan F12Q40419884** (California, so West; TTC PD 0.2223%, downturn LGD 14.77%). Use the primary loading 0.15:

1. N⁻¹(0.002223) = −2.8447.
2. (−2.8447 − 0.3873 × (−2.305)) / 0.9220 = (−2.8447 + 0.8928) / 0.9220 = −2.1170.
3. N(−2.1170) = **1.71%**, about 7.7 times its average PD.

**4c. Whole book.** Look up all four 2009 factors in the grid and add the four regional losses: **$117.9M**, about 3.2 times the expected loss of $36.7M.

---

## Step 5: Monte Carlo, and how precise it is

`copula.main` draws Z one million times (1,000,000 × 4 independent normals), sets Y = L Z, looks up each region's loss and adds them. The 99.9% loss is the 999,000th smallest of the million totals.

**Confidence interval without any distribution assumption.** The number of draws below the true quantile is Binomial(n, 0.999). Its 95% range is 999,000 ± 1.96 × √(999,000 × 0.001) = **998,938 to 999,062**. The 998,938th and 999,062nd sorted losses bracket the true quantile.

**Results** (`copula_loss_variants.csv`; expected loss $36.7M in every row):

| Dependence (loadings 0.15) | 99.9% loss | 95% CI | Unexpected loss | vs one factor |
|---|---|---|---|---|
| One factor (Phase 5) | closed form $193.27M; MC $192.11M | 190.12–193.81 (covers 193.27) | $156.6M | — |
| **Regions, estimated Σ (primary)** | **$186.48M** | 185.01–188.55 | **$149.8M** | **−4.3%** |
| Σ from year-on-year changes | $181.51M | | $144.8M | −7.5% |
| Σ from 2000–2025 | $186.07M | | $149.4M | −4.6% |
| Regions independent (Σ = I) | $99.65M | | $63.0M | −60% |

With the estimated loadings (4–8%): $95.0M with regions, against $98.0M for the one-factor model at the national 4.77%.

**Bootstrap.** Resample 3-year blocks of years, all regions together, 1,000 times, and re-estimate Σ each time. The diversification benefit has a 90% interval of 2.1%–12.1%. None of the 1,000 matrices needed a positive-definite repair.

---

## Step 6: checks you can do (all are unit tests)

| Check | Test |
|---|---|
| A matrix with legal entries can still be invalid: [[1, .9, −.9], [.9, 1, .9], [−.9, .9, 1]] has a negative eigenvalue; Cholesky refuses it, and Higham's repair returns a valid matrix nearby | `test_correlation_matrix_checks`, `test_cholesky_reconstructs_and_rejects`, `test_nearest_correlation_repairs` |
| 2 × 2 Cholesky = [[1, 0], [r, √(1−r²)]]; L Lᵀ = Σ | `test_cholesky_reconstructs_and_rejects` |
| Simulated factors reproduce Σ; margins uniform; Kendall τ = (2/π) arcsin r; Spearman = (6/π) arcsin(r/2) | `test_simulated_factors_reproduce_sigma`, `test_copula_margins_uniform_and_rank_correlations` |
| Joint default probability and default correlation by formula = by simulation | `test_joint_default_probability_and_default_correlation` |
| P(U₂ ≤ q given U₁ ≤ q) → 0 as q → 0 (no tail dependence) | `test_no_tail_dependence` |
| Estimation recovers known ρ_r, PD_r and Σ from simulated data | `test_factor_model_estimation_recovers_truth` |
| Σ → all ones gives Phase 5's closed form; lower correlation never raises the tail; E[L] does not depend on Σ | `test_one_factor_collapse_and_diversification_ordering` |
| Real run: Σ valid, regional ρ = Phase 5's, national consistency, one-factor case covers $193.27M, independent regions lowest | `test_estimated_sigma_is_valid`, `test_estimates_consistent_with_phase5`, `test_loss_variants_reconcile` |
