# Phase 5 walkthrough: redo the Vasicek model and IRB capital by hand

> **New to finance?** Read the [plain-English report](../plain_english_report.md) first. It explains the whole project in everyday words, and its [key](../plain_english_report.md#the-key) explains the abbreviations.

This guide assumes nothing beyond the earlier walkthroughs: a PD and an LGD by hand (Phase 3), and the Stage 1 loan F12Q40419884 (Phase 3b). It has three parts:

1. estimate the asset correlation ρ from the default-rate history with a spreadsheet;
2. compute Basel IRB capital, first for three made-up loans, then for loan F12Q40419884;
3. check that the loan-level capital adds up to the portfolio's 1-in-1,000-year loss.

Python reproduces every number. The code is in `src/models/vasicek.py` and `src/models/capital.py`; the outputs are in `data/outputs/phase5/`. Nothing here is a claim of regulatory compliance.

---

## Step 0: vocabulary

| Term | Meaning |
|---|---|
| **Systematic factor Z** | The state of the economy that year: one number, standard normal. Negative is a recession |
| **Asset correlation ρ** | How much of each borrower's fortunes is driven by the shared economy rather than their own luck |
| **Conditional PD p(z)** | Default probability once you know the economy is at z |
| **Worst-case PD** | The default rate in a 1-in-1,000-year economy, i.e. p(z) at z = −3.09 |
| **Capital K** | Money held per $1 of exposure to absorb unexpected loss: LGD × (worst-case PD − PD) |
| **RWA** | Risk-weighted assets = 12.5 × K × EAD. Banks need capital of at least 8% of RWA, and 8% × 12.5 = 1 |
| **TTC PD** | Through-the-cycle PD: the long-run average, rather than today's point-in-time (PIT) PD |
| **Downturn LGD** | LGD in a bad housing market |

Excel functions: `NORM.S.DIST(x,TRUE)` is N(x), and `NORM.S.INV(p)` is N⁻¹(p).

---

## Step 1: ρ from 20 years of default rates

**1a. Data.** In `data/processed/default_rates_annual.parquet`, take `group = US`, `definition = approved (forbearance excluded)`, years 2000–2019. These are the years known at the 31 Dec 2019 reporting date. For example, 2009 has 7,704 defaults out of 245,551 loans = **3.137%**. (The series is also exported as `annual_default_rate_national.csv` in Phase 2.)

**1b. Probit transform.** For each year, y = `NORM.S.INV(default_rate)`. For 2009, y = N⁻¹(0.03137) = −1.861.

**1c. Mean and variance** of the 20 y values. Use the *population* variance, `VAR.P`, because this is maximum likelihood:
- if the default rate X follows the Vasicek distribution, then N⁻¹(X) is normal with variance ρ/(1−ρ);
- so ρ = s² / (1 + s²) and PD = N(ȳ × √(1−ρ)).

You get **ρ ≈ 0.048** and **PD ≈ 1.02%**. This matches the "MLE (probit)" row of `rho_estimates.csv`, to rounding.

**1d. What it means.**
- Only about 5% of the variation in a borrower's "asset value" comes from the national economy. Basel assumes 15% for mortgages.
- The 3-year block bootstrap gives a 90% interval of 1.2%–6.6%.
- Under the fitted model, the 2009 default rate (3.14%) is a **1-in-94-year** event. Under Basel's ρ it is **1-in-17**.

**1e. Why so low, and why not to trust it too much.**
- This is a national, prime, diversified pool, observed over one housing cycle.
- The probit default rates have **lag-1 autocorrelation 0.81**: bad years come in runs, so there are few independent observations.
- The West alone gives 8.2%.

---

## Step 2: IRB capital for three hypothetical loans (SYNTHETIC)

Constants for ρ = 0.15 and α = 99.9%:
- N⁻¹(0.999) = **3.0902**
- √0.15 = **0.38730**
- √0.85 = **0.92195**

| | A (prime) | B (average) | C (weak) |
|---|---|---|---|
| PD / LGD | 0.2% / 15% | 1% / 25% | 5% / 35% |
| N⁻¹(PD) | −2.8782 | −2.3263 | −1.6449 |
| (N⁻¹(PD) + 0.38730 × 3.0902) / 0.92195 | −1.8236 | −1.2251 | −0.4859 |
| Worst-case PD = N(…) | **3.41%** | **11.03%** | **31.35%** |
| K = LGD × (worst − PD) | 0.15 × 0.0321 = **0.48%** | 0.25 × 0.1003 = **2.51%** | 0.35 × 0.2635 = **9.22%** |
| Risk weight = 12.5 × K | **6.0%** | **31.3%** | **115.3%** |

**Excel for B:** `=0.25*(NORM.S.DIST((NORM.S.INV(0.01)+SQRT(0.15)*NORM.S.INV(0.999))/SQRT(0.85),TRUE)-0.01)` = 0.025066.

**Reading it.**
- A 5× higher PD (A → B) gives a 3.2× higher worst-case PD and a 5.2× higher risk weight.
- Capital is in proportion to LGD, so halving LGD halves capital.

---

## Step 3: IRB capital for the real loan F12Q40419884

From the Phase 3b walkthrough: point-in-time PD **0.0989%**, best-estimate LGD **8.11%**, EAD **$100,459.68**, house value today **$382,271**.

**3a. Through-the-cycle PD.**
- National default rates averaged **1.036%** over 2000–2019 but only **0.460%** over 2017–2019. December 2019 was a benign point in the cycle.
- Multiplier: 1.036 / 0.460 = **2.250**, applied to the odds so that the ranking is kept and the PD stays below 1:
  - odds = 0.000989 / 0.999011 = 0.000990;
  - × 2.250 = 0.002228;
  - PD = 0.002228 / 1.002228 = **0.2223%**.
- Above the 0.05% floor, so no floor applies.

**3b. Downturn LGD.** National house prices (FHFA, Q4 to Q4) fell 7.16% in 2008, 5.19% in 2009 and 1.85% in 2010: a cumulative fall of **−13.60%**.
1. Downturn house value = 382,271 × (1 − 0.1360) = **$330,277**.
2. LTV at default = 100 × 100,459.68 / 330,277 = **30.417%** (Phase 3b year 1 used 25.835%).
3. The 12-month house-price change is set to the worst year, **−7.158%** (base: +3.470%).

Starting from the Phase 3b LGD score z = −2.42720, only two terms change:

| Term | Base | Downturn | Coef | Change in z |
|---|---|---|---|---|
| ltv_default | 25.835 | 30.417 | +0.037761 | +0.17300 |
| hpi_chg_12m | +0.03470 | −0.07158 | −4.719763 | +0.50163 |

z = −2.42720 + 0.17300 + 0.50163 = −1.75257, so **downturn LGD** = 1/(1 + e^1.75257) = **14.77%**. This is above the 5% floor.

**3c. Capital.**
1. N⁻¹(0.002223) = −2.84465.
2. (−2.84465 + 0.38730 × 3.0902) / 0.92195 = −1.78729.
3. Worst-case PD = N(−1.78729) = **3.6945%**.
4. K = 0.14772 × (0.036945 − 0.002223) = **0.5129%**.
5. Capital = 0.005129 × 100,459.68 = **$515.28**.
6. RWA = 12.5 × 515.28 = **$6,441** (risk weight 6.4%).
7. Regulatory EL = 0.002223 × 0.14772 × 100,459.68 = **$32.99**.

**Check:** row F12Q40419884 in `irb_manual_examples.csv` gives K 0.005129, capital 515.28 and RWA 6,441.05.

For comparison:
- the IFRS 9 provision on this loan is **$8.80** (Phase 3b);
- regulatory EL is $33, higher because of the TTC PD and the downturn LGD;
- capital is $515: the 1-in-1,000-year cushion.

---

## Step 4: the portfolio adds up

**4a. The totals** (`irb_capital_variants.csv`, first row):

| Component | Amount |
|---|---|
| Capital: 71,750 performing loans | $156.6M |
| Capital: 747 defaulted loans, K = max(0, downturn LGD − best-estimate LGD) | $16.5M |
| **Capital total** | **$173.1M** |
| RWA | **$2.16bn** on $9.04bn of exposure (average risk weight 23.9%) |

**4b. Portfolio invariance.** The analytic tail loss of the performing book is the sum of the per-loan capital and EL:
1. Take the 1-in-1,000 economy, z* = N⁻¹(0.001) = −3.0902.
2. For every loan, compute p_i(z*) = N((N⁻¹(PD_i) − 0.3873 × z*)/0.92195). This is the worst-case PD of Step 2.
3. Loss = Σ EAD_i × LGD_i × p_i(z*) = **$193,271,234**.
4. Σ (K_i + PD_i × LGD_i) × EAD_i = $156.6M + $36.7M = **$193,271,234**. The two are identical.

Because every loan's bad year happens at the same z*, the tail loss is a plain sum. That is why Basel can set capital loan by loan.

**4c. Monte Carlo check** (`loss_distribution_mc.csv`). Draw Z one million times and compute the portfolio loss L(Z) for each. The 99.9th percentile is within **0.25%** of $193.3M. With 1,000 draws it was 6.7% off: only one draw in a thousand lands in the tail, so the tail needs many draws.

**4d. Sensitivities** (same file):

| Change | Capital |
|---|---|
| Primary (TTC PD, downturn LGD, ρ 0.15) | $173.1M |
| Point-in-time PD | $117.4M |
| Best-estimate LGD | $100.9M |
| Estimated ρ 0.048 | $78.2M |
| No floors | $172.7M |

---

## Step 5: checks you can do (all are unit tests)

| Check | Test |
|---|---|
| ρ → 0 gives every year the same default rate (= PD). ρ → 1 gives all or nothing | `test_vasicek_boundaries_in_rho` |
| E[p(Z)] = PD by numerical integration | `test_conditional_pd_averages_to_pd_and_falls_with_z` |
| A simulated finite pool converges to the Vasicek quantile as the number of loans grows | `test_large_pool_converges_to_vasicek` |
| Loan B's K = 0.025066 by hand | `test_irb_k_by_hand` |
| 99.9% portfolio loss = Σ(K + EL); mean loss = Σ EL | `test_portfolio_loss_identities`, `test_capital_outputs_reconcile` |
| The Phase 5 book is the Phase 3b book: same 71,750 loans, identical PDs | `test_book_reconciles_with_phase3b` |
