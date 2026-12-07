# Phase 3b walkthrough: redo the expected credit loss by hand

> **New to finance?** Read the [plain-English report](../plain_english_report.md) first. It explains the whole project in everyday words, and its [key](../plain_english_report.md#the-key) explains the abbreviations.

This guide assumes nothing beyond the Phase 3 walkthrough, where you computed a PD and an LGD by hand. It shows how a bank turns them into a **provision**. It works in three parts:

1. a two-borrower example, entirely by hand;
2. one real loan, `F12Q40419884`, followed year by year from 31 December 2019;
3. how the portfolio total is assembled and checked.

Python reproduces every number. The code is in `src/models/ecl.py` and `src/data/reporting_snapshot.py`; the outputs are in `data/outputs/phase3b/`. Nothing here is a claim of IFRS 9 or CECL compliance.

---

## Step 0: vocabulary

| Term | Meaning |
|---|---|
| **ECL** | Expected credit loss: probability-weighted loss, discounted to today |
| **12-month ECL** | Loss from defaults in the next 12 months only |
| **Lifetime ECL** | Loss from defaults at any time until the loan matures |
| **Survival** | Chance the loan is still on the book: it has not defaulted and not prepaid |
| **Marginal PD** | Chance of defaulting *in* a given future year, seen from today = survival to the start of that year × that year's PD |
| **Prepayment** | The borrower repays early, by refinancing or selling the house. The loan is gone and can no longer default |
| **Stage 1 / 2 / 3** | IFRS 9 buckets: performing / significantly deteriorated / in default. Stage 1 gets 12-month ECL, the others lifetime |
| **CECL** | The US standard: lifetime ECL for every loan, no stages |
| **Scenario** | A possible path for the economy (base, upside, downside) with a probability weight |

---

## Step 1: two borrowers by hand (illustrative numbers)

**SYNTHETIC: these are made-up numbers to practise the arithmetic. The same numbers are in the unit test `test_hand_example_matches_engine`.**

| | Year 1 | Year 2 | Year 3 |
|---|---|---|---|
| Borrower A: PD / LGD / EAD | 2% / 20% / $100,000 | 3% / 25% / $95,000 | 4% / 30% / $90,000 |
| Borrower B: PD / LGD / EAD | 10% / 40% / $50,000 | 8% / 40% / $48,000 | 6% / 40% / $46,000 |

Note rate: A 6%, B 12%. Each year 10% of surviving loans prepay. Both mature after 3 years.

**Borrower A.** Monthly rate i = 6 ÷ 1200 = 0.005. Discount from the middle of each year: months 6, 18 and 30.

| Year | Survival at start S | Marginal PD = S × PD | Discount factor 1.005^(−months) | ECL = marginal PD × LGD × EAD × DF |
|---|---|---|---|---|
| 1 | 1 | 0.02 | 1.005^−6 = 0.970518 | 0.02 × 0.20 × 100,000 × 0.970518 = **388.21** |
| 2 | 1 × 0.98 × 0.90 = 0.882 | 0.882 × 0.03 = 0.02646 | 1.005^−18 = 0.914136 | 0.02646 × 0.25 × 95,000 × 0.914136 = **574.47** |
| 3 | 0.882 × 0.97 × 0.90 = 0.76999 | 0.76999 × 0.04 = 0.03080 | 1.005^−30 = 0.861030 | 0.03080 × 0.30 × 90,000 × 0.861030 = **716.02** |

- **12-month ECL** = 388.21
- **Lifetime ECL** = 388.21 + 574.47 + 716.02 = **1,678.69**
- **Lifetime PD** = 0.02 + 0.02646 + 0.03080 = **7.73%**, less than 2% + 3% + 4% = 9%, because a loan that has already defaulted or prepaid cannot default again.

**Borrower B** (do it yourself; i = 0.01):

| Year | S | Marginal PD | DF | ECL |
|---|---|---|---|---|
| 1 | 1 | 0.10 | 0.942045 | 1,884.09 |
| 2 | 0.81 | 0.0648 | 0.836017 | 1,040.14 |
| 3 | 0.67068 | 0.04024 | 0.741923 | 549.34 |

B's 12-month ECL is 1,884.09 and its lifetime ECL **3,473.57**.

**Provisions:**
- **IFRS 9**, with A healthy (Stage 1) and B deteriorated (Stage 2): 388.21 + 3,473.57 = **3,861.78**.
- **CECL**, lifetime for both: 1,678.69 + 3,473.57 = **5,152.26**.

**Excel:** for A's year 2, `=0.882*0.03*0.25*95000*1.005^-18`.

---

## Step 2: the real loan at the reporting date

Loan `F12Q40419884`, from the December 2019 row of `data/processed/pd_snapshots.parquet` (built in Phase 2):

| Field | Value |
|---|---|
| Vintage / state / region | 2012 / California / West |
| Balance today | $100,459.68 |
| Note rate | 3.625% |
| Months to maturity | 276 (23 years) |
| Loan age | 84 months |
| Estimated current LTV | 26.28% (California prices have risen a lot since 2012) |
| FICO / DTI / MI | 808 / 28 / none |
| Type | investment property, cash-out refinance, one borrower |
| Late payments | none now, none in the last 12 months |
| Unemployment change, last year (to Nov 2019) | −0.2 pp |
| House-price change, last year (to Q3 2019) | +2.74% |

**Stage.** It is not late, not in forbearance, not modified, and has never defaulted. Its PD at its first year-end (2012) was 0.149%, and today it is 0.099%, which is lower, not 2× higher. So it is **Stage 1**.

---

## Step 3: year-1 PD

Use the Phase 3 PD coefficients (`pd_logit_coefficients.csv`), exactly as in the Phase 3 walkthrough, Step 3:

| Term | Value | × Coef | = |
|---|---|---|---|
| const | 1 | −6.09136 | −6.09136 |
| fico | 808 | −0.00642 | −5.18459 |
| ltv_cur | 26.2797 | 0.02582 | +0.67859 |
| dti | 28 | 0.01747 | +0.48920 |
| loan_age | 84 | 0.00473 | +0.39755 |
| loan_age_h36 | 48 | −0.00267 | −0.12795 |
| rate_spread | 0.125 | 0.37635 | +0.04704 |
| log_upb | ln(125,000) = 11.73607 | 0.23963 | +2.81234 |
| ur_chg_12m | −0.2 | 0.10589 | −0.02118 |
| hpi_chg_12m | 0.02741 | −4.38764 | −0.12028 |
| occ_investor | 1 | 0.03544 | +0.03544 |
| purpose_cashout | 1 | 0.35093 | +0.35093 |
| single_borrower | 1 | 0.47830 | +0.47830 |
| **z** | | | **−6.25597** |

**The P2 calibration.** The loan is a 2012 vintage, so add δ = −0.66168 (`pd_calibration.json`):

$$z = -6.25597 - 0.66168 = -6.91765, \qquad PD_1 = 1/(1 + e^{6.91765}) = \mathbf{0.0989\%}.$$

**Why the calibration:** post-crisis loans defaulted about half as often as the 2005–10 loans the model learned from, for the same FICO and LTV. δ was chosen so the model's average PD for 2011–12 loans matched what they actually did in 2011–2016.

---

## Step 4: year-1 LGD, EAD and ECL

**EAD.** Today's balance is **$100,459.68**: year 1 starts now, so no payments have been made yet.

**LGD.** If the loan defaults during 2020, the house is worth today's value, moved by half a year of the scenario's price change. Base scenario: +3.47% a year.

1. Today's house value = balance ÷ LTV = 100,459.68 ÷ 0.262797 = **$382,271**
2. Value at mid-2020 = 382,271 × 1.0347^0.5 = **$388,849**
3. LTV at default = 100 × 100,459.68 ÷ 388,849 = **25.835%**

Then the LGD coefficients (`lgd_coefficients.csv`):

| Term | Value | × Coef | = |
|---|---|---|---|
| const | 1 | 4.27415 | +4.27415 |
| ltv_default | 25.835 | 0.03776 | +0.97557 |
| log_ead | ln(100,459.68) = 11.51751 | −0.60342 | −6.94992 |
| fico | 808 | −0.00089 | −0.71682 |
| hpi_chg_12m | 0.03470 | −4.71976 | −0.16378 |
| occ_investor | 1 | 0.70303 | +0.70303 |
| purpose_cashout | 1 | 0.29411 | +0.29411 |
| region_west | 1 | −0.84355 | −0.84355 |
| **z** | | | **−2.42720** |

$$LGD_1 = 1/(1 + e^{2.42720}) = \mathbf{8.112\%}.$$

The house is worth almost four times the loan, so the only losses expected are costs and the time value of money.

**Discount factor.** At the note rate from mid-year: (1 + 3.625/1200)^(−6) = **0.982065**.

**12-month ECL (base):**

$$0.000989 \times 0.08112 \times 100{,}459.68 \times 0.982065 = \mathbf{\$7.92}.$$

---

## Step 5: year 2, what changes

A year later, if the loan has neither defaulted nor prepaid:

- **Survival:** S₁ = (1 − 0.000989) × (1 − 0.15) = **0.84916**. The 15% is the assumed annual prepayment rate.
- **Balance after 12 scheduled payments:**
  1. monthly payment P = 100,459.68 × 0.00302083 ÷ (1 − 1.00302083^(−276)) = **$537.08**;
  2. B₁₂ = 100,459.68 × 1.0368584 − 537.08 × (1.0368584 − 1) ÷ 0.00302083 = **$97,609.29**.
- **House value:** 382,271 × 1.0347 = $395,536, so the LTV is 100 × 97,609.29 ÷ 395,536 = **24.68%**.

**PD year 2: only five inputs change.** The loan is assumed current. Its macro inputs become the base scenario's changes over 2020: unemployment −0.0857 pp, house prices +3.47%.

| Term | Year 1 | Year 2 | Coef | Change in z |
|---|---|---|---|---|
| ltv_cur | 26.2797 | 24.6777 | 0.025822 | −0.04137 |
| loan_age | 84 | 96 | 0.004733 | +0.05679 |
| loan_age_h36 | 48 | 60 | −0.002666 | −0.03199 |
| ur_chg_12m | −0.2 | −0.0857 | 0.105894 | +0.01210 |
| hpi_chg_12m | 0.02741 | 0.03470 | −4.387638 | −0.03198 |
| **total** | | | | **−0.03644** |

So z₂ = −6.91765 − 0.03644 = −6.95409, and **PD₂ = 0.0954%**.

**LGD year 2.** LTV at mid-year 24.26% and EAD $97,609.29 give **7.804%**. The steps are the same as Step 4.

**Year-2 ECL:**

$$m_2 = 0.84916 \times 0.000954 = 0.000810, \qquad DF_2 = 1.00302083^{-18} = 0.947155,$$
$$\text{ECL}_2 = 0.000810 \times 0.07804 \times 97{,}609.29 \times 0.947155 = \mathbf{\$5.84}.$$

**Check:** `data/outputs/phase3b/ecl_manual_paths.csv` lists every year for this loan (7.92, 5.84, 4.41, 3.33, …). Its 23 years add to **$31.90**, the loan's base-scenario lifetime ECL.

---

## Step 6: the scenarios, and the number that goes in the accounts

`ecl.py` repeats Steps 3–5 for the upside and downside paths (`scenarios.csv`), then weights them 60/20/20:

| | Base | Upside | Downside | Weighted |
|---|---|---|---|---|
| 12-month ECL | 7.92 | 7.21 | 13.02 | 0.6 × 7.92 + 0.2 × 7.21 + 0.2 × 13.02 = **8.80** |
| Lifetime ECL | 31.90 | 27.61 | 68.57 | 0.6 × 31.90 + 0.2 × 27.61 + 0.2 × 68.57 = **38.38** |

The downside is higher even in year 1, where the PD is the same in every scenario (its macro inputs are last year's actuals). The difference comes from the LGD: house prices fall 7.2% in that year, so the value at default is lower.

The loan is Stage 1, so the **IFRS 9 provision is $8.80**: the 12-month figure. Under **CECL** it would be **$38.38**: the lifetime figure. On a $100k loan both are tiny, as they should be for a 26%-LTV, 808-FICO borrower. Almost all of a bank's provision comes from a few weak loans (Step 7).

**Why weight ECLs rather than inputs:** losses grow faster in bad times than they shrink in good times. Across the portfolio, the probability-weighted lifetime ECL is $21.7M, while the ECL of the single "average" scenario is $19.8M. The difference is the reason the standards require weighting.

---

## Step 7: the portfolio, and how to check it adds up

| | Loans | Exposure | ECL | Coverage |
|---|---|---|---|---|
| Stage 1 (12-month) | 66,123 | $8,090M | $2.7M | 0.03% |
| Stage 2 (lifetime) | 5,627 | $825M | $12.2M | 1.48% |
| Stage 3 (LGD × EAD) | 747 | $122M | $19.7M | 16.1% |
| **IFRS 9 total** | | $9,037M | **$34.6M** | 0.38% |
| CECL (lifetime for all) | | | $41.3M | 0.46% |

**Where Stage 2 and Stage 3 come from.** 4,844 loans had defaulted *before* December 2019 and were still on the book. The PD table had dropped them after their first default (approved A1), so `reporting_snapshot.py` reads their December 2019 status from the raw monthly file:
- **766 still in default:** Stage 3, ECL = LGD × today's balance;
- **4,078 paying again:** Stage 2, lifetime ECL.

The first version of the engine skipped this check and put all 4,844 in Stage 3, overstating ECL about sevenfold.

**Checks you can do (all are unit tests):**
1. Stage 1 + Stage 2 + Stage 3 = IFRS 9 total, and each stage total = the sum over its loans (`test_portfolio_ecl_reconciles`).
2. Each loan's weighted ECL = 0.6 × base + 0.2 × upside + 0.2 × downside.
3. Each manual-path row = marginal PD × LGD × EAD × DF, and the rows add to the loan's lifetime ECL (`test_manual_paths_rebuild_lifetime_ecl`).
4. Lifetime ECL ≥ 12-month ECL for every loan, and every ECL ≥ 0.
5. The 2-borrower table above (`test_hand_example_matches_engine`).

**Backtest (what happened in 2020):**

| Segment | Expected defaults | Realised defaults |
|---|---|---|
| Stage 1 | 158 (216 without calibration) | 150 |
| Stage 2, never defaulted | 114 | 119 |
| Stage 2, re-performing | 225 | 299 |

The model under-predicts the re-performing group, because it never saw a loan with an earlier default. This is a decision for the review.
