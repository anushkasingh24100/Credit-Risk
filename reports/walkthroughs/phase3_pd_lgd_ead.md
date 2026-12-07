# Phase 3 walkthrough: redo the PD, LGD and EAD models by hand

> **New to finance?** Read the [plain-English report](../plain_english_report.md) first. It explains the whole project in everyday words, and its [key](../plain_english_report.md#the-key) explains the abbreviations.

This guide assumes you know nothing about statistics or Python. It continues with the **same real loan** as the Phase 2 walkthrough, **`F05Q10000744`**, and asks three questions about it:

1. On 31 December 2009, what was its probability of defaulting within a year? (**PD**)
2. When it did default, how much was owed? (**EAD**)
3. What share of that was lost? (**LGD**)

Every step can be done in Excel with a calculator. Python reproduces every number: `src/models/pd_model.py`, `lgd_model.py` and `ead_model.py`. The coefficients come from `data/outputs/phase3/pd_logit_coefficients.csv` and `lgd_coefficients.csv`.

**What happened to this loan** (from Phase 2):
- $25,000, Indiana, FICO 609, 95% LTV, 30% mortgage insurance, taken out in 2005;
- it was current every December from 2005 to 2009;
- it first went 90 days past due in **August 2010**;
- the house was sold out of foreclosure (REO) in October 2011, with a loss of $19,995.67.

---

## Step 0: vocabulary

| Term | Meaning |
|---|---|
| **Odds** | p ÷ (1 − p). A 2% chance is odds of 0.02 ÷ 0.98 = 0.0204 |
| **Log-odds, z** | ln(odds). Any number from −∞ to +∞ |
| **Logistic function** | p = 1 ÷ (1 + e^(−z)). Turns any z back into a probability between 0 and 1 |
| **Coefficient** | How much one unit of an input adds to z. A positive coefficient raises the risk |
| **Hinge** | max(x − k, 0): zero below the knot k, then counts the excess above it. It lets a slope change at k |
| **Economic LGD** | Loss share after allowing for the time value of money: money recovered later is worth less |
| **Annuity** | A loan repaid by equal monthly payments, each covering that month's interest plus some principal |

---

## Step 1: the PD-table row for December 2009

Open `data/processed/pd_snapshots.parquet`, or follow Phase 2 Step 3, and find loan `F05Q10000744`, period `200912`:

| Field | Value | Where it comes from |
|---|---|---|
| Delinquency at snapshot | 0 (current) | performance file, December 2009 |
| Late months in last 12 | 0 | count of months with status ≥ 1, January–December 2009 |
| Balance (UPB) | $22,994.82 | performance file |
| Loan age | 57 months | performance file |
| Estimated current LTV | 86.66% | Phase 2 Step 3: 100 × 22,994.82 ÷ (26,315.79 × HPI ratio) |
| State unemployment, 12-month change | +3.0 points | FRED `INUR`: Nov 2009 minus Nov 2008 (lagged one month) |
| State house prices, 12-month change | −1.95% | FRED `INSTHPI`: Q3 2009 ÷ Q3 2008 − 1 (lagged one quarter) |
| Defaulted within 12 months? | **yes**, August 2010 | the target, which the model does not see |

From the origination file: FICO 609, DTI 15, original balance $25,000, one borrower, first-time buyer, primary residence, purchase, single-family.

**Rate spread.** The loan's 5.875% minus the median note rate of all loans whose first payment was in April 2005 (5.625%) gives **+0.25**.

**Why lagged macro values:** on 31 December 2009 the December unemployment figure had not yet been published. Using it would be cheating (look-ahead).

---

## Step 2: build the model inputs (caps and hinges)

| Term | Rule | Value |
|---|---|---|
| const | always 1 | 1 |
| fico | cap to 580–820 | 609 |
| ltv_cur | cap to 0–200 | 86.6634 |
| ltv_cur_h80 | max(86.6634 − 80, 0) | 6.6634 |
| ltv_cur_h120 | max(86.6634 − 120, 0) | 0 |
| dti | DTI, or 0 if missing | 15 |
| loan_age | cap at 240 | 57 |
| loan_age_h36 | max(57 − 36, 0) | 21 |
| rate_spread | cap ±3 | 0.25 |
| log_upb | ln(25,000) | 10.12663 |
| ur_chg_12m | cap ±10 | 3.0 |
| hpi_chg_12m | cap ±0.30 | −0.01951 |
| single_borrower | 1 borrower | 1 |
| first_time_buyer | Y | 1 |
| every other flag | late, modified, investor, condo, … | 0 |

---

## Step 3: the PD by hand

Multiply each input by its coefficient (5 decimals) and add:

| Term | Value | × Coefficient | = Contribution |
|---|---|---|---|
| const | 1 | −6.09136 | −6.09136 |
| fico | 609 | −0.00642 | −3.90769 |
| ltv_cur | 86.6634 | 0.02582 | +2.23780 |
| ltv_cur_h80 | 6.6634 | 0.00857 | +0.05708 |
| dti | 15 | 0.01747 | +0.26207 |
| loan_age | 57 | 0.00473 | +0.26977 |
| loan_age_h36 | 21 | −0.00267 | −0.05598 |
| rate_spread | 0.25 | 0.37635 | +0.09409 |
| log_upb | 10.12663 | 0.23963 | +2.42667 |
| ur_chg_12m | 3.0 | 0.10589 | +0.31768 |
| hpi_chg_12m | −0.01951 | −4.38764 | +0.08562 |
| single_borrower | 1 | 0.47830 | +0.47830 |
| first_time_buyer | 1 | −0.02026 | −0.02026 |
| **z** | | | **−3.84622** |

(Contributions use the full-precision coefficients from the CSV. Multiplying the rounded coefficients shown gives the same z to about 3 decimals.)

$$PD = \frac{1}{1 + e^{3.84622}} = \frac{1}{1 + 46.81} = \mathbf{2.09\%}.$$

**Check in Excel:** `=1/(1+EXP(3.84622))` gives 0.020914.

**Reading it.** This borrower was current, yet the PD of 2.09% is above the 1.89% average:
- A FICO of 609 contributes −3.91. A 780 borrower would contribute −5.00, so FICO alone puts this loan 1.1 log-odds units (×3 the odds) above a prime borrower.
- Indiana unemployment rose 3 points that year, adding +0.32 (×1.37 the odds).
- One borrower adds +0.48 (×1.6).

**The same loan in earlier Decembers** (same coefficients, that year's inputs):

| December | 2005 | 2006 | 2007 | 2008 | 2009 |
|---|---|---|---|---|---|
| PD | 1.12% | 1.27% | 1.25% | 1.90% | 2.09% |

The PD rose as the recession arrived. In the 2008 and 2009 snapshots unemployment was rising and house prices falling. In 2010 the loan defaulted.

**What a PD of 2% means:** among 100 loans like this one, about 2 default within the year. This loan was one of them. A PD model is judged on groups, not on single loans (notebook 02 §8.3).

**Python check:** `pm.predict_pd(beta, pm.logit_design(row))` gives 0.020914. This loan is in the *training* sample, because the hash of its ID falls in the 70%.

---

## Step 4: EAD, what was owed at default

**The model:** EAD = today's balance = **$22,994.82**.

**What actually happened:** the borrower kept paying for a few months into 2010, then stopped. The balance in August 2010, the first month 90 days late, was **$22,791.15**. That is the realised EAD.

**The schedule (what the balance would be after 8 more on-time payments).** Rate 5.875% gives i = 5.875 ÷ 1200 = 0.00489583. Remaining term n = 303 months, and k = 8 months from December 2009 to August 2010.

1. Payment: P = B × i ÷ (1 − (1 + i)^(−n)) = 22,994.82 × 0.00489583 ÷ (1 − 1.00489583^(−303)) = **$145.77**
2. Growth factor: (1 + i)^8 = **1.0398444**
3. Balance after 8 payments: B₈ = 22,994.82 × 1.0398444 − 145.77 × (1.0398444 − 1) ÷ 0.00489583 = **$22,724.72**

| | Amount | Realised ÷ this |
|---|---|---|
| Model (today's balance) | 22,994.82 | 0.9911 |
| Scheduled balance | 22,724.72 | 1.0029 |
| **Realised EAD** | **22,791.15** | 1 |

**Reading it:** the truth sits between the two, as for the portfolio as a whole (99.3% of the balance, 100.3% of the schedule). The borrower paid some months on schedule, then stopped, and the balance froze. Using today's balance over-states EAD by 0.9% here, a small and conservative error.

**Excel:** `=22994.82*0.00489583/(1-(1+0.00489583)^-303)` gives the payment.

---

## Step 5: economic LGD, the target

From the Phase 2 LGD table:
- EAD $22,791.15;
- loss $19,995.67;
- resolved (REO sale) **14 months** after default;
- note rate 5.875%.

1. Accounting LGD L = 19,995.67 ÷ 22,791.15 = **87.73%**
2. Recovery share = 1 − 0.87734 = 0.12266
3. Discount factor = (1 + 5.875/1200)^14 = **1.070766**
4. Economic LGD = 1 − 0.12266 ÷ 1.070766 = 1 − 0.11455 = **88.55%**

**Why discount:** the $2,795 that was recovered arrived 14 months after default. Money that late is worth less than money at default, so the true loss is slightly bigger than the accounting figure.

**Why so high, with 30% mortgage insurance?** On a $22,791 loan, the fixed costs of foreclosing and selling (legal, taxes, maintenance, sales commission) are large compared with the balance. Freddie Mac's Actual Loss already nets off the MI recovery (Phase 2 loss identity).

---

## Step 6: the model's LGD prediction, by hand

Inputs at the default date:
- **LTV at default.** House value = 26,315.79 × HPI(Q2 2010, lagged one quarter) ÷ HPI(Q1 2005 at origination), and LTV = 100 × 22,791.15 ÷ value = **87.03%**.
- **House-price change** over the year before default: **−3.05%**.
- **log EAD** = ln(22,791.15) = **10.03413**.
- **Region:** Midwest.

| Term | Value | × Coefficient | = Contribution |
|---|---|---|---|
| const | 1 | 4.27415 | +4.27415 |
| ltv_default | 87.03049 | 0.03776 | +3.28637 |
| ltv_default_h100 | 0 | −0.03152 | 0 |
| mi_pct | 30 | −0.02376 | −0.71265 |
| log_ead | 10.03413 | −0.60342 | −6.05481 |
| fico | 609 | −0.00089 | −0.54028 |
| hpi_chg_12m | −0.03048 | −4.71976 | +0.14387 |
| region_midwest | 1 | −0.05531 | −0.05531 |
| all other flags | 0 | | 0 |
| **z** | | | **+0.34134** |

$$\widehat{LGD} = \frac{1}{1 + e^{-0.34134}} = \mathbf{58.45\%}.$$

**Reading it.** The model expected a heavy loss, 58% against an average of 37%, mainly because of the very small balance. Smaller loans lose a larger share: log EAD 10.03 here against about 12 for a typical loan, a difference of +1.2 in z. The actual loss of 88.5% was larger still. LGD of single loans is very dispersed (R² 0.23), so the model is judged on averages across groups (notebook 03 §A8.2).

**Python check:** `lm.predict_lgd(beta, lm.design(row))` gives 0.584515.

---

## Step 7: what this loan contributes to expected loss

Expected loss over 2010, as seen on 31 December 2009, is ECL = PD × LGD × EAD:

$$0.020914 \times 0.5845 \times 22{,}994.82 = \$281.$$

The realised loss was $19,995.67, because the loan did default, at a high LGD. Expected loss is an average over many loans: a bank with 1,000 loans like this would expect about 21 defaults and about $281,000 of losses. **ECL itself, with discounting, lifetime horizons and scenarios, is built in the next step (decision P5). This line only shows how the three models combine.**

---

## Step 8: checks to do yourself

1. **The logistic function.** Using Step 3's z, check that the odds 0.020914 ÷ (1 − 0.020914) = e^(−3.84622) = 0.02136.
2. **One coefficient's effect.** Raise FICO to 709 (100 points). z falls by 0.6417 (100 × 0.0064166), to −4.48788, and the PD becomes 1.11%. The odds fall by a factor of e^0.642 = 1.90.
3. **The LTV hinge.** At LTV 79 the hinge term is 0. At 81 it is 1, and the slope above 80 is 0.02582 + 0.00857 = 0.03439 per point.
4. **Annuity.** With B = 100,000, r = 6%, n = 360: payment 599.55, and 98,772.00 left after 12 payments (this is a unit test).
5. **Economic LGD with no delay.** With m = 0 the discount factor is 1, so economic LGD = accounting LGD.
6. **Run the tests:** `python -m pytest -q`. The test `test_pd_manual_examples_rebuild_by_hand` repeats Step 3 for three other loans, and `test_lgd_manual_examples_rebuild_by_hand` repeats Step 6.
