# Findings

> **New to finance?** Read the [plain-English report](plain_english_report.md) first. It explains the whole project in everyday words, and its [key](plain_english_report.md#the-key) explains the abbreviations.
>
> **Quick key:** PD = chance of default · LGD = share of the debt lost · EAD = amount owed · ECL = money set aside for expected losses · IRB = the bank rulebook's capital formula · EC = our own capital estimate · AUC = how well a model ranks risk (0.5 guessing, 1 perfect) · ρ = how much borrowers fail together · VaR 99.9% = the loss beaten in 1 year out of 1,000.

The results of the whole framework on one page, plus the evidence behind each.

**Data.** US residential mortgages from the Freddie Mac Single-Family Loan-Level Dataset (sample files): 1.375M loans.
- Models are developed on the 2005–2010 vintages, which include the 2008 crisis.
- Out-of-time tests use the 2011–2012 vintages.
- Provisions and capital are measured on the book at **31 December 2019**: 71,750 performing loans, $8.9bn.

This is an educational, professional-grade framework. Nothing here claims regulatory compliance, and the validation is a self-assessment ([model_validation.md](model_validation.md), F-09).

Detail:
- [model_development.md](model_development.md): how each model was built;
- [model_validation.md](model_validation.md): ratings and the findings register;
- the notebooks and the redo-by-hand walkthroughs in [walkthroughs/](walkthroughs/).

---

## 1. Headline numbers (31 Dec 2019 book)

| Measure | Value | Note |
|---|---|---|
| Regulatory expected loss (TTC PD × downturn LGD × EAD, performing) | $36.7M | 0.41% of EAD |
| **IFRS 9 allowance, adopted** (S3 + S4) | **$42.1M** (0.47%) | as built $34.6M; Stage 1 $2.7M, Stage 2 $19.7M, Stage 3 $19.7M |
| CECL (lifetime, discounted), adopted | $49.0M | as built $41.3M |
| **IRB capital** (ρ 0.15, TTC PD, downturn LGD) | **$173.1M** (performing $156.6M) | risk weight 23.9% including defaulted loans; about 22% for performing loans |
| **Economic capital** (VaR 99.9% − EL, regional copula, 10M years) | **$150.9M** | 3.6% below IRB |
| ES 99.9% | $219.2M | |
| Economic view (PIT PD, house-price-linked LGD, estimated ρ) | EC $35.9M | 77% below IRB |
| **Severe 3-year stress** (state 2008–10 paths, backtest-calibrated) | **$72.7M** | as built $43.1M; factor replay $83.9M |
| 2008–10 replay with regulatory inputs | $172.0M | about the allowance plus capital |
| Reverse stress | 1.95 × the 2008–10 shocks | or a one-factor y = −2.88 (1-in-500) with regulatory inputs |

---

## 2. Ten findings

**1. The PD model ranks well everywhere; its level needs constant care.**
- AUC is 0.80–0.94 in every year from 2005 to 2024, on both the test split and the out-of-time sample. XGBoost is ahead by only 0.01–0.03.
- Out of time it over-predicted by 1.7×: post-crisis underwriting made the same FICO, LTV and DTI profile safer. The calibration shift (δ = −0.66) fixes this for 2011–2019.
- After 2020 the shift breaks down: re-estimated yearly it reads −1.10, +0.54, +0.46, and out-of-time 2021–22 calibration is red.
- *Implication:* any reporting date after 2019 needs δ re-estimated first.

**2. Ordinary calibration tests reject good models in every recession.**
- On 48,441 loans, the 2008 cohort is 11.6 standard deviations above prediction under a binomial test.
- Correct for the correlation the model leaves unexplained (ρ_res = 0.55%) and the same miss has p = 0.054: green, just.
- The model's inputs, taken together, explain about 89% of the shared swing in default rates (measured on the same years).

**3. A late loan stays risky for years, but the ECL projection forgot it.**
- From year 2, Phase 3b reset every survivor to "current".
- Out of time, loans late at the reporting date defaulted at 5.8% in year 2. The reset predicted 0.58%; lateness decaying at λ = 0.77 a year predicts 3.4%.
- Adopting decay (S3) raises Stage 2 ECL by 31%.

**4. Loans that defaulted before re-default about 50% more often than the model expects (odds ×1.53).**
- Re-performing loans were under-predicted by 25–35% in 2017–2019.
- A flag fitted on 2012–16 (γ = 0.42) is right on 2019 (298 vs 299). Adopting it (S4) adds $3.3M to Stage 2.
- Together, S3 and S4 raise the IFRS 9 allowance from **$34.6M to $42.1M (+22%)** and Stage 2 by 61%.
- Re-performing loans are 6.9% of exposure but 43.5% of severe-stress loss.

**5. LGD is a two-humped outcome and the simple model is adequate.**
- 36% of resolved defaults cure at zero, and losses cluster around 57%.
- The fractional logit gets segment means right (test 36.9% vs 37.2%).
- A two-stage cure × severity model adds only 0.004–0.015 to R².
- Out of time the model over-predicts ×1.14 because cures rose after the crisis. That is conservative and left as is.

**6. Capital is the choice of correlation.**
- Assuming independent defaults gives a 99.9% loss of $40.5M against EL $36.7M: almost no unexpected loss.
- With ρ = 0.15 it is $192.8M, so correlation is about 97% of unexpected loss.
- The data say ρ ≈ 4.8%. Under ρ = 0.15, 2009 (3.14% defaults) is a 1-in-17 year; under 4.8% it is 1-in-94. A KS test rejects 0.15 as a description of 2000–2019 (p = 0.007).
- IRB's 0.15 is a prudent rule, not an estimate. Using the data's ρ instead cuts EC by about 60%.

**7. Regional diversification is worth only about 4%.**
- US mortgage regions moved almost as one in 2000–2019 (factor correlations 0.93–0.97; 0.86–0.94 in year-on-year changes).
- The four-region copula lowers **unexpected loss** by 4.3% (7.5% using year-on-year changes). The total 99.9% loss falls by about 3.5%.
- Assuming independent regions would understate unexpected loss by 60% (the total 99.9% loss by 48%).

**8. Granularity and Monte Carlo error are negligible here, but not in general.**
- With 47,921 effective loans, loan-level simulation and the large-pool shortcut agree within 0.3%.
- A 50-loan pool would add 27% to ES.
- 10M simulated years pin the 99.9% VaR to ±0.3%.

**9. The stress projection understated the 2008 crisis by half.**
- Replaying 2008–10 on the December 2007 book, it projected 4.76% cumulative defaults where 9.06% happened. The reset-to-current assumption (finding 3) explains two-thirds of the 2009 gap.
- Calibrated to that backtest, severe stress costs $72.7M. A second route, which replays the default-rate history (Phase 6 factors) instead of the macro scenario, gives $83.9M. It shares the loan book and the PD and LGD inputs, so it is a cross-check, not independent proof.

**10. The book is resilient because it is seasoned.**
- In 2019 the average current LTV is 37% (69% for 2005–2010 loans) and the average age is 99 months.
- A replay of 2008 costs 0.8–0.9% of EAD, and losses only exhaust allowance plus capital at about twice the 2008 shock. The loss curve is convex (k = 1: $43M; k = 2: $184M) because LTVs cross 100%.
- The flip side: the population is far from the one the models were built on (PSI > 1.6 on score, LTV, age and macro inputs), so monitoring matters more than usual.

---

## 3. The Merton case study (separate)

- **The firms.** Five listed US firms, 2009–2024.
- **What it shows.** Distance to default flags the 2020 stress clearly: Boeing, Delta and Royal Caribbean fell to DD ≈ 1. The textbook and KMV solvers agree (correlation 0.994).
- **Limits.**
  - The model spread is near zero, while Baa spreads were 1.4–3.9% (the credit-spread puzzle).
  - There is no defaulter in the free data.
- **Use.** DD is useful as a ranking and early-warning signal, not as a calibrated PD.

---

## 4. Decisions taken (all approved)

| Phase | Decisions |
|---|---|
| 3 | P1 unemployment as a 12-month change; P2 a calibration layer in the ECL step; P3 LGD evaluated on resolved years; P4 fractional logit primary; P5 an ECL phase |
| 3b | E1 Dec 2019 reporting date; E2 60/20/20 scenarios; E3 15% prepayment; E4–E6 tested in Phase 8; E7 staging rules; E8 national scenarios; E9 LGD left uncalibrated |
| 4 | M1–M5: five firms, KMV default point, two-equation solver, risk-neutral PD as a ranking |
| 5 | V1 ρ 0.15; V2 PIT → TTC by one scalar; V3 downturn LGD from the 2008–10 house-price path; V4 defaulted loans; V5 2000–2019 window |
| 6 | C1 four Census regions; C2 Σ from probit levels; C3 loading 0.15; C4 one factor as benchmark |
| 7 | K1 10M-draw factor engine; K2 fixed downturn LGD; K3 99.9%; K4 VaR − EL with ES-Euler allocation; K5 Phase 8 inherits the engine |
| 8 | S1 calibrated severe headline; S2 lag 1 primary; **S3 lateness decay in ECL; S4 re-performing flag** (both applied in Phase 9); S5 keep 2019 and re-estimate δ before later dates; S6 keep the fractional logit; S7 residual-ρ traffic light; S8 Phase 9 scope |

---

## 5. What I would do next

1. **A delinquency roll-rate (transition-matrix) model.** It would replace both the reset-to-current assumption and the stress overlay (F-01, F-02).
2. **Re-estimate δ, γ and λ together on post-2020 data.** Estimate γ and λ jointly too: they were fitted separately and may overlap for late re-performing loans.
3. **State-level ECL scenarios** (F-10). The severe state path costs 23% more than the national one.
4. **A prepayment model** with rate incentive (E3).
5. **An independent review** of everything above (F-09).
6. **A strict cut-off date for training data** (F-22). The PD model was trained on some outcomes after December 2019. Refitting without them raises one-year expected loss by 2.3%; the adopted numbers are unchanged.
