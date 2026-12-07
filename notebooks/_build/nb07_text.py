# Interpretation text for notebook 07 (numbers from data/outputs/phase7/, checked against the run).

limitations = r"""
1. **The Gaussian copula's tail.** There is no tail dependence and correlation is constant. The 99.97% and ES figures depend most on exactly what this copula gets wrong.
2. **Σ and ρ.** Σ is uncertain (Phase 6 bootstrap), and the loading 0.15 is a regulatory choice, not an estimate. Estimated loadings would cut EC by about 60%. The model's own data cannot settle which is right.
3. **One year, static book.** There is no prepayment, amortisation or new lending within the year, and no multi-year recession. EC measures one bad year, not a 2008–2012 sequence.
4. **Fixed LGD in the primary run.** The downturn LGD is high in every scenario, including good ones. The factor-linked sensitivity rests on 20 annual points per region and leaves out the residual house-price noise (correlation 0.57–0.78), so it makes LGD follow the factor more tightly than the data do.
5. **Monte Carlo error.** The loan-level 99.9% VaR carries a 95% interval of roughly ±2–3%. ES at 99.97% rests on 60 scenarios.
6. **Performing book only.** Defaulted loans ($16.5M of IRB capital) and the regulatory EL-versus-provisions shortfall are outside the simulation.
7. **Euler allocation by loan** uses the factor-level tail and ignores each loan's own small contribution to the tail. The segment allocation from the loan-level run confirms it to within simulation error.
8. **Indicative only.** A real EC model also covers model-risk margins, diversification across risk types, and a validated confidence level linked to the bank's target rating.
"""

applications = r"""
- **ICAAP and Pillar 2.** Banks compare internal EC with Pillar 1 capital and explain the gap: concentration, correlation, LGD. The bridge in §8.2 is that explanation for this book.
- **Risk appetite.** Limits are set as EC or ES at a target confidence, for example 99.97% for an AA rating. §8.1 shows how fast capital rises from 99.9% to 99.97%.
- **Risk-adjusted pricing (RAROC).** A loan must earn EL + cost of capital × its Euler EC + costs. The tail PD makes this concrete: loan F12Q40419884 needs capital for a 4.5% default rate in the bad years, not its 0.2% average.
- **Concentration management.** Euler contributions by region, PD band or vintage show where capital concentrates. Here: high-PD loans and the Northeast and South, not the West.
- **Stress testing (Phase 8).** The same engine, conditioned on a chosen factor path (for example the 2009 replay), gives the stressed loss distribution.
- **Model validation (Phase 8).** Benchmarks (the one-factor closed form), convergence, sensitivity to Σ, ρ and LGD, and reconciliation are exactly what an SR 11-7 review asks for.
"""

hand_exact = r"""
**Reading it.**
- **EL** = 34.0 = 100 × 0.10 + 60 × 0.20 + 40 × 0.30. Dependence never changes the mean.
- **95% level.** The cumulative probability first reaches 95% at a loss of 140 (P(L ≤ 100) = 94.5%), so **VaR(95%) = 140**. ES(95%) averages the worst 5% of probability:
  - 200 with probability 1.283%;
  - 160 with probability 1.513%;
  - 140 for the remaining 2.204%.

  That gives (2.566 + 2.421 + 3.085) / 0.05 = **161.45**.
- **99% level.** All three default together with probability 1.28%, more than 1%, so VaR(99%) = ES(99%) = 200.
- **Correlation matters.** If the loans were independent, all three would default with probability 0.1 × 0.2 × 0.3 = 0.6%. The common factor more than doubles the worst case, to 1.28%.
"""

hand_20 = r"""
**By hand.**
1. Sort the 20 losses: nine 0s, 40, 40, 60, 60, 60, 100, 100, 100, 100, 140, 160.
2. **VaR(90%)** = the 18th smallest (⌈20 × 0.9⌉ = 18) = **100**.
3. **ES(90%)** = the average of the 2 worst years, year 17 (160) and year 1 (140) = **150**.

**Euler contributions:** each loan's average loss in those 2 years.
- A lost 100 in both, so 100.
- B lost 60 in year 17 only, so 30.
- C lost 40 in year 1 only, so 20.

100 + 30 + 20 = 150 = ES. A uses two thirds of the capital: it is the largest exposure, and it defaulted in both bad years.

**Twenty years are not enough.** The exact ES(90%) of this portfolio (§6.1) is 132.6, but the 20-year sample says 150. Only 2 of the 20 draws inform a 90% tail. At 99.9% the problem is a thousand times worse, which is why the engine uses 200,000 to 10,000,000 scenarios.
"""

real_loan = r"""
**Loan F12Q40419884** (California → West):
- TTC PD 0.222%, downturn LGD 14.77%, EAD $100,460;
- EL $33; IRB capital $515 (Phase 5).

**Its tail PD.** Averaged over the 1,000 worst of the million factor scenarios (the ES 99.9% tail), the loan's conditional PD is **4.54%**. The IRB formula uses 3.69%, the PD *at* the 99.9% point; ES averages the scenarios beyond it.

**Its ES contribution:**
- 100,459.68 × 0.14772 × 0.04544 = **$674**;
- minus EL gives **$641** of ES-based capital;
- scaled to the VaR-based EC (× 149.8 / 182.2, the factor-engine totals) that is about **$527**, 2% above its IRB capital of $515.

Across all 71,750 loans the ES-based EC and the IRB capital have a correlation of **0.999**. With Σ close to 1 and loadings of 0.15, the economic model ranks loans almost exactly as Basel does.

**With LGD linked to house prices**, this loan's LGD at the 1-in-1,000 West economy (house prices −10.1%) would be 15.26%: slightly above the fixed downturn LGD.
"""

loan_level = r"""
**The headline numbers** (expected loss $36.7M; IRB capital for the performing book $156.6M):

| Measure | Value | Source |
|---|---|---|
| **VaR 99.9%** | **$187.6M** (95% CI 187.0–188.1) | factor engine, 10 million scenarios |
| **Economic capital = VaR − EL** | **$150.9M**, 3.6% below IRB | |
| ES 99.9% | $219.2M (± $0.7M) | |
| ES-based EC = ES − EL | $182.5M | |
| VaR 99.97% (AA target) | $224.8M: EC $188.2M, +25% on 99.9% | |
| Loan-level VaR 99.9% | $191.3M (CI 188.0–195.1); ES $224.2M | loan-level engine, 200,000 scenarios: agrees within its wider interval |

**Granularity is negligible.**
- On the *same* 200,000 draws, the loan-level 99.9% VaR differs from the large-pool VaR by −0.3%, and ES by +0.1%. In the one-factor run the difference is +0.002%.
- All three are inside simulation noise. The effective number of loans is **47,921**, and the largest loan is 0.008% of exposure.
- For a retail mortgage book, Basel's infinitely-granular assumption costs nothing. For a corporate book of a few hundred names it would not hold (see the 50-loan test, +27% on ES).

**Reconciliations.**
- **Mean defaults:** 938.8 simulated per year against Σ PD = 938.3. Mean loss: $36.69M simulated against EL $36.67M.
- **Segments:** the PD-band losses add up to the total in every scenario (to 4 × 10⁻⁷, float32 rounding).
- **Closed form:** the one-factor precision run gives $192.85M against Phase 5's closed form of $193.27M (−0.22%, inside the 95% interval), so EC = $156.2M against IRB's $156.6M.
- **Phase 6 headline:** its single million-draw figure, $186.5M, sits 0.6% below the 10-million-draw value. That is within Phase 6's own stated interval, but at the low end. The precision run replaces it.
"""

views = r"""
**What moves economic capital** (all views share the same million scenarios):

| View | EC | vs IRB $156.6M | What it shows |
|---|---|---|---|
| **Primary** (regions, ρ 0.15, TTC PD, downturn LGD) | **$149.8M** (precision run $150.9M) | −4% | regional diversification is small (C1–C4) |
| One factor | $155.4M | −1% | reproduces IRB, within simulation error |
| Σ from year-on-year changes | $144.8M | −7.5% | the main Σ uncertainty |
| Estimated loadings ρ_r (4–8%) | $58.4M | −63% | **the largest single driver** |
| One factor, estimated ρ 4.8% | $61.4M | −61% | |
| Point-in-time PD | $96.1M | −39% | December 2019 was benign |
| Best-estimate LGD, fixed | $80.8M | −48% | |
| LGD linked to house prices | $135.3M | −14% | PD–LGD correlation |
| Economic view (PIT PD, estimated ρ_r, linked LGD) | $35.9M | −77% | the bank's own best estimate of everything |

**Reading it.**
1. **ρ dominates.** Loadings set the level of the tail; Σ, granularity and the copula only trim it. The data's 4–8% would cut capital by about 60%. This is the V1 decision again, and why supervisors fix ρ.
2. **Regulatory and economic views diverge most in the inputs, not in the dependence model.**
   - TTC PD, downturn LGD and ρ = 0.15 are each *conservative by design*.
   - Taken together, the economic view needs a quarter of IRB capital.
   - An ICAAP would present this bridge and then justify a buffer above the economic figure for model risk.
3. **PD–LGD correlation is real but smaller than the downturn assumption.**
   - Linking LGD to house prices raises EL from $19.9M to $21.9M (+10%) and EC from $80.8M to $135.3M (+67%), against a fixed best-estimate LGD. Losses per default are highest in exactly the years with the most defaults.
   - It still stays below the fixed downturn LGD ($149.8M). The downturn assumption applies a −13.6% house-price fall *every* year. The fitted link reaches −6% to −10% only at the 1-in-1,000 economy.
"""

link = r"""
**The house-price link.** For each region, the annual house-price change is regressed on the Phase 6 implied factor, 2000–2019 (20 points):
- slopes of 2.8–5.0 percentage points per standard deviation;
- correlations of 0.57–0.78;
- at the 1-in-1,000 economy the fitted change is −6.3% (Midwest) to −10.1% (West).

The fit is loose: 2005–2006 had booming prices and few defaults, and prices kept falling in 2010–2011 after defaults had peaked. A one-year lag fits better (correlation 0.75–0.84). This is a sensitivity, not the primary model.
"""

allocation = r"""
**Allocation (ES 99.9%, loan-level run; EC = contribution − EL; adds up exactly to ES).**
- **By region,** EC shares are almost identical to IRB shares:

  | Region | EC share | IRB share | Exposure share |
  |---|---|---|---|
  | Northeast | 30.4% | 30.9% | 20.8% |
  | Midwest | 27.6% | 27.0% | 20.1% |
  | South | 29.9% | 30.0% | 30.5% |
  | West | 12.1% | 12.1% | 28.6% |

  With Σ ≈ 0.95 the regions behave as one, so the multi-factor model does not reshuffle capital. The West's small share comes from its low PDs and high home equity, not from diversification.
- **By PD band,** capital follows default risk, not exposure. Loans above 2% TTC PD are 9.5% of exposure but carry 40% of EC (42% of IRB capital). Loans below 0.25% PD are 28.7% of exposure and 5.7% of EC.
- **The highest band (PD ≥ 20%)** gets a slightly *smaller* share of EC (8.5%) than of IRB (9.7%). Most of its loss is already expected loss.
- **Loan-level allocation** (from the factor tail) adds up to the factor-engine ES to 5 × 10⁻⁷, and it correlates 0.999 with IRB capital.
"""
