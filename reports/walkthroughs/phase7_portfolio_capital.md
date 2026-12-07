# Phase 7 walkthrough: redo VaR, ES, economic capital and its allocation by hand

> **New to finance?** Read the [plain-English report](../plain_english_report.md) first. It explains the whole project in everyday words, and its [key](../plain_english_report.md#the-key) explains the abbreviations.

This guide assumes the Phase 5 walkthrough (Vasicek's conditional PD, IRB capital, loan F12Q40419884) and the Phase 6 walkthrough (regional factors, Σ, Cholesky). It has seven parts:

1. the exact loss distribution of three made-up loans, with its VaR and ES;
2. twenty simulated years: VaR, ES and the Euler allocation from a sample;
3. the real loan's tail PD and capital contribution;
4. how precise a 99.9% Monte Carlo estimate is (order statistics, the ES standard error, the precision run);
5. granularity: loan by loan against the large-pool shortcut;
6. LGD that moves with house prices;
7. checks you can do.

Python reproduces every number. The code is in `src/portfolio/loss_engine.py` and the outputs are in `data/outputs/phase7/`. Parts 1 and 2 use **synthetic** loans (a labelled mathematical demonstration); everything else is the real performing book. Nothing here is a claim of regulatory compliance.

---

## Step 0: vocabulary

| Term | Meaning |
|---|---|
| **Loss L** | The book's credit loss over one year: Σ EAD × LGD over the loans that default |
| **EL** | Expected loss, the mean of L: Σ EAD × LGD × PD. Dependence never changes it |
| **VaR(α)** | The α-quantile of L: the smallest loss x with P(L ≤ x) ≥ α. In a sample of n years it is the ⌈nα⌉-th smallest loss |
| **ES(α)** | Expected shortfall: the average loss in the worst (1 − α) of years. In a sample, the mean of the n(1 − α) largest losses |
| **Economic capital (EC)** | VaR(99.9%) − EL: the unexpected loss that capital must absorb (EL is covered by provisions and pricing). ES-based EC = ES − EL |
| **Euler contribution** | A loan's (or segment's) average loss in the tail scenarios. The contributions add up exactly to ES |
| **Tail PD** | A loan's default probability averaged over the tail scenarios |
| **Large pool** | Basel's shortcut: with very many small loans, the loss given the factors equals its conditional mean (no idiosyncratic noise) |

Excel: `NORM.S.INV`, `NORM.S.DIST(x,TRUE)`, `NORM.S.DIST(x,FALSE)` (the density φ), `SUMPRODUCT`, `PRODUCT`, `SMALL`, `LARGE`, `AVERAGEIFS`.

---

## Step 1: three loans, exact (SYNTHETIC)

| Loan | Loss if it defaults (EAD × LGD) | PD | c = N⁻¹(PD) |
|---|---|---|---|
| A | 100 | 10% | −1.2816 |
| B | 60 | 20% | −0.8416 |
| C | 40 | 30% | −0.5244 |

One common factor z with loading ρ = 0.15, so √ρ = 0.3873 and √(1 − ρ) = 0.9220.

**1a. Conditional PDs.** Given z, loan i defaults with probability p_i(z) = N((c_i − 0.3873 z) / 0.9220), independently of the other two. At z = −2 (a bad year):
- A: N((−1.2816 + 0.7746) / 0.9220) = N(−0.5499) = 29.12%;
- B: 47.10%; C: 60.69%;
- all three: 0.2912 × 0.4710 × 0.6069 = 8.33%.

At z = 0 the three PDs are 8.23%, 18.07% and 28.47%, and all three default together with probability 0.42%.

**1b. Integrate over z.** There are 2³ = 8 default patterns. Build a spreadsheet:
1. Column z from −6 to 6 in steps of 0.25 (49 rows); weight = `NORM.S.DIST(z,FALSE)` × 0.25. The weights sum to 1.0000.
2. Three columns p_A(z), p_B(z), p_C(z) as in 1a.
3. One column per pattern. For example DDD = p_A p_B p_C, and −−D = (1 − p_A)(1 − p_B) p_C.
4. Each pattern's probability = `SUMPRODUCT(weight, column)`.

Even 25 rows (step 0.5) give the same four decimals. The result (`hand_exact_distribution.csv`):

| Pattern | Loss | Probability | Cumulative |
|---|---|---|---|
| none | 0 | 52.984% | 52.98% |
| C | 40 | 19.813% | 72.80% |
| B | 60 | 10.977% | 83.77% |
| A | 100 | 4.527% | |
| B + C | 100 | 6.227% | 94.53% (loss ≤ 100) |
| A + C | 140 | 2.677% | 97.20% |
| A + B | 160 | 1.513% | 98.72% |
| A + B + C | 200 | **1.283%** | 100% |

**1c. EL** = 100 × 0.10 + 60 × 0.20 + 40 × 0.30 = **34**. The table gives the same (Σ loss × probability).

**1d. VaR(95%).** The cumulative probability first reaches 95% at a loss of 140, so **VaR(95%) = 140**.

**1e. ES(95%)** averages the worst 5% of probability:
- 200 with probability 1.283%;
- 160 with probability 1.513%;
- 140 with the remaining 5% − 1.283% − 1.513% = 2.204%.

ES = (200 × 1.283 + 160 × 1.513 + 140 × 2.204) / 5 = (256.6 + 242.1 + 308.6) / 5 = **161.45**.

**1f. 99%.** All three default with probability 1.283%, more than 1%, so VaR(99%) = ES(99%) = 200.

**1g. Why the factor matters.** Independent loans would all default with probability 0.1 × 0.2 × 0.3 = 0.60%. The common factor more than doubles that, to 1.28%. That is the whole reason a portfolio needs capital beyond the sum of its expected losses.

---

## Step 2: twenty simulated years (SYNTHETIC)

Now pretend we only have a simulation. Each year draws one z and three independent ε. Loan i defaults if 0.3873 z + 0.9220 ε_i < c_i. The 20 years are in `hand_20_years.csv`.

**2a. Check one year.** Year 1: z = 0, ε = (−1.84, −0.24, −1.27).
- A: 0.9220 × −1.84 = −1.696 < −1.2816, so A defaults.
- B: −0.221 > −0.8416, so B survives.
- C: −1.171 < −0.5244, so C defaults.

Loss = 100 + 40 = 140.

**2b. Sort the 20 losses:** nine 0s, 40, 40, 60, 60, 60, 100, 100, 100, 100, 140, 160.

**2c. VaR(90%)** = the ⌈20 × 0.9⌉ = 18th smallest = **100**.

**2d. ES(90%)** = the average of the 20 × 0.1 = 2 largest: year 17 (160) and year 1 (140), so **150**.

**2e. Euler contributions:** each loan's average loss in those two years.

| Loan | Year 17 | Year 1 | Contribution |
|---|---|---|---|
| A | 100 | 100 | **100** |
| B | 60 | 0 | **30** |
| C | 0 | 40 | **20** |
| Total | 160 | 140 | **150 = ES** |

They add up because the tail years are fixed and an average of sums is the sum of averages. This is the only allocation that is both additive and consistent with marginal risk (Tasche's Euler principle).

**2f. Twenty years are not enough.** The exact ES(90%) of this portfolio is 132.6. The sample says 150, because only 2 draws inform the tail. At 99.9%, a sample of n has n/1,000 tail draws. That is why the engine uses 200,000 to 10,000,000 years.

---

## Step 3: the real book and loan F12Q40419884

The book is Phase 5's performing book: 71,750 loans, EAD $8.915bn, EL $36.67M, IRB capital $156.60M.

**3a. One scenario, loan by loan.** Draw Z (4 numbers) and form Y = L Z with Phase 6's Cholesky factor. Each loan i in region r then draws its own ε_i and defaults if √0.15 · Y_r + √0.85 · ε_i < N⁻¹(PD_i). The year's loss is Σ EAD × LGD over the defaulters.

The engine does this for 71,750 loans × 200,000 years in chunks of 250 years (`simulate_loan_level`). Over the 200,000 years:
- defaults average **938.8** a year, against Σ PD = 938.3;
- the loss averages $36.69M, against EL $36.67M.

**3b. The large-pool shortcut.** Given Y, loan i's loss averages EAD × LGD × p_i(Y_r). Summing over a region gives L_r(y), the conditional loss curve. Phase 6 computed it on a 3,201-point grid. One year's loss is then simply L_NE(Y_NE) + L_MW(Y_MW) + L_S(Y_S) + L_W(Y_W), read off four curves. That makes 10 million years cheap.

**3c. The loan's conditional PD at the 1-in-1,000 economy.** The loan is in California (West), with PD 0.2223%, LGD 14.77% and EAD $100,459.68.

N⁻¹(0.002223) = −2.8434. At Y_W = −3.0902:
- p = N((−2.8434 + 0.3873 × 3.0902) / 0.9220) = N(−1.786) = **3.69%**;
- that is Phase 5's conditional PD, from which IRB capital = EAD × LGD × (3.69% − 0.22%) × maturity adjustment = $515.

**3d. Its tail PD.** In the ES(99.9%) tail of the million-year factor run (the 1,000 worst years for the *whole book*), average this loan's p(Y_W). The result is **4.544%**.
- It is higher than 3.69% because ES averages years beyond the 99.9% point.
- It is not simply p at the worst West factor, because some tail years are driven by the other regions.

**3e. Its ES contribution and EC.**
- Contribution = 100,459.68 × 0.14772 × 0.04544 = **$674.33**.
- ES-based EC = 674.33 − EL 32.99 = **$641.34**.
- Scaled to VaR-based EC (× 149.8 / 182.2, the two book totals): about **$527**, against IRB's $515.

Summed over all 71,750 loans, the contributions give $218,847,878, against the factor engine's ES of $218,847,982 (a difference of 5 × 10⁻⁷). Across loans, the EC and IRB capital have a correlation of 0.9988.

**3f. Segments.** The same averaging over the 200 worst of the 200,000 loan-level years, by region and by PD band (`capital_allocation_segments.csv`), adds up to the loan-level ES of $224,167,213 exactly. For example, the West's ES contribution is $26.39M. Less its EL of $3.70M, that is $22.69M, or 12.1% of the total ES-EC of $187.49M.

---

## Step 4: how precise is a 99.9% estimate?

**4a. VaR's confidence interval from order statistics.** With n draws, the number falling below the true 99.9% quantile is Binomial(n, 0.999). Its standard deviation is √(n × 0.999 × 0.001).

| n | Rank of VaR | sd of rank | 95% CI ranks | Interval ($M) |
|---|---|---|---|---|
| 200,000 (loan level) | 199,800 | 14.1 | 199,772 to 199,828 | 187.97–195.07 (±1.9%) |
| 10,000,000 (precision) | 9,990,000 | 99.9 | 9,989,804 to 9,990,196 | 186.97–188.14 (±0.3%) |

Read each interval's endpoints as the sorted losses at those ranks. No distributional assumption is needed.

**4b. ES's standard error** ≈ sd of the tail losses / √(tail size).
- Precision run: 10,000 tail years, sd $33.1M, so **se = $0.33M**.
- Loan level: 200 tail years, se $2.6M.

**4c. The precision run.** Ten million factor years (seed + 30), in blocks of one million:

| | VaR 99.9% ($M) | 95% CI | ES 99.9% ($M) | EC ($M) | vs IRB |
|---|---|---|---|---|---|
| Primary (regions) | **187.61** | 186.97–188.14 | 219.21 (se 0.33) | **150.94** | −3.6% |
| One factor | 192.85 | 192.28–193.50 | 226.20 | 156.17 | −0.3% |
| Phase 5 closed form | 193.27 | | | 156.60 | |

- **One-factor check.** The closed form lies inside the one-factor interval, as it must.
- **Phase 6 headline.** Its million-draw figure of $186.48M lies below this interval (and 0.6% below the point estimate), though inside Phase 6's own wider interval. The 10-million figure supersedes it.

---

## Step 5: granularity (does loan-level randomness add capital?)

**5a. Effective number of loans** = 1 / Σ s_i², where s_i is loan i's share of EAD. For this book that is **47,921**; the largest loan is 0.0076% of EAD.

**5b. Paired comparison.** On the *same* 200,000 factor draws, compute the loss twice: loan by loan (step 3a) and from the curves (step 3b). Both share the factor noise, so the difference is the granularity effect alone.

| | Loan level | Large pool | Difference |
|---|---|---|---|
| Regions, VaR 99.9% | $191.28M | $191.89M | −0.3% |
| Regions, ES 99.9% | $224.17M | $223.91M | +0.1% |
| One factor, VaR 99.9% | $193.18M | $193.18M | +0.002% |

All three differences are inside simulation noise. For a book of 50 equal loans the same paired test gives +26.6% on ES (+1.3% at 500 loans, +0.1% at 5,000) (unit test `test_granularity_vanishes_as_pool_grows`).

---

## Step 6: LGD that moves with house prices

**6a. The link.** For each region, regress the book-weighted annual house-price change H (Q4 to Q4, `regional_hpi_change.csv`) on Phase 6's implied factor Ŷ for 2000–2019 (`LINEST` or `SLOPE`/`INTERCEPT`):

| Region | a | b | Correlation | H at z* = −3.09 |
|---|---|---|---|---|
| Northeast | 0.0372 | 0.0359 | 0.666 | −7.4% |
| Midwest | 0.0242 | 0.0282 | 0.783 | −6.3% |
| South | 0.0373 | 0.0329 | 0.656 | −6.4% |
| West | 0.0517 | 0.0495 | 0.567 | −10.1% |

**6b. The real loan's LGD at H = −10.125%.** Only the two house-price inputs of Phase 3's LGD model change. The base is the ECL base scenario, g = +3.4701%, at which the model returns the loan's best-estimate LGD of 8.112%.

1. **House value today** V = EAD / LTV = 100,459.68 / 0.26280 = $382,270.
2. **Value at default** V × (1 + H)^0.5. At g that is $388,847, giving an LTV of 25.835%. At H = −10.125% it is $362,402, giving an LTV of 27.721%.
3. **Logit at the base point:** z₀ = ln(0.08112 / 0.91888) = −2.4272.
4. **Change in the logit:**
   - LTV term: 0.037761 × (27.721 − 25.835) = +0.0712;
   - LTV-above-100 term: 0 (the loan is far below 100);
   - HPI term: −4.71976 × (−0.10125 − 0.03470) = +0.6417.
5. **New logit:** z = −2.4272 + 0.0712 + 0.6417 = −1.7143, so LGD = 1 / (1 + e^1.7143) = **15.26%**.

This is above the fixed downturn LGD of 14.77% for this loan, but only at the 1-in-1,000 economy. In a typical year the linked LGD is near 8%.

**6c. Book-level effect** (factor engine, one million years):
- EL rises from $19.90M (fixed best-estimate LGD) to $21.93M (linked).
- EC rises from $80.8M to $135.3M (+67%).
- Linked EC stays below the fixed-downturn primary of $149.8M.

---

## Step 7: checks you can do (all are unit tests)

| Check | Test |
|---|---|
| VaR and ES of a normal sample match μ + σz_α and μ + σφ(z_α)/(1 − α) | `test_var_es_normal` |
| The 20-year example: VaR 100, ES 150, contributions 100/30/20 | `test_var_es_and_euler_by_hand` |
| Euler contributions add up to ES for any split | `test_euler_contributions_add_up` |
| The exact pattern distribution sums to 1, reproduces each PD and EL, obeys the VaR definition, and puts more weight on "all default" than independence | `test_exact_small_portfolio` |
| The loan-level simulator reproduces the exact binomial mixture | `test_loan_level_matches_exact_binomial_mixture` |
| Granularity on ES, paired: +26.6% at 50 loans, +1.3% at 500, +0.1% at 5,000 | `test_granularity_vanishes_as_pool_grows` |
| Regional loan-level engine: mean defaults = Σ PD, segments add up | `test_loan_level_with_regions_reconciles` |
| Linked LGD = best estimate at H = g, and rises as prices fall | `test_lgd_given_h_reproduces_best_and_falls_with_house_prices` |
| The link regression recovers a known line | `test_fit_lgd_link_recovers_line` |
| Factor engine = Phase 6 headline on the same draws; fixed-LGD views have EL = regulatory EL | `test_factor_engine_reconciles_with_phases_5_and_6` |
| Loan-level engine reconciles (mean, ES ≥ VaR, granularity small) | `test_loan_level_engine_reconciles` |
| Segment and loan allocations add up to ES | `test_allocation_adds_up` |
| Precision run: one-factor CI covers the closed form; EC within 0.4% of IRB | `test_precision_run_matches_closed_form` |

Run: `python -m src.portfolio.loss_engine` (about 12 minutes), then `pytest tests/test_loss_engine.py`.
