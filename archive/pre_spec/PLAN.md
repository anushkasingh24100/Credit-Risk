# Credit Risk Modelling & Portfolio Capital — US loan-level + India

## The merge in one line

**One model library, two markets.** Every model is written once and run on both markets where the data allows:

- **US (Freddie Mac)** gives the depth. It has a clean loan-level chain (PD → LGD → EAD on the *same* loans), quarterly history from 1999, and 2008 inside the sample. This fixes the India plan's biggest weakness, the "loose chain".
- **India** gives the relevance: RBI's ECL Directions (in force from 1 Apr 2027), IBC recoveries, sector correlations from RBI's Financial Stability Reports, and IL&FS/DHFL.

**Headline finding: "same copula, two crises."**

- Asset correlation ρ estimated from US 2008 against ρ from India's 2015–18 AQR and the 2018 NBFC crisis.
- Each estimate compared with the fixed ρ in the Basel/RBI formula.
- Capital under every copula in both markets, in one table.

**CV bullet target:** "Built PD, LGD and EAD models on Freddie Mac loan-level data and Indian vehicle loans; estimated Vasicek asset correlations for the US (2008) and India (2018) and compared capital under Gaussian, Student-t and multivariate copulas; ran RBI ECL and CECL with Fed DFAST and RBI FSR stress scenarios; wrote an SR 11-7 style validation report."

---

## What runs where

| Piece | US (Freddie Mac) | India |
|---|---|---|
| Retail PD | Loan-level logistic + XGBoost + SHAP | L&T vehicle loans, same pipeline |
| Corporate PD | — | Rating-agency transition matrices + Merton distance-to-default (IL&FS, DHFL) |
| LGD | Actual loss fields → fractional logit / beta | IBBI resolution recoveries |
| EAD | Amortisation + prepayment projection | RBI credit conversion factors (documented limitation) |
| ECL | CECL + IFRS 9 | **RBI ECL Directions 2026**: staging, scenarios, floors |
| Vasicek ρ | Quarterly default rates, 1999–now | Sector fresh-slippage ratios (RBI FSR) |
| Multi-factor copula | Census regions | RBI sectors (agri, industry, services, retail) |
| Student-t / multivariate copulas / Frye–Jacobs / Euler / importance sampling | Real loan portfolio | Representative Indian book (L&T retail sleeve + sector corporate sleeve, labelled as constructed) |
| Stress | Fed DFAST | RBI FSR baseline / medium / severe |
| IRB calibration | TTC PD, downturn LGD from 2008, margin of conservatism | Estimated ρ vs the RBI capital formula |
| Validation | SR 11-7 structure | Cross-referenced to RBI model-risk guidance |

---

## Structure

The structure mirrors the VaR project, so it reads the same on GitHub:

```
Credit Risk/
  config.py               # the only file you edit: years, markets, scenarios, seeds
  creditrisk/             # the model library (classes, market-agnostic)
    data/  pd/  lgd/  ead/  ecl/  portfolio/  stress/  irb/
  levels/level00_*.py …   # runnable steps; each prints what it did + "➜" interpretation
  concepts/NN_*.md        # every formula and idea explained, beginner-followable
  tests/                  # pytest
  data/raw/{us,india}/    # your downloads (not committed)
  data/processed/         # parquet (not committed)
  results/  charts/  reports/
```

---

## Build order

Phases are ordered so that every phase ends with something you can put on a CV. If time runs out, you still have a finished project, not half of one.

### Phase 1: foundations and the first headline (target: by 8 Dec)

| Level | What | Market |
|---|---|---|
| 0 | Setup: own git repo, package, pytest; data pipeline raw → parquet | both |
| 1 | **Vasicek**: large-homogeneous-pool loss distribution, Basel IRB as a special case, ρ by MLE with bootstrap CIs | US + India |

Level 1 runs before the PD models because it only needs aggregate default rates. The centrepiece runs on day one.

### Phase 2: the loan-level models (target: by 14 Dec, GitHub-ready)

| Level | What | Market |
|---|---|---|
| 2 | PD: logistic (champion) vs XGBoost (challenger), SHAP | US + L&T |
| 3 | LGD: fractional logit / beta regression | US (India IBC in L13) |
| 4 | EAD: amortisation + prepayment; CCF limitation note | US + RBI CCFs |
| 5 | Gaussian copula Monte Carlo on the real portfolio; granularity effect vs closed form | US |

### Phase 3: the portfolio module in full (target: by 21 Dec)

| Level | What | Market |
|---|---|---|
| 6 | Multivariate (multi-factor) Gaussian copula: factor correlation matrix, Cholesky; diversification shrinking in a crisis | US regions + India sectors |
| 7 | Student-t copula, one-factor and multivariate: ν by MLE, tail dependence | both |
| 8 | Euler VaR/ES contributions by region, LTV bucket and sector; importance sampling with joblib | both |
| 9 | Frye–Jacobs PD–LGD correlation | US |
| 10 | **Copula model-risk table**: capital under Gaussian vs Student-t, one-factor vs multivariate, in both markets, told through Li's Gaussian copula and 2008 | both |

**Copula scope (decided 2 Dec):** Gaussian, Student-t, and their multivariate (multi-factor) versions. Archimedean copulas (Clayton etc.) are out of scope and are listed as further work.

### Phase 4: regulation and India depth (target: by 31 Dec)

| Level | What | Market |
|---|---|---|
| 11 | ECL: RBI ECL Directions (headline) beside CECL / IFRS 9 | both |
| 12 | Stress testing through PD → LGD → portfolio model | DFAST + RBI FSR |
| 13 | India corporate: transition matrices, Merton DtD on IL&FS/DHFL, IBC recoveries → LGD | India |
| 14 | IRB calibration: TTC PD, downturn LGD, margin of conservatism | both |
| 15 | Validation report (SR 11-7 style) + PD model rebuilt in SAS | — |
| 16 | Model development document, README, summary deck | — |

### Tests (they grow with the levels)

- Monte Carlo converges to the Vasicek closed form for a uniform portfolio.
- At ρ = 0 the loss distribution is binomial.
- As ν → ∞, the t copula becomes the Gaussian.
- Euler contributions add up to the total.
- The ECL stage-transfer rules match the RBI text on hand-built cases.
- Each PD model's calibration on the hold-out set falls within its tolerance band.

---

## Who does what

**Claude:** all code, tests, concepts docs, the report drafts, and downloading the public files that need no login (if you say yes).

**You:**

1. Get the files that need your login (list below).
2. After each level, run it once, read its `concepts/` file, and write a 3-line interpretation in your own words in `reports/my_notes.md`. This is what makes you able to defend the project in an interview.
3. Tell me where an explanation didn't land, and I'll rewrite it.

### Files only you can get (login or terms to accept)

| # | What | Where it goes | Needed by |
|---|---|---|---|
| 1 | **Freddie Mac Single-Family Loan-Level Dataset, sample files.** Register free, accept the terms, download `sample_1999.zip` … the latest year. All years, not just 2005–10, because ρ needs full cycles. Leave them zipped. | `data/raw/us/freddie/` | Level 0 |
| 2 | **L&T Vehicle Loan Default** (Kaggle): `train.csv` and the data dictionary | `data/raw/india/lt_vehicle/` | Level 2 |
| 3 | Rating-agency default/transition studies (CRISIL, ICRA, CARE), only if a sign-up form blocks me | `data/raw/india/ratings/` | Level 13 |
| 4 | SAS OnDemand for Academics account (free), optional | — | Level 15 |

### Public files Claude can fetch (no login)

- RBI Financial Stability Reports and their data
- RBI sectoral credit deployment
- RBI ECL Directions text
- IBBI quarterly newsletters
- Fed DFAST scenario CSVs
- FRED macro series (house prices, unemployment)
- NSE/BSE prices for the Merton case study

DHFL's delisted price history may need a manual pull later; I'll flag it if so.
