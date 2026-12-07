# 01 — The Vasicek model, Basel, and estimating ρ

Code: `creditrisk/portfolio/vasicek.py`, `levels/level01_vasicek.py`
Output: `results/level01/`, `charts/level01_*.png`
Redo it by hand: `walkthroughs/level01_vasicek.md`

---

## 1. The question

Each year a bank expects some loans to default — that is the **average** (expected
loss), and it is covered by provisions. Capital is for the **bad year**. How bad can a
year get? That depends on whether loans default *independently* or *together*.

## 2. The model in words

Every borrower has a hidden "financial health" score. Two things move it:

- **The economy** (Z): one shared number for everyone. Bad year → Z is low for all.
- **Personal luck** (ε): job loss, illness, divorce — independent across borrowers.

A borrower defaults if their health score falls below a threshold. The threshold is
set so that, on average, the share defaulting equals PD.

**ρ (rho, the asset correlation)** is the share of each borrower's health that comes
from the economy. ρ = 0: only personal luck, so in a big portfolio exactly PD default
every year. ρ large: everyone moves with the economy, so some years almost nobody
defaults and some years a huge share do.

## 3. The model in formulas

```
X_i = √ρ · Z + √(1−ρ) · ε_i          Z, ε_i ~ Normal(0, 1), independent
borrower i defaults if X_i < Φ⁻¹(PD)
```

Φ is the standard normal CDF (Excel: `NORM.S.DIST(x, TRUE)`), Φ⁻¹ its inverse
(Excel: `NORM.S.INV(p)`).

**Conditional PD.** If we knew this year's economy Z = z, each borrower would default
with probability

```
p(z) = Φ( (Φ⁻¹(PD) − √ρ · z) / √(1−ρ) )
```

**Large homogeneous pool (LHP).** With thousands of similar loans, personal luck
averages out, so the share defaulting this year *is* p(Z). Because Z is random, the
yearly default rate has a distribution — the **Vasicek distribution**:

```
P(default rate ≤ x) = Φ( (√(1−ρ) · Φ⁻¹(x) − Φ⁻¹(PD)) / √ρ )
```

Its α-quantile (the default rate of a year that is worse than all but 1 − α of years):

```
x_α = Φ( (Φ⁻¹(PD) + √ρ · Φ⁻¹(α)) / √(1−ρ) )
```

What ρ does, with PD fixed at 2% (`results/level01/lhp_quantiles_pd2pct.csv`):

| ρ | median year | 1-in-100 year | 1-in-1,000 year |
|---|---|---|---|
| 1% | 1.95% | 3.36% | 3.98% |
| 5% | 1.76% | 5.78% | 8.10% |
| 15% | 1.30% | 10.56% | 17.63% |
| 30% | 0.71% | 17.57% | 33.30% |

Higher ρ makes the *typical* year better and the *bad* year much worse. The average
stays 2%.

### Asset correlation ≠ default correlation

ρ is the correlation between two borrowers' health scores. The correlation between
their actual *default events* is much smaller: at PD 2% and ρ 15% it is 2.4%. Data
people sometimes measure default correlation and plug it into a ρ slot — a big error.

## 4. Basel IRB *is* this model

The Basel IRB capital formula for a retail exposure is

```
K = LGD × [ Φ( (Φ⁻¹(PD) + √ρ · Φ⁻¹(0.999)) / √(1−ρ) ) − PD ]
```

The bracket is the Vasicek 99.9% quantile minus the average. So Basel capital =
"loss in a 1-in-1,000-year year" − "average loss". The average is already provisioned
for; capital covers the rest (the *unexpected* loss). Basel fixed three choices:

1. the model (one-factor Vasicek / Gaussian copula),
2. the confidence level (99.9%),
3. ρ — **15% for residential mortgages**, 4% for credit cards, 3–16% for other retail
   (lower for riskier PDs), 12–24% for corporates.

Risk-weighted assets = K × 12.5 × exposure (12.5 = 1/8%, the minimum capital ratio).

> India note: Indian banks still use the **standardised** approach — RBI has never
> approved IRB models. The IRB formula is used here as the global benchmark; the RBI
> ECL rules (Level 11) are where Indian PD models are actually used.

## 5. Estimating PD and ρ from data

We have 25 annual default rates (2001–2025). Three estimators:

**Maximum likelihood (probit form) — the base case.** If x ~ Vasicek(PD, ρ), then
y = Φ⁻¹(x) is Normal with mean μ = Φ⁻¹(PD)/√(1−ρ) and variance s² = ρ/(1−ρ). So:

```
y_t = Φ⁻¹(x_t)          μ = average(y)          s² = variance(y)   (divide by T)
ρ̂ = s² / (1 + s²)        PD̂ = Φ( μ · √(1−ρ̂) )
```

That is the whole MLE — doable in Excel.

**Method of moments.** Pick PD and ρ so the model's mean and variance of x equal the
data's. Gives more weight to the extreme years (the variance is dominated by
2009–10), so it gives a higher ρ (6.2% vs 4.3%).

**Binomial (noise-corrected) MLE.** An observed rate d/n has sampling noise on top of
the true p(Z). With few loans, that noise looks like extra volatility → ρ too high.
This version models the default *count* as Binomial(n, p(Z)) and integrates Z out.
With 85k–320k US loans a year the correction is nil (4.3% either way); it matters for
small regions or sectors, and the tests prove it removes the bias.

**Block bootstrap (the uncertainty).** Resample the 25 years with replacement and
re-estimate, 2,000 times. Bad years come in runs (2008–12), so we resample *blocks*
of 3 consecutive years; resampling single years would scatter the crisis and
understate uncertainty. The 2.5th–97.5th percentiles give a 95% interval.

## 6. US results

| | PD (long-run) | ρ |
|---|---|---|
| MLE, base case | 0.92% | **4.3%** (95%: 0.9%–7.3%) |
| Method of moments | 0.94% | 6.2% |
| Strict definition (COVID forbearance counted) | 1.06% | 5.2% |
| Without 2008–12 | 0.64% | 1.0% |
| Quarterly data | 0.23% / qtr | 3.4% |
| Regions | 0.85%–1.01% | West 7.1%, South 4.0%, Midwest 3.9%, Northeast 3.4% |

**How rare was 2009?** 3.14% of performing loans defaulted. Under the fitted model
that is a 1-in-209-year event; the fitted 1-in-1,000-year rate is 3.96%. Under
Basel's ρ = 15%, 2009 is a 1-in-20-year event, and the 1-in-1,000 year is 10.4% —
3.3× the worst year of the 2008 crash.

**Capital** (PD 0.92%, LGD 44% placeholder): K = 1.34% with fitted ρ, 4.17% with
Basel's 15%. **Basel needs 3.1× the capital the data supports.**

## 7. Why the estimate may be too low (the honest part)

Do not conclude "Basel is wrong". Reasons the fitted ρ understates risk:

1. **No memory.** Vasicek treats each year as a fresh draw. The GFC lasted 2008–2012;
   five moderately bad years in a row look, to this model, like five separate mild
   draws. A bank that lives through all five loses far more than any single year
   shows. (Quarterly ρ is even lower for the same reason.)
2. **One crisis.** 25 years with one housing crash is very little evidence of the
   tail. Without 2008–12, ρ is 1%.
3. **Prime, agency loans.** Freddie Mac buys conforming loans only. Subprime and
   private-label loans — where 2008 losses concentrated — are not in the data.
   Basel's 15% covers all mortgage books in all countries.
4. **Changing portfolio.** The book's mix of vintages, LTVs and FICOs moves over time;
   the model assumes one constant PD.
5. **The Gaussian tail.** The normal distribution makes extreme joint defaults very
   unlikely. Level 7's Student-t copula tests whether a fatter tail fits better.
6. **One factor for the whole US.** Regions differ (West 7.1% vs Northeast 3.4%).
   Level 6's multivariate copula models them separately.

## 8. India

Same estimators on RBI Financial Stability Report **sector fresh-slippage ratios**
(agriculture, industry, services, retail) — half-yearly, roughly 2014 onwards. The
level runs as soon as `data/raw/india/rbi_fsr/sector_slippage.csv` is filled in.
Expect wider intervals (~25 points) and a different crisis: the 2015–18 asset quality
review and the 2018 IL&FS/NBFC stress.

---

## Interview questions this level prepares you for

1. *Derive the Basel IRB formula.* — One-factor model → conditional PD → LHP → 99.9%
   quantile → subtract EL → multiply by LGD.
2. *Why subtract PD in the capital formula?* — EL is covered by provisions; capital
   covers unexpected loss only.
3. *What is ρ and how would you estimate it?* — Asset correlation; MLE on Φ⁻¹ of
   annual default rates; bootstrap for uncertainty.
4. *Your ρ is 4%, Basel's is 15%. Who is right?* — Section 7.
5. *Asset vs default correlation?* — 15% vs 2.4% at PD 2%.
6. *Why does Basel give riskier corporates a LOWER ρ?* — Risky firms default for
   idiosyncratic reasons; safe firms default mainly when the whole economy breaks.
