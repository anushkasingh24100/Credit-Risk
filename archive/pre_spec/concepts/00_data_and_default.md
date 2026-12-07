# 00 — The data, and what "default" means

Level 0 turns the raw downloads into clean tables. That sounds like plumbing, but
two modelling decisions are made here that every later number depends on:
**what counts as a default**, and **how a default rate is counted**.

Code: `creditrisk/data/us_freddie.py`, `creditrisk/data/india_lt.py`, `levels/level00_data.py`
Output: `data/processed/`, `results/level00/`, `charts/level00_*.png`

---

## 1. The US data: Freddie Mac Single-Family Loan-Level Dataset

Freddie Mac buys mortgages from US lenders. It publishes a random sample of
~50,000 loans for every origination year (vintage) from 1999, in two files:

| File | One row per | Examples of fields |
|---|---|---|
| `sample_orig_YYYY.txt` | loan | FICO score, LTV, DTI, interest rate, state, purpose |
| `sample_perf_YYYY.txt` | loan per month | balance, months past due, modification, how it ended, loss amounts |

Across 28 vintages that is ~1.4M loans and ~100M loan-months (8 GB of text). The
pipeline streams each file in 32 MB blocks and keeps only:

- **`loans.parquet`** — one row per loan: origination data + its lifetime outcome
  (default month, how it ended, the loss).
- **`snapshots/`** — each loan's row at every quarter end (Mar/Jun/Sep/Dec). Used
  later for behavioural PD, EAD (how balances run down) and stress testing.
- **`default_rates.parquet`** — quarterly default rates, national and by region,
  division and state. This is the input to Vasicek in Level 1.

**Why "sample" files are enough.** They are a random sample, so default *rates*
are unbiased. What we lose is precision in thin cells (e.g. a small state in one
quarter), which is why the multi-factor model uses 4 regions, not 50 states.

## 2. The default definition

> A loan defaults in the first month it is **90+ days past due** (3 missed
> payments) **or** ends in a **credit event** (short sale, foreclosure/REO sale,
> third-party sale, note sale).

This mirrors the Basel definition (Basel CRE36.69: 90 days past due, or "unlikely
to pay"). The credit-event part catches loans that were sold off at a loss before
reaching 90 days. Set in `config.py` (`DPD_DEFAULT_MONTHS`, `CREDIT_EVENT_ZB_CODES`).

### The forbearance problem (COVID)

In 2020 millions of US borrowers were allowed to pause payments. Freddie still
reports those loans as months past due, so a mechanical 90-day rule calls them
defaults even though most resumed paying. We therefore keep **two** default dates:

| Column | Rule |
|---|---|
| `default_month` | strict: any 90+ DPD month or credit event |
| `default_month_xfb` | same, but 90+ DPD months **while in forbearance or disaster relief** don't count |

Level 1 estimates the asset correlation under both. If they differ a lot, that
is a model-risk finding in its own right: the "correlation" partly measures a
policy decision, not borrowers.

## 3. Counting a default rate: the cohort method

For quarter *q*:

```
default rate(q) = loans that default during q
                  -----------------------------------------------
                  loans that were alive and not in default at the start of q
```

- A loan enters the denominator from the first full quarter after it is first
  seen (so a loan made in February is in the cohort from Q2).
- A loan that **prepays** during q stays in q's denominator — it was alive at the
  start. Taking it out would overstate the rate.
- After defaulting, a loan leaves for good. Each loan defaults at most once.
- The last quarter is dropped if the data stops mid-quarter.

This is a **quarterly hazard rate**. The Basel formula works with a 1-year PD;
Level 1 converts (1 − (1 − q₁)(1 − q₂)(1 − q₃)(1 − q₄)) and explains why the
choice matters for ρ.

### Vintage vs calendar time

Two different questions:

- **Calendar view** (default rate by quarter): "how bad was 2009?" This is the
  view Vasicek uses — the systematic factor is a calendar-time shock that hits
  every loan alive at that moment.
- **Vintage view** (default by 36 months, per origination year): "how bad were
  loans written in 2006?" This mixes underwriting quality with the shock that
  hit them later.

Early quarters (1999–2001) contain only young loans, which default less (loans
need time to "season"). That is why Level 1 starts its series later.

## 4. Loss data and the sign convention

When a defaulted loan is resolved, Freddie reports the money in and out. It stores
**money coming in** (house sale proceeds, mortgage-insurance and other
recoveries) as **negative** numbers and **costs** as positive. After flipping the
credits to positive amounts:

```
actual loss = UPB at removal + accrued unpaid interest + expenses
              − net sale proceeds − MI recoveries − other recoveries
```

Level 0 checks this identity on every loss (the share that reconciles is printed
in the log). LGD in Level 3 = actual loss ÷ exposure at default.

## 5. The India data: L&T vehicle loans

~233k two-wheeler loans from L&T Financial Services, disbursed Aug–Oct 2018.

**The target is not a standard default.** `loan_default = 1` means the borrower
**missed the first EMI**. This is a first-payment default — it picks up fraud,
poor documentation and borrowers who never intended to pay, as well as weak
credit. Consequences:

- The ~22% default rate is not comparable with a 12-month PD.
- All loans come from one quarter, so this data says nothing about how defaults
  move together over time. India's correlation comes from RBI sector data.
- It is still a good **application scorecard** dataset: the bureau score,
  enquiries, existing loans and LTV are all available at the moment of lending.

Cleaning done here:

| Raw | Clean |
|---|---|
| `"1yrs 11mon"` | `23` months |
| `"15-09-49"` (date of birth) | 1949, not 2049 (two-digit years after the disbursal date are moved back a century) |
| 20 bureau descriptions (`"I-Medium Risk"`, `"Not Scored: …"`) | 7 bands |
| missing employment type | `"Missing"` (it is a category, not noise: these borrowers may differ) |

About half of borrowers have **no bureau history** — a new-to-credit book, which
is typical of Indian two-wheeler lending and a real modelling constraint.

---

## Interview questions this level prepares you for

1. *Why 90 days?* — Basel's default definition; it is also where cure rates drop
   sharply, so it separates temporary arrears from genuine default.
2. *Why keep prepaid loans in the denominator for the quarter they prepay?* —
   They were at risk at the start of the quarter; removing them inflates the rate.
3. *What did COVID forbearance do to default data, and how did you handle it?*
4. *What's the difference between a vintage curve and a calendar default rate,
   and which one drives a correlation estimate?*
5. *Your Indian target is first-EMI default. What can and can't you use it for?*
