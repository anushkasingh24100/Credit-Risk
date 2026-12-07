# Phase 2: Data engineering and data-quality report

> **New to finance?** Read the [plain-English report](plain_english_report.md) first. It explains the whole project in everyday words, and its [key](plain_english_report.md#the-key) explains the abbreviations.
>
> **Quick key:** PD = chance of default · LGD = share of the debt lost · EAD = amount owed · ECL = money set aside for expected losses · IRB = the bank rulebook's capital formula · EC = our own capital estimate · AUC = how well a model ranks risk (0.5 guessing, 1 perfect) · ρ = how much borrowers fail together · VaR 99.9% = the loss beaten in 1 year out of 1,000.

**Status:** approved. This report records the data as built in Phase 2; later phases build on it.

**Rebuild:**

```
python -m src.data.macro    # download the FRED series (already done; files are kept)
python -m src.data.build    # about 6 minutes
```

**Explore:** [notebooks/01_data_exploration.ipynb](../notebooks/01_data_exploration.ipynb), with its charts in `reports/figures/phase2/`.

**Redo by hand:** [walkthroughs/phase2_data_engineering.md](walkthroughs/phase2_data_engineering.md), which follows one real loan from the raw files into every table.

---

## 1. What was built

| Table (`data/processed/`) | Rows | One row is | Used in |
|---|---|---|---|
| `loans.parquet` | 1,375,000 | a loan (every vintage 1999–2026): origination data, default month under both definitions, how it ended, loss amounts, flags | everything |
| `pd_snapshots.parquet` | 2,098,948 | a loan performing on 31 December, with 53 columns of features and the 12-month default target | Phase 3 PD |
| `lgd.parquet` | 55,157 | a defaulted loan and how the default was resolved | Phase 3 LGD and EAD |
| `default_rates_annual.parquet` | 312 | a year × group (national or region) × definition | Phase 5 Vasicek |
| `default_rates_quarterly.parquet` | 1,308 | the same, by quarter | Phases 5–8 |

**Macro data** (`data/raw/macro/fred/`): 105 FRED series are kept exactly as downloaded, with `manifest.csv` recording each URL, status and download time.

- **Unemployment:** the US rate (`UNRATE`) and the rate for every state, DC and Puerto Rico (`{ST}UR`).
- **House prices:** the FHFA house price index for the US (`USSTHPI`) and every state and DC (`{ST}STHPI`).
- **Not available:** FRED publishes no Puerto Rico house price index (it returned 404). It is reported as missing, not filled in.

**Code:**

| File | What it does |
|---|---|
| `src/data/preprocessing.py` | Reading, flags, default months, loan outcomes, snapshots, LGD table, cohort rates |
| `src/data/macro.py` | FRED download and lagged lookups |
| `src/data/build.py` | The runner and the data-quality tables (`data/outputs/phase2/`) |

**Design change:** the old pipeline glued together pieces of a loan that were split across 32 MB blocks. Phase 1 proved the file is sorted by loan, so the reader now holds back the last loan of each block and joins it to the next. Every chunk contains whole loan histories, which the trailing-12-month features need. A test confirms that chunking never changes a result.

---

## 2. Definitions and the mathematics

### 2.1 Default (approved D3)

The default month of loan *i* is the first month *t* in which either of these holds:

  status_t ≥ 3 (90+ days past due) **and** the loan is not in forbearance or disaster relief that month,
  **or** the zero-balance code ∈ {02, 03, 09, 15} (a credit-event exit).

- Forbearance means assistance plan = `F`; disaster relief means the disaster flag = `Y`.
- The definition that counts every 90+ days month is kept as `default_month_strict`, a sensitivity.
- Only the **first** default counts (see A1 in §5).

### 2.2 PD target (approved D4)

For a loan observed on 31 December of year *Y*, still open and not yet defaulted:

  default_12m = 1 if its default month falls in Jan–Dec of *Y*+1, otherwise 0.

- A loan that prepays inside the window stays in with target 0 (a competing exit).
- A row is kept only if the whole window lies inside the data, which ends in June 2026, so the last snapshot is December 2024.

### 2.3 Estimated current LTV (new feature)

  value_0 = original UPB ÷ (LTV₀ / 100)

  value_t ≈ value_0 × HPI_state(t) ÷ HPI_state(origination)

  current LTV_t = 100 × UPB_t ÷ value_t

- **Why:** Freddie's own current-LTV field (ELTV) is blank before 2017, so we rebuild it from the state house price index.
- **Origination quarter:** the quarter of the month before the first payment.
- **HPI_state(t):** the previous quarter's index, the latest one published at time *t*.

### 2.4 LGD (approved D6)

  EAD_i = balance in the default month. If that balance is 0, because the default *is* the credit-event exit, the removal UPB is used instead (723 of 30,407 defaults).

  LGD_i = Actual Loss_i ÷ EAD_i for a loss exit, and LGD_i = 0 for a cure (a later full payoff).

**Actual Loss** uses Freddie Mac's formula with the signs as stored. Recoveries are negative, so they reduce the loss:

  loss = removal UPB + net sales proceeds + delinquent interest + expenses + MI recoveries + non-MI recoveries

### 2.5 Cohort default rate (Vasicek input)

  DR_Y = (loans performing on 1 Jan *Y* that default during *Y*) ÷ (loans performing on 1 Jan *Y*)

A loan enters a cohort the period after it is first seen. Loans that prepay during *Y* stay in the denominator.

### 2.6 No look-ahead

| Input | Value used at snapshot month *t* | Why |
|---|---|---|
| Unemployment | month *t* − 1 | It is published about a month later |
| House prices | the quarter before *t*'s quarter | It is published about two months after the quarter ends |
| Trailing delinquency | months *t* − 11 … *t* | Only the past |

---

## 3. Results

### 3.1 Data checks that pass

| Check | Result |
|---|---|
| Loss identity (guide formula, stored signs) | **19,681 of 19,681** losses reconcile; largest gap $1e-10 |
| Loans present in both files | all 1,375,000 |
| Chunking never splits a loan | enforced in code; tested |
| No loan appears in the PD table after its default month | enforced in code; tested |
| Snapshot windows inside the data | December 2025 rows dropped (816–9,731 per vintage, `pd_waterfall.csv`) |

### 3.2 Default rates: the forbearance lesson (`annual_default_rate_national.csv`)

| Year | Approved (forbearance excluded) | Strict (counts every 90+ days month) |
|---|---|---|
| 2008 | 1.45% | 1.45% |
| **2009** | **3.14%** | 3.14% |
| 2010 | 2.65% | 2.65% |
| 2017 | 0.50% | 0.63% (hurricane disaster flags) |
| **2020** | **0.38%** | **3.77%** |
| 2021 | 0.50% | 0.77% |

**What we learned:** under the strict rule, 2020 (3.77%) looks worse than 2009 (3.14%). Yet in April 2020 unemployment hit 14.8% while house prices kept rising, and borrowers paused payments under agreed forbearance. Excluding those months gives 0.38%, and 2009 is the worst year again. Finding the spike is what forced us to read the assistance-plan and disaster fields properly.

**Limitation:** those fields only start in 2014, so the late-2005 Hurricane Katrina bump is still in the approved series (see the quarterly chart).

### 3.3 PD table (`pd_target_by_year.csv`, `pd_target_by_vintage.csv`)

| Sample | Vintages | Rows | 12-month default rate |
|---|---|---|---|
| Development | 2005–2010 | 1,447,803 | 1.90% |
| Out-of-time | 2011–2012 | 651,145 | 0.34% |

- **By year being predicted (development):**
  - 2006: 0.44%
  - 2008: 1.88%
  - **2009: 4.01%**
  - 2010: 3.14%
  - then falling to 0.6–0.8% from 2019.
- **By vintage:** 2007 is the worst at 3.74% a year and 2012 the best at 0.30%.
- **How windows end:**
  - 82.7% still performing;
  - 15.9% prepaid inside the window;
  - 1.4% defaulted;
  - 0.03% repurchased or sold as reperforming.

**Signal check** (development sample, notebook §4):

| Feature | Lowest-risk group | Highest-risk group |
|---|---|---|
| FICO | 0.5% (above 780) | 6.0% (620 and below) |
| Origination LTV | 0.8% (60 and below) | 3.6% (91–100) |
| **Estimated current LTV** | **0.6%** (60 and below) | **11.4%** (above 120) |

The rebuilt current LTV is the strongest single driver seen so far.

The origination-LTV bucket above 100% (2.4%) is 99.9% HARP refinances. These borrowers had already kept paying an underwater loan, which is why the bucket breaks the trend.

### 3.4 LGD table (`lgd_resolution.csv`, `lgd_summary.csv`)

**How the defaults in the development and out-of-time vintages were resolved:**

| Resolution | Development | Out-of-time | In the LGD sample? |
|---|---|---|---|
| Loss (credit event, loss published) | 13,471 | 750 | yes |
| Cured (paid off in full later) | 7,284 | 815 | yes, LGD = 0 |
| Reperforming sale (16) | 3,691 | 379 | no: no loss published |
| Lender repurchase (96) | 1,078 | 19 | no |
| Credit event, loss blank (defect) | 1,114 | 13 | no |
| Still unresolved at June 2026 | 1,464 | 329 | no: censored |

**The LGD sample has 22,320 loans** (20,755 development and 1,565 out-of-time).

| Group | Mean LGD | Median LGD | Below 0 | Above 1 | Median months to resolution |
|---|---|---|---|---|---|
| Loss | 51.5% | 49.1% | 2.2% | **7.6%** | 19 |
| Cured | 0 | 0 | — | — | 45 |

36% of the sample cured.

### 3.5 Missing values left in the PD table (`pd_missing.csv`)

Nothing has been imputed.

| Column | Missing | Reason |
|---|---|---|
| DTI | 17.9% | All HARP loans, by Freddie's design. `dti_missing` flags it |
| House price columns, current LTV | 0.41% | Puerto Rico has no FRED house price index; Guam and the US Virgin Islands are outside the state series used. `macro_missing` flags them |
| Unemployment columns | 0.05% | Guam and the Virgin Islands |
| FICO | 0.04% | "Not available" in the raw file |
| LTV, CLTV, units, borrowers and similar | < 0.03% | "Not available" in the raw file |
| `default_month`, `upb_at_default` | 94.1% | Expected: the loan never defaulted |

---

## 4. Tests

**31 tests pass** (`python -m pytest -q`). New or rewritten in Phase 2, all on small hand-built (labelled synthetic) loans:

- **Default definitions:** default months under the approved definition and the strict sensitivity, plus the config switch.
- **Chunking:**
  - chunking never splits a loan;
  - chunked results equal one-block results;
  - an unsorted file is rejected.
- **Trailing windows:** 12-month sums and maxima stop at loan boundaries.
- **Snapshot targets:**
  - default inside the window gives 1;
  - prepaid inside the window gives 0 and is labelled;
  - an already-defaulted loan gets no row;
  - the window end is correct.
- **LGD resolutions:**
  - loss, cure, defect, reperforming sale and unresolved cases;
  - the EAD fallback to removal UPB.
- **Loss identity:** checked on a real loan with Freddie's signs.
- **Macro lookups:** unemployment lags one month; house prices lag one quarter; a missing series stays missing.

---

## 5. Assumptions I made that need your review

**A1. First default only; cured loans do not re-enter the PD table.**
- Options:
  - (a) First default only. **This is what I built.** It is simple, standard for a first-default PD, and a defaulted loan's later behaviour belongs to the LGD and cure analysis.
  - (b) Let a loan re-enter after 12 consecutive current months (a probation period), as some banks do. This adds rows for loans that cured and stayed current.
- **Recommend (a).**

**A2. The trailing 12-month window counts rows, not calendar months.**
- For the 110 loans with gaps in their history, "the last 12 rows" can span more than 12 months.
- That is 0.04% of loans, so I left it.

**A3. Origination quarter = the month before the first payment.**
- The guide gives no note date. 168 loans with very late first-payment dates are flagged (`flag_late_first_pay`).

**A4. LGD values outside 0–1 are kept as they are.**
- 2.2% of losses are gains (LGD below 0) and 7.6% exceed 100%: costs on small balances.
- The fractional logit in Phase 3 needs values in [0, 1].
- Options:
  - (a) Cap at [0, 1] for fitting only and report how many were capped. **Recommend.**
  - (b) Drop them. This biases the result.
  - (c) Use a model that allows values outside the range.
- This is a Phase 3 decision. Nothing is capped in the data.

**A5. EAD fallback.**
- When the default *is* the exit (the default-month balance is already 0), EAD = removal UPB. That is 723 cases.

**A6. Old processed files.**
- `data/processed/us/` and `data/processed/india/` are outputs of the pre-spec pipeline, superseded by this build.
- They are reproducible and ignored by git. I left them in place; say if you want them deleted.

---

## 6. Unresolved issues and limitations

1. **Katrina in 2005** still counts as default, because the disaster flag starts in 2014.
2. **Survivorship in later snapshots.** 2005-vintage loans still alive in 2020 are the survivors of 2008. This is fine for a point-in-time PD, but the model should include loan age and vintage.
3. **Unemployment is not a sufficient stress driver on its own.** 2020 had the highest unemployment and almost no defaults, so Phase 8 stress scenarios need house prices too.
4. **The out-of-time vintages never saw a crisis.** Their test checks the model's ranking and calibration in benign years, not in a downturn. A second test, holding out the snapshot years 2008–2010, could be added in Phase 8.
5. **Recovery cash flows have only a resolution month.** A discounted LGD will be approximate.
