# Phase 1: Environment, structure and dataset inspection

> **New to finance?** Read the [plain-English report](plain_english_report.md) first. It explains the whole project in everyday words, and its [key](plain_english_report.md#the-key) explains the abbreviations.
>
> **Quick key:** PD = chance of default · LGD = share of the debt lost · EAD = amount owed · ECL = money set aside for expected losses · IRB = the bank rulebook's capital formula · EC = our own capital estimate · AUC = how well a model ranks risk (0.5 guessing, 1 perfect) · ρ = how much borrowers fail together · VaR 99.9% = the loss beaten in 1 year out of 1,000.

**Status:** approved. This report records the state of the project at the end of Phase 1.
**Scope:** the six development vintages from the spec, **2005–2010**. Each vintage is the 50,000-loan random sample of one origination year.
**Rerun:** `python -m src.data.inspect_raw`. The tables land in `data/outputs/phase1/` and take about 2.5 minutes to produce.

The inspection reads every raw field as **text**, so it sees exactly what Freddie Mac delivered. It does not clean, impute or change anything. The raw zips are never modified.

---

## 1. What was built

| Item | What it does |
|---|---|
| `config.yaml` + `src/config.py` | One settings file: paths, vintages, default definition (still *proposed*), seed and memory limits |
| `src/` layout from the spec | `data/`, `models/`, `portfolio/` and `validation/`. Only `data/preprocessing.py`, `data/geo.py`, `models/vasicek.py` and `utils.py` have content so far |
| `src/data/inspect_raw.py` | **New.** The raw-file inspection that produced every number in this report |
| `archive/pre_spec/` | The earlier Level 0/1 work, India files and old plan. It is kept for reference and **not** treated as approved |
| Environment | Python 3.12.2. Packages added: seaborn 0.13.2, PyYAML 6.0.4, jupyterlab 4.6.6 and ipykernel 7.4.0. The machine has about 5 GB of RAM, so large files are streamed in 32 MB blocks |

---

## 2. The dataset in one paragraph

Freddie Mac buys mortgages from lenders. For every loan in the sample it publishes two files:

- **Origination file:** one row per loan, with what was known on day one: FICO, LTV, DTI, rate, state, loan purpose and so on. It has 31 fields.
- **Performance file:** one row per loan per month: balance, how many payments are missed, any modification and, when the loan ends, why it ended and what was lost. It has 35 fields.

The user guide (Release 48, October 2026) confirms three things:

- The sample is a **simple random sample of 50,000 loans per vintage**.
- It covers only fixed-rate, fully amortising, full-documentation conforming loans (the "Standard" dataset).
- Performance runs to the **performance cutoff, June 2026**.

---

## 3. Results

### 3.1 The file layout matches the dictionary

All 31 origination and 35 performance fields in `file_layout_july_2026.xlsx` line up, position by position, with the column names the code uses (`layout_check.csv`). There are no missing or extra columns.

### 3.2 Integrity checks (`checks.csv`)

| Check | 2005 | 2006 | 2007 | 2008 | 2009 | 2010 |
|---|---|---|---|---|---|---|
| Loans (origination file) | 50,000 | 50,000 | 50,000 | 50,000 | 50,000 | 50,000 |
| Loan-months (performance file) | 3,880,689 | 3,206,738 | 3,015,985 | 2,459,814 | 3,166,993 | 3,455,416 |
| Duplicate loan IDs | 0 | 0 | 0 | 0 | 0 | 0 |
| Duplicate loan-months | 0 | 0 | 0 | 0 | 0 | 0 |
| Rows out of (loan, month) order | 0 | 0 | 0 | 0 | 0 | 0 |
| Loans with origination but no performance, or the reverse | 0 | 0 | 0 | 0 | 0 | 0 |
| Loans with a gap of missing months | 29 | 32 | 30 | 14 | 4 | 1 |
| Loans with more than one zero-balance row | 0 | 0 | 0 | 0 | 0 | 0 |
| First performance month | 2005-01 | 2006-01 | 2006-12 | 2008-01 | 2009-01 | 2010-01 |
| Last performance month | 2026-06 | 2026-06 | 2026-06 | 2026-06 | 2026-06 | 2026-06 |

What this tells us:

- **The files are clean in structure.** Every loan appears in both files exactly once, and the monthly rows are sorted. This matters because the block-streaming reader depends on it: a loan split across two blocks is stitched back together correctly.
- **110 loans (0.04%) have gaps** of 1 to 56 missing months. They are listed in `odd_loans.csv`. A missing month is *unknown*, not "current", and it must not be filled in.
- **The first performance row is usually one month before the first payment.** That row is the origination month, at loan age 0. It is not an error.
- **Late acquisition (left truncation).** For the 2005 vintage, 1% of loans first appear 28 or more months after their first payment date. Freddie bought them after they had seasoned, so any default *before* Freddie bought a loan is never seen. This is small, but a loan-age model must start each loan's clock at its first observed month.

### 3.3 How each loan ends (`outcomes.csv`)

| Outcome | Zero-balance code | 2005 | 2006 | 2007 | 2008 | 2009 | 2010 |
|---|---|---|---|---|---|---|---|
| Prepaid or matured | 01 | 45,182 | 43,678 | 42,584 | 45,708 | 46,901 | 46,127 |
| Third-party sale (foreclosure auction) | 02 | 447 | 548 | 541 | 293 | 91 | 91 |
| Short sale / charge-off | 03 | 657 | 1,013 | 1,197 | 544 | 153 | 145 |
| REO disposition (bank took and sold the house) | 09 | 1,586 | 2,274 | 2,525 | 1,175 | 248 | 221 |
| Whole-loan (note) sale | 15 | 162 | 235 | 223 | 123 | 52 | 41 |
| Reperforming loan sale | 16 | 698 | 968 | 1,127 | 689 | 165 | 208 |
| Defect, repurchased by the lender | 96 | 112 | 228 | 516 | 380 | 151 | 89 |
| Still active at June 2026 | — | 1,156 | 1,056 | 1,287 | 1,088 | 2,239 | 3,078 |

The **credit-event** codes are 02, 03, 09 and 15; the guide calculates Actual Loss only for those. They cover **5.7% of 2005, 8.1% of 2006 and 9.0% of 2007** loans, against about 1% for 2009–2010. Most loans prepay.

### 3.4 Codes found in the performance file (`perf_codes.csv`)

- **Delinquency status:**
  - two-digit months past due, `00` to `99`, plus `RA` (REO acquired);
  - no blanks and no `XX` (not available) in these vintages;
  - 90+ days past due (status `03` or higher, or `RA`) appears on 2.7–5.4% of loan-months for 2005–2008.
- **Modification flag:** `Y` marks the month of a modification and `P` a prior one. Modified loan-months are 7.8% of 2007 rows but under 1% for 2009–2010.
- **Assistance plan** (`F` forbearance, `R` repayment, `T` trial) and the **disaster flag** (`Y`):
  - they exist **only from January 2014**, as the guide says;
  - so they cannot flag forbearance during 2005–2012.
- **Step-rate indicator:** `Y` appears only for modified loans (2005–2008).
- **ELTV (current estimated LTV):**
  - every row before April 2017 is `999` (not available);
  - after that, 16–33% of rows are still `999`.
  - **ELTV is therefore unusable for the 2005–2012 crisis period.**
- **MI cancellation:** always `7` (not applicable).

### 3.5 The loss fields: what Freddie actually stores (`loss_field_signs.csv`)

The guide's rule is that **recoveries and gains are negative, expenses and losses positive**. For the 14,585 credit-event loans in 2005–2010:

| Field | Blank | Negative | Zero | Positive |
|---|---|---|---|---|
| Removal UPB (balance at exit) | 0 | 0 | 0 | 14,585 |
| Net sales proceeds | 1,114 | 13,324 | 115 | 32 |
| MI recoveries | 1,114 | 3,190 | 10,281 | 0 |
| Non-MI recoveries | 1,114 | 11,394 | 2,068 | 9 |
| Total expenses | 1,114 | 41 | 44 | 13,386 |
| Actual loss | 1,114 | 282 (gains) | 22 | 13,167 |

Two checks settle how to use these fields:

1. **Freddie's own formula reproduces Actual Loss on every loan that has one (13,471 of 13,471), to the cent.** The formula is: removal UPB + net sales proceeds + delinquent interest + expenses + MI recoveries + non-MI recoveries, with signs as stored. Total expenses also equal the sum of their four parts on every loan.
2. **Every blank Actual Loss is explained by the guide's rules.**
   - 1,111 of the 1,114 have a defect settlement date. The lender bought the loan back, so Freddie bears no loss.
   - The other 3 were disposed in the last three months before the cutoff.
   - None are unexplained.

The median loss is **46–55% of the exit balance for the 2005–2008 vintages** and 35% for 2009–2010.

> Our earlier pipeline flipped the sign of the three recovery fields and wrote the identity with minus signs. That is the same arithmetic, so both give identical losses. Phase 2 will use the guide's form directly, so the code reads like the dictionary.

### 3.6 Origination fields: missing values and sentinels (`orig_missing.csv`, `orig_numeric.csv`, `orig_categories.csv`)

Freddie writes "not available" as a code rather than a blank: 9999 for FICO, 999 for LTV, CLTV and DTI, 99 for units and borrowers, and 9 for the code fields. These codes match the guide.

| Field | % unavailable, 2005–2008 | 2009 | 2010 | Why |
|---|---|---|---|---|
| DTI | 2.1–3.1% | **10.9%** | **29.3%** | The guide: *all HARP loans have DTI disclosed as not available* |
| MSA | 16–23% | 19% | 20% | Rural properties are outside any metro area |
| FICO | < 0.1% | 0% | 0% | — |
| LTV / CLTV | < 0.02% | — | — | — |
| Pre-HARP loan ID | 100% blank | 89% | 71% | Filled only for HARP refinances |
| VantageScore, special program | 100% blank | 100% | 100% | Only disclosed for newer loans |

- **HARP loans:** 5,364 in 2009 and 14,641 in 2010, which is **29% of the 2010 sample**.
  - They are refinances of *existing underwater* Freddie loans under a government programme.
  - LTV can reach 125% and CLTV 382%.
  - Every one has DTI unavailable.
- **Channel `T`** (third-party, not specified) exists only up to 2008. From 2008 the guide splits it into Broker and Correspondent, so the channel definition changes across vintages.
- **Loan term:** 64–86% of loans have 25–30-year terms (almost all 360 months); most of the rest are 10–15-year.
- **Property valuation method:** always `7` (not applicable). **Interest-only:** always `N`.
- **Odd records** (`odd_loans.csv`):
  - 1 loan in the 2008 file has a 2009 ID prefix (`F09Q10107924`);
  - 168 loans in total (26–50 per pre-2009 vintage) have a first payment date 2 or more years after the vintage year.
  - These are tiny and flagged, not removed.

---

## 4. Defaults: early sizing (from the carried-over pipeline)

These numbers come from the earlier pipeline and are **not yet approved**. Phase 2 re-derives them under whatever definition you approve.

| Vintage | Loans ever 90+ DPD (ex-forbearance) |
|---|---|
| 2005 | 10.9% |
| 2006 | 14.3% |
| 2007 | **16.3%** |
| 2008 | 9.2% |
| 2009 | 2.8% |
| 2010 | 2.8% |

**How those 28,102 defaulted loans eventually ended** matters for LGD:

| Eventually ended as | Loans | Share | What it means for LGD |
|---|---|---|---|
| Credit event (02/03/09/15) | 14,585 | 52% | A realised loss is published |
| Paid off in full (01) | 7,284 | 26% | Cured: loss is about 0 |
| Reperforming loan sale (16) | 3,691 | 13% | Sold while paying; no loss figure published |
| Lender repurchase (96) | 1,078 | 4% | Freddie bears no loss |
| Still active | 1,464 | 5% | Outcome unknown (censored) |

---

## 5. Decisions for you (with my recommendation)

**D1. Which vintages to use**
- (a) Only 2005–2010 for everything.
- (b) **Recommended:** 2005–2010 to *develop* the models, 2011–2012 as an *out-of-time* test, and the annual default-rate series from **all vintages (1999–2025)** for the Vasicek ρ.

Why (b): six crisis-heavy years give a very short and biased series for estimating correlation, and validation (Phase 8) needs data the model never saw. Everything stays config-driven.

**D2. HARP loans (29% of 2010)**
- (a) Drop them.
- (b) **Recommended:** keep them, add a `harp` flag, and represent "DTI not available" as its own category. Do not impute it.
- (c) Impute DTI. Not allowed: it would be silent imputation.

Why (b): dropping them shrinks and biases 2009–2010. Their risk is genuinely different, and the flag lets the model learn that. A sensitivity run without them goes into validation.

**D3. Default definition**
- **Recommended:** default = first month at **90+ days past due**, or a credit-event exit (02/03/09/15).
  - Months flagged as forbearance or disaster do **not** count toward the 90+ days.
  - Codes **16** (reperforming sale) and **96** (defect repurchase) are *not* defaults by themselves; a loan with one of these codes still counts as a default if it reached 90+ days first.
- This matches Basel's 90-days-past-due backstop and the standard definition for US mortgages.
- Strict 90+ days, ignoring forbearance, is reported as a sensitivity.

**D4. PD sample design and horizon**
- (a) One row per loan, with default within 12/24/36 months of origination. This is simple, but it is not a point-in-time PD.
- (b) **Recommended:** **year-end snapshots**. Every loan that is performing at 31 Dec becomes one row, with target = defaults in the next 12 months.
  - Features: origination data plus the loan's current state (age, months delinquent in the last year, modified flag).
  - Prepaying in the window counts as non-default (a competing exit). Windows that run past June 2026 are dropped.

Why (b): it gives the IFRS 9 12-month PD directly and a term structure for lifetime PD. It is also how banks build behavioural mortgage PD.

**D5. Macro data for stress testing (needed by Phase 8; decide now because it shapes the PD features)**
- The Freddie data has no unemployment or house-price series.
- (a) No macro variables. Stress is applied by shocking PD through the Vasicek factor only.
- (b) **Recommended:** add the US unemployment rate and the FHFA house price index (national and state).
  - Both are free public CSVs on FRED and FHFA with no registration, so I can download them if you approve.
  - The PD model can then take baseline, adverse and severe paths that resemble 2008.

**D6. LGD target (Phase 3, flagged now because Phase 2 builds the table)**
- (a) LGD on the 14,585 credit-event loans only: realised loss ÷ balance at exit. This overstates LGD, because cures are ignored.
- (b) **Recommended:** LGD over **all resolved defaults**:
  - the loss ratio for credit events;
  - **0 for loans that cured** (later paid off);
  - reperforming sales (16) and repurchases (96) excluded, because no loss is published.
- The fractional-logit model can then be fit either way, and both are reported. Recovery timing is known (default month to disposal month), so a discounted LGD at the note rate is possible.

**D7. Odd records** (110 loans with gaps, 168 with odd first-payment dates, 1 with the wrong ID prefix)
- **Recommended:** keep them, flag them, and never fill the missing months. Together they are 0.1% of loans.

**D8. Earlier work and India**
- **Recommended:** India is out of scope, as in the spec; the raw files stay on disk, unused.
- The carried-over data pipeline and Vasicek code get re-validated in Phases 2 and 5 rather than assumed correct.

**D9. Merton data (Phase 4)**
- The spec wants a manual hypothetical company plus optional listed-company data.
- **Recommended:** the hypothetical company first. Then optionally 2–3 US companies using yfinance (prices and shares outstanding, no registration) plus debt from their annual reports, which I will cite.

---

## 6. Unresolved issues and limitations

1. **The default definition, horizon and modelling table are not built yet.** They wait on D3 and D4.
2. **No macro data on disk** (D5). Without it, stress testing in Phase 8 can only shock the systematic factor.
3. **Forbearance and disaster flags start in 2014**, so a 2005 Katrina forbearance cannot be told apart from a real default. This is a known, small spike.
4. **No recovery cash-flow timing below the disposal month.** A discounted LGD will use the default-to-disposal time at a single rate.
5. **The 50k sample is a random sample per vintage**, not a portfolio a bank held. Portfolio results describe "a portfolio like Freddie's book".
6. **Freddie may revise historical rows between releases.** This analysis is pinned to Release 48, with performance to June 2026.

---

## 7. Redo it by hand (assume no prior knowledge)

You can check any of the numbers above without Python.

1. **Open the files.** Unzip `data/raw/US/freddie mac/sample_2005.zip` into a *new* folder; leave the zip untouched. You get `sample_orig_2005.txt` (50,000 lines) and `sample_perf_2005.txt` (3.9M lines).
2. **Read the origination file in Excel.** Use Data → From Text/CSV, delimiter `|`, and *no header row*. Name the columns from the first sheet of `file_layout_july_2026.xlsx`: column 1 is Credit Score, column 20 is Loan Identifier, and so on.
   - Check: 50,000 rows.
   - Filter DTI = `999` to see the "not available" code.
3. **The performance file is too big for Excel's 1,048,576 rows.** Use Power Query (Data → Get Data → From Text) and filter to one loan before loading. For example, Loan Identifier = `F05Q10000744`.
4. **Follow that one loan:**
   - Column 4 is the delinquency status. Watch it go `00`, `01`, `02`, `03`: the first `03` is its first 90+ days month.
   - In its last row, column 9 is the zero-balance code (`09` = REO sold).
   - Columns 14–22 and 27–28 hold the loss pieces.
5. **Recompute Actual Loss.** Add removal UPB (column 27), net sales proceeds (15), delinquent accrued interest (28), total expenses (17), MI recoveries (14) and non-MI recoveries (16) *as they are, signs included*. The total should equal column 22. Earlier work found $19,995.67 for this loan, which is 87.7% of its exit balance.
6. **Count outcomes.** In the performance query, keep only rows where column 9 is not blank, then group by column 9 and count. You should get the 2005 column of §3.3: 45,182 / 447 / 657 / 1,586 / 162 / 698 / 112.
7. **Why each check matters:**
   - Duplicate or unsorted rows would double-count defaults.
   - Gaps hide missed payments.
   - The sign convention decides whether a recovery reduces or increases a loss.
   - The sentinels (999, 9999) are not real values. Left in, a DTI of 999% would wreck any model.

---

## 8. Decisions (approved 2 Dec 2026)

| # | Decision | What was approved |
|---|---|---|
| D1 | Vintages | Develop on 2005–2010; out-of-time test on 2011–2012; all vintages (1999–2026) for the annual default-rate history behind Vasicek ρ |
| D2 | HARP loans | Keep, with a `harp` flag and "DTI not available" as its own category. No imputation |
| D3 | Default definition | 90+ days past due or a credit-event exit (02/03/09/15). Months in forbearance or flagged as disaster-related do **not** count toward the 90+ days |
| D4 | PD sample | Year-end snapshots of performing loans; target = default in the next 12 months |
| D5 | Macro data | US and state unemployment, plus FHFA house price indices, from FRED (public CSVs) |
| D6 | LGD target | All resolved defaults: credit-event loss ratio, or 0 for a cure; codes 16 and 96 excluded |
| D7 | Odd records | Keep and flag; never fill missing months |
| D8 | India and earlier work | India out of scope; earlier pipeline and Vasicek code are re-validated, not assumed |
| D9 | Merton | Hypothetical company plus **5 listed US companies** |

**Note on D3: what forbearance taught us about the data.** Applied mechanically, the 90-days-past-due rule makes COVID look worse than 2008: 1.94% of loans defaulted in 2020 Q2. That spike is mostly borrowers in agreed forbearance plans, whom Freddie still reports as days-past-due. They had paused payments with permission, and most resumed without loss. Finding that spike is what made us read the assistance-plan and disaster fields, and taught us how Freddie reports delinquency.

Forbearance is a pause in payments agreed with the lender, not a default, so the approved definition does not count those months. The strict version, which counts every 90+ days month, is still built in Phase 2 as a sensitivity (`default_month_strict`). Later phases, Vasicek ρ in particular, can then show how much the choice matters.

One limitation remains: the forbearance and disaster flags only exist from January 2014. Earlier forbearance, such as after Hurricane Katrina in 2005, cannot be identified and still counts as default.
