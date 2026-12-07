# Phase 2 walkthrough: redo the data engineering by hand

> **New to finance?** Read the [plain-English report](../plain_english_report.md) first. It explains the whole project in everyday words, and its [key](../plain_english_report.md#the-key) explains the abbreviations.

This guide assumes you know nothing about mortgages, Freddie Mac or Python. It follows **one real loan**, `F05Q10000744`, from the raw files to:

- its rows in the PD table;
- its row in the LGD table;
- its contribution to the default-rate series.

Every number here can be checked in Excel. Python reproduces all of them: the code is in `src/data/preprocessing.py`, `src/data/macro.py` and `src/data/build.py`.

---

## Step 0: the vocabulary

| Term | Meaning |
|---|---|
| **UPB** | Unpaid principal balance: what the borrower still owes |
| **Delinquency status** | How many monthly payments are missed. `00` is up to date, `01` is 30 days late, `03` is 90 days late |
| **Default (our definition)** | The first month the loan is **90+ days past due** (status ≥ `03`), *or* the loan leaves the book through a credit event: a foreclosure sale (`02`), short sale (`03`), sale of a foreclosed house (`09`) or sale of the bad loan (`15`). Months in an agreed **forbearance** plan do not count, because the payments were paused with permission |
| **Zero-balance code** | Why the loan left the book: `01` paid off, `02/03/09/15` credit events, `16` sold while performing, `96` the lender bought it back |
| **PD** | Probability of default within 12 months |
| **LGD** | Loss given default: the share of the balance lost when a loan defaults |
| **EAD** | Exposure at default: the balance owed when it defaults |
| **HPI** | House price index: an index of average house prices in a state |

---

## Step 1: the loan at origination (origination file)

1. Unzip `data/raw/US/freddie mac/sample_2005.zip` into a new folder.
2. Open `sample_orig_2005.txt` in Excel (Data → From Text/CSV, delimiter `|`, no header).
3. Find loan `F05Q10000744`, which is in column 20.

| Field (column) | Value | What it means |
|---|---|---|
| FICO (1) | 609 | A weak credit score (the US range is 300–850) |
| First payment (2) | 200504 | First payment due April 2005, so the loan was taken out around March 2005 |
| MI % (6) | 30 | Mortgage insurance covers 30% of the loss |
| DTI (10) | 15 | Debt payments are 15% of income |
| Original UPB (11) | 25,000 | A small loan: $25,000 |
| LTV (12) | 95 | The loan is 95% of the house value, so 5% equity |
| Rate (13) | 5.875% | Fixed rate |
| State (17) | IN | Indiana |

**Derived value:** the house value at origination is loan ÷ LTV = 25,000 ÷ 0.95 = **$26,315.79**.

**Why:** we need the house value later to update the LTV as prices change. Freddie gives us only the loan and the LTV, so the value is implied.

---

## Step 2: find the default month (performance file)

1. Load `sample_perf_2005.txt` with Power Query (it has 3.9M rows, too many for an Excel sheet).
2. Filter column 1 to `F05Q10000744`. Columns 2 and 4 give the month and the delinquency status.
3. Walk down column 4 until you first see `03` or higher. That happens in **August 2010 (201008)**.
4. Check columns 29 and 30 in that month. Both are blank, so the borrower was not in forbearance or disaster relief. **Default month = 201008.**
5. The balance in that month, column 3, is **$22,791.15**. That is the **EAD at default**.

**Why the first month only:** a PD model predicts the *first* time a loan defaults. Later months of the same default episode are not new defaults.

---

## Step 3: build its PD-table rows (year-end snapshots)

**Rule:** for every **December** in which the loan still exists, is open, and has **not yet defaulted**, write one row. The target is **1 if the default month falls in the next 12 months**, otherwise 0.

| Snapshot (31 Dec) | Default month 201008 within the next 12 months? | Target `default_12m` |
|---|---|---|
| 200512 | window Jan–Dec 2006: no | 0 |
| 200612 | window Jan–Dec 2007: no | 0 |
| 200712 | window Jan–Dec 2008: no | 0 |
| 200812 | window Jan–Dec 2009: no | 0 |
| **200912** | window Jan–Dec 2010: **yes, Aug 2010** | **1** |
| 201012 | already defaulted in Aug 2010, so **no row** | — |

That gives 5 rows, matching `pd_snapshots.parquet`.

**Features in the Dec 2009 row, and how to recompute each:**

| Feature | Value | How |
|---|---|---|
| Loan age | 57 | Column 5 in Dec 2009 |
| Balance | 22,994.82 | Column 3 in Dec 2009 |
| Times 30+ days late in the last 12 months | 0 | Count of statuses ≥ `01` from Jan to Dec 2009 |
| State unemployment | 10.4% | FRED `INUR`, **November** 2009 (one month back, because December's figure is published in January) |
| Change in unemployment over 12 months | +3.0 pts | 10.4 (Nov 2009) − 7.4 (Nov 2008) |
| House price growth since origination | +0.83% | FRED `INSTHPI`: 246.21 (2009 Q3) ÷ 244.19 (2005 Q1) − 1 |
| Estimated current LTV | 86.66% | 22,994.82 ÷ (26,315.79 × 246.21 ÷ 244.19) × 100 |

**Why the lags:** a bank scoring this loan on 31 Dec 2009 did not yet know December's unemployment or Q4's house prices. Using them would leak the future into the model, and the model would look better than it really is.

**Why the current LTV:** the origination LTV (95%) says nothing about 2009 prices. In Indiana, prices barely moved, so this borrower still had about 13% equity. In Nevada the same loan would have been far underwater.

**Prepayments:** if a loan pays off inside the 12-month window, its target is **0**. It left for a reason other than default, which is called a competing exit.

---

## Step 4: build its LGD row

1. Go to the loan's **last** performance row (October 2011). The zero-balance code in column 9 is `09`: the house was taken over by Freddie and sold (REO disposition).
2. Read the loss pieces **with their signs as stored**:

| Piece (column) | Amount | Sign rule |
|---|---|---|
| Removal UPB (27) | +22,791.15 | Balance written off |
| Net sales proceeds (15) | −3,036.47 | Money in (negative) |
| Delinquent accrued interest (28) | +1,783.88 | Unpaid interest (positive) |
| Total expenses (17) | +6,682.28 | Legal, upkeep, taxes (positive) |
| MI recoveries (14) | −7,521.07 | Insurance payout (negative) |
| Non-MI recoveries (16) | −704.10 | Other money in (negative) |
| **Sum** | **19,995.67** | Equals Actual Loss in column 22 ✓ |

3. **LGD = loss ÷ EAD at default = 19,995.67 ÷ 22,791.15 = 87.7%.**
4. **Months to resolution** = Oct 2011 − Aug 2010 = **14 months**.

**Why so high:** the house sold for only about $3,000 after selling costs. Expenses ($6,682) and unpaid interest ($1,784) were added on top. Mortgage insurance covered part of the rest. Small loans on cheap houses tend to have high LGDs, because fixed costs are large relative to the balance.

**The other LGD cases, by hand:**
- **Cured:** a loan defaulted, then later paid off in full (code `01`). LGD = 0.
- **Excluded:** code `16` (sold while re-performing) or `96` (the lender bought it back), because Freddie publishes no loss. Also excluded: a credit event with a blank loss (a defect settlement) and a loan still open at June 2026.

---

## Step 5: the loan's place in the default-rate series

The annual default rate for year Y is: loans performing on 1 Jan Y that default during Y ÷ loans performing on 1 Jan Y.

- This loan is in the denominator for 2006, 2007, 2008, 2009 and 2010.
- It is in the **numerator for 2010 only**.
- From 2011 it is gone, because it had already defaulted.

Summed over all 1.375M loans, this gives the national series. In it, 2009 is 3.14%, the worst year.

---

## Step 6: checks to do yourself

1. Recompute Actual Loss for any defaulted loan with the six signed pieces. It always matches; the build checked all 19,681.
2. Pick a loan that was in **forbearance** in 2020 (column 30 = `F`) and 90+ days late. Its default month must *not* be in 2020, unless it was also 90+ outside the forbearance months.
3. Pick a December row with target 1 and confirm the default month is in the following year.
4. Check that no loan appears in the PD table after its default month.
