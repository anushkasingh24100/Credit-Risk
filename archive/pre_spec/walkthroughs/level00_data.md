# Walkthrough — Level 0, by hand

**Goal:** turn the raw downloads into (a) a definition of "default", (b) one loan's
story from start to finish, and (c) a default rate for one year. You'll do it on a
small piece of the data in Excel, then see how the code does the same thing for
everything.

**You need:** Excel (with Power Query, built into Excel 2016+ as *Data → Get Data*),
the files in `data/raw/`, and about 1–2 hours.

**What you'll check against:** every step gives a number. If yours matches, you did
it right.

---

## Part A — Understand what you downloaded

### Step 1. Unzip one year
Right-click `data/raw/US/freddie mac/sample_2005.zip` → **Extract All** → choose a folder
outside OneDrive (e.g. `C:\temp\freddie2005`). You get two text files:

| File | Size | One row = |
|---|---|---|
| `sample_orig_2005.txt` | 6 MB | one loan, as it was when it was made |
| `sample_perf_2005.txt` | 426 MB | one loan in one month |

**Why two files?** Facts that never change (credit score at application, house
value, state) are stored once. Facts that change every month (balance, how late the
payment is) get a new row each month. This is how every bank's loan system is laid out.

### Step 2. Open the file layout
Open `file_layout_july_2026.xlsx`. It lists the columns of each file in order. The
text files have **no header row**: column 1 is always Credit Score in the origination
file, column 4 is always Delinquency Status in the performance file, and so on. Keep
this open; you'll need it to name the columns.

### Step 3. Look at the raw text
Open `sample_orig_2005.txt` in Notepad. Each line looks like
`609|200503|N|202002||12|1|P|90|...` — values separated by `|` (a "pipe").
Empty `||` means the value is missing. `9999` in the credit-score column also means
missing (Freddie's code for "not available").

**Why it matters:** if you averaged credit scores without removing 9999s, the average
would be wrong. The code replaces all these "missing" codes with blanks (listed in
`ORIG_SENTINELS` in `creditrisk/data/us_freddie.py`).

---

## Part B — Follow one loan from start to finish

### Step 4. Load the origination file into Excel
Excel → **Data → Get Data → From File → From Text/CSV** → pick `sample_orig_2005.txt`
→ in the preview set **Delimiter: Custom → `|`** → **Load**. 50,000 rows appear,
columns `Column1 … Column31`. Rename the ones you need using the layout file:
Column1 = FICO, Column10 = DTI, Column11 = Original UPB, Column12 = LTV,
Column17 = State, Column20 = Loan ID.

### Step 5. Find our example loan
Filter Loan ID (Column20) = **`F05Q10000744`**. You should see:

| FICO | LTV | DTI | Original UPB | State |
|---|---|---|---|---|
| 609 | 95 | 15 | $25,000 | IN (Indiana) |

A low credit score (609 is subprime territory) and a 95% LTV (only a 5% down payment).
Two classic risk flags.

### Step 6. Load that loan's monthly history
The performance file has ~3.7 million rows — more than Excel's 1,048,576-row limit,
so we filter *before* loading. **Data → Get Data → From Text/CSV** → `sample_perf_2005.txt`
→ Delimiter `|` → **Transform Data** (not Load). This opens Power Query.
In Power Query: click the filter arrow on Column1 → **Text Filters → Equals →
`F05Q10000744`** → **Close & Load**. About 80 rows appear — one per month.

Rename: Column1 = Loan ID, Column2 = Month (YYYYMM), Column3 = Current balance,
Column4 = Delinquency status, Column9 = Zero balance code.

### Step 7. Read the story
Scroll down Column4 (delinquency status). It counts **missed payments**, written
with two digits: `00` = paid on time, `01` = one payment behind (30 days late),
`02` = 60 days, `03` = 90 days, … , `RA` = the lender has repossessed the house.

This loan pays on time for almost five years, then:

| Month | Status | Balance |
|---|---|---|
| 201001–201003 | 01 | slipping, then catches up in Apr–May |
| 201006 | 01 | 22,791.15 |
| 201007 | 02 | 22,791.15 |
| 201008 | **03** | 22,791.15 |
| … | 04, 05, … | (balance stops falling: no payments) |
| 201110 | RA | repossessed |

Notice it was one payment late in early 2010 and **recovered** — that's why one
or two missed payments don't count as default.

### Step 8. Apply the default rule
**Rule:** the loan defaults in the **first month the status is 3 or more**, or the first
month the zero-balance code (Column9) is 02, 03, 09 or 15 — whichever comes first.

**Why 3?** Three missed payments = 90 days past due, the Basel definition of default.
Borrowers 1–2 payments behind often catch up; past 90 days most don't.
**Why the codes?** 02 = sold to a third party, 03 = short sale, 09 = repossessed and
sold (REO), 15 = loan sold at a loss. A loan can end in a loss before it ever
shows "3", so these also count.

Find the first row with status `03` or worse. **Expected: month 201008 (August 2010)**,
balance $22,791.15. That's this loan's default month.

### Step 9. Find how it ended
Go to the last row. **Expected:** month 201110, zero balance code **09** (REO
disposition: the house was repossessed and sold).

### Step 10. Work out the loss
On the last row, find these columns (positions from the layout file) and copy them
into a small table:

| Column | Field | Value as stored |
|---|---|---|
| 27 | Zero balance removal UPB | 22,791.15 |
| 28 | Delinquent accrued interest | 1,783.88 |
| 17 | Total expenses | 6,682.28 |
| 15 | Net sales proceeds | **−3,036.47** |
| 14 | MI recoveries | **−7,521.07** |
| 16 | Non-MI recoveries | **−704.10** |
| 22 | Actual loss | 19,995.67 |

**The trap:** money coming back to the lender (sale proceeds, insurance payouts) is
stored as a **negative** number. Flip those three to positive, then:

```
loss = balance + unpaid interest + expenses − sale proceeds − MI recoveries − other recoveries
     = 22,791.15 + 1,783.88 + 6,682.28 − 3,036.47 − 7,521.07 − 704.10
     = 19,995.67   ✓ matches column 22
```

**Loss given default (LGD)** for this loan = 19,995.67 / 22,791.15 = **87.7%**. The
lender lost most of what was owed — a cheap house in a falling market, with heavy
foreclosure costs.

**Why check the identity?** If the pieces didn't add up to the reported loss, we'd
be building the LGD model (Level 3) on numbers we don't understand. The code checks
this on all 19,681 losses; all reconcile.

### Step 11. Contrast: a loan that prepaid
Filter the performance query for `F05Q10000006` instead. 100 months, status `00`
every month, and the last row (201305) has zero balance code **01** = paid off (refinanced or
house sold). No default.

---

## Part C — Count a default rate for one year

### Step 12. The question
"Of the 2005 loans that were still healthy on 1 January 2009, what share defaulted
during 2009?"

### Step 13. The rule (the "cohort method")
A loan is **in the 2009 group** if all three are true:
1. it was already in the data before 2009 (first month < 200901),
2. it had not defaulted before 2009 (default month ≥ 200901, or never),
3. it was still on the books on 1 Jan 2009 (last month ≥ 200901).

It **counts as a 2009 default** if its default month is between 200901 and 200912.

**Why keep loans that pay off during 2009 in the group?** They were at risk on
1 January. Removing them would shrink the denominator and make the rate look worse.

### Step 14. Do it
You need, for every 2005 loan: first month, last month, default month. In Power
Query that's one **Group By** on the performance file (Loan ID → Min of Month, Max of
Month, and the first month with status ≥ 3). This is heavy for Excel; the result
the code gives is:

**2005 vintage, 2009: 36,960 loans at risk, 1,174 defaulted → 3.18%.**

### Step 15. Scale up
The national 2009 rate (`results/level01/us_annual_default_rates.csv`) is the same
count across all 28 vintage files: 245,551 at risk, 7,704 defaults → **3.14%**.
The 2005 loans were a bit worse than average — they were made near the top of
the housing bubble.

### Step 16. The COVID trap
Repeat Step 13 for 2020 using the **strict** rule and you get a spike; Freddie marks
loans in COVID *forbearance* (payments paused by agreement) as late. The ex-forbearance
rule skips months where column 30 (Borrower Assistance Plan) = `F` or column 29
(Delinquency Due to Disaster) = `Y`. That's why the code keeps two default columns.

---

## Part D — India (L&T vehicle loans), fully in Excel

### Step 17. Open the data
Unzip `data/raw/india/L&T vehicle default/archive.zip`. Open `train.csv` in Excel —
233,154 rows, which fits. The last column `loan_default` is 1 if the borrower missed
their **first EMI**.

### Step 18. Clean three columns
- **Tenure text → months.** `AVERAGE.ACCT.AGE` holds text like `1yrs 11mon`. In a new
  column (it's column AL): `=VALUE(LEFT(AL2,FIND("yrs",AL2)-1))*12 + VALUE(MID(AL2,FIND(" ",AL2)+1,FIND("mon",AL2)-FIND(" ",AL2)-1))` → `1yrs 11mon` becomes 23.
- **Date of birth.** `01-01-84` is day-month-two-digit-year. Excel may read `49` as
  2049. Any birth year after the loan date should have 100 years subtracted.
- **Bureau band.** `PERFORM_CNS.SCORE.DESCRIPTION` starts with a letter A–M. Group:
  A–D Very low, E–G Low, H–I Medium, J–K High, L–M Very high; "No Bureau History…"
  and "Not Scored…" as their own groups (a VLOOKUP on the first letter).

### Step 19. Pivot table
Insert → PivotTable → Rows: bureau band; Values: Count of loan_default and Average
of loan_default (format as %). **Expected:**

| Band | Loans | First-EMI default |
|---|---|---|
| Very low risk | 50,728 | 15.8% |
| Low risk | 18,294 | 18.4% |
| Medium risk | 12,412 | 25.6% |
| High risk | 12,025 | 27.0% |
| Very high risk | 9,910 | 30.2% |
| Not scored | 12,835 | 21.5% |
| No history | 116,950 | 23.1% |

**What to read from it:** default rises with bureau risk (the score works), half the
borrowers have no bureau record at all, and even the best band defaults 16% of the
time — first-EMI default is partly about intent and paperwork, not just credit.

---

## What the code adds

Everything above, for all 28 years and 76 million rows, in ~5 minutes:
- it reads the big files in 32 MB pieces so memory never runs out;
- it reduces each loan to one row (first/last month, default month, how it ended,
  the loss);
- it keeps each loan's balance at every quarter end for later levels;
- it counts default rates by quarter and year, nationally and by region.

The tests in `tests/test_level00_data.py` check the rules on tiny made-up loans with
answers worked out by hand — the same thing you just did.
