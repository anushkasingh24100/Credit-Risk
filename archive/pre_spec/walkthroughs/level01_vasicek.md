# Walkthrough — Level 1 (Vasicek), by hand in Excel

**Goal:** from 25 yearly default rates, estimate how strongly US mortgages default
together (ρ), check it against Basel's 15%, and turn both into a capital number.

**You need:** Excel, and `results/level01/us_annual_default_rates.csv` (made by Level 0
and Level 1). About 1 hour. Read `concepts/01_vasicek.md` first if any word here is
unfamiliar.

**Excel functions used** (all built in):

| Function | What it does | Example |
|---|---|---|
| `NORM.S.DIST(x, TRUE)` | Φ(x): probability a standard normal is below x | `NORM.S.DIST(0,TRUE)` = 0.5 |
| `NORM.S.INV(p)` | Φ⁻¹(p): the x with that probability below it | `NORM.S.INV(0.999)` = 3.090 |
| `AVERAGE`, `VAR.P` | mean; variance dividing by n (not n−1) | |
| `PERCENTILE.INC` | the value below which a % of a list falls | |

---

## Part A — Feel what ρ does (10 min)

### Step 1. Build the "bad year" formula
In a new sheet: `B1` = PD = `0.02`, `B2` = ρ = `0.15`, `B3` = confidence = `0.999`.
In `B4`:

```
=NORM.S.DIST((NORM.S.INV(B1)+SQRT(B2)*NORM.S.INV(B3))/SQRT(1-B2),TRUE)
```

**Expected: 17.63%.** This is "the share of loans that default in a 1-in-1,000-year
year", if on average 2% default and ρ is 15%.

**Why this formula:** in the one-factor model a borrower defaults when
√ρ·(economy) + √(1−ρ)·(own luck) falls below Φ⁻¹(PD). In a 1-in-1,000 bad year the
economy sits at −Φ⁻¹(0.999) = −3.09. Plug that in, and the share of borrowers whose
own luck pushes them over the line is the formula above. (Derivation: `concepts/01`,
section 3.)

### Step 2. Change ρ and watch
Set `B2` to 0.01, 0.05, 0.30. Expected `B4`: **3.98%, 8.10%, 33.30%**.
Same 2% average every time — only the bad year changes. *That is why capital depends
on ρ.*

### Step 3. Simulate it (to believe it)
In `D2`: `=NORM.S.INV(RAND())` (a random economy). In `E2`:
`=NORM.S.DIST((NORM.S.INV($B$1)-SQRT($B$2)*D2)/SQRT(1-$B$2),TRUE)` (that year's
default rate). Fill both down to row 10001 (10,000 simulated years).
- `=AVERAGE(E2:E10001)` → about **2%** (the average is PD, whatever ρ is).
- `=PERCENTILE.INC(E2:E10001,0.999)` → about **17–18%** (matches Step 1; it moves
  slightly each time you press F9 because the sample is random).

**Why do this:** it shows the formula in Step 1 is not magic — it is just the
1-in-1,000 worst of many simulated years. Level 5 does the same with real loans.

---

## Part B — Estimate PD and ρ from US data (20 min)

### Step 4. Get the data
Open `results/level01/us_annual_default_rates.csv`. Filter
`definition` = **`default_month_xfb`** (defaults excluding COVID forbearance months —
see `walkthroughs/level00_data.md` Step 16) and `year` **2001 to 2025**. Copy `year`
and `default_rate` into a new sheet, columns A and B, rows 2–26.

**Why 2001–2025:** 2000 has too few loans that have been around long enough to
default (new loans rarely default in year one); 2026 isn't finished.

**Check:** `B10` (2009) = **0.03137** — 3.14% of loans that were healthy on 1 Jan 2009
defaulted during 2009, the worst year.

### Step 5. Transform each rate
`C2`: `=NORM.S.INV(B2)`, fill down. **Expected `C2` (2001) = −2.3798, `C10` (2009) = −1.8610.**

**Why:** if the model is right, these transformed values follow a plain bell curve.
Fitting a bell curve is easy: you just need its mean and spread.

### Step 6. Mean and variance
`F2` (mean μ): `=AVERAGE(C2:C26)` → **−2.4095**
`F3` (variance s²): `=VAR.P(C2:C26)` → **0.04484**

**Why VAR.P, not VAR.S:** maximum likelihood divides by n. (The difference is small:
25 vs 24.)

### Step 7. Turn them into ρ and PD
`F4` (ρ): `=F3/(1+F3)` → **0.0429 = 4.3%**
`F5` (PD): `=NORM.S.DIST(F2*SQRT(1-F4),TRUE)` → **0.0092 = 0.92%**

**Why these two lines:** the model says the transformed rates have variance
ρ/(1−ρ) and mean Φ⁻¹(PD)/√(1−ρ). Solve those two equations backwards for ρ and PD.
That's the maximum-likelihood estimate.

**What you found:** the long-run average default rate is 0.92% a year, and each
borrower's fate is about 4% "the economy" and 96% "their own circumstances".
Basel assumes 15% for mortgages.

---

## Part C — What it means (15 min)

### Step 8. How bad is a 1-in-1,000 year?
`F7`: `=NORM.S.DIST((NORM.S.INV(F5)+SQRT(F4)*NORM.S.INV(0.999))/SQRT(1-F4),TRUE)`
→ **3.96%** (fitted ρ).
Copy it to `F8` but replace `F4` with `0.15` → **10.41%** (Basel ρ).

### Step 9. How rare was 2009?
`F10`: `=NORM.S.DIST((SQRT(1-F4)*NORM.S.INV(B10)-NORM.S.INV(F5))/SQRT(F4),TRUE)`
→ **0.9952** (the probability a year is *better* than 2009).
`F11`: `=1/(1-F10)` → **209**: under the fitted model 2009 is a 1-in-209-year event.
Repeat with ρ = 0.15 → about **1-in-20**.

**Read it as:** Basel's ρ says a 2009 would come along every 20 years, and it plans
capital for a year 3.3× worse than 2009 (10.41% ÷ 3.14%).

### Step 10. Capital
LGD (the share of a defaulted loan that's lost) isn't modelled until Level 3; use the
average realised loss from Level 0: **44.0%** (total losses ÷ total defaulted
balances). Put it in `F13`.

`F14` (capital, fitted): `=F13*(F7-F5)` → **1.34%** of every dollar lent.
`F15` (capital, Basel ρ): `=F13*(F8-F5)` → **4.17%**.
Risk-weighted assets per 100 lent: `=F14*12.5*100` → **16.7** vs **52.2**.

**Why subtract PD:** the average loss (PD × LGD = 0.41%) is already set aside as a
provision. Capital only covers the extra loss of the bad year.
**Why × 12.5:** banks must hold capital of at least 8% of risk-weighted assets;
1/8% = 12.5 converts capital back into "RWA".

**Headline:** with the same PD and LGD, Basel's ρ needs **3.1×** the capital the data
supports.

---

## Part D — How sure are we? (15 min)

### Step 11. Block bootstrap, by hand
Idea: pretend history could have been reshuffled, re-estimate ρ many times, and see
how much it moves.

1. Years come in runs (2008–2012 were all bad), so reshuffle **blocks of 3 consecutive
   years**, not single years. 25 years need 9 blocks (27 years, drop the last 2).
2. In `H2:H10`: `=RANDBETWEEN(2,24)` — 9 random block starting rows.
3. In `I2:I28`, fetch the transformed values: block k, position j →
   `=INDEX($C$2:$C$26, start_k - 1 + j)` for j = 0, 1, 2 (sheet row r is position
   r − 1 in a list that starts at row 2; a start of 24 covers rows 24–26, the last
   three years). Use the first 25 values.
4. Recompute mean, VAR.P and ρ on those 25 values (as in Steps 6–7).
5. Press F9 a few times: ρ jumps around — sometimes 1%, sometimes 7%.
6. To do it 2,000 times, use **Data → What-If Analysis → Data Table** (a one-column
   data table pointing at an empty cell recalculates once per row), then
   `=PERCENTILE.INC(results,0.025)` and `0.975`.

**Expected (from the code, 2,000 resamples):** 95% interval **0.9% to 7.3%**; none of
the 2,000 reached 15%.

**Why blocks:** if you shuffle single years, a resample can scatter 2009 and 2010
among calm years, which hides how a real crisis clusters and understates the
uncertainty.

### Step 12. Sensitivities — redo Steps 5–7 with a different filter
| Change the filter to… | Expected ρ | What it tells you |
|---|---|---|
| `definition` = `default_month` (strict) | 5.2% | counting COVID forbearance as default adds a fake crisis year |
| years 2003–2025 | 4.6% | dropping the young early book barely matters |
| years 2001–2019 | 4.6% | pre-COVID only, same story |
| drop 2008–2012 | 1.0% | ρ is almost entirely "how bad was the GFC" |

### Step 13. By region
Open `results/level01/us_region_annual_default_rates.csv`, filter one `group` at a time
(Northeast, Midwest, South, West) and repeat Steps 5–7.
**Expected ρ:** West 7.1%, South 4.0%, Midwest 3.9%, Northeast 3.4%.
The West (California, Nevada, Arizona) had the wildest boom and bust. Different
regions behaving differently is the reason for the multivariate copula in Level 6.

---

## What the code adds (and what Excel can't easily do)

- **Method of moments** (ρ 6.2%) needs the *bivariate* normal distribution, which
  Excel doesn't have. The code uses `scipy`.
- **Noise-corrected MLE** treats each year's default *count* as a binomial draw and
  integrates over the economy — a numerical integral over 4,001 points per year.
  With 85k+ loans a year it gives the same 4.3%; it matters for small samples.
- **Default correlation** (2.4% at PD 2%, ρ 15%) also needs the bivariate normal.
- The tests in `tests/test_level01_vasicek.py` check: Basel's formula equals the
  Vasicek 99.9% quantile; the estimators recover known answers from simulated data;
  annual cohort counts match a hand-counted example.

## Your three lines for `reports/my_notes.md`
1. What Level 1 does — in one sentence.
2. ρ = 4.3% (95%: 0.9–7.3%) vs Basel 15% → capital 1.34% vs 4.17%. What does that mean?
3. "Your ρ is far below Basel's — is Basel wrong?" Your answer (hint: `concepts/01`, section 7).
