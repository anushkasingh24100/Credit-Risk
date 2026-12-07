# Phase 4 walkthrough: redo the Merton model by hand

> **New to finance?** Read the [plain-English report](../plain_english_report.md) first. It explains the whole project in everyday words, and its [key](../plain_english_report.md#the-key) explains the abbreviations.

This guide assumes nothing beyond school algebra and a spreadsheet. It has three parts:

1. a hypothetical company, **Beta**, solved by hand;
2. **Delta Air Lines at 31 December 2020**, rebuilt from the raw files: SEC filing, share prices, Treasury yield;
3. how to check the rest.

Python reproduces every number. The code is in `src/data/merton_data.py` and `src/models/merton.py`; the outputs are in `data/outputs/phase4/`.

---

## Step 0: vocabulary

| Term | Meaning |
|---|---|
| **Assets V** | What the whole company is worth: its factories, planes, cash, brands. It cannot be observed directly |
| **Equity E** | What the shares are worth on the stock market = share price × number of shares |
| **Default point D** | The debt the company must be able to cover within a year. Here: current liabilities + half of long-term liabilities |
| **Volatility σ** | How much a value typically moves in a year, as a standard deviation of percentage changes |
| **Call option** | The right to buy something at a fixed price. Shareholders effectively have the right to "buy" the company back from its lenders by repaying D |
| **N(x)** | The standard normal cumulative probability. Excel: `=NORM.S.DIST(x, TRUE)` |
| **φ(x)** | The standard normal density. Excel: `=NORM.S.DIST(x, FALSE)` |
| **Distance to default (DD)** | How many standard deviations the assets are above the default point, one year ahead |

---

## Step 1: the two equations

The shareholders get max(V − D, 0) in a year: a call option on the assets. Black–Scholes values it:

$$E = V N(d_1) - D e^{-rT} N(d_2), \quad d_1 = \frac{\ln(V/D) + (r + \sigma_V^2/2)T}{\sigma_V\sqrt T}, \quad d_2 = d_1 - \sigma_V\sqrt T \qquad (1)$$

Because E moves with V, the two volatilities are linked:

$$\sigma_E E = N(d_1)\,\sigma_V V \qquad (2)$$

We know E, σ_E, D, r and T. We want V and σ_V: two equations in two unknowns.

---

## Step 2: Beta by hand (illustrative numbers)

**SYNTHETIC: made-up company, $ million.** E = 200, σ_E = 50%, D = 500, r = 4%, T = 1.

**2a. Starting guess.**
- V₀ = E + D·e^(−r) = 200 + 500 × 0.960789 = **680.3947**. This is equity plus the debt valued as if it were safe.
- σ₀ = σ_E × E / V₀ = 0.5 × 200 / 680.3947 = **0.146974**. This is the equity volatility diluted by the debt.

**2b. Evaluate at the guess.**

| Quantity | Formula | Value |
|---|---|---|
| ln(V/D) | ln(680.3947 / 500) | 0.30807 |
| d₁ | (0.30807 + (0.04 + 0.146974²/2)) / 0.146974 | **2.44170** |
| d₂ | d₁ − 0.146974 | **2.29473** |
| N(d₁), N(d₂), φ(d₁) | | 0.992691, 0.989126, 0.020244 |
| f₁ = model E − 200 | 680.3947 × 0.992691 − 480.3947 × 0.989126 − 200 | **+0.25090** |
| f₂ = model σ_E·E − 100 | 680.3947 × 0.992691 × 0.146974 − 0.5 × 200 | **−0.73091** |

The guess gives slightly too much equity and too little equity volatility.

**2c. One Newton step.** Newton's method fixes both errors at once using the slopes (the Jacobian):

| | ∂/∂V | ∂/∂σ |
|---|---|---|
| f₁ | N(d₁) = 0.99269 | V·φ(d₁) = 13.77394 |
| f₂ | σ·[N(d₁) + φ(d₁)/σ] = 0.16614 | V·N(d₁) − V·φ(d₁)·d₂ = 643.81418 |

Solve the 2×2 system J·(ΔV, Δσ) = −(f₁, f₂):
- **ΔV = −0.26947**, **Δσ = +0.0012048**
- new values: V₁ = 680.1253, σ₁ = 0.148178.

In Excel: `=MMULT(MINVERSE(J), -f)`.

**2d. Repeat.** Two more steps give **V = 680.1247, σ_V = 0.148181**. Check against `merton_newton_trace.csv`. At this point both equations hold to 10⁻⁸.

**2e. Read off the credit measures.**
- DD = d₂ = [ln(680.1247/500) + (0.04 − 0.148181²/2)] / 0.148181 = (0.30768 + 0.02902) / 0.148181 = **2.2722**
- risk-neutral PD = N(−2.2722) = **1.15%**
- spread = −ln[N(d₂) + (V / (D·e^(−r))) · N(−d₁)] = **0.06%** a year

**What it means.** Beta's shares swing 50% a year, but its *assets* swing only 14.8%. Most of the share volatility comes from leverage. Its assets are 2.27 standard deviations above its debt, so a fall that large within a year has a 1.15% chance.

---

## Step 3: a real company from the raw files. Delta Air Lines, 31 December 2020

### 3a. Equity value E

- **Share count.** `data/raw/merton/sec/DAL.json` → `facts` → `dei` → `EntityCommonStockSharesOutstanding`. The latest value *filed by* 31 Dec 2020 is from the Q3 10-Q filed 14 Oct 2020 (accession 0000027904-20-000013): **637,734,301 shares**, as of 30 Sep 2020.
- **Price.** `data/raw/merton/prices/DAL.csv`, row 2020-12-31, column `Close`: **$40.21**. There was no stock split after that date, so no adjustment is needed.
- **E** = 40.21 × 637,734,301 = **$25.643 billion**.

### 3b. Equity volatility σ_E

1. In the same price file, take the **Adj Close** column for the 253 trading days from 2 Jan 2020 to 31 Dec 2020. Adj Close is used because a dividend payment should not look like a price fall.
2. Compute daily log returns: `=LN(B3/B2)`. That gives 252 returns.
3. σ_E = `=STDEV.S(returns) * SQRT(252)` = **81.71%**. It is huge because the window holds the March 2020 crash.

### 3c. Default point D

From the Q3 10-Q balance sheet, dated 30 Sep 2020, which is the latest one at least 3 months old by 31 Dec 2020. All values are in `DAL.json` → `us-gaap`, with accession 0000027904-20-000013:

| Item | Tag | $bn |
|---|---|---|
| Current liabilities | `LiabilitiesCurrent` | 19.725 |
| Total liabilities and equity | `LiabilitiesAndStockholdersEquity` | 79.076 |
| Shareholders' equity | `StockholdersEquity` | 3.357 |
| Total liabilities | 79.076 − 3.357 | **75.719** (Delta does not tag `Liabilities` directly) |
| Long-term liabilities | 75.719 − 19.725 | 55.994 |
| **D** = current + ½ × long-term | 19.725 + 0.5 × 55.994 | **47.722** |

### 3d. Risk-free rate

`data/raw/merton/fred/DGS1.csv`, row 2020-12-31: **0.10%**, so r = 0.001. (This is the 1-year Treasury yield, used as if it were continuously compounded. At 0.1% the difference is nil.)

### 3e. Solve

Repeat Step 2 with E = 25.643, σ_E = 0.81708, D = 47.722, r = 0.001, T = 1 ($ billions):

| Iteration | V | σ_V | f₁ | f₂ |
|---|---|---|---|---|
| start | 73.3176 | 0.285779 | +0.4847 | −1.0387 |
| 1 | 72.6356 | 0.307544 | +0.0222 | −0.0412 |
| 2 | 72.6025 | 0.308508 | +0.00004 | −0.00008 |
| 3 | **72.6025** | **0.308510** | 10⁻¹⁰ | 10⁻¹⁰ |

**Credit measures:**
- leverage D/V = 47.722 / 72.6025 = **65.7%**
- **DD** = [ln(72.6025/47.722) + (0.001 − 0.30851²/2)] / 0.30851 = (0.41960 − 0.04659) / 0.30851 = **1.209**
- **PD** (risk-neutral) = N(−1.209) = **11.3%**
- model **spread** = **1.51%**

A year earlier, at 31 Dec 2019, Delta's DD was 6.08.

**Check:** row DAL / 2020-12-31 in `merton_inputs.csv` and `merton_results.csv`.

### 3f. The same date with the iterative (KMV) method

The iterative method uses the whole path of daily equity values, not just one volatility number. It gives σ_V 26.0% and **DD 1.51**:
1. scale the 2020 Close prices so the last one equals E;
2. guess σ_V;
3. back out V for each day;
4. measure the volatility of V;
5. repeat until it stops changing (9 rounds here).

The two methods differ most in a year like 2020, when volatility jumped mid-year.

---

## Step 4: checks you can do (all are unit tests)

1. **Black–Scholes.** Assets 100, debt 100, r 5%, σ 20% gives E = 10.4506 (`test_equity_is_black_scholes_call`).
2. **Round trip.** Pick V and σ_V, compute E and σ_E from (1) and (2), and the solver gives back V and σ_V (`test_two_equation_recovers_known_assets`).
3. **At every company and date,** the solved V and σ_V reproduce the observed E and σ_E (`test_case_study_outputs_reconcile`).
4. **Risky debt** V − E = D·e^(−(r + spread)) (`test_credit_measures_and_boundaries`).
5. **Default point** D = current + 0.5 × (total − current) in every row, and every balance sheet used is at least 3 months old.
6. **Data issues.** The two zero share counts (AT&T 10-K 2010, Royal Caribbean 10-K 2011) are listed in `merton_data_issues.csv` and not used.
