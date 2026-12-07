"""Writes notebooks/03b_ecl.ipynb (then executed with nbconvert)."""
import nbformat as nbf
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# 03b · Expected credit loss (ECL)

**Phase 3b.** This notebook explains and checks the ECL built by:
- `python -m src.data.reporting_snapshot`
- `python -m src.models.ecl`

It recomputes nothing except the small hand example: every portfolio number is read from `data/outputs/phase3b/`.

ECL combines the three Phase 3 models:

$$\text{ECL} = PD \times LGD \times EAD,$$

projected over the life of each loan, discounted, and weighted across economic scenarios.

**This is an indicative, educational implementation of the IFRS 9 and CECL concepts. It makes no claim of accounting or regulatory compliance.**

| # | Point | Section |
|---|---|---|
| 1–2 | The real-world problem, and why ECL exists | §1 |
| 3 | Assumptions | §2 |
| 4 | Intuition | §3 |
| 5 | Derivation | §4 |
| 6 | Every variable | §5 |
| 7 | Manual example: 2 borrowers by hand, then 3 real loans | §6 |
| 8–9 | Python implementation, and what each block does | §7 |
| 10 | Interpretation: calibration, scenarios, staging, CECL, backtest | §8 |
| 11 | Limitations | §9 |
| 12 | Banking applications | §10 |
""")

code(r"""
import sys, pathlib, inspect, json
ROOT = pathlib.Path.cwd().parent if pathlib.Path.cwd().name == "notebooks" else pathlib.Path.cwd()
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.config import CFG, path
from src.models import ecl

OUT = path("outputs") / "phase3b"
FIG = ROOT / "reports" / "figures" / "phase3b"
FIG.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 160)

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "font.size": 10, "axes.edgecolor": GRID,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titlelocation": "left", "legend.frameon": False,
    "lines.linewidth": 2, "axes.axisbelow": True,
})
SCOL = {"base": BLUE, "upside": AQUA, "downside": ORANGE}
def save(fig, name):
    fig.tight_layout(); fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
money = lambda v: f"${v / 1e6:,.1f}M"
""")

md(r"""
## 1. The problem, and why ECL exists

Before 2018, banks set aside provisions only once a loss was *incurred*: a borrower had missed payments or a house had been repossessed. In 2007–2008 this proved **too little, too late**. Banks knew house prices were falling and their borrowers were weakening, but the accounting rules did not let them provide until the defaults arrived.

The response was **expected-loss** accounting:
- **IFRS 9** (most of the world, 2018);
- **CECL** (US GAAP, 2020–2023).

A bank must provide for losses it *expects*, using forward-looking information, from the day it makes a loan. The two standards differ in one important way:

| | IFRS 9 | CECL |
|---|---|---|
| Performing, no significant deterioration (Stage 1) | 12-month ECL | lifetime ECL |
| Significant increase in credit risk (Stage 2) | lifetime ECL | lifetime ECL |
| Credit-impaired (Stage 3) | lifetime ECL (PD = 1) | lifetime ECL |
| Discounting | at the effective interest rate | allowed, not required |
| Forward-looking scenarios | probability-weighted, required | "reasonable and supportable" forecast, then reversion |

The ECL model turns the Phase 3 PD, LGD and EAD into this provision, loan by loan.
""")

md(r"""
## 2. Assumptions

Each assumption is set in `config.yaml` under `ecl:` and stated openly.

1. **Reporting date: 31 December 2019.** The book is every 2005–2012 loan still open: 71,750 performing and 766 in default. 2020 outcomes are known, so the result can be backtested.
2. **PD: the Phase 3 logit, with the approved P2 calibration.** For 2011+ vintages the log-odds are shifted so the average PD matches 2011–16 experience.
3. **Lifetime PD: the same model re-applied each year.**
   - *Year 1:* uses the loan's actual inputs today, including any lateness. The model's macro inputs are the past year's changes, so year-1 PD is already known.
   - *From year 2:* the loan is aged, its balance amortised, its house price moved by the scenario, and the scenario's previous-year unemployment and house-price changes are used. **Survivors are assumed current** (no late payments).
4. **Prepayment: a constant 15% a year among surviving loans.** This is the 2011–18 average of the post-crisis book. A loan that prepays can no longer default; sensitivity is run at 8% and 25%.
5. **EAD:** the scheduled balance at the start of each year (Phase 3).
6. **LGD:** the Phase 3 model at the default date, with LTV and house-price change following the scenario.
7. **Scenarios (national, applied to every state).** Weights are an assumption:
   - **Base (60%):** the 1991–2018 average change.
   - **Upside (20%):** the favourable quartile.
   - **Downside (20%):** the actual 2008–2010 path.
   - Scenarios run for 3 years, then revert to the long-run average.
8. **Discounting:** at the loan's note rate (the effective interest rate proxy), from the middle of each year.
9. **Staging (indicative).** Stage 2 if any of these hold:
   - previously defaulted and now re-performing;
   - 30+ days late;
   - in forbearance;
   - ever modified;
   - 12-month PD at least 2× its value at initial recognition **and** at least 0.5 pp higher.

   Initial recognition is proxied by the loan's first year-end snapshot. Stage 3 means in default at the reporting date.
""")
code(r"""
run = json.loads((OUT / "ecl_run.json").read_text())
pd.Series(run).to_frame("value")
""")

md(r"""
## 3. Intuition

Take a loan of $100,000 with a 2% chance of default this year and a 20% loss if it does. Its expected loss this year is 2% × 20% × $100,000 = **$400**. That is the 12-month ECL, before discounting.

Over its **lifetime**, the loan can default in year 1, 2, 3 and so on, but only if it is still there:
- it did not default earlier;
- it did not prepay (refinance or sell).

So each year's PD is multiplied by the chance of surviving to that year. The further away the year, the smaller the chance of still being around, and the more the loss is discounted.

**Scenarios.** Losses are not linear in the economy: a bad year hurts more than a good year helps. Averaging the ECL across scenarios therefore gives *more* than the ECL of the average scenario. This is why the standards ask for probability-weighted ECL.
""")

md(r"""
## 4. Derivation

For loan $i$ and year $k = 1, \dots, T_i$ (to contractual maturity):

**Survival.** It has neither defaulted nor prepaid by the end of year $k$:
$$S_0 = 1, \qquad S_k = S_{k-1}\,(1 - PD_k)\,(1 - c),$$
with $c$ the annual prepayment rate. Default is applied before prepayment within a year.

**Marginal default probability.** It defaults *in* year $k$, as seen today:
$$m_k = S_{k-1}\, PD_k, \qquad \text{lifetime PD} = \sum_k m_k \le 1.$$

**Discount factor** at the note rate $r$ (% a year), from mid-year:
$$DF_k = (1 + r/1200)^{-(12k - 6)}.$$

**ECL:**
$$\text{ECL}^{12m} = m_1\, LGD_1\, EAD_1\, DF_1, \qquad \text{ECL}^{life} = \sum_{k=1}^{T} m_k\, LGD_k\, EAD_k\, DF_k.$$

**Scenario weighting:**
$$\text{ECL} = \sum_s w_s\, \text{ECL}_s, \qquad \sum_s w_s = 1.$$

**Staging:**
$$\text{ECL}^{IFRS 9} = \begin{cases}\text{ECL}^{12m} & \text{Stage 1}\\ \text{ECL}^{life} & \text{Stage 2}\\ LGD \times EAD & \text{Stage 3 (already in default: } PD = 1)\end{cases} \qquad \text{ECL}^{CECL} = \text{ECL}^{life} \text{ for every loan.}$$

**Calibration (P2).** Find the shift $\delta$ with
$$\frac{1}{n}\sum_i \Lambda\big(\text{logit}(p_i) + \delta\big) = \bar y,$$
solved numerically. Every loan's log-odds move by the same $\delta$, so the *ranking* is unchanged and only the level moves.
""")

md(r"""
## 5. Every variable

| Symbol | Meaning | Where it comes from |
|---|---|---|
| $PD_k$ | probability of default in year $k$ if still on the book | Phase 3 logit, re-applied (§2 point 3), P2-calibrated for 2011+ vintages |
| $c$ | annual prepayment rate | 15% (`ecl.prepayment_rate`) |
| $S_k$, $m_k$ | survival, marginal default probability | §4 |
| $LGD_k$ | economic LGD if default happens in year $k$ | Phase 3 fractional logit; LTV from the scheduled balance and the scenario's house prices |
| $EAD_k$ | scheduled balance at the start of year $k$ | annuity schedule (Phase 3) |
| $r$ | note rate, % a year (effective interest rate proxy) | performance file |
| $DF_k$ | discount factor to the reporting date | §4 |
| $w_s$ | scenario weight | base 0.6, upside 0.2, downside 0.2 |
| $T$ | years to contractual maturity | remaining months ÷ 12, rounded up, at most 30 |
| $\delta$ | P2 calibration shift | fitted on 2011–16 snapshots of the 2011–12 vintages |
""")
code(r"""
sc = pd.read_csv(OUT / "scenarios.csv")
sc.pivot(index="year", columns="scenario", values=["ur_chg", "hpi_chg"]).round(4)
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
lr = run["long_run"]
for name in ["base", "upside", "downside"]:
    ur, hp = ecl.path_for(sc, name, lr, 6)
    axes[0].plot(range(1, 7), ur, "o-", color=SCOL[name], label=name, ms=4)
    axes[1].plot(range(1, 7), hp, "o-", color=SCOL[name], label=name, ms=4)
axes[0].set_title("Unemployment, change over the year (pp)"); axes[1].set_title("House prices, change over the year")
axes[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
for ax in axes:
    ax.axvspan(3.5, 6.3, color=GRID, alpha=0.5, lw=0); ax.set_xlabel("projection year"); ax.axhline(0, color=INK2, lw=0.8)
axes[0].text(3.6, axes[0].get_ylim()[1] * 0.9, "long-run average", color=INK2, fontsize=8.5)
axes[0].legend(loc="center left")
save(fig, "scenarios")
""")
md(r"""
The downside is the national path actually seen in 2008–2010: unemployment +2.3 and +2.6 points, house prices −7.2% and −5.2%. It is a historical, not a hypothetical, severity. National averages hide the worst states (California, Nevada and Florida fell far more), so applying one national path to every state *understates* a 2008-type shock for loans there. Phase 8 can run state-level stresses.
""")

md(r"""
## 6. Manual example

### 6.1 Two borrowers by hand

**SYNTHETIC: illustrative numbers, not data.** The same numbers are used in the unit test `test_hand_example_matches_engine`.

| | Year 1 | Year 2 | Year 3 |
|---|---|---|---|
| **A** PD / LGD / EAD | 2% / 20% / 100,000 | 3% / 25% / 95,000 | 4% / 30% / 90,000 |
| **B** PD / LGD / EAD | 10% / 40% / 50,000 | 8% / 40% / 48,000 | 6% / 40% / 46,000 |

Note rates: A 6%, B 12%. Prepayment 10% a year. Three years to maturity.

**Borrower A, step by step.**
- **Year 1.** $S_0 = 1$, so $m_1 = 0.02$. $DF_1 = 1.005^{-6} = 0.970518$. ECL = 0.02 × 0.20 × 100,000 × 0.970518 = **388.21**.
- **Survival.** $S_1 = 1 × 0.98 × 0.90 = 0.882$.
- **Year 2.** $m_2 = 0.882 × 0.03 = 0.02646$. $DF_2 = 1.005^{-18} = 0.914136$. ECL = 0.02646 × 0.25 × 95,000 × 0.914136 = **574.47**.
- **Survival.** $S_2 = 0.882 × 0.97 × 0.90 = 0.76999$.
- **Year 3.** $m_3 = 0.76999 × 0.04 = 0.03080$. $DF_3 = 1.005^{-30} = 0.861030$. ECL = 0.03080 × 0.30 × 90,000 × 0.861030 = **716.02**.

**Totals for A:** 12-month ECL **388.21**; lifetime ECL **1,678.69**; lifetime PD 0.02 + 0.02646 + 0.03080 = **7.73%**, not 2% + 3% + 4% = 9%, because of survival.

The engine reproduces this for both borrowers:
""")
code(r"""
from tests.test_ecl import HAND
df = ecl.discount_factors(HAND["rate"], 3)
r = ecl.ecl_paths(HAND["pd"], HAND["lgd"], HAND["ead"], df, HAND["prepay"])
rows = []
for i, b in enumerate("AB"):
    for k in range(3):
        rows.append({"borrower": b, "year": k + 1, "PD": HAND["pd"][i, k],
                     "survival at start": r["marginal"][i, k] / HAND["pd"][i, k], "marginal PD": r["marginal"][i, k],
                     "LGD": HAND["lgd"][i, k], "EAD": HAND["ead"][i, k], "DF": df[i, k], "ECL": r["ecl_year"][i, k]})
t = pd.DataFrame(rows)
display(t.round(6))
pd.DataFrame({"12-month ECL": r["ecl_12m"], "lifetime ECL": r["ecl_life"], "lifetime PD": r["pd_life"]},
             index=["A", "B"]).round(4)
""")
md(r"""
**Reading it.** Borrower B is riskier, so most of its lifetime ECL falls in year 1. By year 3 only 57% of B's loans are still around. Its higher rate also discounts later years harder. If A were in Stage 1 and B in Stage 2, the IFRS 9 provision would be 388.21 + 3,473.57 = **3,861.78**. Under CECL it would be 1,678.69 + 3,473.57 = **5,152.26**.

### 6.2 Three real loans, every year

`ecl.py` saves every projection year (base scenario) for three real loans:
- a typical Stage 1 loan (median balance);
- a Stage 2 loan that was 30 days late in December 2019;
- a Stage 2 loan that had defaulted earlier and was paying again.

The test `test_manual_paths_rebuild_lifetime_ecl` checks that each row equals $m_k \times LGD_k \times EAD_k \times DF_k$, and that the rows add to the loan's lifetime ECL.
""")
code(r"""
m = pd.read_csv(OUT / "ecl_manual_paths.csv")
m["m x LGD x EAD x DF"] = m["marginal_pd"] * m["lgd"] * m["ead"] * m["discount_factor"]
display(m[m["year"] <= 4].round(5))
loans = pd.read_parquet(OUT / "ecl_loans.parquet").set_index("loan_id")
g = m.groupby("loan_id").agg(years=("year", "size"), lifetime_pd=("marginal_pd", "sum"), sum_of_years=("ecl", "sum"))
g = g.join(loans[["stage", "stage_reason", "dlq", "pd_initial", "pd12", "ead", "ecl_12m_base", "ecl_life_base",
                  "ecl_12m", "ecl_life", "ifrs9_ecl"]])
g.T
""")
md(r"""
**Reading the three loans.**

- **Stage 1 (F12Q40419884).** A $100k, 2012 loan with a 12-month PD of 0.10% and an LGD of about 8%: low LTV after years of house-price growth.
  - Its 12-month ECL is about $8 (base) and $9 weighted.
  - Over its 23 remaining years the lifetime ECL is about $32 (base), with a lifetime PD of 0.59%.
  - Stage 1 carries only the 12-month figure.
- **Stage 2, 30 days late (F05Q10024404).** Its 12-month PD is 6.1%, about thirty times its PD at initial recognition (0.2%). Almost all of its lifetime ECL ($550 base) falls in year 1.
  - From year 2 the projection assumes it is current, so the PD drops to 0.3%. That is the **year-2 cliff** (limitation §9.1).
- **Stage 2, re-performing (F05Q10002661).** It defaulted years ago and is paying again. Its PD of 0.5% looks low, and the backtest (§8.6) shows that for this group the model **under-predicts** re-default.
""")

md(r"""
## 7. Python implementation, and what each block does
""")
code(r"""
print(inspect.getsource(ecl.ecl_paths))
print(inspect.getsource(ecl.calibrate_intercept))
print(inspect.getsource(ecl.stage))
""")
md(r"""
- **`ecl_paths`** is §4 in array form: rows are loans, columns are years. `cumprod` builds the survival curve; the `alive` mask stops each loan at its maturity. It returns the year-by-year ECL and its sums. All the arithmetic lives here, and it is unit-tested against the plain loop in §6.1.
- **`calibrate_intercept`** solves the P2 equation with a bracketing root-finder (Brent's method).
- **`project`** builds the PD, LGD and EAD paths for every loan under one macro path:
  1. ages the loan;
  2. amortises the balance (`scheduled_balance`);
  3. moves the house value by the scenario and recomputes LTV;
  4. feeds those into `pd_model.logit_design` and `lgd_model.design`.
- **`stage`** applies the indicative staging rules in priority order and records the first reason that applies.
- **`src/data/reporting_snapshot.py`** handles loans that defaulted *before* the reporting date and are still on the book. The PD table drops a loan after its first default (approved A1), so this pass reads their December 2019 status straight from the raw monthly files. Of 4,844 such loans:
  - **766** were still in default: Stage 3;
  - **4,078** were paying again: re-performing, Stage 2.

  Without this pass, the first version of the engine put all 4,844 in Stage 3, overstating ECL about sevenfold.
- **`main()`**:
  1. calibrates;
  2. loads the book;
  3. stages it;
  4. projects four macro paths: three scenarios plus the weighted-average path, for comparison;
  5. weights, sums, runs the prepayment sensitivity and the backtest;
  6. saves everything.
""")

md(r"""
## 8. Interpretation

### 8.1 The P2 calibration
""")
code(r"""
cal = json.loads((OUT / "pd_calibration.json").read_text())
by = pd.read_csv(OUT / "pd_calibration_by_year.csv")
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.axvspan(2010.5, 2016.5, color=GRID, alpha=0.6, lw=0)
ax.text(2010.7, 0.0098, "fitted on these years", color=INK2, fontsize=8.5)
ax.plot(by["snap_year"], by["observed"], "o-", color=INK, lw=1.5, ms=4, label="Observed")
ax.plot(by["snap_year"], by["p_logit"], color=BLUE, ls="--", lw=1.5, label="Phase 3 logit")
ax.plot(by["snap_year"], by["p_calibrated"], color=BLUE, label="Calibrated (P2)")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1%}")); ax.set_ylim(0, 0.0105)
ax.set_title("2011–12 vintages: 12-month default rate by snapshot year"); ax.legend(loc="upper right")
ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
save(fig, "pd_calibration")
pd.DataFrame({k: cal[k] for k in ("fit", "check")}).T
""")
md(r"""
**Reading it.** The shift is δ = −0.66: the odds of default for 2011+ vintages are multiplied by 0.52.

- **Fit years (2011–16):** the average PD now matches by construction, 0.365%.
- **Check years (2017–24):** the calibrated model is about 17% low (0.244% vs 0.294%), against 50% high before. The year-by-year detail matters:
  - 2017–2019: close (0.22–0.27% vs 0.26–0.29%);
  - 2020: still too high (the forbearance year);
  - 2021–2024: too low.

  After 2020, house prices rose 18% in a single year, and the model reads that as near-zero risk. Defaults did not fall that far.

For a December 2019 reporting date the calibration is fit for purpose: the 2020 backtest below shows 158 expected against 150 realised for Stage 1. It is not a permanent fix, and it should be re-estimated each year: a model-monitoring point for Phase 8.

### 8.2 The ECL by stage
""")
code(r"""
s = pd.read_csv(OUT / "ecl_summary.csv")
show = s.assign(ead=s["ead"].map(money), ecl=s["ecl"].map(money), coverage=s["coverage"].map(lambda v: f"{v:.3%}"))
show
""")
code(r"""
st = s.iloc[:3]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
labels = ["Stage 1", "Stage 2", "Stage 3"]
axes[0].bar(labels, st["ecl"] / 1e6, color=BLUE, width=0.55)
axes[1].bar(labels, st["coverage"] * 100, color=BLUE, width=0.55)
for i, (e, c) in enumerate(zip(st["ecl"], st["coverage"])):
    axes[0].text(i, e / 1e6 + 0.3, money(e), ha="center", fontsize=9, color=INK2)
    axes[1].text(i, c * 100 + 0.3, f"{c:.2%}", ha="center", fontsize=9, color=INK2)
axes[0].set_title("IFRS 9 ECL by stage ($M)"); axes[1].set_title("Coverage: ECL ÷ exposure (%)")
for ax in axes: ax.grid(axis="x", visible=False)
save(fig, "ecl_by_stage")
""")
md(r"""
**Reading it.** On $9.04B of exposure the IFRS 9 provision is **$34.6M, 0.38%**, but it is very unevenly spread:
- **Stage 1:** 91% of the loans, 0.03% coverage, $2.7M.
- **Stage 2:** 5,627 loans, 1.5% coverage, $12.2M.
- **Stage 3:** 747 loans in default, 16% coverage, $19.7M. That is 57% of the total from 1.4% of the exposure.

Stage 3 coverage is low by crisis standards. By 2019 house prices had recovered, so these loans' LTV averaged 57% and the model's LGD 17%.

Staging is the lever: moving a loan from Stage 1 to Stage 2 multiplies its provision several times. The staging reasons:
""")
code(r"""
pd.read_csv(OUT / "staging_reasons.csv")
""")
md(r"""
Most Stage 2 loans are there because they defaulted before and are now paying again (3,989), or are 30+ days late (726). Another 726 are there on the **PD-increase rule** alone: median 12-month PD 2.0% against 0.7% at initial recognition.

### 8.3 Scenarios, and why weighting matters
""")
code(r"""
bs = pd.read_csv(OUT / "ecl_by_scenario.csv")
bs.assign(**{c: bs[c].map(money) for c in ["ecl_12m_all", "ecl_lifetime_all", "ifrs9_performing"]})
""")
code(r"""
by_y = pd.read_csv(OUT / "ecl_by_year.csv")
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
for name in ["base", "upside", "downside"]:
    d = by_y[by_y["scenario"].eq(name) & by_y["year"].le(15)]
    axes[0].plot(d["year"], d["expected_defaults"], "o-", ms=3, color=SCOL[name], label=name)
    axes[1].plot(d["year"], d["ecl"] / 1e6, "o-", ms=3, color=SCOL[name], label=name)
axes[0].set_title("Expected defaults by projection year"); axes[1].set_title("ECL by projection year ($M, discounted)")
for ax in axes: ax.set_xlabel("projection year (1 = 2020)"); ax.set_ylim(0); ax.legend(loc="upper right")
save(fig, "ecl_term_structure")
""")
md(r"""
**Reading it.**

- **Year 1 is scenario-free for PD.** The model's macro inputs are the past year's changes, so the year-1 PD (0.69% on average) is the same in every scenario. The year-1 ECL still differs, $9.7M to $16.8M, because LGD at default follows that year's house prices.
- **The downside bites from year 2.** Expected defaults are 2.3–2.4 times the base for years 2–3, then fade back as the path reverts to the long-run average.
- **Lifetime ECL** ranges from $15.2M (upside) to $40.1M (downside), against $17.7M in the base.
- **Probability weighting:** 0.6 × base + 0.2 × upside + 0.2 × downside = **$21.7M**. Running the single *weighted-average* scenario gives only $19.8M.

The $1.9M gap (+9%) is the non-linearity from §3: losses rise faster in bad times than they fall in good times. This is why IFRS 9 requires probability-weighted ECL rather than the ECL of one central scenario.

### 8.4 IFRS 9 vs CECL (indicative)
""")
code(r"""
cmp = s.set_index("group").loc[["IFRS 9 total", "CECL (lifetime all, discounted)", "CECL (lifetime all, undiscounted)"]]
cmp.assign(ecl=cmp["ecl"].map(money), coverage=cmp["coverage"].map(lambda v: f"{v:.3%}"))[["ecl", "coverage"]]
""")
md(r"""
**Reading it.** CECL provides lifetime ECL for every loan, including Stage 1, so it comes to **$41.3M** (0.46%), 19% above IFRS 9's $34.6M. The whole difference is the Stage 1 book: lifetime ($9.4M) instead of 12-month ($2.7M) ECL. Not discounting, which CECL allows under loss-rate methods, adds another $2.1M.

This matches what US banks reported on adopting CECL: a day-one increase in mortgage reserves, largest for long-dated, low-risk loans.

### 8.5 Prepayment sensitivity
""")
code(r"""
ps = pd.read_csv(OUT / "ecl_prepayment_sensitivity.csv")
ps.assign(**{c: ps[c].map(money) for c in ["ecl_12m", "ecl_lifetime", "ifrs9_total"]})
""")
md(r"""
**Reading it.** Prepayment does not touch the 12-month ECL: year 1 is before any prepayment. It moves lifetime ECL a lot:
- **8% prepayment:** lifetime ECL $24.3M, lifetime PD 2.5%.
- **25% prepayment:** lifetime ECL $19.0M, lifetime PD 1.4%.

Loans that refinance away cannot default later. The IFRS 9 total moves only from $33.7M to $35.5M, because lifetime ECL matters only for Stage 2. The CECL total, which is lifetime for every loan, is much more sensitive. In a real bank the prepayment model is as important to CECL as the PD model.

### 8.6 Backtest: what happened in 2020
""")
code(r"""
bt = pd.read_csv(OUT / "ecl_backtest_pd.csv")
display(bt.round(1))
json.loads((OUT / "ecl_backtest_loss.json").read_text())
""")
md(r"""
**Defaults.**
- **Never-defaulted Stage 1:** 158 expected, 150 realised. Without P2 the model would have said 216.
- **Never-defaulted Stage 2:** 114 expected, 119 realised.
- **Re-performing loans: under-predicted.** 225 expected, 299 realised (+33%). The PD model was trained only on loans that had never defaulted, as approved under A1, so it does not know that a past default raises the risk of another. A decision for the review: an overlay or a separate re-default model.

**Losses.**
- **Expected:** the never-defaulted book's first-year expected loss (probability-weighted, undiscounted) is $5.0M.
- **Realised:** the 175 resolved 2020 defaults lost $1.7M. Another 94 are unresolved or were sold.
- **Why lower:** house prices rose 6% in 2020 and 18% in 2021, against a 3.5% base assumption, and many 2020 defaults were cured during the rally.

A full loss backtest needs the unresolved defaults to resolve, which is the same resolution bias as P3.
""")

md(r"""
## 9. Limitations

1. **Year-2 cliff.** From year 2 every survivor is assumed current, so a loan that is late today has a high year-1 PD and then a low one. This understates Stage 2 lifetime ECL. The fix is a transition (roll-rate) model for delinquency states, or carrying recent lateness forward with decay.
2. **Re-default of previously defaulted loans is under-predicted** by about a quarter: 225 expected against 299 realised in the backtest. The PD model has no "previously defaulted" input.
3. **Year-1 PD does not respond to scenarios.** The model uses lagged macro, which is consistent but means the near-term forward-looking effect enters only through LGD. IFRS 9 expects forward-looking information in 12-month ECL as well. A bank would add an overlay or re-specify the model with forecast macro.
4. **National scenarios applied to every state** understate regional crises.
5. **Constant prepayment.** Real prepayment depends on the rate incentive: 2020–21 refinancing reached about 24% a year, then collapsed when rates rose.
6. **Initial-recognition PD** is proxied by the first year-end snapshot, not the origination date.
7. **The calibration (P2) is not stable over time.** Right for 2017–19, too low after 2020. It needs annual re-estimation.
8. **Stage 3 LGD and EAD are measured at the reporting date** using today's LTV. Arrears, interest and costs since default are not added to EAD.
9. **Scenario weights (60/20/20) and severities are judgements.** Phase 8 tests sensitivity to them.
10. **No management overlays, no cure-to-Stage-1 probation rules, no compliance claim.**
""")

md(r"""
## 10. Banking applications

- **Financial statements.** ECL is the loan-loss allowance on the balance sheet. Changes in it hit profit every quarter, so the year-by-year term structure and the staging drive earnings volatility.
- **Stage migration analysis.** Moving loans between stages is the largest swing factor. Banks report migration matrices and the ECL impact of each staging rule.
- **Scenario governance.** Weights and severities are approved by a committee, and the non-linearity in §8.3 is why the downside weight matters so much.
- **CECL vs IFRS 9.** Banks reporting under both (US subsidiaries of foreign banks) reconcile the two. The difference sits almost entirely in Stage 1.
- **Capital.** Under Basel, expected loss is compared with provisions: a shortfall is deducted from capital. Phase 5 computes regulatory expected loss from the same PD and LGD.
- **Model validation (Phase 8).** The backtest, the calibration check and the prepayment sensitivity are the evidence a validator would ask for.
""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks" / "03b_ecl.ipynb"
nbf.write(nb, out)
print(out)
