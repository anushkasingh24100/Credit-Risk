"""Writes notebooks/03_lgd_ead_model.ipynb (then executed with nbconvert)."""
import nbformat as nbf
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# 03 · Loss given default (LGD) and exposure at default (EAD)

**Phase 3, models.** This notebook explains and checks the models fitted by:
- `python -m src.models.lgd_model`
- `python -m src.models.ead_model`

It refits nothing: every number is read from `data/outputs/phase3/`.

Together with notebook 02's PD these give the three ingredients of expected loss:
$$\text{ECL} = PD \times LGD \times EAD.$$

**Part A — LGD (fractional logit)**

| # | Point | Section |
|---|---|---|
| 1–2 | The real-world problem, and why the model exists | A1 |
| 3 | Assumptions | A2 |
| 4 | Intuition | A3 |
| 5 | Derivation | A4 |
| 6 | Every variable | A5 |
| 7 | Manual example | A6 |
| 8–9 | Python implementation, and what each block does | A7 |
| 10 | Interpretation | A8 |
| 11 | Limitations | A9 |
| 12 | Banking applications | A10 |

**Part B — EAD (outstanding balance)** covers the same twelve points, in sections B1–B10.
""")

code(r"""
import sys, pathlib, inspect, json
ROOT = pathlib.Path.cwd().parent if pathlib.Path.cwd().name == "notebooks" else pathlib.Path.cwd()
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.config import path
from src.models import lgd_model as lm, ead_model as em

PROC, OUT3 = path("processed"), path("outputs") / "phase3"
FIG = ROOT / "reports" / "figures" / "phase3"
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
pct = plt.FuncFormatter(lambda v, _: f"{v:.0%}")
def save(fig, name):
    fig.tight_layout(); fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
""")

# ============================== LGD ==========================================
md(r"""
# Part A · LGD

## A1. The problem, and why an LGD model exists

When a mortgage defaults, the bank does not lose the whole balance. It can:
- foreclose and sell the house;
- claim on mortgage insurance;
- or see the borrower catch up.

**LGD is the share of the exposure that is finally lost**, after recoveries and after the costs of getting them (legal fees, taxes, maintenance, time).

LGD varies enormously from loan to loan. A loan with 60% LTV in a rising market may lose nothing. An uninsured investor condo at 120% LTV in a falling market can lose well over half. A single average LGD would misprice both, so the model predicts each loan's expected LGD from what is known at default.

**Data (approved D6, A1, A4).**
- Every loan in the sample that defaulted and has since been resolved.
- **Losses:** credit-event exits with a published loss.
- **Cures:** loans that defaulted and later paid off in full, LGD = 0.
- **Excluded:** re-performing loan sales (16) and code 96. They have no loss figure, and treating them as zero would bias LGD down.
""")
code(r"""
pd.read_csv(OUT3 / "lgd_rows_used.csv")
""")

md(r"""
## A2. Assumptions

1. **Economic LGD is the target**, not accounting LGD. Money recovered months later is worth less, so recoveries are discounted at the loan's note rate (A4 below).
2. **The expected LGD follows a logistic curve in the inputs.** Only the *mean* is modelled. No shape is assumed for the spread around it, which is what makes the fractional logit robust.
3. **LGD lies in [0, 1].** A few values fall outside: a loss slightly above the balance from costs, or a small gain on sale. They are capped to [0, 1] *for fitting only*, and the counts are reported (approved A4).
4. **Resolved defaults represent all defaults.** This is the weakest assumption, discussed in A8.4: recent defaults that are still unresolved are missing from the data, and they are not a random subset.
5. **Inputs are measured at the default date.** House-price values come from the quarter before default, so there is no look-ahead.
""")
code(r"""
pd.read_csv(OUT3 / "lgd_capping.csv").set_index("capped")
""")

md(r"""
## A3. Intuition

The LGD of a mortgage is mostly about **equity at default**. If the house is worth more than the debt, the bank sells it and recovers in full, losing only costs and time. If it is worth less, the shortfall is lost, softened by mortgage insurance. So the key drivers are:
- the loan-to-value at the default date;
- the house-price trend;
- the insurance cover.

Then come the frictions: costs and how long foreclosure takes.

A straight line could predict an LGD below 0 or above 1. The **logistic curve** keeps every prediction strictly between 0 and 1, exactly as in the PD model. The only difference is that the outcome is a fraction rather than a 0/1 event.
""")

md(r"""
## A4. Derivation

**Economic LGD.** Let $L$ be the accounting LGD (loss ÷ EAD). The recovery share $R = 1 - L$ arrives $m$ months after default. Discounting at the note rate $r$ (% a year):
$$LGD_{econ} = 1 - \frac{1 - L}{(1 + r/1200)^{m}}.$$
Cures stay at 0: the borrower repaid in full with interest, so nothing was lost.

**Fractional logit (Papke & Wooldridge, 1996).** The model is for the mean:
$$E[LGD \mid x] = \Lambda(x^\top\beta) = \frac{1}{1 + e^{-x^\top\beta}}.$$
Estimate $\beta$ by maximising the *Bernoulli* quasi-log-likelihood, the PD formula with a fraction in place of 0/1:
$$Q(\beta) = \sum_i \big[\, y_i \ln \Lambda_i + (1-y_i)\ln(1-\Lambda_i) \,\big], \qquad y_i \in [0,1].$$
The first-order condition is the same as in the PD model, $\sum_i (y_i - \Lambda_i)\,x_i = 0$. It holds on average whenever the *mean* is right, whatever the true distribution of $y$. That is why the estimate is consistent without assuming, say, a beta distribution. Two consequences:
- **Robust (sandwich) standard errors.** The Bernoulli variance $\Lambda(1-\Lambda)$ is not the true variance of a fraction, so the usual standard errors would be wrong.
- **Fitted LGDs average exactly to the observed mean on training data**, because of the intercept: 36.56% both, below.

In code this is a GLM with a binomial family and logit link, fitted to a fraction with HC0 robust errors.
""")

md(r"""
## A5. Every variable
""")
code(r"""
pd.DataFrame({"term": list(lm.TERMS), "meaning": list(lm.TERMS.values())})
""")
md(r"""
- `ltv_default` re-values the house at the default date with the state house-price index: $LTV_{default} = 100 \times EAD \,/\, (\text{value at origination} \times HPI_{default}/HPI_{origination})$. The hinge at 100 lets the slope change once the borrower is underwater.
- `log_ead`: LGD is a *share*, and some costs are fixed (legal, maintenance), so they weigh more on a small loan.
- Region (base: Northeast) proxies foreclosure law. Most Northeastern states require a court process, which takes years, while much of the South and West allows faster non-judicial sale.
""")

md(r"""
## A6. Manual example: three real defaulted loans

`lgd_model.py` picks three real test-set loans at the 10th, 50th and 90th percentile of predicted LGD. Below, each prediction is rebuilt by hand from the coefficients, and the test `test_lgd_manual_examples_rebuild_by_hand` asserts the same arithmetic.

**First, the economic LGD of the loss loan, by hand.** Loan F07Q20448681 (Colorado):
- defaulted in December 2009 with $322,230.82 outstanding;
- accounting loss $48,697.85, so $L$ = 15.11%;
- resolved 24 months later; note rate 6.75%.
""")
code(r"""
L, m, r = 48_697.85 / 322_230.82, 24, 6.75
disc = (1 + r / 1200) ** m
print(f"accounting LGD          L = {L:.4%}")
print(f"discount factor (1 + {r}/1200)^{m} = {disc:.5f}")
print(f"economic LGD = 1 - (1 - L) / factor = 1 - {1 - L:.5f} / {disc:.5f} = {1 - (1 - L) / disc:.4%}")
print(f"src.models.lgd_model.economic_lgd -> {lm.economic_lgd(L, m, r):.4%}")
""")
md(r"""
Two years of waiting at 6.75% turn a 15.1% accounting loss into a 25.8% economic loss. Across all losses the average rises from 51.4% (accounting) to 56.7% (economic). Time to recovery is a real cost.

**Now the model's prediction for each loan, term by term:**
""")
code(r"""
ex = pd.read_csv(OUT3 / "lgd_manual_examples.csv")
co = pd.read_csv(OUT3 / "lgd_coefficients.csv").set_index("term")
names = [f"{r.loan_id} ({r.resolution})" for r in ex.itertuples()]
values = ex[co.index].T; values.columns = names
contrib = values.mul(co["coef"], axis=0)
hand = pd.concat({"value": values, "coef x value": contrib}, axis=1)
hand = hand[(values != 0).any(axis=1)]
hand.insert(0, "coef", co["coef"].reindex(hand.index))
display(hand.round(4))
z = contrib.sum()
pd.DataFrame({"z = sum": z, "LGD by hand = 1/(1+e^-z)": 1 / (1 + np.exp(-z)),
              "LGD from model": ex["lgd_hat"].to_numpy(), "actual (economic)": ex["target"].to_numpy()},
             index=names).round(6)
""")
md(r"""
**Reading the three loans.** The hand sums reproduce the model exactly. The comparison with what actually happened shows the model's nature: it predicts an **expected** LGD.

- **Colorado loss loan.** Predicted 15.5% because of the West region (−0.84), 25% MI and a relatively large balance. The actual economic LGD was 25.8%.
- **The two Midwest loans.** Predicted 35.9% and 59.4%: underwater at default (LTV 103–104%), falling house prices, and for the third a second home with cash-out. Both **cured** (actual 0). A predicted 59% means "roughly 40% chance of a cure, and a heavy loss otherwise". For any single loan the outcome is either 0 or a large loss, rarely the average. This is why loan-level R² is modest (A8.2) while portfolio averages are accurate.
""")

md(r"""
## A7. Python implementation, and what each block does
""")
code(r"""
print(inspect.getsource(lm.economic_lgd))
print(inspect.getsource(lm.fit_fractional_logit))
print(inspect.getsource(lm.predict_lgd))
""")
md(r"""
- **`economic_lgd`** is the discounting formula from A4, with cures held at 0.
- **`load()`**:
  1. reads the Phase 2 LGD table and keeps resolved development and out-of-time loans;
  2. looks up state house prices at origination and at default to build `ltv_default` and `hpi_chg_12m`;
  3. computes economic LGD;
  4. caps it to [0, 1] into `target`, recording which rows were capped.
- **`design()`** builds the model matrix: caps, the LTV hinge, and 0/1 flags.
- **`fit_fractional_logit`** is a statsmodels GLM: binomial family, logit link, a fractional *y*, `cov_type="HC0"` for sandwich standard errors.
- **`main()`**:
  1. drops rows missing an input (96, counted);
  2. splits development loans 70/30 by loan, with the same hash rule as the PD model;
  3. fits on train;
  4. writes coefficients, performance, decile calibration and calibration by default year.
""")

md(r"""
## A8. Interpretation

### A8.1 Coefficients
""")
code(r"""
co.reset_index()[["term", "coef", "robust_se", "p_value", "meaning"]].round(4)
""")
md(r"""
- **LTV at default.** The steepest driver below 100%: +0.038 per point, so 10 points more LTV multiplies the odds of loss by ≈1.46. Above 100% the extra slope is −0.032, leaving +0.006 per point. Deep negative equity adds little more. Above 100% the loss is increasingly absorbed by mortgage insurance, and many such loans are HARP refinances with better outcomes.
- **Mortgage insurance.** −0.024 per point of cover: 25% cover multiplies the odds by e^(−0.59) ≈ 0.55.
- **Loan size.** Doubling the balance multiplies the odds by 2^(−0.60) ≈ 0.66. Fixed costs weigh less on large loans.
- **House-price change.** −4.7: a 10% fall over the year before default multiplies the odds by ≈1.6.
- **Investor property** ×2.0, **manufactured housing** ×1.8, **condo** ×1.2. These are harder to sell and more often damaged.
- **Region.** West ×0.43 and South ×0.64 against the Northeast. This is the foreclosure-law effect: long judicial timelines mean carrying costs and, in economic LGD, more discounting.
- **FICO** is significant but tiny: credit score matters for *whether* a borrower defaults, much less for *how much* is lost.

### A8.2 Fit and calibration
""")
code(r"""
pd.read_csv(OUT3 / "lgd_performance.csv").round(4)
""")
code(r"""
sc = pd.read_parquet(OUT3 / "lgd_scored.parquet")
tr = sc[sc["part"].eq("train")]
fig, ax = plt.subplots(figsize=(7.5, 3.4))
ax.hist(tr["target"], bins=np.linspace(0, 1, 41), color=BLUE, edgecolor="white", linewidth=1)
ax.set_title("Economic LGD of resolved defaults (training loans)")
ax.set_xlabel("economic LGD (capped to 0–1)"); ax.set_ylabel("loans"); ax.xaxis.set_major_formatter(pct)
ax.annotate(f"cures: {(tr['target'] == 0).mean():.0%} of loans at exactly 0", (0.01, (tr["target"] == 0).sum()),
            xytext=(60, -10), textcoords="offset points", color=INK2, fontsize=9,
            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
save(fig, "lgd_distribution")
""")
md(r"""
**Reading it:** the distribution is **bimodal**:
- 36% of resolved defaults cured, at exactly 0;
- the losses spread widely around a mean of 57%;
- 5% sit at the cap of 1.

No single curve fits a two-humped shape loan by loan, so R² is 0.23 on both train and test, typical for published mortgage LGD models. What matters for ECL is that the **averages** are right, and for that the decile chart is the test.
""")
code(r"""
cb = pd.read_csv(OUT3 / "lgd_calibration_bands.csv")
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4), sharey=True)
for ax, part, title in zip(axes, ["test", "out_of_time"], ["Test", "Out-of-time"]):
    d = cb[cb["part"].eq(part)]
    ax.plot([0, 0.8], [0, 0.8], color=INK2, lw=1, ls="--")
    ax.plot(d["predicted"], d["observed"], "o-", color=BLUE, ms=6, lw=1.2, markeredgecolor="white", markeredgewidth=1)
    ax.set_xlim(0, 0.8); ax.set_ylim(0, 0.8)
    ax.xaxis.set_major_formatter(pct); ax.yaxis.set_major_formatter(pct)
    ax.set_title(f"{title}: by decile of predicted LGD"); ax.set_xlabel("mean predicted LGD")
axes[0].set_ylabel("mean observed economic LGD")
save(fig, "lgd_calibration_bands")
""")
md(r"""
**Reading it:** on the test set every decile sits on the diagonal, from about 10% in the lowest band to 68% in the highest. The model ranks loans well and gets the level right: mean 36.9% predicted against 37.2% observed.

Out of time, the shape holds but the points sit **below** the diagonal in the middle and lower bands. Overall the model predicts 22.1% against 18.9% observed, an over-prediction by a factor of 1.17. Two reasons, explained next: more cures, and resolution bias.

### A8.3 By default year, and the resolution-bias problem
""")
code(r"""
by = pd.read_csv(OUT3 / "lgd_by_default_year.csv")
lg = pd.read_parquet(PROC / "lgd.parquet", columns=["default_month", "resolution", "sample"])
lg = lg[lg["sample"].astype(str).isin(["development", "out_of_time"])]
lg["default_year"] = (lg["default_month"] // 100).astype(int)
unres = lg.groupby("default_year")["resolution"].apply(lambda r: (r.astype(str) == "unresolved").mean())

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
d = by[by["default_year"] <= 2024]
axes[0].plot(d["default_year"], d["observed"], "o-", color=INK, lw=1.5, ms=4, label="Observed")
axes[0].plot(d["default_year"], d["predicted"], color=BLUE, label="Predicted")
axes[0].plot(d["default_year"], d["cure_share"], color=AQUA, lw=1.5, ls="--", label="Share cured")
axes[0].set_title("LGD by year of default (2005–2024)"); axes[0].yaxis.set_major_formatter(pct)
axes[0].set_ylim(0, 1); axes[0].legend(loc="upper center")
axes[1].bar(unres.index, unres.values, color=ORANGE, width=0.7)
axes[1].set_title("Defaults still unresolved at June 2026"); axes[1].yaxis.set_major_formatter(pct)
axes[1].set_ylim(0, 1); axes[1].grid(axis="x", visible=False)
for ax in axes: ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
save(fig, "lgd_by_default_year")
by.round(3)
""")
md(r"""
**Reading it.**

**The crisis.** Defaults in 2008–2009 had the highest LGDs: 49% and 43% observed. Few cured (21–31%), and house prices were falling. As prices recovered after 2012, more defaults cured and LGD fell steadily, to about 10% by 2020. The model follows the trend because house-price change and LTV at default are in it.

**Resolution bias (right panel).** A default only enters the LGD data once it is resolved. For defaults up to 2017 fewer than 8% are still open. That rises to 12% in 2018, 51% in 2024 and 91% in 2026. The defaults resolved so far are the quick ones, and the slow ones still open are more likely to be heading to foreclosure. The 2025–26 rows are therefore all cures (observed LGD 0), and the observed LGD for recent years is **biased down**.

Part of the out-of-time "over-prediction" is therefore not a model error. **This needs a decision at the Phase 3 review.** Options:
1. Evaluate and report LGD only for default years with < 10% unresolved, up to 2017.
2. Keep all years and caveat them.
3. Model time-to-resolution explicitly.

Option 1 is recommended.
""")

md(r"""
## A9. Limitations

1. **Bimodal outcome, one curve.** The fractional logit predicts the mean well but cannot represent "cure or heavy loss". A **two-stage model** (P(cure) × severity given loss) is the standard refinement, and it would also separate the cure and severity drivers.
2. **Resolution bias** in recent default years (A8.3).
3. **Re-performing loan sales (code 16) are excluded.** They are a large group: 852 of the 2009 defaults. Their true economics are unknown, so LGD is measured on the rest.
4. **Accounting losses are Freddie Mac's own.** They already include mortgage-insurance recoveries, and a different holder would see different costs.
5. **Discounting at the note rate** is one convention. A funding rate or a risk-adjusted rate would give different economic LGDs.
6. **Downturn LGD.** Basel requires an LGD that reflects a downturn. That is the 2008–2009 level (43–49%), well above the long-run average (37%). The model can produce it by plugging in crisis house prices, but this is not done here.
""")

md(r"""
## A10. Banking applications

- **ECL.** LGD multiplies PD × EAD in every IFRS 9 and CECL provision.
- **Basel IRB (advanced).** Banks estimate their own *downturn* LGD per segment. Under foundation IRB a fixed supervisory value is used instead.
- **Pricing and collateral policy.** LTV, mortgage-insurance and property-type effects quantify how much each protects the lender.
- **Collections strategy.** The predicted LGD of a defaulted loan helps choose between modification, short sale and foreclosure.
- **Stress testing.** A house-price shock raises both PD and LGD. This **PD–LGD correlation** makes losses in a crisis worse than PD alone suggests, and it is used in Phase 7–8.
""")

# ============================== EAD ==========================================
md(r"""
# Part B · EAD

## B1. The problem, and why the model is simple

EAD is the amount the bank is owed at the moment of default. For a credit card or a credit line it is hard to predict, because borrowers draw on unused limits as they get into trouble, and a *credit conversion factor* (CCF) has to be modelled. **A mortgage has no unused limit.** It is fully drawn on day one and can only go down as principal is repaid. So, as the spec says, there is no CCF to model:
$$EAD(t) = \text{outstanding balance at } t, \text{ floored at } 0.$$

The work is to **check** that this is right and to know its bias.
""")

md(r"""
## B2. Assumptions

1. The balance cannot rise before default. Exception: a modification can add arrears to the balance. The check below measures how often this happens.
2. Before default the borrower may keep paying for a while, so the balance falls. Using today's balance is then **slightly conservative**, which is the intended direction.
3. Where the default *is* the exit (a short sale or foreclosure in the same month), the balance field is already 0. The realised EAD is then the balance removed at exit, the same rule as the LGD table.
""")

md(r"""
## B3. Intuition and B4. Derivation (the annuity schedule)

A fixed-rate mortgage is an annuity. With balance $B$, monthly rate $i = r/1200$ and $n$ payments left, the level payment $P$ makes the present value of the payments equal the balance:
$$B = P\sum_{k=1}^{n}(1+i)^{-k} = P\,\frac{1-(1+i)^{-n}}{i} \;\Rightarrow\; P = \frac{B\,i}{1-(1+i)^{-n}}.$$
After $k$ payments the balance is what was owed, grown at the loan rate, minus the payments, grown the same way:
$$B_k = B(1+i)^k - P\,\frac{(1+i)^k - 1}{i}.$$
(At $i = 0$: $P = B/n$ and $B_k = B - kP$.)

**Intuition.** A borrower who keeps paying for $k$ months reaches default with $B_k$. A borrower who stops at once stays at $B$. The true EAD sits between the *scheduled* balance and *today's* balance. Today's balance is the conservative end, which is the EAD model. The schedule is still needed: lifetime ECL projects exposures many years ahead.

## B5. Variables

| Symbol | Meaning | Column |
|---|---|---|
| $B$ | current unpaid principal balance at the snapshot | `current_upb` |
| $r$ | current note rate, % a year | `current_rate` |
| $n$ | months to maturity | `remaining_months` |
| $k$ | months from snapshot to default | `months_to_default` |
| $EAD_{realised}$ | balance in the default month, or the balance removed at exit if that is 0 | `ead_realised` |
""")

md(r"""
## B6. Manual example: three real borrowers

Three real development loans that were **current** at a December snapshot and defaulted 3, 7 and 11 months later. For each: the scheduled payment and balance by hand, against today's balance and what was actually owed at default.
""")
code(r"""
e = pd.read_parquet(OUT3 / "ead_scored.parquet")
cand = e[e["sample"].astype(str).eq("development") & e["dlq"].eq(0) & e["remaining_months"].notna()
         & (e["upb_at_default"] > 0)].sort_values(["loan_id", "period"])
three = pd.concat([cand[cand["months_to_default"].eq(k)].head(1) for k in (3, 7, 11)])
rows = []
for r in three.itertuples():
    B, i, n, k = r.current_upb, r.current_rate / 1200, r.remaining_months, r.months_to_default
    P = B * i / (1 - (1 + i) ** -n)                           # level payment
    Bk = B * (1 + i) ** k - P * ((1 + i) ** k - 1) / i        # balance after k payments
    rows.append({"loan": f"{r.loan_id} ({r.period})", "B today": B, "rate %": r.current_rate, "n left": n,
                 "k to default": k, "payment P (hand)": P, "scheduled B_k (hand)": Bk,
                 "B_k (code)": em.scheduled_balance(B, r.current_rate, n, k).item(),
                 "realised EAD": r.ead_realised, "realised / B today": r.ead_realised / B})
pd.DataFrame(rows).set_index("loan").round(4)
""")
md(r"""
**Reading the three loans:**

- **First loan.** Defaulted 3 months after a clean December. The realised EAD equals today's balance exactly: the borrower stopped paying straight away and the balance froze.
- **Second and third loans.** Kept paying for a few months, so the realised EAD sits **between** the scheduled balance and today's balance. The balance falls until payments stop, then freezes for the months it takes to reach 90 days past due.

In each case the hand calculation of $B_k$ matches `scheduled_balance` in the code, and `test_annuity_payment_and_balance_hand_values` checks the textbook case: 100,000 at 6% over 30 years gives a payment of 599.55, and 98,772 left after one year.
""")

md(r"""
## B7. Python implementation, and what each block does
""")
code(r"""
print(inspect.getsource(em.ead))
print(inspect.getsource(em.scheduled_payment))
print(inspect.getsource(em.scheduled_balance))
""")
md(r"""
- **`ead`** is the whole EAD model: the balance, floored at 0.
- **`scheduled_payment` / `scheduled_balance`** are the annuity formulas from B4, with the zero-rate case handled. Two guards:
  - a loan already at or past maturity ($n \le 0$) has no schedule left, so its balance is returned unchanged;
  - $k$ is capped at $n$, so a balance can never go negative.
  Both were added after the check found loans past maturity giving meaningless ratios.
- **`main()`** takes every PD-table row that defaulted within 12 months, attaches the realised EAD, and compares it with today's balance and with the schedule, overall and by group.

The schedule is skipped for **2 development rows** whose remaining term is blank in the raw file. They are counted, not filled in.
""")

md(r"""
## B8. Interpretation
""")
code(r"""
s = pd.read_csv(OUT3 / "ead_ratio_summary.csv")
s.round(4)
""")
code(r"""
d = e[e["sample"].astype(str).eq("development")]
ratio = (d["ead_realised"] / d["ead_model"]).clip(0.90, 1.05)
fig, ax = plt.subplots(figsize=(7.5, 3.4))
ax.hist(ratio, bins=np.linspace(0.90, 1.05, 61), color=BLUE, edgecolor="white", linewidth=0.6)
ax.axvline(1.0, color=INK2, lw=1, ls="--")
ax.set_title("Realised EAD ÷ balance at the snapshot (development, defaults within 12 months)")
ax.set_xlabel("ratio (values outside 0.90–1.05 are shown at the edge bins)"); ax.set_ylabel("loans")
save(fig, "ead_ratio")
fs = json.loads((OUT3 / "ead_fit_stats.json").read_text())
pd.DataFrame({k: {"R2 balance": v["balance"]["r2"], "R2 scheduled": v["scheduled"]["r2"],
                  "rows without remaining term": v["rows_without_remaining_term"],
                  "exit-month defaults using removal balance": v["zero_balance_default_rows_using_removal_upb"]}
              for k, v in fs.items()}).round(4)
""")
md(r"""
**Reading it.** Across 27,457 development defaults:
- **Today's balance vs realised EAD.** Realised EAD is 99.3% of today's balance in total, and the median ratio is 0.994. Only 0.7% of loans owed *more* at default than at the snapshot (modifications adding arrears, or the odd fee).
- **The schedule.** It slightly *under*-states EAD (total ratio 1.003), because most borrowers stop paying before the schedule says they would have repaid that much.
- **Out of time.** The same picture: 99.1% and 1.006.

So today's balance over-states EAD by about 0.7%. It is a small, conservative bias, and the spec's choice is confirmed. The balance and the schedule bracket the truth, and both have R² above 0.998.

Two data points behind these numbers:
- **617 development and 90 out-of-time defaults** were exit-month defaults (short sale or foreclosure in the same month), with balance 0 that month. The balance removed at exit was used. Before this fix, those loans showed a ratio of 0 and dragged the average down.
- The modified-loan group is small: 225 development rows.

## B9. Limitations

1. **Fixed-rate only.** The Freddie Mac sample is fixed-rate, so the schedule ignores rate resets.
2. **Prepayment is not in the EAD.** Partial prepayments lower the balance faster than the schedule. They belong in the lifetime-ECL survival curve, not in EAD.
3. **Unpaid interest, fees and advances** (taxes, insurance paid by the servicer) are not in the balance. Here they appear in the LGD instead, as part of the loss.
4. **Modification capitalisation** is visible only after the fact.

## B10. Banking applications

- **ECL.** EAD at each future date comes from the amortisation schedule. A lifetime ECL multiplies the marginal PD, the LGD and the scheduled EAD for each future year.
- **Basel IRB.** For mortgages EAD is the drawn balance; the CCF only matters for undrawn commitments, such as a HELOC.
- **Capital planning.** A book that amortises sheds exposure every year. The schedule quantifies how fast.
""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks" / "03_lgd_ead_model.ipynb"
nbf.write(nb, out)
print(out)
