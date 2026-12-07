"""Writes notebooks/02_pd_model.ipynb (then executed with nbconvert)."""
import nbformat as nbf
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# 02 · Probability of default (PD)

**Phase 3, models.** This notebook explains and checks the PD models fitted by `python -m src.models.pd_model`. It refits nothing: every number is read from `data/outputs/phase3/`.

The PD model follows the project's twelve-point layout:

| # | Point | Section |
|---|---|---|
| 1–2 | The real-world problem, and why the model exists | §1 |
| 3 | Assumptions | §2 |
| 4 | Intuition | §3 |
| 5 | Derivation | §4 |
| 6 | Every variable defined | §5 |
| 7 | Manual example with 3 real borrowers | §6 |
| 8–9 | Python implementation, and what each block does | §7 |
| 10 | Interpretation: coefficients, discrimination, calibration, stability | §8 |
| — | The XGBoost challenger and SHAP | §9 |
| 11 | Limitations | §10 |
| 12 | Banking applications | §11 |
""")

code(r"""
import sys, pathlib, inspect, json
ROOT = pathlib.Path.cwd().parent if pathlib.Path.cwd().name == "notebooks" else pathlib.Path.cwd()
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
from src.config import path
from src.models import pd_model as pm

OUT3 = path("outputs") / "phase3"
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
pct = plt.FuncFormatter(lambda v, _: f"{v:.1%}" if v < 0.1 else f"{v:.0%}")
def save(fig, name):
    fig.tight_layout(); fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
""")

md(r"""
## 1. The problem, and why a PD model exists

A bank holding a mortgage needs one number for each loan: **how likely is this borrower to stop paying within the next year?** That probability drives:

- **Expected loss** (ECL = PD × LGD × EAD), which IFRS 9 and CECL require as a provision.
- **Capital.** The Basel IRB formula takes the PD as its main input (Phase 5).
- **Pricing, limits and early-warning lists.**

A raw default rate ("2% of our loans default each year") is not enough. It is the same for every loan, and it cannot tell a 780-FICO borrower with 40% LTV from a 620-FICO borrower who is underwater and already 60 days late. The PD model turns each loan's characteristics into its own probability.

**Target (approved D3/D4).** For every loan performing on 31 December, did it default within the next 12 months? Default means 90+ days past due outside forbearance, or a credit-event exit. Prepayment is a competing exit, counted as "did not default".
""")

md(r"""
## 2. Assumptions

1. **Logistic link.** The log-odds of default are a straight-line (additive) function of the inputs. Curvature is added explicitly through caps and hinges (§5).
2. **Rows are independent given the inputs.** This is not quite true: snapshots of the same loan in successive years are related, and all loans share the economy. The split therefore keeps all rows of a loan together, and standard errors are treated as optimistic.
3. **The past relates to the future.** The model is fitted on 2005–2010 vintages, crisis years included. Out-of-time testing on 2011–2012 vintages checks how far that holds.
4. **Inputs are known at the snapshot date.** Unemployment is lagged one month and house prices one quarter, as published, so there is no look-ahead.
5. **Missing inputs are not filled in.** 10,153 rows (0.5%) lack a required input and are excluded and counted. DTI missing by design (HARP) gets its own indicator instead.
""")
code(r"""
pd.read_csv(OUT3 / "pd_rows_used.csv")
""")

md(r"""
## 3. Intuition

Think in **odds** rather than probabilities. A PD of 2% means odds of 2 : 98 ≈ 0.0204. Logistic regression says each input *multiplies* the odds by a fixed factor. If one more point of LTV multiplies the odds by 1.026, then 10 more points multiply them by 1.026¹⁰ ≈ 1.29.

Multiplying odds means adding on the log scale, so the model is a weighted sum:

$$z = \beta_0 + \beta_1 x_1 + \dots + \beta_k x_k \quad(\text{log-odds}), \qquad PD = \frac{1}{1 + e^{-z}}$$

The S-shaped function maps any z (−∞ to +∞) into (0, 1), so the PD can never leave its bounds. A loan that is safe on every count has a very negative z and a PD near 0. Each risk factor pushes z up.
""")

md(r"""
## 4. Derivation

**From odds to the formula.** Write $p$ for the PD and set the log-odds equal to the linear score:
$$\ln\frac{p}{1-p} = z \;\Rightarrow\; \frac{p}{1-p} = e^{z} \;\Rightarrow\; p = e^{z}(1-p) \;\Rightarrow\; p\,(1+e^{z}) = e^{z} \;\Rightarrow\; p = \frac{e^{z}}{1+e^{z}} = \frac{1}{1+e^{-z}}.$$

**Fitting (maximum likelihood).** Each row is a coin flip with its own probability $p_i$. The chance of seeing outcome $y_i \in \{0,1\}$ is $p_i^{y_i}(1-p_i)^{1-y_i}$. Choose $\beta$ to make the observed outcomes as likely as possible:
$$\ell(\beta) = \sum_i \big[\,y_i \ln p_i + (1-y_i)\ln(1-p_i)\,\big].$$

**Gradient.** Since $\partial p/\partial z = p(1-p)$, the derivative works out to a simple form:
$$\frac{\partial \ell}{\partial \beta} = \sum_i (y_i - p_i)\,x_i = X^\top(y - p).$$
At the optimum this is zero. A useful consequence: because the model has an intercept, **the fitted PDs average exactly to the observed default rate on the training data.** Training below shows mean PD 1.89% against a default rate of 1.89%.

**Newton's method.** The second derivative is $-X^\top W X$ with $W = \text{diag}\,p_i(1-p_i)$. Each step is
$$\beta_{new} = \beta + (X^\top W X)^{-1} X^\top (y - p).$$
The log-likelihood is concave, so there is a single maximum. Newton's method reached it in 10 steps. Standard errors come from $\sqrt{\text{diag}\,(X^\top W X)^{-1}}$.
""")

md(r"""
## 5. Every variable

Each term is the raw variable, capped, or a **hinge** $\max(x - k, 0)$. A hinge lets the slope change at a knot (for example LTV 80% and 120%) while every coefficient still reads in the variable's own units. The slope of log-odds in LTV is:
- $\beta_{ltv}$ below 80%;
- $\beta_{ltv} + \beta_{h80}$ from 80% to 120%;
- $\beta_{ltv} + \beta_{h80} + \beta_{h120}$ above 120%.
""")
code(r"""
pd.DataFrame({"term": list(pm.TERMS), "meaning": list(pm.TERMS.values())})
""")
md(r"""
Three design choices deserve a word:

- **rate_spread.** A borrower charged more than other borrowers starting the same month was judged riskier at the time, on information not in the file. Comparing with the *same month* removes the effect of market rates changing over 2005–2012.
- **ur_chg_12m, not the unemployment level.** The first fit used the level. With house-price change also in the model, the level came out **negative**: more unemployment, lower PD. That is confounding, not economics. The level and house-price change move together (correlation −0.59), and the level stays high after a recession, when the surviving loans are the stronger ones. The comparison below refits the model five ways on the same rows. The 12-month change has the expected sign, a lower AIC and a higher AUC. The level-plus-change version has the lowest AIC, but it keeps the wrong-signed level, which a stress test cannot use.
- **No channel variable.** "Third-party origination" exists only before 2008, so it would act as a vintage marker rather than a risk driver.
""")
code(r"""
pd.read_csv(OUT3 / "pd_macro_spec_comparison.csv").round(4)
""")

md(r"""
## 6. Manual example: three real borrowers

`pd_model.py` picks three **real** test-set loans that were current at their snapshot, at the 10th, 50th and 99th percentile of predicted PD. Below, each PD is rebuilt **by hand**: coefficient × value for every term, summed to z, then $1/(1+e^{-z})$. The test `test_pd_manual_examples_rebuild_by_hand` repeats this arithmetic and asserts it equals the model's output.
""")
code(r"""
ex = pd.read_csv(OUT3 / "pd_manual_examples.csv")
co = pd.read_csv(OUT3 / "pd_logit_coefficients.csv").set_index("term")
names = [f"{r.loan_id} ({r.period})" for r in ex.itertuples()]
values = ex[co.index].T
values.columns = names
contrib = values.mul(co["coef"], axis=0)                       # coefficient x value, term by term
hand = pd.concat({"value": values, "coef x value": contrib}, axis=1)
hand = hand[(values != 0).any(axis=1)]                          # hide terms that are 0 for all three
hand.insert(0, "coef", co["coef"].reindex(hand.index))
hand.round(4)
""")
code(r"""
z = contrib.sum()
summary = pd.DataFrame({"z = sum": z, "PD by hand = 1/(1+e^-z)": 1 / (1 + np.exp(-z)),
                        "PD from model": ex["p_logit"].to_numpy(), "defaulted in 12m": ex["default_12m"].to_numpy()},
                       index=names)
summary.round(6)
""")
md(r"""
**Reading the three loans:**

- **Low risk (0.14%).** A 2018 snapshot of a loan nine years old, now at 28% LTV, FICO 781, local house prices up 6%. The large negative intercept (−6.09) is only partly offset.
- **Middle (0.59%).** End of 2009: unemployment in the state up 4.6 points and house prices down 8.8%. Those two terms alone add 0.49 + 0.39 ≈ +0.87 to z, more than doubling the odds. Low LTV and good FICO keep the PD under 1%.
- **High (10.6%).** End of 2008: FICO 652 (vs 781 for the first loan: −0.0064 × 652 = −4.18 rather than −5.01), DTI 57, one late payment in the last year (+1.47, ×4.4 the odds), house prices falling. It is current, yet nearly 1 in 10 such loans default within a year. None of these three actually defaulted, which is the most likely outcome even for the third.
""")

md(r"""
## 7. Python implementation, and what each block does

The production code is in `src/models/pd_model.py`. The core is small; here are the three functions that matter.
""")
code(r"""
print(inspect.getsource(pm.logit_design))
print(inspect.getsource(pm.predict_pd))
print(inspect.getsource(pm.fit_logit))
""")
md(r"""
- **`logit_design`** turns a table of loans into the model matrix. It applies every cap and hinge from §5, sets DTI to 0 when it is not available (the separate `dti_missing` indicator then carries that level), and adds the 0/1 flags (`flags()`). It returns float32 to keep 2 million rows in memory.
- **`predict_pd`** is the formula from §3: a matrix product, then the logistic function. The manual example above is this function written out by hand.
- **`fit_logit`** maximises the log-likelihood with Newton's method (statsmodels `Logit`), exactly as derived in §4.
- **`main()`** does the rest:
  1. loads the PD table;
  2. drops rows missing a required input, and counts them;
  3. splits development loans 70/30 into train/test by a hash of the loan ID, so all snapshots of one loan land on the same side;
  4. fits on train;
  5. scores everything in 200k-row chunks;
  6. writes performance, calibration, PSI and the manual examples.
""")

md(r"""
## 8. Interpretation

### 8.1 Coefficients

Exponentiating a coefficient gives an odds ratio: how much one unit multiplies the odds.
""")
code(r"""
c = co.reset_index()[["term", "coef", "std_err", "p_value", "odds_ratio", "meaning"]]
c.round(4)
""")
md(r"""
**What the model learned.** Every main driver has the sign that credit logic expects:

- **FICO.** 100 points lower multiplies the odds by e^(0.64) ≈ 1.9.
- **Current LTV.** The slope steepens above 80% (0.0258 + 0.0086 per point) and flattens above 120%. The flattening is because loans above 120% are almost all HARP refinances (Phase 2), which were re-underwritten and perform better than their LTV suggests.
- **Recent delinquency.** The strongest effects: currently 60 days late multiplies the odds by ~30.
- **Macro.** Falling local house prices and rising unemployment both raise PD.
- **Single borrower (×1.6).** One income and no second earner to fall back on.

Small or insignificant terms (`ever_modified`, `occ_investor`, `prop_pud`, `first_time_buyer`) are kept. They were specified up front, and removing variables because their p-value is high inflates the remaining ones.

### 8.2 Discrimination: does the model rank risky loans first?

- **AUC** is the chance a random defaulter scores above a random non-defaulter.
- **Gini** = 2·AUC − 1.
- **KS** is the largest gap between the two cumulative score distributions.
""")
code(r"""
perf = pd.read_csv(OUT3 / "pd_performance.csv")
perf.pivot(index="part", columns="model", values=["auc", "gini", "ks", "mean_pd", "default_rate"]).round(4)
""")
code(r"""
sc = pd.read_parquet(OUT3 / "pd_scored.parquet", columns=["part", "default_12m", "p_logit", "p_xgb", "snap_year"])
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4), sharey=True)
for ax, part, title in zip(axes, ["test", "out_of_time"], ["Test (2005–10 vintages, held-out loans)", "Out-of-time (2011–12 vintages)"]):
    d = sc[sc["part"].eq(part)]
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--")
    for name, colr, lab in [("p_logit", BLUE, "Logistic"), ("p_xgb", ORANGE, "XGBoost")]:
        fpr, tpr, _ = roc_curve(d["default_12m"], d[name])
        keep = np.unique(np.linspace(0, len(fpr) - 1, 1500).astype(int))
        a = perf.query("part == @part and model == @name")["auc"].item()
        ax.plot(fpr[keep], tpr[keep], color=colr, label=f"{lab}  AUC {a:.3f}")
    ax.set_title(title); ax.set_xlabel("share of non-defaulters flagged"); ax.legend(loc="lower right")
axes[0].set_ylabel("share of defaulters caught")
save(fig, "pd_roc")
""")
md(r"""
**Reading it:** both models rank well. On the test set the logistic model has AUC 0.898 (Gini 0.80) and XGBoost 0.905. Out of time, the logistic model holds AUC 0.882, and XGBoost (0.904) generalises slightly better. Flagging the riskiest 10% of non-defaulters catches about 70% of defaulters. A Gini of 0.80 is high for a PD model. Most of it comes from delinquency in the last 12 months, which is information a behavioural (existing-customer) model legitimately has, unlike an application scorecard.

### 8.3 Calibration: are the PD *levels* right?

Ranking is not enough. ECL and capital use the PD level itself. Loans are sorted into 10 equal-count bands by predicted PD, and each band's average prediction is compared with its observed default rate.
""")
code(r"""
cb = pd.read_csv(OUT3 / "pd_calibration_bands.csv")
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4))
for ax, part, title in zip(axes, ["test", "out_of_time"], ["Test", "Out-of-time"]):
    lim = [1e-4, 0.2]
    ax.plot(lim, lim, color=INK2, lw=1, ls="--")
    for name, colr, lab in [("p_logit", BLUE, "Logistic"), ("p_xgb", ORANGE, "XGBoost")]:
        d = cb[(cb["part"] == part) & (cb["model"] == name)]
        ax.plot(d["predicted"], d["observed"], "o-", color=colr, ms=6, lw=1.2, label=lab,
                markeredgecolor="white", markeredgewidth=1)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.xaxis.set_major_formatter(pct); ax.yaxis.set_major_formatter(pct)
    ax.set_title(f"{title}: predicted vs observed, by PD decile"); ax.set_xlabel("mean predicted PD")
    ax.legend(loc="upper left")
axes[0].set_ylabel("observed default rate")
save(fig, "pd_calibration_bands")
cb.query("part == 'test' and model == 'p_logit'").round(4)
""")
md(r"""
**Reading it:** on the test set the logistic model is right on average (1.90% vs 1.90%), but it is **too steep at the bottom**. In the safest five deciles it predicts about 1.5–1.9 times the observed rate, for example 0.29% against 0.15% in band 3. XGBoost tracks the diagonal more closely. In absolute terms the gap is small: a few basis points of PD on the safest loans.

The binomial p-values reject in most bands. With 43,000 loans per band the test detects tiny differences, and it assumes defaults are independent, which they are not: loans in the same year share the economy. Phase 8 treats this properly, with a test that allows for default correlation.

Out of time, both models **over-predict across the board**: 0.58% predicted against 0.34% observed for the logistic model. The next chart shows why.
""")
code(r"""
by = pd.read_csv(OUT3 / "pd_calibration_by_year.csv")
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, part, title in zip(axes, ["test", "out_of_time"], ["Test, by snapshot year", "Out-of-time, by snapshot year"]):
    d = by[by["part"].eq(part)]
    ax.plot(d["snap_year"], d["observed"], "o-", color=INK, lw=1.5, ms=4, label="Observed")
    ax.plot(d["snap_year"], d["p_logit"], color=BLUE, label="Logistic")
    ax.plot(d["snap_year"], d["p_xgb"], color=ORANGE, label="XGBoost")
    ax.set_title(title); ax.yaxis.set_major_formatter(pct); ax.set_ylim(0)
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True)); ax.legend(loc="upper right")
axes[0].set_ylabel("12-month default rate")
save(fig, "pd_calibration_by_year")
""")
md(r"""
**Reading it.**

**Test set.** The model follows the crisis:
- from 0.4% in 2005 to a 4.1% peak in 2008, then back down;
- it is low in 2008 (3.2% vs 4.1%) and high in 2009 (3.7% vs 3.2%);
- that one-year lag is the cost of macro inputs that are, by design, already a month or a quarter old.

**Out of time.** Loans written in 2011–2012 default at 0.3–0.4% a year. Until 2019 the model says 0.4–0.8%. From 2021 the two agree. Those vintages were underwritten after the crisis, under the new ability-to-repay rules, so a loan with the same FICO, LTV and DTI was a better risk in 2012 than in 2006. The model cannot see underwriting standards, so it carries the 2005–10 risk level forward.

**2020 (both panels).** State unemployment rose 3.3 points over the year for the median loan (8.2 at most), and the model more than doubles the PD (0.99% vs 0.40% observed out of time). Defaults did not follow: forbearance let borrowers pause payments, and house prices rose.

**After 2021 (test panel).** The logistic model under-predicts the few 2005–10 loans still open (0.4–0.5% against 0.6–0.8%). These are long-surviving loans, a small and unusual group. XGBoost, with no fixed shape, stays closer.

This is the core finding for stress testing (Phase 8). An unemployment shock without forbearance support and without falling house prices is not what happened in 2020. The scenario design must say which world it assumes.

### 8.4 Stability (PSI)

The population stability index compares the PD distribution of two populations (< 0.10 stable, > 0.25 a major shift).
""")
code(r"""
fs = json.loads((OUT3 / "pd_fit_stats.json").read_text())
pd.Series({k: fs[k] for k in ["psi_train_vs_test_logit", "psi_train_vs_oot_logit", "pseudo_r2", "iterations"]}).round(4)
""")
md(r"""
**Reading it:** train and test are the same population (PSI ≈ 0), as a random split by loan should give. Out of time, PSI is 0.59, a major shift. It is real: the 2011–12 book has lower LTVs, higher FICOs and better house-price growth. A bank would treat a PSI this large as a trigger to **recalibrate**. The usual fix is to re-estimate the intercept, or a calibration curve, on recent data while keeping the ranking. That decision belongs in Phase 8 (validation) and in the ECL step. The model is not refitted here, so the out-of-time results stay a genuine test.
""")

md(r"""
## 9. The XGBoost challenger and SHAP

**Why a challenger.** A logistic regression can only draw the shapes it is given (the hinges in §5). Gradient-boosted trees find their own shapes and interactions. If the trees do much better, the logistic model is missing structure. Here the gain is real but modest (test AUC 0.905 vs 0.898), so the logistic model is not missing much.

**Set-up:**
- 23 raw inputs, with no caps or hinges;
- DTI left missing for HARP loans, since trees route missing values themselves;
- **monotone constraints** where credit logic is not in doubt: PD can only rise with LTV, DTI, recent lates and rising unemployment, and only fall with FICO and rising house prices. This stops the trees learning noise such as "PD dips at LTV 97";
- early stopping on a 15% slice of training loans: 274 trees of depth 5.

**SHAP.** For one loan, SHAP splits the model's log-odds into a contribution from each input, and the contributions add up exactly to the prediction. It is the tree-model counterpart of the coef × value table in §6. Averaging |SHAP| over 20,000 test loans ranks the inputs by how much they move predictions.
""")
code(r"""
sv = pd.read_parquet(OUT3 / "pd_shap_values.parquet")
sf = pd.read_parquet(OUT3 / "pd_shap_features.parquet")
imp = sv.abs().mean().sort_values()
top = imp.tail(12)
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.barh(top.index, top.values, color=BLUE, height=0.6)
for y, v in enumerate(top.values):
    ax.text(v + 0.01, y, f"{v:.2f}", va="center", fontsize=8.5, color=INK2)
ax.set_title("XGBoost: mean |SHAP| (log-odds), top 12 inputs"); ax.set_xlabel("average absolute contribution to log-odds")
ax.grid(axis="y", visible=False)
save(fig, "pd_shap_importance")
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, col, lab in [(axes[0], "est_current_ltv", "estimated current LTV %"), (axes[1], "fico", "FICO at origination")]:
    ax.scatter(sf[col], sv[col], s=4, alpha=0.25, color=BLUE, linewidths=0)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlabel(lab); ax.set_title(f"SHAP for {col.replace('est_current_ltv', 'current LTV')}")
axes[0].set_xlim(0, 160); axes[0].set_ylabel("contribution to log-odds")
save(fig, "pd_shap_dependence")
""")
md(r"""
**Reading it:** XGBoost relies on the same drivers as the logistic model, in nearly the same order: current LTV, number of recent lates, FICO, single borrower, house-price change. The dependence plots show the shapes the trees found:

- **LTV.** Flat below about 35%, rising steadily to 80%, with a **step at 80%**, then rising faster to about 120% and levelling off. The step is plausibly the origination threshold above which mortgage insurance is required: borrowers who put down less than 20% are a riskier group. The logistic hinges (knots 80 and 120) capture the slope changes but not the step. This is one reason XGBoost scores slightly better.
- **FICO.** A falling line, steepest between about 690 and 730 and flatter at both ends. A single linear term is a fair but not perfect approximation. A hinge near 720 is an option if the logistic model is refined.

The two models tell the same story, which is the main point of a challenger.
""")

md(r"""
## 10. Limitations

1. **Out-of-time over-prediction** (×1.7 on average) and **PSI 0.59**. The model carries crisis-era risk levels into a better-underwritten book. Use for ECL needs recalibration. To raise at the Phase 3 review.
2. **Over-prediction in the safest bands** on the test set, under-prediction in the riskiest: the logistic curve is slightly too steep.
3. **Macro inputs lag by design**, so turning points are caught a year late (2008 under, 2009 over).
4. **2020 shows the model cannot see forbearance or policy support.** It reads an unemployment spike as default risk.
5. **Behavioural, not application, model.** Much of the Gini comes from recent delinquency. For a loan at origination, with no payment history, it would be much lower.
6. **Correlated rows.** Repeated snapshots of the same loan and a shared economy make standard errors and binomial p-values optimistic.
7. **Freddie Mac conforming loans only.** There are no subprime or jumbo loans, so the risk range is narrower than a full bank book.
""")

md(r"""
## 11. Banking applications

- **IFRS 9 / CECL provisions.** The 12-month PD feeds Stage 1 ECL directly. Lifetime PD (Stage 2/3, CECL) needs a term structure, built in the ECL step.
- **Significant increase in credit risk (IFRS 9 staging).** Compare a loan's current PD with its PD at origination. A large relative rise moves it to Stage 2.
- **Basel IRB capital.** A PD per rating grade feeds the Vasicek formula (Phase 5). Regulators require long-run average PDs there, which is another reason for the recalibration point above.
- **Early-warning and collections.** Rank current loans by PD and contact the top of the list before they go 90 days late.
- **Stress testing.** Shocking `hpi_chg_12m` and `ur_chg_12m` moves every loan's PD. This is why the unemployment term had to have the right sign.
- **Model risk management (SR 11-7).** The challenger, the SHAP comparison and the out-of-time test here are the evidence a validator asks for.
""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks" / "02_pd_model.ipynb"
nbf.write(nb, out)
print(out)
