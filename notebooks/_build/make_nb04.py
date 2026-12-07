"""Writes notebooks/04_merton.ipynb (then executed with nbconvert)."""
import nbformat as nbf
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# 04 · Merton structural model: a separate case study

**Phase 4.** This notebook explains and checks:
- `python -m src.data.merton_data`, which saves the raw SEC filings, daily prices and Treasury yields;
- `python -m src.models.merton`, which writes `data/outputs/phase4/`.

It is a **separate case study** from the mortgage models. Merton describes a *company* with traded shares. A household mortgage has no share price.

It reads every listed-company number from `data/outputs/phase4/`. Only the hypothetical companies are computed here, by hand.

| # | Point | Section |
|---|---|---|
| 1–2 | The real-world problem, and why the model exists | §1 |
| 3 | Assumptions | §2 |
| 4 | Intuition | §3 |
| 5 | Derivation | §4 |
| 6 | Every variable | §5 |
| 7 | Manual example: three hypothetical companies, one solved by hand | §6 |
| 8–9 | Python implementation, and what each block does | §7 |
| 10 | Interpretation: five listed companies, 2009–2024 | §8 |
| 11 | Limitations | §9 |
| 12 | Banking applications | §10 |
""")

code(r"""
import sys, pathlib, inspect
ROOT = pathlib.Path.cwd().parent if pathlib.Path.cwd().name == "notebooks" else pathlib.Path.cwd()
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
from src.config import CFG, path
from src.models import merton as m

OUT = path("outputs") / "phase4"
FIG = ROOT / "reports" / "figures" / "phase4"
FIG.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 170)

# categorical slots 1-5 of the project palette, assigned in fixed order to the 5 companies
COL = {"MSFT": "#257de0", "T": "#f47230", "BA": "#00b894", "DAL": "#f2a600", "RCL": "#ee7fac"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "font.size": 10, "axes.edgecolor": GRID,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titlelocation": "left", "legend.frameon": False,
    "lines.linewidth": 2, "axes.axisbelow": True,
})
def save(fig, name):
    fig.tight_layout(); fig.savefig(FIG / f"{name}.png", bbox_inches="tight")

inp = pd.read_csv(OUT / "merton_inputs.csv", parse_dates=["date", "bs_date", "shares_asof"])
res = pd.read_csv(OUT / "merton_results.csv", parse_dates=["date"])
hyp = pd.read_csv(OUT / "merton_hypothetical.csv")
trace = pd.read_csv(OUT / "merton_newton_trace.csv")
bench = pd.read_csv(OUT / "spread_benchmarks.csv", parse_dates=["date"]).set_index("date")
x = inp.merge(res.drop(columns="name"), on=["ticker", "date"])
NAMES = dict(zip(inp["ticker"], inp["name"]))
""")

md(r"""
## 1. The problem, and why the model exists

A bank lends to a listed company: a revolving credit line, a bond, a derivative exposure. It needs a probability of default. For companies there is a problem the mortgage book did not have: **defaults are rare and every company is different.** There are not thousands of identical borrowers from which to count a default rate.

But a listed company's **share price** moves every second. It is the market's running verdict on the firm's prospects. Merton (1974) saw that shareholders hold something like an **option on the firm**:
- if the firm is worth more than its debt, they repay the lenders and keep the rest;
- if not, they walk away and the lenders take the firm (limited liability).

Option pricing can then *read the firm's credit risk out of its share price*.

**Why the model exists.**
1. It gives a forward-looking PD for any listed company, updated daily, with no default history needed.
2. It explains *why* firms default: low asset value relative to debt, or high volatility of that value.
3. It is the foundation of Moody's KMV "Expected Default Frequency", a commercial credit measure banks use.
4. It is the foundation of Phase 5. The Vasicek model and the Basel IRB formula are a Merton model for many borrowers who share one economic factor.
""")

md(r"""
## 2. Assumptions

1. **Asset value follows geometric Brownian motion.** $dV = \mu V\,dt + \sigma_V V\,dW$: log-normal, constant volatility, no jumps.
2. **One zero-coupon debt, due at $T$.** Here $T$ is 1 year, and the face value is the **default point** $D$ (§5).
3. **Default only at $T$, only if $V_T < D$.** There is no earlier default when the firm runs out of cash (first-passage models relax this).
4. **Frictionless markets:** no taxes, no bankruptcy costs, constant risk-free rate $r$, assets tradable in principle.
5. **No dividends or coupons before $T$.**
6. **Equity is the firm's only traded claim we observe:** its market value $E$ and volatility $\sigma_E$.
7. **Risk-neutral vs physical.** Pricing uses $r$. The real-world probability uses the asset drift $\mu$. Both are shown.
""")

md(r"""
## 3. Intuition

Think of the firm in one year's time. Its assets could end up anywhere on a log-normal distribution. The debt is a fixed line, $D$.
- The area of the distribution **below** $D$ is the probability of default.
- **Distance to default** counts how many standard deviations of asset value separate today's expected value from $D$.

Two things push a firm towards default:
- **leverage**: $D$ close to $V$;
- **volatility**: a wide distribution.

A firm with 80% leverage and very stable assets can be safer than one with 50% leverage and wild assets.

The chart uses the hypothetical company **Beta** (§6): assets $680, debt $500, asset volatility 14.8%.
""")

code(r"""
b = hyp.set_index("name").loc["Beta (middle)"]
VT = np.linspace(300, 1300, 600)
mu, s, T = b["r"], b["sigma_V"], b["T"]
mlog = np.log(b["V"]) + (mu - 0.5 * s**2) * T
dens = norm.pdf((np.log(VT) - mlog) / (s * np.sqrt(T))) / (VT * s * np.sqrt(T))
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.plot(VT, dens, color=COL["MSFT"])
ax.fill_between(VT[VT < b["D"]], dens[VT < b["D"]], color=COL["T"], alpha=0.5, linewidth=0)
ax.axvline(b["D"], color=INK, lw=1); ax.text(b["D"] + 8, dens.max() * 0.9, f"debt D = {b['D']:.0f}", color=INK)
ax.axvline(b["V"], color=INK2, lw=1, ls=":"); ax.text(b["V"] + 150, dens.max() * 0.75, f"assets today V = {b['V']:.0f}", color=INK2)
ax.text(b["D"] - 150, dens.max() * 0.25, f"default:\n{b['pd_rn']:.2%}", color=INK)
ax.set_title("Beta: where its assets could be in one year (risk-neutral)")
ax.set_xlabel("asset value in one year ($m)"); ax.set_yticks([])
save(fig, "intuition_beta"); plt.show()
""")

md(r"""
## 4. Derivation

**Step 1: equity is a call option.** At $T$ the shareholders receive $\max(V_T - D, 0)$, which is the payoff of a European call on $V$ with strike $D$. Under the risk-neutral measure, with $V$ following GBM, the Black–Scholes formula gives its value today:

$$E = V\,N(d_1) - D e^{-rT} N(d_2), \qquad d_1 = \frac{\ln(V/D) + (r + \tfrac12\sigma_V^2)T}{\sigma_V\sqrt T}, \qquad d_2 = d_1 - \sigma_V\sqrt T.$$

**Step 2: link the two volatilities.** $E$ is a function of $V$. By Itô's lemma, the random part of $dE$ is $\frac{\partial E}{\partial V}\sigma_V V\,dW$, and $\frac{\partial E}{\partial V} = N(d_1)$ (the option's delta). Equity volatility is the random part divided by $E$:

$$\sigma_E E = N(d_1)\,\sigma_V V.$$

**Step 3: solve.** These are two equations in the two unknowns $V$ and $\sigma_V$. We observe $E$ and $\sigma_E$; $D$, $r$ and $T$ are given. Newton's method uses the Jacobian:

$$\frac{\partial f_1}{\partial V} = N(d_1), \quad \frac{\partial f_1}{\partial \sigma_V} = V\varphi(d_1)\sqrt T, \quad \frac{\partial f_2}{\partial V} = \sigma_V\Big[N(d_1) + \frac{\varphi(d_1)}{\sigma_V\sqrt T}\Big], \quad \frac{\partial f_2}{\partial \sigma_V} = V N(d_1) - V\varphi(d_1)\,d_2,$$

using $\partial d_1/\partial V = 1/(V\sigma_V\sqrt T)$ and $\partial d_1/\partial\sigma_V = -d_2/\sigma_V$.

**Step 4: default probability.** Under the risk-neutral measure $\ln V_T \sim N\big(\ln V + (r - \tfrac12\sigma_V^2)T,\ \sigma_V^2T\big)$, so

$$P(V_T < D) = N\!\left(-\frac{\ln(V/D) + (r - \tfrac12\sigma_V^2)T}{\sigma_V\sqrt T}\right) = N(-d_2).$$

$d_2$ is the **distance to default** (DD). With the real-world drift $\mu$ in place of $r$ we get the physical DD and PD.

**Step 5: credit spread.** The debt is worth $B = V - E$. Its yield over the risk-free rate is $s = -\frac1T \ln\frac{B}{D e^{-rT}}$. Substituting $E$:

$$s = -\frac1T \ln\Big[N(d_2) + \frac{V}{D e^{-rT}} N(-d_1)\Big].$$
""")

md(r"""
## 5. Every variable

| Symbol | Meaning | Here |
|---|---|---|
| $E$ | market value of equity | share price × shares outstanding (from the latest filing's cover page) |
| $\sigma_E$ | equity volatility, annual | st. dev. of the last 252 daily log returns (dividend-adjusted) × √252 |
| $D$ | default point (face value of debt due at $T$) | **current liabilities + 0.5 × long-term liabilities** (KMV convention), from the latest 10-K/10-Q at least 3 months old |
| $r$ | risk-free rate, continuous | 1-year Treasury yield (FRED DGS1) |
| $T$ | horizon | 1 year |
| $V$ | market value of the firm's assets | **solved** |
| $\sigma_V$ | asset volatility | **solved** |
| $N, \varphi$ | standard normal cdf and density | |
| $d_2$ = DD | distance to default | number of asset standard deviations between $V$ and $D$ |
| $N(-d_2)$ | risk-neutral PD | |
| $\mu$ | asset drift (real-world) | mean daily log asset return × 252 + $\sigma_V^2/2$ (iterative method) |
| $s$ | model credit spread | |

**Why "current + half of long-term"?** Not all debt is due within the horizon. KMV found empirically that firms tend to default when assets fall to roughly short-term liabilities plus half of long-term liabilities. Using *all* liabilities overstates what must be repaid within the year. Using only current liabilities ignores the long-term obligations a firm must keep servicing. Section 8.5 shows the sensitivity.
""")

md(r"""
## 6. Manual example: three hypothetical companies

**SYNTHETIC: made-up numbers ($m) to show the method. They are set in `config.yaml` and asserted in `tests/test_merton.py`.**
""")

code(r"""
hyp[["name", "E", "sigma_E", "D", "r", "V", "sigma_V", "leverage", "dd", "pd_rn", "spread", "iterations"]].round(4)
""")

md(r"""
### 6.1 Beta by hand: one Newton step

Beta: equity $E = 200$, equity volatility $\sigma_E = 50\%$, default point $D = 500$, $r = 4\%$, $T = 1$.

**Starting point.**
- **Assets.** Equity plus debt valued as if risk-free: $V_0 = 200 + 500e^{-0.04} = 200 + 480.395 = 680.395$.
- **Asset volatility.** Equity volatility diluted by leverage: $\sigma_0 = 0.5 \times 200 / 680.395 = 0.14697$.

The code below does the arithmetic of one Newton step, one line per formula, then compares it with the solver's saved trace.
""")

code(r"""
E, sE, D, r, T = 200.0, 0.50, 500.0, 0.04, 1.0
V = E + D * np.exp(-r * T); s = sE * E / V
d1 = (np.log(V / D) + (r + 0.5 * s**2) * T) / (s * np.sqrt(T)); d2 = d1 - s * np.sqrt(T)
N1, N2, n1 = norm.cdf(d1), norm.cdf(d2), norm.pdf(d1)
f1 = V * N1 - D * np.exp(-r * T) * N2 - E          # model equity minus observed equity
f2 = V * N1 * s - sE * E                            # model sigma_E*E minus observed
J = np.array([[N1, V * n1 * np.sqrt(T)],
              [s * (N1 + n1 / (s * np.sqrt(T))), V * N1 - V * n1 * d2]])
step = np.linalg.solve(J, [-f1, -f2])
print(f"start   V0 = {V:.4f}   sigma0 = {s:.6f}")
print(f"d1 = {d1:.5f}  d2 = {d2:.5f}  N(d1) = {N1:.6f}  N(d2) = {N2:.6f}  phi(d1) = {n1:.6f}")
print(f"f1 = {f1:.5f}   f2 = {f2:.5f}")
print("Jacobian:\n", J.round(5))
print(f"step: dV = {step[0]:.5f}, dsigma = {step[1]:.7f}  ->  V1 = {V + step[0]:.4f}, sigma1 = {s + step[1]:.6f}")
print("\nsolver trace (iteration 1 is this step):")
print(trace[trace["name"] == "Beta (middle)"].round(8).to_string(index=False))
""")

md(r"""
At the start, the model equity is too high by $f_1 = 0.25$, and $\sigma_E E$ is too low by $0.73$. The step lowers $V$ by about 0.27 and raises $\sigma_V$ by 0.0012.

Three steps take the errors below $10^{-8}$. Newton converges *quadratically*: the number of correct digits roughly doubles each step.

**Reading Beta's result.**
- Assets $V = 680.12$ with volatility 14.8%, against a default point of 500.
- $\ln(680.12/500) = 0.3077$. Adding the drift term $(r - \tfrac12\sigma_V^2) = 0.0290$ gives 0.3367, and dividing by $\sigma_V = 0.1482$ gives **DD = 2.27**.
- Risk-neutral **PD = N(−2.27) = 1.15%**.

Beta's shares are volatile (50%), but most of that is leverage: equity is a thin slice on top of assets. The assets themselves move only 14.8% a year.
""")

md(r"""
## 7. Python implementation

`src/models/merton.py`. The core is three functions.
""")

code(r"""
print(inspect.getsource(m.solve_two_equation))
""")

md(r"""
**What the block does.**
1. Starts from equity plus risk-free debt.
2. Evaluates both equations and the analytic Jacobian, and solves the 2×2 linear system for the Newton step.
3. Halves the step if it would push $V$ below $E$ (impossible, since equity is a call worth less than the assets) or make $\sigma_V$ negative.
4. Stops when the step is below $10^{-10}$.

The solver refuses $E \le 0$. A zero share count in a filing produced exactly that (§8.1).
""")

code(r"""
print(inspect.getsource(m.solve_iterative))
""")

md(r"""
**The iterative (KMV) method.** Instead of the single observed $\sigma_E$, it uses the whole past year of daily equity values:
1. Guess $\sigma_V$.
2. For each day, find the $V_t$ that makes the call worth that day's equity value (`invert_equity`, vectorised Newton).
3. Measure the volatility of those daily asset values. That becomes the new guess.
4. Repeat until it stops changing.

It avoids relying on the instantaneous Itô relation, which holds only locally. The result is a **fixed point**: a $\sigma_V$ consistent with its own asset path. It is not guaranteed to equal the "true" volatility on a finite sample. The unit test shows this on simulated data: true 25%, fixed point 22.0%, within sampling error.
""")

code(r"""
print(inspect.getsource(m.build_inputs))
""")

md(r"""
**Data rules in `build_inputs`, so there is no look-ahead.**
- **Equity.** Price at the date × the share count from the latest cover page *already filed*. Yahoo's close is split-adjusted, so `split_factor_after` puts it back on that filing's share basis.
- **Volatility.** From dividend-adjusted closes (`Adj Close`), so dividends do not look like price drops.
- **Default point.** From the latest balance sheet dated at least 3 months before (a 10-Q is filed within about 40 days, a 10-K within 60). The **first-filed** value is used, not later restatements.
- **Total liabilities.** Taken as tagged where available, otherwise total liabilities and equity minus equity (including non-controlling interests).
""")

md(r"""
## 8. Interpretation: five listed US companies, 2009–2024

| Company | Why it is in the case study |
|---|---|
| Microsoft (MSFT) | very low leverage; the benchmark for a near-riskless corporate |
| AT&T (T) | large and stable, but heavily indebted |
| Boeing (BA) | 737 MAX grounding (2019) then COVID (2020) |
| Delta Air Lines (DAL) | airline: high operating and financial leverage; COVID |
| Royal Caribbean (RCL) | cruise line: revenue went to zero in 2020 |

**Selection rules.**
- The balance sheet splits current and long-term liabilities, which the default point needs.
- There is one class of common shares, so price × shares is the whole market value.
- **Rejected:** Carnival (its cover share count is only half of a dual-listed company); Ford (consolidated finance arm, no current/long-term split); PulteGroup and Lennar (homebuilders with an unclassified balance sheet); American Airlines (Yahoo's pre-2013 "AAL" prices are US Airways', but the SEC filings are AMR's).
- **None of the five defaulted.** The listed defaults of 2009–2020 (GM, AMR, Hertz, Chesapeake) are no longer quoted on Yahoo under a usable ticker. So this is a study of how the measure *moves*, not a default backtest.
""")

md(r"""
### 8.1 Inputs and the data issues found
""")

code(r"""
print(pd.read_csv(OUT / "merton_data_issues.csv").to_string(index=False))
show = x[x["date"].isin(pd.to_datetime(["2019-12-31", "2020-12-31"]))].copy()
for c in ["E", "current_liabilities", "total_liabilities", "D", "V"]:
    show[c] = show[c] / 1e9
show = show[["ticker", "date", "E", "sigma_E", "current_liabilities", "total_liabilities", "D", "r", "bs_date",
             "V", "sigma_V", "dd", "pd_rn"]]
show.round({c: 3 for c in show.select_dtypes("number").columns})
""")

md(r"""
**Two filings report zero shares outstanding** on the cover page: AT&T's 10-K for 2010 and Royal Caribbean's 10-K for 2011. These are tagging errors. They are dropped and recorded, not repaired, and the previous filed count stays in use until the next filing.

Each value above is in $ billions. Read Royal Caribbean across 2020:
- equity fell from $28.0bn to $16.8bn;
- equity volatility rose from 26% to 115%;
- its default point grew as it borrowed to survive.

Note that the December 2020 default point comes from the **September** balance sheet, because of the 3-month lag.
""")

md(r"""
### 8.2 Distance to default through time
""")

code(r"""
fig, ax = plt.subplots(figsize=(9, 4.2))
ends = {}
for t in ["MSFT", "T", "BA", "DAL", "RCL"]:
    g = res[res["ticker"] == t]
    ax.plot(g["date"], g["dd"], color=COL[t], label=NAMES[t])
    ends[t] = g["dd"].iloc[-1]
y_prev = -1e9                                   # end labels: keep at least 0.8 apart, bottom up
for t, y in sorted(ends.items(), key=lambda kv: kv[1]):
    y = max(y, y_prev + 0.8); y_prev = y
    ax.text(res["date"].max() + pd.Timedelta(days=40), y, t, color=INK2, va="center", fontsize=9)
ax.axvspan(pd.Timestamp("2020-02-15"), pd.Timestamp("2021-03-31"), color=GRID, alpha=0.6, lw=0)
ax.text(pd.Timestamp("2020-03-15"), 21.5, "COVID", color=INK2, fontsize=9)
ax.set_ylim(0, 23); ax.set_ylabel("distance to default (asset st. devs)")
ax.set_title("Distance to default, quarter-ends 2009–2024 (two-equation Merton)")
ax.legend(ncol=5, loc="upper left", bbox_to_anchor=(0, -0.1))
save(fig, "dd_through_time"); plt.show()
res.groupby("ticker").agg(median_dd=("dd", "median"), min_dd=("dd", "min"),
                          max_pd_rn=("pd_rn", "max"), median_leverage=("leverage", "median")).round(3)
""")

md(r"""
**What the chart says.**
- **Microsoft** sits far from default throughout: median DD 9.8, leverage about 13%. Its lowest DD (6.3, end-2020) comes from higher equity volatility, not more debt.
- **AT&T** carries far more debt (leverage about 42%) but very stable assets, so its DD stays high. It is lowest in 2009, its first quarter in the data, which is in the crisis.
- **Boeing, Delta and Royal Caribbean** collapse together in 2020, to DD of 1.2, 1.2 and 0.7. This is the model's signal that the market saw a real chance of default within a year. Royal Caribbean's risk-neutral PD peaks at 23.5%.
- **Recovery** is visible from 2021, but Boeing stays well below its old level: median DD 3.8 since 2021, against 6.4 before 2019.

**Interpretation of DD levels.** Under the normal distribution, DD 1.2 means a PD of 11%, DD 3 means 0.13%, and DD 6 means one in a billion. Real default rates at high DD are much larger than the normal tail implies. That is why KMV maps DD to an *empirical* default frequency from its own default database rather than using $N(-DD)$. Read the PDs here as a ranking and a direction, not as calibrated probabilities.
""")

md(r"""
### 8.3 The two solution methods agree
""")

code(r"""
fig, ax = plt.subplots(figsize=(5.2, 4.4))
for t in ["MSFT", "T", "BA", "DAL", "RCL"]:
    g = res[res["ticker"] == t]
    ax.scatter(g["dd"], g["dd_iter"], s=14, color=COL[t], label=NAMES[t], edgecolor="white", linewidth=0.5)
ax.plot([0, 22], [0, 22], color=INK2, lw=1, ls="--")
ax.set_xlabel("DD, two-equation"); ax.set_ylabel("DD, iterative (KMV)")
ax.set_title("Two methods, same firms and dates"); ax.legend(fontsize=8)
save(fig, "methods_compare"); plt.show()
print(f"correlation {np.corrcoef(res['dd'], res['dd_iter'])[0, 1]:.3f};  "
      f"median difference (iterative - two-equation) {(res['dd_iter'] - res['dd']).median():+.2f}")
print(res[["newton_iterations", "iter_iterations"]].describe().loc[["mean", "max"]])
""")

md(r"""
**Comparison.**
- The two methods give nearly the same distance to default: correlation 0.99, median gap 0.13.
- They differ most when volatility changes inside the year (early 2020). The two-equation method uses a single $\sigma_E$ for the whole year. The iterative method lets the asset path decide.
- **Convergence:** Newton never needed more than 5 iterations; the KMV iteration never more than 10.
""")

md(r"""
### 8.4 Model spreads versus the market
""")

code(r"""
sp = res.pivot(index="date", columns="ticker", values="spread") * 100
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.plot(bench.index, bench["BAA10Y"], color=INK2, lw=1.5, label="Moody's Baa corporate yield − 10y Treasury (market)")
for t in ["BA", "DAL", "RCL"]:
    ax.plot(sp.index, sp[t], color=COL[t], label=f"{NAMES[t]}: Merton model spread")
ax.set_ylabel("% a year"); ax.set_title("Merton spreads are near zero except in a crisis")
ax.legend(fontsize=8, loc="upper left")
save(fig, "spreads_vs_market"); plt.show()
sp.describe().loc[["50%", "max"]].round(3)
""")

md(r"""
**The credit spread puzzle.**
- In normal times the model spread is essentially **zero** for all five firms: median 0.00% for every one.
- The market's Baa spread never fell below about 1.4%.
- Only in 2020 does the model produce real spreads: Royal Caribbean 7.4%, Boeing 2.1%, Delta 1.5%.

This is the well-known empirical failure of the basic Merton model (Jones, Mason & Rosenfeld 1984; Eom, Helwege & Huang 2004). It misses:
- **jump risk:** sudden default, not a slow diffusion;
- **liquidity and tax components** of corporate spreads;
- **a risk premium** for bearing default risk in bad times;
- **default before maturity.**

So Merton is more useful for **ranking and early warning** (DD) than for pricing.

**Caveat.** The Baa index is an average of many firms, not these five, so it is only a reference level.
""")

md(r"""
### 8.5 How much the default point matters
""")

code(r"""
d20 = res[res["date"] == "2020-12-31"].set_index("ticker")[["dd_cl_only", "dd", "dd_total"]]
d20.columns = ["current liabilities only", "current + ½ long-term (used)", "all liabilities"]
d20.round(2)
""")

md(r"""
**Sensitivity of DD to the default point.**
- At end-2020, changing $D$ moves DD by about 1.7–1.8 for Microsoft and AT&T, and by 0.2–0.6 for the three distressed firms.
- The order Microsoft > AT&T > (Boeing, Delta) > Royal Caribbean holds in every version. Boeing and Delta are within 0.03 of each other and swap places.
- At every date, all liabilities gives a lower DD and current liabilities only gives a higher one. This is a mechanical result: more debt means closer to default.

The KMV half-weight is a convention, not something the model derives (decision M2).
""")

md(r"""
## 9. Limitations

1. **The normal tail understates PDs at high DD.** $N(-DD)$ gives PDs near zero for most investment-grade firms. Practice maps DD to empirical default rates, which needs a default database we do not have.
2. **No default backtest.** None of the five defaulted, and the 2009–2020 defaulters have no usable price history in the free source.
3. **The default point is a convention.** Total liabilities include non-debt items: deferred revenue (large for Microsoft), pensions and deferred tax.
4. **Default only at $T$.** Real firms default when they run out of cash before debt matures (first-passage models: Black–Cox 1976).
5. **Constant volatility, no jumps.** Equity volatility from the past year lags fast changes. The 2020 crash entered the volatility estimate only gradually.
6. **Physical PD needs $\mu$.** One year of asset returns gives a very noisy drift; Royal Caribbean's 2020 physical DD is even negative. Risk-neutral PD is reported as primary.
7. **Data coverage** starts in 2009–2010 because machine-readable (XBRL) SEC data begins then. The 2008 crisis is mostly missed.
8. **Market-based measures move with sentiment.** A market panic raises measured PD even if fundamentals have not changed (procyclicality).
""")

md(r"""
## 10. Banking applications

- **Early-warning systems.** A falling DD for a corporate client triggers review before a rating agency moves. Royal Caribbean's DD fell from 6.4 to 1.3 in one quarter.
- **Corporate PD models for low-default portfolios.** Large corporates and banks rarely default, so structural or market-implied PDs supplement internal ratings.
- **Counterparty credit risk.** Market-implied PDs for derivative counterparties; CVA desks use similar models.
- **Benchmarking internal ratings.** Validation teams compare internal grades with DD rankings.
- **Capital (Phase 5).** The Basel IRB formula is the Merton model applied to a portfolio. Each borrower defaults when its asset value, driven partly by a common factor, falls below a threshold. The asset correlation ρ there is the correlation between these $V$ processes.
- **Equity–credit relative value.** Trading desks compare DD-implied spreads with bond and CDS spreads.
""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks" / "04_merton.ipynb"
nbf.write(nb, out)
print(out)
