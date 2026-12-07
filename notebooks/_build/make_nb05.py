"""Writes notebooks/05_vasicek_irb.ipynb (then executed with nbconvert)."""
import nbformat as nbf
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# 05 · Vasicek one-factor model and Basel IRB capital

**Phase 5.** This notebook explains and checks `python -m src.models.capital`, which writes `data/outputs/phase5/`. The distribution and estimators are in `src/models/vasicek.py`.

Phase 3 gave each mortgage a PD and an LGD, and Phase 3b turned them into *expected* loss. A bank also needs **capital**: money to absorb losses in a *bad* year, much worse than expected. That requires knowing how defaults move **together**. One borrower defaulting tells you little; 3% of a whole book defaulting in the same year, as in 2009, is what sinks banks.

**This is an indicative, educational implementation of the Basel IRB formula. It makes no claim of regulatory compliance.**

| # | Point | Section |
|---|---|---|
| 1–2 | The real-world problem, and why the model exists | §1 |
| 3 | Assumptions | §2 |
| 4 | Intuition | §3 |
| 5 | Derivation | §4 |
| 6 | Every variable | §5 |
| 7 | Manual example: three hypothetical loans, then a real one | §6 |
| 8–9 | Python implementation, and what each block does | §7 |
| 10 | Interpretation: correlation estimates, capital, loss distribution | §8 |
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
from scipy.stats import norm
from src.config import CFG, path
from src.models import vasicek as v, capital as cap

OUT = path("outputs") / "phase5"
FIG = ROOT / "reports" / "figures" / "phase5"
FIG.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 170)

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
def save(fig, name):
    fig.tight_layout(); fig.savefig(FIG / f"{name}.png", bbox_inches="tight")

I = CFG["irb"]
run = json.loads((OUT / "capital_run.json").read_text())
fits = pd.read_csv(OUT / "rho_estimates.csv")
var = pd.read_csv(OUT / "irb_capital_variants.csv")
bands = pd.read_csv(OUT / "irb_by_pd_band.csv")
hand = pd.read_csv(OUT / "irb_hand_examples.csv")
real = pd.read_csv(OUT / "irb_manual_examples.csv")
mc = pd.read_csv(OUT / "loss_distribution_mc.csv")
grid = pd.read_csv(OUT / "loss_distribution_grid.csv")
boot = pd.read_csv(OUT / "rho_bootstrap.csv")
dr = cap.national().reset_index()
main_fit = fits[(fits.group == "US") & fits.definition.str.startswith("approved") & fits.window.str.contains("reporting")
                & fits.method.str.startswith("MLE (binomial")].iloc[0]
PD_HAT, RHO_HAT, RHO_REG = main_fit["pd"], main_fit["rho"], I["regulatory_rho"]
""")

md(r"""
## 1. The problem, and why the model exists

**The problem.** A bank's expected loss is covered by provisions (Phase 3b). What it must survive is the *unexpected* loss: a year when defaults are far above average.

How far above average depends on **correlation**:
- If every borrower's fate were independent, a book of 70,000 mortgages would lose almost exactly its expected loss every year. The law of large numbers would remove the risk.
- In reality borrowers share an **economy**. Unemployment, house prices and interest rates hit everyone at once. Freddie Mac's sample defaulted at 0.4–0.6% a year in good years and at **3.1% in 2009**.

**Why the model exists.** Vasicek (1987, 2002) took Merton's idea (Phase 4: default when assets fall below debt) and gave every borrower's asset value a share of one common factor, the economy. The result is a **closed-form distribution of the portfolio default rate**, controlled by two numbers: the average PD and the asset correlation ρ.

Basel II (2004) built the **IRB capital formula** on it:
- capital = the loss in a 1-in-1,000-year economy, minus expected loss;
- computed loan by loan, so it adds up across any portfolio.

That additivity is what makes the formula usable as a regulatory rule.
""")

md(r"""
## 2. Assumptions

1. **One systematic factor.** Each borrower's "asset value" $X_i = \sqrt\rho\,Z + \sqrt{1-\rho}\,\varepsilon_i$. Here $Z$ is the economy and $\varepsilon_i$ is the borrower's own luck. They are independent standard normals.
2. **The same ρ for every pair of borrowers.** Basel uses 0.15 for residential mortgages.
3. **Default when $X_i < N^{-1}(PD_i)$.** This threshold makes each borrower's unconditional default probability exactly $PD_i$.
4. **Infinitely granular portfolio** ("asymptotic single risk factor", ASRF). There are so many small loans that, given the economy, the idiosyncratic luck averages out. Only $Z$ is left.
5. **One period (one year)** and normal distributions. There are no fat tails, and the economy has no memory from year to year.
6. **LGD and EAD are fixed** given default. Basel's answer to their cyclicality is a *downturn* LGD.
""")

md(r"""
## 3. Intuition

Picture 1,000 borrowers standing on a floor that moves up and down: the economy.
- Each also bobs up and down on their own.
- Anyone who sinks below a line defaults.
- With **ρ = 0** the floor never moves. About the same number of people fall below the line every year.
- With **high ρ** the floor carries everyone together. Most years almost nobody defaults, but when the floor drops, many do at once.

The average is the same in both cases. The **tail** is completely different.

The chart below shows exactly that for a PD of 1%. Given the economy $z$ (negative = bad), each borrower's default probability $p(z)$ is low in normal times and rises steeply in a severe recession. Higher ρ makes the curve steeper.
""")

code(r"""
z = np.linspace(-4, 3, 400)
fig, ax = plt.subplots(figsize=(8, 3.6))
for r, c, lab in [(0.05, AQUA, "ρ = 5%"), (0.15, BLUE, "ρ = 15% (Basel mortgages)"), (0.30, ORANGE, "ρ = 30%")]:
    ax.plot(z, v.conditional_pd(0.01, r, z) * 100, color=c, label=lab)
ax.axhline(1, color=INK2, lw=1, ls=":"); ax.text(2.1, 1.3, "average PD 1%", color=INK2, fontsize=9)
ax.axvline(norm.ppf(0.001), color=INK, lw=1); ax.text(norm.ppf(0.001) + 0.08, 30, "1-in-1,000 economy\n(z = −3.09)", fontsize=9)
ax.set_xlabel("economy z (standard deviations; negative = recession)"); ax.set_ylabel("default probability given z (%)")
ax.set_title("Same average PD, very different bad years"); ax.legend()
save(fig, "conditional_pd"); plt.show()
""")

md(r"""
## 4. Derivation

**Step 1: conditional default probability.** Borrower $i$ defaults if $X_i < c_i$, where $c_i = N^{-1}(PD_i)$. Given $Z = z$:

$$P(X_i < c_i \mid z) = P\Big(\varepsilon_i < \frac{c_i - \sqrt\rho\,z}{\sqrt{1-\rho}}\Big) = N\Big(\frac{N^{-1}(PD_i) - \sqrt\rho\,z}{\sqrt{1-\rho}}\Big) \equiv p_i(z).$$

Averaging over $Z$ gives back $PD_i$, by the law of total probability. The notebook checks this numerically in §6.

**Step 2: the large-pool limit.** Given $z$, defaults are independent. With $n \to \infty$ identical loans, the default *fraction* converges to $p(z)$ by the law of large numbers. So the default fraction $X = p(Z)$ is a random variable driven only by $Z$.

**Step 3: its distribution.** $p(z)$ falls as $z$ rises, so $P(X \le x) = P(Z \ge p^{-1}(x))$. Solving $x = p(z)$ for $z$:

$$P(X \le x) = N\Big(\frac{\sqrt{1-\rho}\,N^{-1}(x) - N^{-1}(PD)}{\sqrt\rho}\Big), \qquad x_\alpha = N\Big(\frac{N^{-1}(PD) + \sqrt\rho\,N^{-1}(\alpha)}{\sqrt{1-\rho}}\Big).$$

$x_\alpha$ is the default rate exceeded in only $1-\alpha$ of years. It is $p(z)$ evaluated at the bad-economy point $z = -N^{-1}(\alpha)$.

**Step 4: Basel IRB capital.** Loss in the 99.9% year, minus the expected loss already provided for:

$$K = LGD \times \Big[N\Big(\frac{N^{-1}(PD) + \sqrt\rho\,N^{-1}(0.999)}{\sqrt{1-\rho}}\Big) - PD\Big], \qquad RWA = 12.5 \times K \times EAD.$$

The 12.5 is $1/8\%$: banks must hold capital of at least 8% of RWA, so RWA × 8% = K × EAD. For retail exposures there is no maturity adjustment.

**Step 5: portfolio invariance.** All borrowers are driven by the *same* $Z$, so in the ASRF model the 99.9% portfolio loss is

$$L_{99.9\%} = \sum_i EAD_i\,LGD_i\,p_i(z^*) = \sum_i EAD_i\,(K_i + LGD_i\,PD_i), \qquad z^* = N^{-1}(0.001).$$

Each loan's capital depends only on that loan. Adding a loan never changes another loan's capital.

**Step 6: estimating ρ from history.** If $X \sim$ Vasicek, then $N^{-1}(X)$ is normal with variance $\rho/(1-\rho)$. So the probit MLE is
- $\hat\rho = s^2/(1+s^2)$, where $s^2$ is the variance of $N^{-1}$(annual default rates);
- $\widehat{PD} = N(\bar y\sqrt{1-\hat\rho})$, where $\bar y$ is the mean of $N^{-1}$(annual default rates).

The binomial MLE also allows for the sampling noise of a finite cohort.
""")

md(r"""
## 5. Every variable

| Symbol | Meaning | Here |
|---|---|---|
| $Z$ | the economy, standard normal | not observed; integrated out |
| $\varepsilon_i$ | borrower $i$'s own shock | |
| $\rho$ | asset correlation: share of a borrower's asset variance due to the economy | **0.15** (Basel mortgages); estimated **{:.3f}** from 2000–2019 history |
| $PD_i$ | 1-year probability of default, long-run average | Phase 3 calibrated PD, scaled to a through-the-cycle level (odds ×2.25), floored at 0.05% |
| $LGD_i$ | loss given default | Phase 3 LGD model under a **downturn** (house values −13.6%, 12-month HPI change −7.2%), floored at 5% |
| $EAD_i$ | exposure at default | current balance |
| $\alpha$ | confidence level | 99.9% |
| $p_i(z)$ | default probability given the economy | |
| $x_\alpha$ | worst-case default rate | |
| $K_i$ | capital per $ of EAD | |
| $RWA_i$ | risk-weighted assets | $12.5\,K_i\,EAD_i$ |
| EL | regulatory expected loss | $PD \times LGD \times EAD$ |

**Through-the-cycle PD.**
- Basel wants a **long-run average** PD per grade, not today's point-in-time PD.
- At December 2019 the economy was benign: national default rates for 2017–19 averaged **0.46%**, against **1.04%** over 2000–2019.
- So the Phase 3 PDs are scaled up by multiplying the odds by 1.04/0.46 = **2.25**.
- This keeps every loan's ranking.

**Downturn LGD.** Basel requires LGD that reflects a downturn. The Phase 3 LGD model is re-run with:
- each house worth 13.6% less (the cumulative national fall over 2008–10, FHFA);
- the 12-month house-price change set to −7.2% (2008).
""".replace("{:.3f}", "{:.3f}".format(0.0476)))

md(r"""
## 6. Manual example

### 6.1 Three hypothetical loans (SYNTHETIC)

ρ = 0.15, α = 99.9%, so $N^{-1}(0.999) = 3.0902$ and $\sqrt{0.15} = 0.3873$, $\sqrt{0.85} = 0.9220$.

**Loan B (PD 1%, LGD 25%) by hand:**
1. $N^{-1}(0.01) = -2.3263$.
2. $(-2.3263 + 0.3873 \times 3.0902)/0.9220 = (-2.3263 + 1.1968)/0.9220 = -1.2251$.
3. Worst-case PD $= N(-1.2251) = 11.03\%$: in a 1-in-1,000 year, 11% of such borrowers default.
4. $K = 0.25 \times (0.1103 - 0.01) = 2.51\%$ of EAD. Risk weight $= 12.5 \times 2.51\% = 31.3\%$.
""")

code(r"""
c = norm.ppf(0.01); arg = (c + np.sqrt(0.15) * norm.ppf(0.999)) / np.sqrt(0.85)
print(f"N^-1(0.01) = {c:.4f}; argument = {arg:.4f}; worst-case PD = {norm.cdf(arg):.6f}; K = {0.25 * (norm.cdf(arg) - 0.01):.6f}")
hand.round(6)
""")

md(r"""
**What the three loans show:**
- **A (prime):** PD 0.2%, LGD 15%, risk weight 6%.
- **B (average):** risk weight 31%.
- **C (weak):** PD 5%, LGD 35%, risk weight 115%: more capital than the 8% a flat rule would ask.

Capital rises much faster than PD at the low end. Going from PD 0.2% to 1% (×5) raises the worst-case PD from 3.4% to 11.0% (×3.2). The correlation means even good borrowers default in a severe recession.

### 6.2 Check: the conditional PD averages back to the PD
""")

code(r"""
from scipy import integrate
avg, _ = integrate.quad(lambda x: v.conditional_pd(0.01, 0.15, x) * norm.pdf(x), -10, 10)
print(f"E[p(Z)] for PD 1%, rho 15%: {avg:.10f}")
""")

md(r"""
### 6.3 A real loan: F12Q40419884, the Stage 1 loan from Phase 3b

| Step | Value |
|---|---|
| Phase 3 calibrated (point-in-time) PD | 0.0989% |
| Through-the-cycle: odds × 2.25 | 0.0989% → **0.2223%** |
| Best-estimate LGD (Phase 3b year 1) | 8.11% |
| Downturn LGD: house worth 13.6% less, HPI −7.2% | **14.77%** |
| Worst-case PD: $N((N^{-1}(0.002223) + 0.3873 \times 3.0902)/0.9220)$ | 3.69% |
| $K = 0.1477 \times (0.0369 - 0.0022)$ | **0.513%** |
| Capital = K × $100,459.68 | **$515** |
| RWA = 12.5 × $515 | **$6,441** (risk weight 6.4%) |
| Regulatory EL = 0.002223 × 0.1477 × $100,460 | $33 |

The walkthrough derives the downturn LGD term by term.
""")

code(r"""
r0 = real.set_index("loan_id").loc["F12Q40419884"]
w = v.ppf(0.999, r0["pd_irb"], 0.15)
print(f"worst-case PD {w:.6f};  K {r0['lgd_irb'] * (w - r0['pd_irb']):.6f} (saved {r0['k']:.6f});  "
      f"capital {r0['capital']:.2f};  RWA {r0['rwa']:.2f}")
real.round(6)
""")

md(r"""
## 7. Python implementation
""")

code(r"""
print(inspect.getsource(v.ppf)); print(inspect.getsource(v.basel_capital)); print(inspect.getsource(cap.portfolio_loss))
""")

md(r"""
**What each block does.**
- `vasicek.ppf` is the worst-case default rate $x_\alpha$.
- `basel_capital` subtracts the PD and multiplies by LGD.
- `capital.portfolio_loss` evaluates $L(z) = \sum_i EAD_i\,LGD_i\,p_i(z)$ for a vector of $z$. It works in chunks of 200 so a 71,750-loan book fits in memory.

`capital.main`:
1. Fits ρ in three ways and bootstraps the probit MLE in 3-year blocks. Bad years come in runs, so resampling single years would understate uncertainty.
2. Rebuilds the Phase 3b book. It asserts the same loans and the same PDs.
3. Applies the TTC scaling, the downturn LGD and the floors, then computes K, RWA and EL per loan.
4. Evaluates $L(z)$ on a grid of 2,401 points and checks three things:
   - $L(z^*)$ = Σ(K + EL);
   - ∫ L φ = Σ EL;
   - a Monte Carlo of 10³ … 10⁶ economies converges to the analytic 99.9% loss.
""")

md(r"""
## 8. Interpretation

### 8.1 How correlated are mortgage defaults? Estimates from 2000–2025
""")

code(r"""
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.bar(dr["year"], dr["default_rate"] * 100, color=BLUE, width=0.75, label="observed national default rate")
for r, c, lab in [(RHO_HAT, AQUA, f"fitted ρ = {RHO_HAT:.3f}"), (RHO_REG, ORANGE, "Basel ρ = 0.15")]:
    ax.axhline(v.ppf(0.999, PD_HAT, r) * 100, color=c, lw=1.5, ls="--", label=f"99.9% default rate, {lab}")
ax.axhline(PD_HAT * 100, color=INK2, lw=1, ls=":", label=f"long-run PD {PD_HAT:.2%}")
ax.set_ylabel("% of loans defaulting in the year"); ax.set_title("Annual cohort default rates and the Vasicek tail")
ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(0.0, 0.66))
save(fig, "default_rates_vs_tail"); plt.show()
fits[["definition", "window", "group", "method", "pd", "rho", "mean_rate", "worst_rate", "worst_year"]].round(4)
""")

code(r"""
info = run["rho_info"]
print(json.dumps({k: (np.round(x, 4).tolist() if isinstance(x, list) else round(x, 4)) for k, x in info.items()}, indent=1))
""")

md(r"""
**What the data say.**
- **The estimate is small.** All three estimators put national mortgage asset correlation at **4–6%** (binomial MLE 4.8% for 2000–2019), far below Basel's 15%.
- **It is uncertain.** The 3-year block bootstrap gives a 90% interval of 1.2%–6.6%.
- **Robust to the forbearance definition** (approved 4.8% vs strict 4.7% to 2019). Counting COVID forbearance raises the all-years estimate from 4.4% to 5.3%.
- **The West is more correlated (8.2%).** California, Arizona and Nevada crashed hardest in 2008–10.
- **How rare 2009 was.** The worst year, 3.14%, is a **1-in-94-year** event under the fitted model and a **1-in-17-year** event under Basel's ρ.

**Why the estimate is below 15%, and why that does not prove Basel wrong:**
1. **One cycle.** 20 years contain one housing crash. The probit default rates have lag-1 autocorrelation **0.81**: bad years come in a run (2008–2012), so there are really only a handful of independent observations.
2. **A national pool is diversified.** A bank concentrated in one region sees higher correlation, as the West shows.
3. **Freddie Mac conforming loans** are prime; subprime books were far more correlated in 2008.
4. **Basel's 15% is deliberately conservative** and was calibrated on bank-wide data including more volatile books.
""")

md(r"""
### 8.2 IRB capital for the December 2019 book
""")

code(r"""
t = var.copy()
for c in ["capital", "capital_performing", "capital_defaulted", "rwa", "el_regulatory"]:
    t[c] = t[c] / 1e6
t.round(4)
""")

code(r"""
pdg = np.logspace(-4, np.log10(0.6), 200)
fig, ax = plt.subplots(figsize=(8, 3.8))
for l, c in [(0.15, AQUA), (0.25, BLUE), (0.35, ORANGE)]:
    ax.plot(pdg * 100, 12.5 * cap.irb_k(pdg, l, 0.15) * 100, color=c, label=f"LGD {l:.0%}")
ax.scatter(bands["mean_pd"] * 100, bands["risk_weight"] * 100, color=INK, s=bands["ead"] / bands["ead"].max() * 120 + 10,
           zorder=3, label="this book, by PD band (size = EAD)")
ax.set_xscale("log"); ax.set_xlabel("PD (%, log scale)"); ax.set_ylabel("risk weight (%)")
ax.set_title("Basel IRB risk weight for residential mortgages (ρ = 0.15)"); ax.legend(fontsize=8)
save(fig, "risk_weight_curve"); plt.show()
b = bands.copy(); b[["ead", "capital", "el"]] = b[["ead", "capital", "el"]] / 1e6
b.round(4)
""")

md(r"""
**Reading the capital result.**
- **Primary figure:** capital **$173.1M** on $9.04bn of exposure (1.9%), so RWA **$2.16bn** and an average risk weight of **23.9%**.
  - Performing loans: $156.6M.
  - Defaulted loans: $16.5M, the gap between their downturn and best-estimate LGD.

**What drives it:**
- **Downturn LGD vs best estimate:** $173M vs $101M. With 2019 house prices most loans have so much equity that the best-estimate LGD is about 10%. A 14% house-price fall nearly doubles it.
- **Through-the-cycle PD vs point-in-time:** $173M vs $117M. Capital is meant to be stable across the cycle; a December 2019 PIT PD would set capital at its lowest just before COVID.
- **ρ:** using the estimated 4.8% instead of 15% would **cut capital by more than half**, to $78M. This is why regulators fix ρ rather than let banks estimate it.
- **Floors** (0.05% PD, 5% LGD) barely bind here: $0.4M.

**Where the capital sits.**
- Loans with PD under 1% hold 79% of performing exposure but need only 37% of its capital.
- The 2,572 loans above 5% PD hold 4% of exposure and 25% of capital. Their risk weights exceed 100%.

**Expected loss vs provisions.**
- Regulatory EL is **$56.3M**, against IFRS 9 provisions of $34.6M (Phase 3b). The difference is mainly the TTC scaling and the downturn LGD.
- Under Basel a provision shortfall is deducted from capital, so in this framework a bank would deduct about **$21.7M**.
- The two numbers answer different questions: an accounting estimate today, versus a long-run regulatory one.
""")

md(r"""
### 8.3 The portfolio loss distribution, and why IRB capital adds up
""")

code(r"""
ld = run["loss_distribution"]
p_exceed = norm.cdf(grid["z"])                    # P(Z <= z) = probability the loss is at least L(z)
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.plot(grid["loss"] / 1e6, p_exceed, color=BLUE)
ax.set_yscale("log"); ax.set_ylim(1e-5, 1)
ax.axvline(ld["sum_EL"] / 1e6, color=INK2, lw=1, ls=":"); ax.text(ld["sum_EL"] / 1e6 + 3, 0.3, f"expected loss\n${ld['sum_EL']/1e6:.1f}M", fontsize=9, color=INK2)
ax.axvline(ld["L_star"] / 1e6, color=ORANGE, lw=1.5); ax.text(ld["L_star"] / 1e6 + 3, 0.003, f"99.9% loss ${ld['L_star']/1e6:.1f}M\n= Σ(K + EL)", fontsize=9)
ax.axhline(0.001, color=GRID, lw=1)
ax.set_xlim(0, 450); ax.set_xlabel("annual loss on the performing book ($M)"); ax.set_ylabel("probability loss is at least this")
ax.set_title("One-factor loss distribution of the December 2019 book (ρ = 0.15)")
save(fig, "loss_distribution"); plt.show()
print(f"L(z*) = {ld['L_star']:,.0f}   sum K + EL = {ld['sum_K'] + ld['sum_EL']:,.0f}   difference {ld['L_star'] - ld['sum_K'] - ld['sum_EL']:.2e}")
print(f"E[L] by quadrature {ld['EL_quadrature']:,.0f}   sum EL {ld['sum_EL']:,.0f}")
mc.round(6)
""")

md(r"""
**Three checks hold:**
1. **Portfolio invariance.** The analytic 99.9% loss of the whole performing book ($193.3M) equals the sum of the loan-level IRB capital and EL, to rounding error. Basel capital *is* the one-factor model's tail.
2. **Expected loss.** Integrating the loss over the economy gives back the expected loss ($36.7M) exactly.
3. **Monte Carlo** converges to the analytic 99.9% loss: error −6.7% at 1,000 draws, −1.0% at 10,000, +2.3% at 100,000, −0.25% at 1,000,000. Only about 1 in 1,000 draws lands in the tail, so the 99.9% quantile needs many draws.

**What this distribution leaves out** (Phase 6 and 7):
- **Name concentration:** the book is finite (71,750 loans), so idiosyncratic risk does not fully vanish.
- **More than one factor:** for example, regions that do not crash together.
- **Fat tails:** the normal distribution may understate joint extremes.

Phase 6 replaces the single factor with a multivariate Gaussian copula, and Phase 7 simulates loan by loan.
""")

md(r"""
## 9. Limitations

1. **ρ cannot be estimated reliably from one cycle.** The 90% interval runs from 1.2% to 6.6%, and the series is strongly autocorrelated, which the model assumes away.
2. **Normal factor and single period.** There are no fat tails, and the model has no memory: a real recession lasts 2–4 years.
3. **Infinite granularity.** It ignores name concentration, which is small for 70,000 mortgages but not zero.
4. **The TTC scalar** is one portfolio-level ratio. A bank would calibrate each rating grade to its own long-run default rate.
5. **The downturn LGD** reuses a model fitted mostly on crisis-era defaults, under a national house-price shock applied uniformly to every state.
6. **Fixed LGD and EAD given default,** with no correlation between PD and LGD beyond the downturn choice.
7. **The cohort series mixes vintages** whose quality changed (the 2005–07 loans were weaker). Part of the 2008–10 rise is composition, not only the economy.
8. **Indicative only.** Real IRB also requires a margin of conservatism, output floors against the standardised approach, and supervisory approval.
""")

md(r"""
## 10. Banking applications

- **Regulatory capital (Pillar 1).** IRB banks compute exactly this K per exposure. Risk weights drive pricing hurdles and return-on-capital targets.
- **Loan pricing.** A loan must earn enough to cover expected loss + cost of capital × K + costs. Loan C's 115% risk weight versus Loan A's 6% is a 19× difference in capital charge.
- **Correlation choice.** Supervisors fix ρ because, as §8.2 shows, a bank allowed to estimate it from a benign history would hold half the capital.
- **Provisions vs EL.** The Basel EL-versus-provisions comparison links accounting (IFRS 9 / CECL) to capital.
- **Stress testing (Phase 8).** Conditioning on a chosen $z$ gives a stressed default rate for any scenario: $p(z)$ *is* a stress-testing tool.
- **Economic capital (Phase 7).** Banks replace the regulatory ρ and the 99.9% level with their own estimates, multiple factors and Monte Carlo.
""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks" / "05_vasicek_irb.ipynb"
nbf.write(nb, out)
print(out)
