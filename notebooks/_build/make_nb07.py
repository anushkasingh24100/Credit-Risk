"""Writes notebooks/07_portfolio_capital.ipynb (then executed with nbconvert)."""
import nbformat as nbf
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))
TXT = {}          # interpretation text, filled in from the run's numbers below
exec((Path(__file__).parent / "nb07_text.py").read_text(encoding="utf-8"), TXT)

md(r"""
# 07 · Portfolio loss engine: VaR, expected shortfall and economic capital

**Phase 7.** This notebook explains and checks `python -m src.portfolio.loss_engine`, which writes `data/outputs/phase7/`.

Phases 5 and 6 gave the *shape* of the bad years: one or four economic factors, and each loan's default probability given them. This phase simulates the December 2019 book **loan by loan**, one year ahead, many times over. It then reads off the risk measures a bank uses for its own capital:
- **VaR**: the loss exceeded once in 1,000 years;
- **expected shortfall (ES)**: the average loss in those years;
- **economic capital (EC)**: unexpected loss at the chosen confidence level;
- **Euler allocation**: how much of that capital each loan, region and PD band uses.

**This is an indicative, educational model. It makes no claim of regulatory compliance.**

| # | Point | Section |
|---|---|---|
| 1–2 | The real-world problem, and why the model exists | §1 |
| 3 | Assumptions | §2 |
| 4 | Intuition | §3 |
| 5 | Derivation | §4 |
| 6 | Every variable | §5 |
| 7 | Manual example: three hypothetical loans, 20 simulated years, then a real loan | §6 |
| 8–9 | Python implementation, and what each block does | §7 |
| 10 | Interpretation: loan-level results, granularity, sensitivities, allocation | §8 |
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
from src.portfolio import loss_engine as le
from src.models import copula as cp

OUT = path("outputs") / "phase7"
FIG = ROOT / "reports" / "figures" / "phase7"
FIG.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 180); pd.set_option("display.max_colwidth", 70)

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
REG_COL = dict(zip(cp.REGIONS, [BLUE, ORANGE, AQUA, YELLOW]))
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
M = lambda x: x / 1e6

run = json.loads((OUT / "loss_engine_run.json").read_text())
fv = pd.read_csv(OUT / "factor_engine_views.csv")
lv = pd.read_csv(OUT / "loan_level_results.csv")
sc = pd.read_parquet(OUT / "loan_level_scenarios.parquet")
conv = pd.read_csv(OUT / "loan_level_convergence.csv")
seg = pd.read_csv(OUT / "capital_allocation_segments.csv")
loans = pd.read_parquet(OUT / "capital_allocation_loans.parquet")
link = pd.read_csv(OUT / "lgd_link.csv", index_col=0)
H = pd.read_csv(OUT / "regional_hpi_change.csv", index_col=0)
Yhat = pd.read_csv(path("outputs") / "phase6" / "copula_implied_factors.csv", index_col=0)
d3 = pd.read_csv(OUT / "hand_exact_distribution.csv")
y20 = pd.read_csv(OUT / "hand_20_years.csv")
prim = lv.iloc[0]
""")

md(r"""
## 1. The problem, and why the model exists

**The problem.** Regulatory capital (Phase 5) answers one question with one formula: one factor, ρ = 0.15, 99.9%, loan by loan. A bank must also answer its **own** questions:
- How much capital does *this* portfolio need, with its real concentrations and its real dependence between regions?
- How bad is the tail *beyond* the 99.9% point?
- Which loans, regions and PD bands consume the capital, so that each can be priced, limited and judged on its return?

This is **economic capital**, the internal measure behind ICAAP (Pillar 2), risk appetite and risk-adjusted pricing (RAROC).

**Why a simulation engine.** Once the model has more than one factor, or a finite number of loans, the loss distribution has no closed form. Monte Carlo is the general tool:
1. draw the economy;
2. draw each loan's fate given the economy;
3. add up the losses;
4. repeat.

Every risk measure, and every loan's share of it, is then read off the same simulated losses.
""")

md(r"""
## 2. Assumptions

1. **Dependence (approved C4):** four regional factors with the Phase 6 Σ and loadings 0.15. The one-factor model is the benchmark.
2. **Inputs (approved V2–V3):** the Phase 5 IRB inputs:
   - through-the-cycle PD (odds × 2.25, floored at 0.05%);
   - downturn LGD (floored at 5%);
   - EAD = current balance.

   These make EC directly comparable with IRB capital.
3. **One-year horizon.** Defaults and losses within the year, no new business, and no prepayment within the year.
4. **Conditional independence:** given the regional factors, loans default independently. The loan-level engine draws every default; the factor-level engine replaces each region's loss by its conditional mean.
5. **Fixed LGD given default** in the primary run. A sensitivity lets LGD move with regional house prices, which are driven by the same factor (PD–LGD correlation).
6. **Performing book only** (71,750 loans). The 747 defaulted loans' capital ($16.5M in Phase 5) is a separate add-on.
7. **The Gaussian copula's limits apply:** no tail dependence, and constant correlation.
""")

md(r"""
## 3. Intuition

Picture 200,000 alternative versions of 2020 for this book:
- In most of them a few hundred loans default and the loss is close to the expected $37M.
- In a few the economy collapses in every region at once, thousands of loans default, and the loss is several times that.

The risk measures summarise that tail:
- **VaR(99.9%):** line up the 200,000 losses from smallest to largest; VaR is the one at position 199,800. Only 200 years are worse.
- **ES(99.9%):** the *average* of those 200 worst years. It says how bad "worse than VaR" is.
- **EC = VaR − EL.** The expected part is already covered by pricing and provisions; capital covers the rest.
""")

code(r"""
L = M(sc["loss"].to_numpy())
el = M(run["el_regulatory"])
var999, es999 = M(prim["VaR99.9"]), M(prim["ES99.9"])
fig, ax = plt.subplots(figsize=(9, 3.8))
bins = np.linspace(0, L.max() * 1.02, 160)
ax.hist(L, bins=bins, color=BLUE, edgecolor="white", linewidth=0.3)
ax.set_yscale("log")
for x, col, lab, yy in [(el, INK2, f"expected loss ${el:.1f}M", 0.6), (var999, ORANGE, f"VaR 99.9% ${var999:.0f}M", 0.35),
                        (es999, INK, f"ES 99.9% ${es999:.0f}M", 0.15)]:
    ax.axvline(x, color=col, lw=1.6, ls="--" if col == INK else "-")
    left = col == ORANGE  # VaR label sits left of its line so it does not cross the ES line
    ax.text(x - 4 if left else x + 4, ax.get_ylim()[1] * yy, lab, fontsize=9, color=col, ha="right" if left else "left")
ax.set_xlabel("annual loss on the performing book ($M)"); ax.set_ylabel("number of scenarios (log scale)")
ax.set_title(f"{len(L):,} simulated years, loan by loan (regional factors)")
save(fig, "loss_distribution"); plt.show()
""")

md(r"""
## 4. Derivation

**Step 1: the loss.** For loan $i$ in region $r$, with default indicator $D_i$:

$$L = \sum_i EAD_i\,LGD_i\,D_i, \qquad D_i = \mathbb 1\{\sqrt{\rho}\,Y_r + \sqrt{1-\rho}\,\varepsilon_i < N^{-1}(PD_i)\}, \qquad Y = LZ.$$

Given the factors, $E[D_i \mid Y] = p_i(Y_r)$. So $E[L] = \sum_i EAD_i\,LGD_i\,PD_i$ = EL, whatever the dependence.

**Step 2: risk measures.**

$$\text{VaR}_\alpha = \inf\{x : P(L \le x) \ge \alpha\}, \qquad \text{ES}_\alpha = E[L \mid L \ge \text{VaR}_\alpha], \qquad EC = \text{VaR}_{99.9\%} - EL.$$

From $n$ simulated losses:
- VaR is the $\lceil n\alpha \rceil$-th smallest loss;
- ES is the average of the $n(1-\alpha)$ largest.

**Why ES as well as VaR.**
- ES is **coherent**: in particular it is subadditive, $\text{ES}(A+B) \le \text{ES}(A) + \text{ES}(B)$, so merging two books never creates risk. VaR can violate this.
- ES also sees *how far* the tail extends, which VaR ignores.

**Step 3: Euler allocation.** ES is positively homogeneous: scaling every exposure by $t$ scales ES by $t$. Euler's theorem then gives an exact split:

$$\text{ES}_\alpha = \sum_j c_j, \qquad c_j = E[L_j \mid L \ge \text{VaR}_\alpha],$$

where $L_j$ is the loss of sub-portfolio $j$ (a loan, a region, a PD band). Each part's capital is its **average loss in the portfolio's bad years**. Parts that lose when the portfolio loses carry most of the capital; parts that lose at other times carry little. The EC version is $c_j - EL_j$, which adds up to ES − EL.

For a single small loan, $c_i \approx EAD_i\,LGD_i\,E[p_i(Y_r) \mid L \ge \text{VaR}]$: its exposure times its *tail PD*, the average PD in the bad scenarios.

**Step 4: granularity.** By the law of total variance,

$$L = \underbrace{E[L \mid Y]}_{\text{factor (large-pool) loss}} + \underbrace{\big(L - E[L \mid Y]\big)}_{\text{idiosyncratic noise}}, \qquad \text{Var}(L - E[L\mid Y] \mid Y) = \sum_i (EAD_i LGD_i)^2\,p_i(1-p_i).$$

The noise variance is a sum of squared exposures. Relative to the loss, its standard deviation shrinks like $1/\sqrt{\text{number of loans}}$ when exposures are similar. Two summaries of concentration:
- the Herfindahl index $\sum_i s_i^2$ of exposure shares;
- its inverse, the effective number of loans.

Basel's one-factor formula assumes the noise is zero. The loan-level engine measures it.

**Step 5: Monte Carlo error.**
- **VaR:** the number of draws below the true VaR is Binomial($n$, α), so the order statistics at $n\alpha \pm 1.96\sqrt{n\alpha(1-\alpha)}$ form a 95% confidence interval.
- **ES:** its standard error is roughly the standard deviation of the tail draws over $\sqrt{n(1-\alpha)}$.

Both shrink like $1/\sqrt n$. Only $n(1-\alpha)$ draws inform a 99.9% measure.

**Step 6: LGD that moves with the economy (sensitivity).** Regress each region's annual house-price change on its implied factor (Phase 6), $H_r = a_r + b_r Y_r$, for 2000–2019. Feed $H_r$ into the two house-price terms of the Phase 3 LGD model:
- LTV at default, with the house worth $V(1+H)^{0.5}$;
- the 12-month HPI change, equal to $H$.

At the base house-price change ($H = g$ = 3.47%) this returns the Phase 5 best-estimate LGD exactly. In a bad year it returns a higher LGD, in exactly the scenarios where defaults are high.
""")

md(r"""
## 5. Every variable

| Symbol | Meaning | Here |
|---|---|---|
| $L$ | one-year loss on the performing book | simulated |
| $D_i$ | 1 if loan $i$ defaults in the year | |
| $EAD_i, LGD_i, PD_i$ | Phase 5 IRB inputs | balance; downturn LGD; TTC PD |
| $Y, Z, L, \Sigma, \rho$ | regional factors, independent draws, Cholesky factor, factor correlation, loading | Phase 6 (ρ = 0.15) |
| $p_i(Y_r)$ | conditional PD | |
| α | confidence level | 99%, **99.9%**, 99.97% (the default rate of an AA bank) |
| $\text{VaR}_\alpha$, $\text{ES}_\alpha$ | quantile; average beyond it | |
| EL | expected loss $\sum EAD\cdot LGD\cdot PD$ | $36.7M |
| EC | $\text{VaR}_{99.9\%} - EL$ | primary capital measure; the ES version is $\text{ES}_{99.9\%} - EL$ |
| $c_j$ | Euler (ES) contribution of part $j$ | by region, PD band, loan |
| tail PD | $E[p_i(Y_r) \mid L \ge \text{VaR}]$ | |
| HHI, $1/\text{HHI}$ | exposure concentration; effective number of loans | |
| $H_r = a_r + b_r Y_r$ | regional house-price change given the factor | sensitivity only |
""")

md(r"""
## 6. Manual example

### 6.1 Three hypothetical loans, exactly (SYNTHETIC)

| Loan | Loss if it defaults (EAD × LGD) | PD |
|---|---|---|
| A | 100 | 10% |
| B | 60 | 20% |
| C | 40 | 30% |

One factor, ρ = 0.15. Three loans give $2^3 = 8$ default patterns. Each pattern's probability is $\int \prod_i p_i(z)^{D_i}(1-p_i(z))^{1-D_i}\,\varphi(z)\,dz$: given the economy the loans are independent, then average over the economy.
""")

code(r"""
d3["cum_prob"] = d3["prob"].cumsum()
print(d3.round(5).to_string(index=False))
h = run["hand"]
print(f"\nEL = {h['exact_EL']:.4f} (formula 100x0.10 + 60x0.20 + 40x0.30 = {h['EL_formula']:.1f})")
print("VaR 95%, ES 95% =", np.round(h["exact_VaR95_ES95"], 3), "   VaR 99%, ES 99% =", np.round(h["exact_VaR99_ES99"], 3))
""")

md(TXT["hand_exact"])

md(r"""
### 6.2 Twenty simulated years by hand (SYNTHETIC)

**Each year:**
1. Draw the economy $z$ and three own shocks ε.
2. Compute $X = 0.3873z + 0.9220\varepsilon$.
3. A loan defaults if $X$ is below its threshold: $N^{-1}(10\%) = -1.2816$, $N^{-1}(20\%) = -0.8416$, $N^{-1}(30\%) = -0.5244$.
""")

code(r"""
cols = ["year", "z", "eps_A", "eps_B", "eps_C", "loss_A", "loss_B", "loss_C", "loss"]
print(y20[cols].to_string(index=False))
print("\nsorted losses:", np.sort(y20["loss"].to_numpy()).tolist())
print(f"VaR 90% = {h['sim20_VaR90']:.0f};  ES 90% = {h['sim20_ES90']:.0f};  ES contributions A, B, C = {h['sim20_contrib90']}")
""")

md(TXT["hand_20"])

md(r"""
### 6.3 A real loan: F12Q40419884
""")

code(r"""
r = run["real_loan"]
print(json.dumps(r, indent=1, default=float))
""")

md(TXT["real_loan"])

md(r"""
## 7. Python implementation
""")

code(r"""
for f in (le.var_es, le.es_contributions, le.simulate_loan_level, le.lgd_given_h):
    print(inspect.getsource(f))
""")

md(r"""
**What each block does.**
- **`var_es`, `tail_mask`, `es_contributions`** implement Steps 2–3. ES and the Euler contributions use the *same* set of tail scenarios, so the contributions add up to ES exactly.
- **`simulate_loan_level`** works in blocks of 250 scenarios. For each block it:
  1. draws $Z$ and forms the factors $Y = LZ$;
  2. turns them into a default threshold per loan;
  3. draws 250 × 71,750 own shocks and compares them with the thresholds, which gives the defaults;
  4. multiplies the default matrix by a loans × segments matrix holding EAD × LGD, giving every region's and PD band's loss in one product.

  It stores the factors, segment losses and default counts, about 2 minutes per 100,000 scenarios. Float32 keeps each block near 300 MB.
- **The factor-level engine** reuses Phase 6:
  - each region's conditional loss $L_r(y)$ on a 3,201-point grid, interpolated at a million factor draws;
  - the same draws as Phase 6, so the primary 99.9% loss reproduces Phase 6's figure.
- **`lgd_given_h`** moves the two house-price terms of the Phase 3 LGD score. It returns the Phase 5 best estimate at the base house-price change; a test checks this.
- **`main`**, in order:
  1. fits the house-price link;
  2. runs nine views on the factor engine;
  3. runs the loan-level engine (200,000 scenarios with regions, 100,000 with one factor) and compares each with the large-pool loss on the *same* draws to isolate granularity;
  4. allocates ES by segment, from the loan-level run, and by loan, from the factor tail;
  5. builds the hand examples.
""")

md(r"""
## 8. Interpretation

### 8.1 Loan-level results and granularity
""")

code(r"""
t = lv[["engine", "dependence", "draws", "mean_loss", "VaR99", "VaR99.9", "VaR99.9_ci_lo", "VaR99.9_ci_hi", "ES99.9",
        "VaR99.97", "ES99.97", "EC_VaR", "EC_ES"]].copy()
for c in t.columns[3:]:
    t[c] = M(t[c])
print(t.round(2).to_string(index=False))
print(json.dumps(run["granularity"], indent=1, default=float))
print(json.dumps(run["loan_level"], indent=1, default=float))
""")

code(r"""
pr = pd.read_csv(OUT / "precision_run.csv")
t = pr[["view", "draws", "EL", "VaR99", "VaR99.9", "VaR99.9_ci_lo", "VaR99.9_ci_hi", "ES99.9", "ES99.9_se", "VaR99.97", "ES99.97",
        "EC_VaR", "EC_ES", "EC_vs_IRB"]].copy()
for c in t.columns[2:-1]:
    t[c] = M(t[c])
print(t.round(3).to_string(index=False))
print(f"Phase 5 closed form, one factor: {M(run['phase5_L_star']):.3f}M;  IRB capital (performing) {M(run['irb_capital_performing']):.3f}M")
""")

md(TXT["loan_level"])

code(r"""
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.plot(conv["draws"], M(conv["VaR"]), color=BLUE, marker="o", label="VaR 99.9%")
ax.fill_between(conv["draws"], M(conv["VaR_ci_lo"]), M(conv["VaR_ci_hi"]), color=BLUE, alpha=0.15, lw=0, label="95% interval")
ax.plot(conv["draws"], M(conv["ES"]), color=ORANGE, marker="o", label="ES 99.9%")
ax.fill_between(conv["draws"], M(conv["ES"] - 1.96 * conv["ES_se"]), M(conv["ES"] + 1.96 * conv["ES_se"]), color=ORANGE, alpha=0.15, lw=0)
ax.set_xscale("log"); ax.set_xlabel("number of simulated years (log scale)"); ax.set_ylabel("$M")
ax.set_title("Monte Carlo convergence of the loan-level tail"); ax.legend(fontsize=8, ncol=3, loc="lower right")
save(fig, "convergence"); plt.show()
conv.assign(**{c: M(conv[c]) for c in ["VaR", "VaR_ci_lo", "VaR_ci_hi", "ES", "ES_se"]}).round(3)
""")

md(r"""
### 8.2 Economic capital under different views (factor engine, 1,000,000 scenarios)
""")

code(r"""
t = fv[["view", "EL", "VaR99", "VaR99.9", "ES99.9", "VaR99.97", "EC_VaR", "EC_ES", "EC_vs_IRB"]].copy()
for c in t.columns[1:-1]:
    t[c] = M(t[c])
print(t.round(2).to_string(index=False))
irb = M(run["irb_capital_performing"])
fig, ax = plt.subplots(figsize=(9, 4.2))
lab = fv["view"].str.replace(" \\(.*\\)", "", regex=True)
yy = np.arange(len(fv))[::-1]
ax.barh(yy, M(fv["EC_VaR"]), color=[BLUE if i == 0 else "#9cc3f0" for i in range(len(fv))], height=0.6)
ax.axvline(irb, color=ORANGE, lw=1.6); ax.text(irb + 2, yy[0] + 0.45, f"IRB capital ${irb:.0f}M", color=ORANGE, fontsize=9)
for y_, x_ in zip(yy, M(fv["EC_VaR"])):
    ax.text(x_ - 2, y_, f"${x_:.0f}M", va="center", ha="right", fontsize=8, color="white" if y_ == yy[0] else INK)
ax.set_yticks(yy, lab, fontsize=8); ax.grid(axis="y", visible=False)
ax.set_xlabel("economic capital = VaR 99.9% − EL ($M)"); ax.set_title("Economic capital of the performing book, by view")
save(fig, "ec_by_view"); plt.show()
""")

md(TXT["views"])

code(r"""
fig, ax = plt.subplots(figsize=(8, 3.6))
yg = np.linspace(-3.5, 2.5, 50)
for r in cp.REGIONS:
    ax.scatter(Yhat.loc[H.index, r], H[r] * 100, color=REG_COL[r], s=18, label=r)
    ax.plot(yg, (link.loc[r, "a"] + link.loc[r, "b"] * yg) * 100, color=REG_COL[r], lw=1.2)
ax.axvline(norm.ppf(0.001), color=INK2, lw=1, ls=":"); ax.text(norm.ppf(0.001) + 0.05, 14, "1-in-1,000\neconomy", fontsize=8, color=INK2)
ax.axhline(0, color=INK2, lw=0.8)
ax.set_xlabel("implied regional factor (Phase 6; negative = bad year)"); ax.set_ylabel("house-price change in the year (%)")
ax.set_title("House prices fall when the regional factor is bad (2000–2019)"); ax.legend(fontsize=8, ncol=4, loc="upper left")
save(fig, "house_prices_vs_factor"); plt.show()
link.round(4)
""")

md(TXT["link"])

md(r"""
### 8.3 Who uses the capital? Euler allocation of ES(99.9%)
""")

code(r"""
s = seg.copy()
for c in ["es_contribution", "el", "ead", "irb_capital", "ec_es"]:
    s[c] = M(s[c])
s["share_ead"] = s.groupby("dimension")["ead"].transform(lambda x: x / x.sum())
s["share_ec"] = s.groupby("dimension")["ec_es"].transform(lambda x: x / x.sum())
s["share_irb"] = s.groupby("dimension")["irb_capital"].transform(lambda x: x / x.sum())
print(s[["dimension", "key", "ead", "el", "es_contribution", "ec_es", "irb_capital", "share_ead", "share_ec", "share_irb"]].round(3).to_string(index=False))
b = s[s.dimension == "pd_band"]
fig, ax = plt.subplots(figsize=(9, 3.6))
x = np.arange(len(b)); wd = 0.27
ax.bar(x - wd, b["share_ead"] * 100, wd, color=INK2, label="share of exposure")
ax.bar(x, b["share_irb"] * 100, wd, color=ORANGE, label="share of IRB capital")
ax.bar(x + wd, b["share_ec"] * 100, wd, color=BLUE, label="share of EC (ES Euler)")
ax.set_xticks(x, b["key"], rotation=20, fontsize=8); ax.set_ylabel("%"); ax.set_xlabel("TTC PD band")
ax.set_title("Capital follows default risk, not exposure"); ax.legend(fontsize=8)
save(fig, "allocation_pd_band"); plt.show()
print(json.dumps(run["allocation"], indent=1, default=float))
""")

md(TXT["allocation"])

md(r"""
## 9. Limitations
""" + TXT["limitations"])

md(r"""
## 10. Banking applications
""" + TXT["applications"])

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks" / "07_portfolio_capital.ipynb"
nbf.write(nb, out)
print(out)
