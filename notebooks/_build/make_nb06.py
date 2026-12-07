"""Writes notebooks/06_gaussian_copula.ipynb (then executed with nbconvert)."""
import nbformat as nbf
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# 06 · The multivariate Gaussian copula: regional factors

**Phase 6.** This notebook explains and checks `python -m src.models.copula`, which writes `data/outputs/phase6/`.

Phase 5 put every borrower on **one** economy. That is the Basel assumption, and it says a crash in California and a crash in New York are the same event. Here the economy has **four parts, one per US Census region**, joined by a correlation matrix Σ. The joint behaviour of all borrowers is then a **multivariate Gaussian copula**.

Three questions:
1. How correlated are the regions' economies? The data are 2000–2019 regional default rates.
2. Is the correlation matrix valid, and does the simulated copula behave as the theory says?
3. How much does regional diversification lower the 1-in-1,000-year loss of the December 2019 book?

**This is an indicative, educational model. It makes no claim of regulatory compliance.**

| # | Point | Section |
|---|---|---|
| 1–2 | The real-world problem, and why the model exists | §1 |
| 3 | Assumptions | §2 |
| 4 | Intuition | §3 |
| 5 | Derivation | §4 |
| 6 | Every variable | §5 |
| 7 | Manual example: three hypothetical borrowers in two regions, then real data | §6 |
| 8–9 | Python implementation, and what each block does | §7 |
| 10 | Interpretation: Σ, the copula checks, the loss distribution | §8 |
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
from src.models import copula as cp, vasicek as v

OUT = path("outputs") / "phase6"
FIG = ROOT / "reports" / "figures" / "phase6"
FIG.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 170)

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

run = json.loads((OUT / "copula_run.json").read_text())
params = pd.read_csv(OUT / "copula_factor_estimates.csv", index_col=0)
Sigma = pd.read_csv(OUT / "copula_sigma.csv", index_col=0)
Sigma_diff = pd.read_csv(OUT / "copula_sigma_differences.csv", index_col=0)
chol = pd.read_csv(OUT / "copula_cholesky.csv", index_col=0)
eig = pd.read_csv(OUT / "copula_eigen.csv")
Yhat = pd.read_csv(OUT / "copula_implied_factors.csv", index_col=0)
tail = pd.read_csv(OUT / "copula_tail_ratio.csv")
pairs = pd.read_csv(OUT / "copula_pair_table.csv")
var = pd.read_csv(OUT / "copula_loss_variants.csv")
regtail = pd.read_csv(OUT / "copula_regional_tail.csv")
conv = pd.read_csv(OUT / "copula_mc_convergence.csv")
boot = pd.read_csv(OUT / "copula_bootstrap.csv")
hand = pd.read_csv(OUT / "copula_hand_examples.csv")
lgrid = pd.read_csv(OUT / "copula_loss_grid_regulatory.csv")
rates_all = cp.regional_rates(CFG["copula"]["full_years"])
""")

md(r"""
## 1. The problem, and why the model exists

**The problem.** Capital depends on how losses move **together**. Phase 5 gave one answer: every borrower shares the same national economy, with asset correlation 0.15. That has two consequences:
- **No geographic diversification.** A bank with loans spread over four regions holds the same capital as one with all of them in a single state.
- **One number for all dependence.** A regional bust, such as Texas oil in 1986 or New England in 1990, cannot be represented.

**Why the model exists.** A **copula** is the part of a joint distribution that describes dependence, separated from the individual (marginal) distributions:
- **Sklar's theorem (1959):** any joint distribution = its margins + a copula.
- So each borrower keeps its own PD from Phase 3 (the margin), and the copula alone decides how defaults cluster.
- The **Gaussian copula** is the dependence structure of a multivariate normal. Li (2000) brought it to credit for pricing CDOs. Banks' economic-capital models (CreditMetrics, Moody's KMV Portfolio Manager) use its **multi-factor** form: borrowers load on correlated factors for regions, industries or countries.

Phase 5's Vasicek model is the one-factor special case. Here the factors are the four Census regions, so Σ is a 4 × 4 matrix estimated from data.
""")

md(r"""
## 2. Assumptions

1. **Four systematic factors,** one per Census region (Northeast, Midwest, South, West), jointly normal with unit variances and correlation matrix Σ.
2. **Each borrower loads on their own region only:** $X_i = \sqrt{\rho_r}\,Y_r + \sqrt{1-\rho_r}\,\varepsilon_i$, with $\varepsilon_i$ independent of everything else.
3. **Default when $X_i < N^{-1}(PD_i)$,** exactly as in Phase 5, so each borrower's PD is unchanged.
4. **The Gaussian copula:** all latent variables are jointly normal. This implies **no tail dependence** (§4, Step 5).
5. **Within a region the pool is large:** given $Y_r$, the region's loss equals its conditional expectation. Loan-by-loan simulation with idiosyncratic defaults is Phase 7.
6. **Σ is constant over time and estimated from 20 annual observations** (2000–2019), as known at the reporting date (decision V5).
7. **Loadings $\rho_r$ = 0.15 in every region** for the primary case (decision V1); the estimated $\rho_r$ are a sensitivity.
""")

md(r"""
## 3. Intuition

Go back to Phase 5's picture: borrowers standing on a moving floor, defaulting if they sink below a line. Now there are **four floors**, one per region, and the floors are tied together by springs:
- **Stiff springs (Σ near 1):** the floors move as one, and this is Phase 5 again. Diversifying across regions does nothing.
- **Loose springs (Σ near 0):** a bad year in the West is usually an ordinary year elsewhere, so the national book rarely has a terrible year. Diversification is large.

The data decide how stiff the springs are. The chart shows the four regions' annual default rates: they rose and fell together in 2008–2012. The West rose more and fell faster, but in the same years.
""")

code(r"""
fig, ax = plt.subplots(figsize=(9, 3.8))
for r in cp.REGIONS:
    ax.plot(rates_all.index, rates_all[r] * 100, color=REG_COL[r], label=r, marker="o", ms=3)
ax.axvspan(2019.5, rates_all.index.max() + 0.5, color=GRID, alpha=0.5, lw=0)
ax.text(2020, 3.6, "after the reporting date:\nnot used for Σ", fontsize=8, color=INK2)
ax.set_ylabel("% of loans defaulting in the year"); ax.set_title("Regional annual default rates move together")
ax.legend(ncol=4, loc="upper left")
save(fig, "regional_default_rates"); plt.show()
""")

md(r"""
## 4. Derivation

**Step 1: the factors.** Draw independent standard normals $Z = (Z_1, \dots, Z_4)$ and set $Y = L Z$, where $L$ is the **Cholesky factor** of Σ: lower triangular, with $LL^\top = \Sigma$. Then $\text{Cov}(Y) = L\,\text{Cov}(Z)\,L^\top = LL^\top = \Sigma$.

For a 2 × 2 matrix with correlation $r$: $L = \begin{pmatrix} 1 & 0 \\ r & \sqrt{1-r^2}\end{pmatrix}$, so $Y_1 = Z_1$ and $Y_2 = rZ_1 + \sqrt{1-r^2}\,Z_2$. The 4 × 4 case uses the same recursion (§6.3).

**Step 2: the borrowers.** $X_i = \sqrt{\rho_r}\,Y_r + \sqrt{1-\rho_r}\,\varepsilon_i$ has variance $\rho_r + (1-\rho_r) = 1$. For two different borrowers, $i$ in region $r$ and $j$ in region $s$:

$$\text{corr}(X_i, X_j) = \sqrt{\rho_r}\sqrt{\rho_s}\,\text{corr}(Y_r, Y_s) = \sqrt{\rho_r\rho_s}\,\Sigma_{rs}.$$

The vector $X$ is multivariate normal. Its copula, the joint distribution of $U_i = N(X_i)$, is the **Gaussian copula** with this correlation matrix. Default is $U_i < PD_i$, so each margin is exactly $PD_i$.

**Step 3: joint default.** For two borrowers with asset correlation $a$:

$$P(D_i = D_j = 1) = N_2\big(N^{-1}(PD_i), N^{-1}(PD_j); a\big), \qquad \text{corr}(D_i, D_j) = \frac{N_2(\cdot) - PD_i PD_j}{\sqrt{PD_i(1-PD_i)PD_j(1-PD_j)}},$$

where $N_2$ is the bivariate normal CDF. The **default correlation** is much smaller than the asset correlation: 0.15 becomes about 0.016 for two 1% borrowers.

**Step 4: estimating ρ_r and Σ.** Conditional on its factor, region $r$'s large-pool default rate is $DR_{rt} = N\big((N^{-1}(PD_r) - \sqrt{\rho_r}Y_{rt})/\sqrt{1-\rho_r}\big)$. Take $N^{-1}$ of both sides:

$$y_{rt} \equiv N^{-1}(DR_{rt}) = \frac{N^{-1}(PD_r)}{\sqrt{1-\rho_r}} - \sqrt{\frac{\rho_r}{1-\rho_r}}\;Y_{rt}.$$

So $y_{rt}$ is a linear function of $Y_{rt}$:
- $\text{Var}(y_r) = \rho_r/(1-\rho_r)$, giving $\rho_r = s_r^2/(1+s_r^2)$, Phase 5's estimator region by region;
- $\text{corr}(y_r, y_s) = \text{corr}(Y_r, Y_s) = \Sigma_{rs}$. Both regions have the same negative sign on $Y$, so the signs cancel.

**Σ is the correlation matrix of the probit default rates.** Under normality this is the maximum-likelihood estimate. Inverting the same line gives each year's **implied factor** $\hat Y_{rt}$.

**Step 5: no tail dependence.** For the Gaussian copula with correlation $r < 1$:

$$\lambda_L = \lim_{q \to 0} P(U_2 \le q \mid U_1 \le q) = \lim_{q\to 0} \frac{N_2(N^{-1}(q), N^{-1}(q); r)}{q} = 0.$$

Extreme events become *independent* in the far tail, however high $r$ is. This is the main known weakness of the Gaussian copula.

**Step 6: the portfolio loss.** With region $r$'s loss $L_r(y) = \sum_{i \in r} EAD_i\,LGD_i\,p_i(y)$:

$$L = \sum_r L_r(Y_r), \qquad E[L] = \sum_i EAD_i\,LGD_i\,PD_i \text{ (whatever Σ is)}.$$

Two bounds hold:
- **Upper bound (comonotone, Σ = 1):** all regions have their 1-in-1,000 year together, so $q_{99.9\%} = \sum_r L_r(z^*)$ = Phase 5's $\sum(K + EL)$.
- **Below it, any Σ < 1** gives a lower 99.9% loss. It has no closed form, so it is found by Monte Carlo.
""")

md(r"""
## 5. Every variable

| Symbol | Meaning | Here |
|---|---|---|
| $r, s$ | region index | Northeast, Midwest, South, West |
| $Y_r$ | region $r$'s economy (factor), standard normal | simulated; implied values by year in §8.1 |
| $\Sigma$ | 4 × 4 correlation matrix of the factors | estimated, 2000–2019 |
| $L$ | Cholesky factor, $LL^\top = \Sigma$ | §6.3 |
| $Z$ | independent standard normals | drawn |
| $\rho_r$ | loading: within-region asset correlation | **0.15** (primary); estimated 4.0–8.2% (sensitivity) |
| $\sqrt{\rho_r\rho_s}\Sigma_{rs}$ | asset correlation of two borrowers in regions $r, s$ | 0.139–0.150 at the primary setting |
| $X_i, \varepsilon_i$ | latent asset value; idiosyncratic shock | |
| $U_i = N(X_i)$ | copula variable, uniform on (0, 1) | |
| $PD_i, LGD_i, EAD_i$ | Phase 5 IRB inputs: TTC PD, downturn LGD, balance | 71,750 performing loans |
| $y_{rt}$ | probit of region $r$'s default rate in year $t$ | |
| $L_r(y)$ | region $r$'s loss given its factor | evaluated on a grid of 3,201 points |
| $q_\alpha$ | α-quantile of the annual loss | α = 99.9% |
| UL | unexpected loss, $q_{99.9\%} - E[L]$ | the capital-like quantity |
| Diversification benefit | $1 - UL / UL_{\text{comonotone}}$ | |
""")

md(r"""
## 6. Manual example

### 6.1 Three hypothetical borrowers in two regions (SYNTHETIC)

**Setup.** Factor correlation $\Sigma_{12} = 0.6$; loadings $\rho = 0.15$ in both regions ($\sqrt{0.15} = 0.3873$, $\sqrt{0.85} = 0.9220$).

| Borrower | Region | PD | Default threshold $N^{-1}(PD)$ | Own shock ε |
|---|---|---|---|---|
| A | 1 | 2% | −2.0537 | +0.3 |
| B | 1 | 5% | −1.6449 | −1.2 |
| C | 2 | 3% | −1.8808 | −1.6 |

**Cholesky.** $L = \begin{pmatrix}1 & 0\\0.6 & \sqrt{1-0.36}\end{pmatrix} = \begin{pmatrix}1 & 0\\0.6 & 0.8\end{pmatrix}$.

**One scenario.** Draw $Z = (-1.5, +0.5)$. Then:
- $Y_1 = -1.5$;
- $Y_2 = 0.6 \times (-1.5) + 0.8 \times 0.5 = -0.5$.

Region 1 has a bad year, region 2 a mild one.

**Latent values $X = 0.3873\,Y_r + 0.9220\,\varepsilon$:**

| Borrower | Calculation | X | Compared with threshold | Outcome |
|---|---|---|---|---|
| A | 0.3873 × (−1.5) + 0.9220 × 0.3 | −0.3044 | above −2.0537 | survives |
| B | 0.3873 × (−1.5) + 0.9220 × (−1.2) | **−1.6873** | **below** −1.6449 | **defaults** |
| C | 0.3873 × (−0.5) + 0.9220 × (−1.6) | −1.6688 | above −1.8808 | survives |

**Conditional PDs in this scenario**, $p = N((N^{-1}(PD) - 0.3873\,Y_r)/0.9220)$:
- A: 2% → 5.51%;
- B: 5% → 12.43%;
- C: 3% → 3.36%.

Region 1's bad year more than doubles A's and B's risk. C's barely moves.

**Pairs.**
- A and B share region 1, so their asset correlation is 0.15. $P(\text{both default}) = N_2(-2.0537, -1.6449; 0.15) = 0.195\%$, against 0.10% if independent. Default correlation is **3.1%**.
- A and C are in different regions, so their asset correlation is 0.15 × 0.6 = 0.09. $P(\text{both}) = 0.095\%$ vs 0.06% independent. Default correlation is **1.5%**.
""")

code(r"""
L2 = cp.cholesky([[1, 0.6], [0.6, 1]]); z = np.array([-1.5, 0.5]); y = L2 @ z
print("L =", L2.round(4).tolist(), " Y =", y.round(4).tolist())
print(f"P(A and B) = {cp.joint_default_prob(0.02, 0.05, 0.15):.6f}, default corr {cp.default_correlation(0.02, 0.05, 0.15):.4f}")
print(f"P(A and C) = {cp.joint_default_prob(0.02, 0.03, 0.09):.6f}, default corr {cp.default_correlation(0.02, 0.03, 0.09):.4f}")
hand.round(5)
""")

md(r"""
### 6.2 Σ from real data: one entry by hand

Take the Midwest and South rows of `regional_default_rates.csv` for 2000–2019:
1. Apply `NORM.S.INV` to each of the 2 × 20 rates.
2. Take `CORREL` of the two columns of 20 probits. The answer is **0.9726**, the largest entry of Σ.
3. Take `VAR.P` of each column: Midwest 0.04190, so $\rho_{MW} = 0.04190/1.04190 = 4.02\%$.

The table below shows all four regions. The last two columns are the Phase 5 binomial MLE on the same series: the probit estimate agrees to within 0.05 percentage points.
""")

code(r"""
print(params[["probit_mean", "probit_var", "rho", "pd", "rho_phase5_binomial", "pd_phase5_binomial"]].round(5))
print(); print("Sigma (probit levels)"); print(Sigma.round(4))
""")

md(r"""
### 6.3 The 4 × 4 Cholesky factor by hand

The Cholesky recursion fills $L$ row by row:

$$L_{11} = 1, \quad L_{j1} = \Sigma_{j1}, \quad L_{jk} = \frac{\Sigma_{jk} - \sum_{m<k} L_{jm}L_{km}}{L_{kk}}\ (k<j), \quad L_{jj} = \sqrt{1 - \sum_{m<j} L_{jm}^2}.$$

**Row 2 (Midwest):**
- $L_{21} = 0.9531$;
- $L_{22} = \sqrt{1 - 0.9531^2} = 0.3025$.

**Row 3 (South):**
- $L_{31} = 0.9273$;
- $L_{32} = (0.9726 - 0.9273 \times 0.9531)/0.3025 = 0.2933$;
- $L_{33} = \sqrt{1 - 0.9273^2 - 0.2933^2} = 0.2323$.

**Row 4 (West):**
- $L_{41} = 0.9445$;
- $L_{42} = (0.9536 - 0.9445 \times 0.9531)/0.3025 = 0.1763$;
- $L_{43} = (0.9413 - 0.9445 \times 0.9273 - 0.1763 \times 0.2933)/0.2323 = 0.0588$;
- $L_{44} = \sqrt{1 - 0.9445^2 - 0.1763^2 - 0.0588^2} = 0.2709$.

The first column is large: every region is mostly the Northeast's draw, $Z_1$, which acts as the common national shock. Each region's own shock adds only 0.23–0.30.
""")

code(r"""
L = chol.to_numpy()
print(chol.round(6)); print("max |L L' - Sigma| =", np.abs(L @ L.T - Sigma.to_numpy()).max())
""")

md(r"""
### 6.4 A real scenario: replaying 2009

Inverting Step 4 gives the factor value each region had in each year (`copula_implied_factors.csv`). In **2009** every region was between **−2.19 and −2.31** standard deviations: a 1-in-70 to 1-in-95-year draw, in all four regions at once.

**Loan F12Q40419884** is in California, so it sits in the West, and its TTC PD is 0.2223%. Its conditional PD under the West's 2009 factor (−2.305), at the primary loading 0.15:

$$N\Big(\frac{N^{-1}(0.002223) - 0.3873 \times (-2.305)}{0.9220}\Big) = N\Big(\frac{-2.8447 + 0.8928}{0.9220}\Big) = N(-2.1170) = 1.71\%,$$

about 7.7 times its average. Replaying all four 2009 factors on the whole December 2019 book gives a loss of **$117.9M**, about 3.2 times the expected loss of $36.7M.
""")

code(r"""
print(Yhat.loc[[2008, 2009, 2010, 2011]].round(3))
r0 = run["real_loan"]
print(f"F12Q40419884: PD {r0['pd']:.6f}, West 2009 factor {r0['implied_factors_2009']['West']:.4f} -> conditional PD "
      f"{r0['conditional_pd_2009_west_rho015']:.5f}; book loss at the 2009 factors {r0['book_loss_at_2009_factors_rho015']:,.0f}")
""")

md(r"""
## 7. Python implementation
""")

code(r"""
for f in (cp.cholesky, cp.fit_factor_model, cp.regional_loss_grid, cp.losses_from_factors, cp.comonotone_quantile):
    print(inspect.getsource(f))
""")

md(r"""
**What each block does.**
- `check_correlation` / `cholesky` test every property of a correlation matrix: symmetric, unit diagonal, entries in [−1, 1], positive definite. `cholesky` **refuses** a matrix that fails, so a bad Σ cannot silently produce wrong simulations.
- `nearest_correlation` (Higham's alternating projections) repairs a non-positive-definite matrix. That can happen with hand-set or stressed matrices. None of the 1,000 bootstrap matrices needed it.
- `fit_factor_model` takes probits, then:
  - $\rho_r = s^2/(1+s^2)$ and $PD_r = N(\bar y\sqrt{1-\rho_r})$;
  - Σ = the correlation of the probits (or of their year-on-year changes, as a sensitivity).
- `regional_loss_grid` evaluates $L_r(y)$ for all 71,750 loans on a grid of 3,201 factor values, once per region. `losses_from_factors` then interpolates it for a million scenarios. The interpolation error is at most $1.3\times10^{-6}$ (relative), checked against exact values.
- `main`:
  1. estimates Σ;
  2. runs the copula checks;
  3. simulates 1,000,000 draws of $Z$, reused across every variant (common random numbers), so that differences between variants are not simulation noise;
  4. adds a distribution-free order-statistic confidence interval for each quantile;
  5. bootstraps Σ in 3-year blocks, resampling all regions together.
""")

md(r"""
## 8. Interpretation

### 8.1 How correlated are the regions?
""")

code(r"""
fig, ax = plt.subplots(figsize=(4.8, 4.0))
S = Sigma.to_numpy()
im = ax.imshow(S, cmap="Blues", vmin=0.85, vmax=1.0)
ax.set_xticks(range(4), cp.REGIONS, rotation=30); ax.set_yticks(range(4), cp.REGIONS); ax.grid(False)
for i in range(4):
    for j in range(4):
        ax.text(j, i, f"{S[i, j]:.3f}", ha="center", va="center", color="white" if S[i, j] > 0.95 else INK, fontsize=10)
ax.set_title("Σ: correlation of regional factors, 2000–2019")
fig.colorbar(im, ax=ax, shrink=0.8)
save(fig, "sigma_heatmap"); plt.show()
print("eigenvalues and share of variance:"); print(eig.round(4))
print(); print("Sigma from year-on-year changes:"); print(Sigma_diff.round(4))
print(f"\naverage pair correlation implied by the regions {run['avg_pair_corr_regions_estimated']:.4f}"
      f" vs national one-factor estimate (Phase 5) {run['rho_national_phase5']:.4f}")
""")

md(r"""
**What Σ says.**
- **The regions are almost one economy.** Factor correlations run from **0.927** (Northeast–South) to **0.973** (Midwest–South).
  - The first eigenvalue carries **96.2%** of the variance: one national factor explains nearly all regional movement in default rates.
  - Mortgage credit in 2000–2019 was driven by one national housing and rate cycle.
- **Year-on-year changes are less correlated** (0.86–0.94). Levels share a slow common trend that inflates their correlation, while changes measure whether regions *move* together from year to year. This is the main estimation uncertainty and is shown as a sensitivity.
- **The West is twice as sensitive** (ρ 8.2% against about 4%), but it moves in step with the others. The difference is in amplitude, not in timing.
- **It reconciles with Phase 5.** Weighted by loans at risk, the regional model implies an average pair correlation of **4.87%**. The national one-factor estimate is 4.77%, well inside its 1.2–6.6% bootstrap interval.
- **Uncertainty.** With 20 overlapping years Σ is imprecise. The 90% bootstrap intervals for its entries run from roughly 0.65–0.90 at the bottom to 0.97–0.99 at the top.
""")

code(r"""
b = boot.filter(like="-").quantile([0.05, 0.5, 0.95]).T
b.columns = ["5%", "median", "95%"]; b.round(3)
""")

md(r"""
### 8.2 Does the simulated copula behave as the theory says?
""")

code(r"""
c = run["checks"]
print(json.dumps({k: c[k] for k in ["symmetric", "unit_diagonal", "positive_definite", "min_eigenvalue", "condition_number",
                                     "cholesky_max_abs_error", "sim_corr_max_abs_error", "ks_pvalues_uniform",
                                     "most_correlated_pair", "kendall_tau_formula", "kendall_tau_sample_20k",
                                     "spearman_formula", "spearman_sample"]}, indent=1, default=float))
qq = np.logspace(-12, -0.5, 200)
fig, ax = plt.subplots(figsize=(8, 3.6))
for r, col, lab in [(c["r_max"], BLUE, f"factors, Midwest–South (r = {c['r_max']:.3f})"),
                    (0.15 * c["r_max"], ORANGE, f"two borrowers in those regions (r = {0.15 * c['r_max']:.3f})")]:
    ax.plot(qq, [cp.lower_tail_ratio(q, r) for q in qq], color=col, label=lab)
mc_pts = tail.dropna()
ax.scatter(mc_pts["q"], mc_pts["monte_carlo"], color=INK, s=25, zorder=3, label="Monte Carlo, 200,000 draws")
ax.set_xscale("log"); ax.set_ylim(0, 1); ax.invert_xaxis()
ax.set_xlabel("q (how extreme, log scale)"); ax.set_ylabel("P(U₂ ≤ q | U₁ ≤ q)")
ax.set_title("No tail dependence: joint extremes fade, slowly"); ax.legend(fontsize=8, loc="upper right")
save(fig, "tail_ratio"); plt.show()
""")

md(r"""
**The checks pass:**
- **Σ is a valid correlation matrix.** It is symmetric with a unit diagonal. Its smallest eigenvalue is 0.023, so it is positive definite, but its condition number is 170, so it is close to singular.
- **The Cholesky factor** reconstructs Σ to $10^{-16}$.
- **Simulated correlations.** 200,000 simulated factor draws reproduce Σ to within 0.0003.
- **Margins.** Each $U$ margin is uniform (Kolmogorov–Smirnov p-values 0.10–0.51).
- **Rank correlations.** Kendall's τ (0.8515 sample vs 0.8507 formula) and Spearman's ρ (0.9702 vs 0.9700) match their closed forms.

**Tail dependence.** Even at r = 0.973, the chance that the South is in its worst 1-in-1,000 when the Midwest is falls to 69%. In the limit it goes to 0, slowly: at q = 10⁻¹² it is still 40%. For two individual borrowers (r = 0.146) joint extremes fade much faster.

This is exactly the criticism of the Gaussian copula after 2008: it lets crises *decouple* in the far tail. The spec limits the project to the Gaussian copula; §9 records this as a limitation.
""")

md(r"""
### 8.3 The December 2019 book: how much does regional diversification save?
""")

code(r"""
t = var[["variant", "EL_exact", "q99.9", "q99.9_ci_lo", "q99.9_ci_hi", "ul99.9", "comonotone_q99.9",
         "diversification_benefit_99.9", "ul999_vs_onefactor_same_draws"]].copy()
for col in t.columns[1:7]:
    t[col] = t[col] / 1e6
t.round(4)
""")

code(r"""
y = lgrid["y"].to_numpy(); G = lgrid[cp.REGIONS].to_numpy().T
Z = np.random.default_rng(2024).standard_normal((1_000_000, 4))
curves = {"one factor (Phase 5)": None,                      # every region on the same draw
          "regions, estimated Σ (primary)": Sigma.to_numpy(),
          "regions independent (Σ = I)": np.eye(4)}
fig, ax = plt.subplots(figsize=(8, 3.8))
for (lab, S_), col in zip(curves.items(), [INK2, BLUE, ORANGE]):
    Y_ = np.repeat(Z[:, :1], 4, axis=1) if S_ is None else cp.sample_factors(S_, 0, Z=Z)
    Ls = np.sort(cp.losses_from_factors(Y_, G, y).sum(axis=1))[::-1] / 1e6
    ax.plot(Ls, np.arange(1, Ls.size + 1) / Ls.size, color=col, label=lab)
ax.set_yscale("log"); ax.set_ylim(1e-5, 1); ax.set_xlim(0, 350)
ax.axhline(0.001, color=INK2, lw=1, ls="--"); ax.text(345, 0.0013, "1 in 1,000 years", fontsize=8, color=INK2, ha="right")
ax.axvline(run["book_EL"] / 1e6, color=INK2, lw=1, ls=":")
ax.text(run["book_EL"] / 1e6 + 3, 3e-5, f"expected loss ${run['book_EL'] / 1e6:.1f}M", fontsize=8, color=INK2)
ax.set_xlabel("annual loss on the performing book ($M)"); ax.set_ylabel("probability loss is at least this")
ax.set_title("Loss tail: one factor vs four regional factors (loadings 0.15)"); ax.legend(fontsize=8)
save(fig, "loss_tail_regions"); plt.show()
""")

md(r"""
**Reading the result** (loadings 0.15 everywhere; expected loss $36.7M in every case):

| Dependence | 99.9% loss | Unexpected loss | vs one factor |
|---|---|---|---|
| One factor (Phase 5, closed form) | $193.3M | $156.6M | — |
| **Regions, estimated Σ (primary)** | **$186.5M** (95% CI 185.0–188.5) | **$149.8M** | **−4.3%** (−3.6% on the same draws) |
| Regions, Σ from year-on-year changes | $181.5M | $144.8M | −7.5% |
| Regions, Σ from 2000–2025 | $186.1M | $149.4M | −4.6% |
| Regions independent (Σ = I) | $99.6M | $63.0M | −60% |

- **Regional diversification is worth about 4% of unexpected loss** with the estimated Σ. Because the regions moved together, splitting the book four ways barely helps.
- **If the regions were independent,** unexpected loss would fall by 60% (the total 99.9% loss by 48%). That is the size of the error a model makes if it **assumes** diversification the data do not show.
- **The estimated loadings** (4–8%) cut the 99.9% loss to about $95M, compared with $98M for the one-factor estimated-ρ model. The level is set by ρ; Σ only trims it.
- **Monte Carlo precision.** The two "vs one factor" numbers differ because:
  - −4.3% compares with the closed form;
  - −3.6% compares with the one-factor simulation on the same draws, whose own 99.9% point sits 0.6% below the closed form by chance.

  Both are inside the simulation error. With $10^6$ draws the 99.9% quantile has a relative standard deviation of 0.26%.
""")

code(r"""
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.hist(boot["diversification_benefit"] * 100, bins=40, color=BLUE, edgecolor="white")
p = var.set_index("variant").loc["Regions, rho_r 0.15, estimated Sigma (primary)", "diversification_benefit_99.9"] * 100
ax.axvline(p, color=ORANGE, lw=2); ax.text(p + 0.4, ax.get_ylim()[1] * 0.85, f"point estimate {p:.1f}%", fontsize=9)
ax.set_xlabel("diversification benefit: 1 − UL / UL(one factor), %"); ax.set_ylabel("bootstrap samples")
ax.set_title("How sure are we? 1,000 block-bootstrap Σ's")
save(fig, "bootstrap_benefit"); plt.show()
print(boot[["q999", "diversification_benefit"]].quantile([0.05, 0.5, 0.95]).round(4))
print(conv.round(5))
""")

md(r"""
**Uncertainty.**
- **Bootstrap.** The diversification benefit has a 90% interval of **2.1%–12.1%**, and the 99.9% loss of $174M–$190M. The distribution is skewed to the right: resamples that contain fewer of the 2008–2011 crisis years show weaker co-movement between regions, and so more diversification.
- **Monte Carlo** error falls as $1/\sqrt{n}$: the relative standard deviation is 15% at $10^3$ draws, 6.2% at $10^4$, 1.3% at $10^5$ and 0.26% at $10^6$.
""")

code(r"""
r = regtail.copy()
for col in ["ead", "el", "irb_capital", "mean_loss_in_worst_0.1pct", "standalone_q999"]:
    r[col] = r[col] / 1e6
r.round(2)
""")

md(r"""
**Where the bad years hit.** Averaged over the worst 0.1% of scenarios, the four regions lose $68M, $59M, $66M and $26M. Each is a little *more* than its own standalone 99.9% loss: in the worst national years every region is in its own tail, as in 2009.

The West has 28% of the exposure but only about 12% of the tail loss. It has the lowest TTC PDs (1.1%) and the most home equity.

How to split capital across regions, with Euler / expected-shortfall contributions, is Phase 7.
""")

md(r"""
## 9. Limitations

1. **No tail dependence.** The Gaussian copula lets extremes decouple. A Student-t copula would keep joint crashes together, but the spec limits this project to the Gaussian copula.
2. **Σ is estimated from 20 overlapping, trending annual observations.** Levels and changes give 0.93–0.97 and 0.86–0.94, and the bootstrap intervals are wide. The result is dominated by one event, 2008–2011.
3. **Constant correlation.** In reality correlations rise in crises. A Σ fitted to calm years would understate the tail, and one fitted to crisis years would overstate the calm.
4. **Four regions are coarse.** A state-level or MSA-level shock, such as Texas in 1986 or a hurricane, is averaged away. Division- or state-level factors would need many more parameters than 20 years can support.
5. **Single loading per region.** Borrowers in a region differ in sensitivity (LTV, loan type), but all load on their region with the same ρ_r.
6. **Large pool within each region,** and fixed LGD given default. Idiosyncratic defaults, finite granularity and LGD risk come in Phase 7.
7. **One period, normal factors,** as in Phase 5: no multi-year recession dynamics.
8. **Indicative only.** No regulatory model recognises this diversification; Basel IRB deliberately uses one factor.
""")

md(r"""
## 10. Banking applications

- **Economic capital (Phase 7).** Bank EC models (CreditMetrics, Moody's Portfolio Manager, internal ICAAP models) are multi-factor Gaussian copulas like this one, with factors for regions, industries and countries.
- **Concentration risk (Pillar 2).** Basel's one-factor Pillar 1 ignores concentration. Supervisors expect banks to measure it under Pillar 2, and a regional factor model is the standard tool. Here the result is reassuring in one direction only: geographic spread does **not** protect a US mortgage book much.
- **Limits and pricing.** Regional exposure limits, and pricing that rewards diversification, need Σ. With Σ ≈ 0.95, a bank should not pay much for geographic diversification within US mortgages.
- **Stress testing (Phase 8).** A scenario is a set of factor values: the 2009 replay above ($117.9M) is one. Conditioning on chosen regional shocks gives regional stress losses.
- **Structured credit.** The same machinery prices CDO and MBS tranches. The Gaussian copula's thin joint tail is why senior tranches looked safe before 2008.
- **Model risk.** Σ, the copula family and the loadings all move the tail. An SR 11-7 validation (Phase 8) would challenge each one: the benchmark here is the one-factor model, and the sensitivities are the year-on-year Σ and the estimated loadings.
""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks" / "06_gaussian_copula.ipynb"
nbf.write(nb, out)
print(out)
