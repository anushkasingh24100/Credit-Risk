"""Writes notebooks/08_stress_validation.ipynb (then executed with nbconvert)."""
import nbformat as nbf
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# 08 · Stress testing and model validation

**Phase 8.** This notebook explains and checks two runs:
- `python -m src.portfolio.stress_testing` writes `data/outputs/phase8/stress_*`;
- `python -m src.validation.run_validation` writes `data/outputs/phase8/validation_*`.

Phases 3–7 built the models. This phase asks two questions a bank must answer before relying on them:
1. **What happens to this book in a crisis like 2008?** That is stress testing: baseline, adverse and severe scenarios, a reverse stress, and a replay of the real crisis on the 2007 book.
2. **Do the models work, and where do they fail?** That is validation in the spirit of the Fed's SR 11-7: outcomes analysis, benchmarking against challengers, and monitoring.

The full assessment and the findings register are in `reports/model_validation.md`.

**This is an indicative, educational exercise. It makes no claim of regulatory or supervisory compliance.**

| # | Point | Section |
|---|---|---|
| 1–2 | The real-world problem, and why it exists | §1 |
| 3 | Assumptions | §2 |
| 4 | Intuition | §3 |
| 5 | Derivation | §4 |
| 6 | Every variable | §5 |
| 7 | Manual examples: a loan through the severe scenario; a calibration test by hand | §6 |
| 8–9 | Python implementation, and what each block does | §7 |
| 10 | Interpretation: stress results, the 2007 backtest, validation evidence | §8–9 |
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
from scipy import stats
from src.config import CFG, path
from src.models import ecl, pd_model as pm
from src.portfolio import stress_testing as st
from src.validation import model_validation as mv

OUT = path("outputs") / "phase8"
FIG = ROOT / "reports" / "figures" / "phase8"
FIG.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 180); pd.set_option("display.max_colwidth", 60)

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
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
M = lambda x: x / 1e6

srun = json.loads((OUT / "stress_run.json").read_text())
vrun = json.loads((OUT / "validation_run.json").read_text())
anc = srun["anchors"]
print(f"book: {srun['n_loans']:,} loans, EAD ${srun['ead'] / 1e9:.3f}bn")
print(f"IFRS 9 allowance (performing) ${M(anc['ifrs9_allowance_performing']):.2f}M + IRB capital ${M(anc['irb_capital_performing']):.2f}M "
      f"= loss capacity ${M(anc['loss_capacity']):.2f}M")
""")

md(r"""
## 1. The problem, and why stress testing and validation exist

**Stress testing.** Capital at 99.9% (Phases 5–7) is a statement about a *distribution*. Boards and supervisors also want a *story*: "if 2008 happened again, starting from today's book, what would we lose, year by year, and could we absorb it?"
- A scenario is concrete: unemployment +3.5 points, Californian house prices −23%. It can be challenged, communicated and planned for.
- Supervisory programmes (CCAR/DFAST in the US, the EBA and Bank of England tests) are built on this idea.
- **Reverse stress** turns the question round: how bad must things get before we fail?

**Validation.** A model is an opinion with code attached. SR 11-7 (Fed/OCC, 2011) requires an *effective challenge* by people who did not build the model:
- **conceptual soundness** (is the design right for its use?);
- **outcomes analysis** (backtesting: did its predictions come true?);
- **benchmarking** (does a different model disagree?);
- **ongoing monitoring** (is it drifting?).

Findings are rated, and each gets a remediation. Weak models are not banned. They are used with limits, overlays or challengers.
""")

md(r"""
## 2. Assumptions

**Stress testing.**
1. **Book.** The 31 Dec 2019 performing book (71,750 loans), static apart from scheduled amortisation, prepayment and default.
2. **Horizon.** 3 years. Losses are undiscounted (a stress loss, not a provision). There is no new lending.
3. **Scenarios** are paths of state unemployment (Dec-to-Dec change) and state house prices (Q4-to-Q4), fed through the Phase 3 PD and LGD models exactly as the Phase 3b ECL engine does:
   - **baseline**: the long-run national average every year;
   - **adverse**: the *national* 2008–2010 path in every state (= Phase 3b downside);
   - **severe**: *each state's own* 2008–2010 path. That is the crisis replayed where it actually happened.
4. **The PD model is lagged** (it was estimated with last year's macro change). A shock starting in year 1 therefore raises defaults from year 2. An "immediate" sensitivity removes the lag.
5. **Surviving loans are assumed current** from year 2 (Phase 3b's assumption; tested here as E4).
6. **Prepayment.** 15% a year in the baseline. Adverse and severe use the observed 2008–2010 rate of the 2007 book (16.6%).

**Validation.**
1. The PD **test split** (30% of development loans, never used for fitting) and the **out-of-time** vintages (2011–2012) are the evidence. In-sample evidence is labelled.
2. Correlated defaults: a year's default count is a Vasicek *mixture* of binomials, not a binomial.
""")

md(r"""
## 3. Intuition

- **Stress test = run the credit models forward on a bad path.** House prices fall, so LTVs rise, so PDs rise (the LTV and house-price terms of the PD logit) and LGDs rise (less collateral). Unemployment rises, so PDs rise. Each year some loans default, some prepay, the rest survive into the next year.
- **The factor route is a second opinion.** Phase 6 measured each year's "economy" as a factor: 2009 was −2.24 standard deviations. Push today's book through that factor and you get a 2009-like default rate, without any macro model in between.
- **Backtest the stress machinery on the real crisis.** Take the December 2007 book, feed it the *actual* 2008–2010 paths, and compare with what happened. If it cannot reproduce 2008 from 2007, its 2019 severe scenario is not credible as it stands.
- **A calibration test must allow for correlation.** In a bad year *every* loan's risk rises at once. Observed default rates therefore swing far more than a binomial allows, and an ordinary binomial test rejects good models in every recession. The adjusted test widens the band by exactly the amount the factor model implies.
""")

md(r"""
## 4. Derivation

**Projection** (per loan i, year k = 1…3):

$$z_{ik} = \beta^\top x_{ik} + \delta\,\mathbb 1[\text{vintage}\ge 2011],\qquad PD_{ik} = \frac{1}{1+e^{-z_{ik}}}$$

The inputs $x_{ik}$ carry the scenario:
- loan age + 12(k−1);
- LTV = $100\,B_{ik} / (V_i \prod_{j<k}(1+H_{ij}))$;
- unemployment change $U_{i,k-1}$ and house-price change $H_{i,k-1}$ (the lag);
- lateness reset to 0 for k ≥ 2.

$$S_{i0}=1,\quad m_{ik} = S_{i,k-1}\,PD_{ik},\quad S_{ik} = S_{i,k-1}(1-PD_{ik})(1-c),\quad \text{Loss}_k = \sum_i m_{ik}\,LGD_{ik}\,EAD_{ik}$$

**Factor replay** (static book, year k with regional factor $y_{r,k}$):

$$p_i(y) = N\!\left(\frac{N^{-1}(PD_i) - \sqrt{\rho_r}\,y_{r}}{\sqrt{1-\rho_r}}\right),\qquad \text{Loss}_k = \sum_i S_{i,k-1}\,p_i(y_{r,k})\,LGD_i(y_{r,k})\,EAD_i$$

**Reverse stress.** Scale each severe shock's distance from the long run by k: $U = \bar u + k(u^{sev}-\bar u)$, and the same for H. Solve $\text{Loss}_{3y}(k)$ = allowance + IRB capital. On the factor side, solve $\sum_i EAD_i\,LGD_i\,p_i(y) = $ capacity for y.

**Correlation-adjusted calibration test.** Given the factor z, defaults are independent with probability p(z):

$$P(D\ge d) = \int_{-\infty}^{\infty} P\big(\text{Bin}(n, p(z)) \ge d\big)\,\varphi(z)\,dz$$

- ρ = 0 gives the binomial test.
- For a point-in-time model, the right ρ is the **residual** correlation left after its macro inputs. Its MLE comes from the yearly (observed, predicted) pairs: maximise $\sum_t \log f_{Vasicek}(DR_t;\,\widehat{PD}_t,\rho)$.

**PIT test of Vasicek.** If the model is right, $u_t = F(DR_t;PD,\rho)$ is uniform on (0, 1) (Kolmogorov–Smirnov test).

**Flag and decay challengers** (both maximum likelihood with the PD model's log-odds held fixed as an offset):
- E5: $\text{logit}\,PD = z + \gamma\,\mathbb 1[\text{previously defaulted}]$;
- E4: $\text{logit}\,PD_{k} = z^{reset}_k + \lambda^{k-1} z^{late}_1$, where $z^{late}_1$ is the log-odds the loan's payment record added in year 1.
""")

md(r"""
## 5. Every variable

| Symbol | Meaning |
|---|---|
| $U_{ik}, H_{ik}$ | unemployment change (pp) and house-price change (fraction) in year k for loan i's state |
| $\bar u, \bar h$ | long-run national averages (−0.09 pp, +3.47%) |
| $k$ (reverse) | multiple of the severe shocks' distance from the long run |
| $PD_{ik}, LGD_{ik}, EAD_{ik}$ | model PD, LGD and scheduled balance in projection year k |
| $S_{ik}, m_{ik}$ | survival to the end of year k; probability of defaulting in year k, as seen today |
| $c$ | annual prepayment rate |
| $\delta$ | Phase 3b calibration shift for 2011+ vintages (−0.662) |
| $y_{r,k}$ | Phase 6 implied factor of region r in year k (2009: about −2.2) |
| $\rho_r$ | asset correlation: estimated 4–8% by region, 0.15 regulatory |
| $\rho_{res}$ | residual correlation after the PD model |
| $D, n, d$ | default count, loans, observed count in a calibration test |
| $u_t$ | PIT value of year t's default rate |
| $\gamma, \lambda$ | previously-defaulted log-odds shift; share of lateness log-odds surviving a year |
| PSI | population stability index, $\sum (a-e)\ln(a/e)$ over score bands |
""")

md(r"""
## 6. Manual examples

### 6.1 A real loan through the severe scenario (by hand)

Loan **F12Q40419884**: California, 2012 vintage, FICO 808, balance $100,459.68 at 3.625% with 276 months left, current LTV 26.28%.

The severe scenario gives California its own 2008–2010 path:
- unemployment +3.5, +3.0 and −0.1 points;
- house prices −22.74%, −7.23% and −1.59%.

**Year 1** uses today's inputs (the model is lagged): log-odds z₁ = −6.9177 (with the δ = −0.6617 shift), so **PD₁ = 0.0989%**. Its LGD uses this year's price fall:
- the house is worth $382,271 (= 100,459.68 / 0.26280);
- at default it is worth 382,271 × (1 − 0.2274)^0.5;
- the LTV at default is therefore 29.90%, and the LGD model gives **26.18%** (8.1% in the baseline).

**Year 2.** Only five inputs change. Their contributions to the log-odds:

| Term | Today | Year 2 | Change | β | β × change |
|---|---|---|---|---|---|
| current LTV | 26.280 | 33.051 | +6.772 | 0.025822 | +0.1749 |
| loan age | 84 | 96 | +12 | 0.004733 | +0.0568 |
| age above 36 months | 48 | 60 | +12 | −0.002666 | −0.0320 |
| unemployment change | −0.20 | +3.50 | +3.70 | 0.105894 | +0.3918 |
| house-price change | +0.0274 | −0.2274 | −0.2549 | −4.387638 | +1.1182 |
| **total** | | | | | **+1.7097** |

- The year-2 LTV is the scheduled balance $97,609.29 against the house value after the year-1 fall: 100 × 97,609.29 / (382,271 × 0.7726) = 33.05%.
- z₂ = −6.9177 + 1.7097 = −5.2080, so **PD₂ = 0.544%**: 5.5 times year 1. The house-price term alone contributes two-thirds of the rise.

**Survival and loss** (prepayment 16.56%):
- marginal default m₂ = (1 − 0.000989)(1 − 0.1656) × 0.005443 = 0.4537%;
- year-2 loss = 0.004537 × 17.01% × 97,609 = **$75.35**;
- over 3 years the loan loses **$127.01**, against $33 of one-year regulatory EL and $515 of IRB capital.
""")

code(r"""
port, beta_pd, delta, beta_lgd = st.load_book(CFG["ecl"]["reporting_date"])
hist = st.state_history(); _, long_run = ecl.scenarios()
one = port[port["loan_id"].eq("F12Q40419884")].reset_index(drop=True)
U, H = st.scenario_paths(one["state"], "severe", hist, long_run, 3)
r = st.run_scenario(one, beta_pd, delta, beta_lgd, U, H, 3, srun["prepayment"]["severe"])
print("paths: unemployment", U.round(2), " house prices", H.round(4))
print(pd.DataFrame({"PD": r["pd"][0], "LGD": r["lgd"][0], "EAD": r["ead"][0], "marginal": r["marginal"][0],
                    "loss": r["loss"][0]}, index=[1, 2, 3]).round(6))
print(f"3-year loss ${r['loss'].sum():.2f}")
""")

md(r"""
### 6.2 A calibration test by hand: the 2008 test-split cohort

**Inputs.** At December 2008, 48,441 test-split loans had a mean predicted PD of 3.216%, and 2,007 of them (4.14%) defaulted.

**The ordinary binomial test.**
- Expected defaults are n × p = 1,558, with a standard deviation of √(n p (1 − p)) = 38.8 defaults.
- The observed count is (2,007 − 1,558) / 38.8 = **11.6 standard deviations** above expected.
- p-value ≈ 0: **red**. The model "fails".

**The correlated view.**
- The economy moves all loans together. With the unconditional ρ = 4.8%, the 2008 default rate has a 90% range of 1.2% to 6.3% around a 3.2% PD: p-value 0.24, green.
- That is too lenient for a model that already uses the macro data. Its *residual* correlation is 0.55%. With that, the p-value is 0.054: **green, but only just**. A 22% miss at the start of a crisis is at the edge of normal residual noise.

**The lesson.** On 40,000 loans a binomial test rejects any model in any year that is not average. Calibration evidence must be read with correlation, and over several years.
""")

code(r"""
yr = pd.read_csv(OUT / "validation_pd_by_year.csv")
row = yr[(yr["part"] == "test") & (yr["snap_year"] == 2008)].iloc[0]
for lab, rho in [("binomial", 0.0), ("residual rho", vrun["rho_residual"]), ("unconditional rho", vrun["rho_estimated"])]:
    up, lo = mv.vasicek_pvalues(row["defaults"], row["n"], row["predicted"], rho)
    print(f"{lab:18s} rho {rho:.4f}: P(D >= {int(row['defaults'])}) = {up:.4f}  -> {mv.traffic_light(up)}")
""")

md("## 7. Python implementation")
code(r"""
for f in (st.scenario_paths, st.run_scenario, st.factor_replay, st.lateness_logit, mv.vasicek_pvalues, mv.residual_rho, mv.decay_mle):
    print(inspect.getsource(f)); print("-" * 100)
""")
md(r"""
**What each block does.**
- `scenario_paths` builds per-loan unemployment and house-price paths. Baseline is the long run; adverse is the national 2008–10 path; severe looks up each loan's own state. `k` scales the shocks for the reverse stress, and house prices never fall more than 50% in a year.
- `run_scenario` is a thin wrapper around Phase 3b's `ecl.project` (now generalised to per-loan paths and a switchable lag; its defaults reproduce Phase 3b exactly, which a test checks) and `ecl.ecl_paths` (survival and marginal defaults).
- `factor_replay` pushes a static book through a sequence of factor years: conditional PD, optional factor-linked LGD, survival.
- `lateness_logit` gives the log-odds a loan's payment record adds: the PD with the actual record minus the PD reset to current.
- `vasicek_pvalues` integrates the binomial tail over the factor on a 4,001-point grid.
- `residual_rho` and `decay_mle` are one-parameter maximum-likelihood fits.
""")

md("## 8. Stress test results")
code(r"""
res = pd.read_csv(OUT / "stress_results.csv")
main = res[res["pd_lag"].eq(1) & ((res["scenario"].eq("baseline") & res["prepay"].eq(0.15)) | ~res["scenario"].eq("baseline"))]
main = main[~(main["scenario"].isin(["adverse", "severe"]) & main["prepay"].eq(0.15))]
t = main.pivot_table(index="scenario", columns="year", values="loss", aggfunc="first").map(M)
t["3-year"] = t.sum(axis=1)
t = t.loc[["baseline", "adverse", "severe", "adverse_calibrated", "severe_calibrated"]]
print("Losses by projection year ($M, PD lag 1):"); print(t.round(2))
sc = pd.read_csv(OUT / "stress_scenarios.csv"); print(sc.round(4).to_string(index=False))
imm = res[res["pd_lag"].eq(0) & ~res["scenario"].str.endswith("calibrated")].groupby(["scenario", "prepay"])["loss"].sum().map(M)
print("\nImmediate-shock sensitivity (PD lag 0), 3-year loss $M:"); print(imm.round(2))
""")

code(r"""
fr = pd.read_csv(OUT / "stress_factor_replay_2008_2010.csv")
rep = fr.groupby("variant")["loss"].sum().map(M)
bars = [("Baseline", srun["loss_3y"]["baseline"]), ("Adverse\n(national 2008-10)", srun["loss_3y"]["adverse"]),
        ("Severe\n(state 2008-10)", srun["loss_3y"]["severe"]), ("Severe,\nrecalibrated to\n2007 backtest", srun["loss_3y"]["severe_calibrated"]),
        ("Factor replay\n2008-10 (TTC PD,\ndata rho, linked LGD)", rep["TTC PD, estimated rho_r, linked LGD"] * 1e6),
        ("Factor replay\n2008-10\n(regulatory inputs)", rep["regulatory: TTC PD, rho 0.15, downturn LGD"] * 1e6)]
fig, ax = plt.subplots(figsize=(11.5, 4.6))
x = np.arange(len(bars))
cols = [BLUE, BLUE, BLUE, ORANGE, AQUA, "#9cc3f0"]
ax.bar(x, [M(b) for _, b in bars], color=cols, width=0.62)
for xi, (_, b) in zip(x, bars):
    ax.text(xi, M(b) + 3, f"${M(b):.0f}M", ha="center", fontsize=9, color=INK)
for val, lab, ls in [(anc["ifrs9_allowance_performing"], "IFRS 9 allowance", ":"), (anc["loss_capacity"], "allowance + IRB capital", "--")]:
    ax.axhline(M(val), color=INK2, lw=1.2, ls=ls); ax.text(len(bars) - 0.35, M(val) + 2, lab, ha="left", va="bottom", fontsize=8.5, color=INK2)
ax.set_xlim(-0.5, len(bars) + 0.9)
ax.set_xticks(x, [b for b, _ in bars], fontsize=8.5); ax.grid(axis="x", visible=False)
ax.set_ylabel("3-year credit loss ($M)"); ax.set_ylim(0, 200)
ax.set_title("Three years of 2008: losses on the December 2019 book")
save(fig, "stress_losses"); plt.show()
""")

md(r"""
**Reading it.**
- **As built, the severe scenario costs $43.1M over three years** (adverse $35.1M, baseline $15.1M). That is under 30% of IRB capital and far below allowance plus capital ($171.6M).
- **But the machinery fails its own backtest (below).** Replaying 2008–10 on the 2007 book, it projects 4.8% cumulative defaults where 9.1% happened. Scaling each projection year's PDs by the backtest ratio (×1.25, ×2.12, ×2.01) gives a **recalibrated severe loss of $72.7M**.
- **A second route gives a similar answer.** The factor replay of 2008–10 (TTC PDs, the data's own regional correlations, house-price-linked LGD) gives **$83.9M**, within 15% of the recalibrated macro route. One route drives defaults with the macro scenario; the other with default-rate history. They share the loan book and the PD and LGD inputs, so this is a cross-check, not independent proof.
- **With regulatory inputs** (ρ = 0.15, downturn LGD) the same three years cost $172M, almost exactly allowance plus capital. Basel's conservatism is sized like one full crisis.
- **Why this book is resilient.** It is seasoned and low-LTV (average 37%, against 69% in 2005–2010), so house-price falls rarely push it into negative equity. The re-performing loans are 7% of exposure but 44% of the severe loss: a 9.2% three-year default rate, against 1.3% for the rest.
""")

code(r"""
bt = pd.read_csv(OUT / "stress_backtest_2007.csv")
dcy = pd.read_csv(OUT / "validation_stress_backtest_decay.csv")
fig, ax = plt.subplots(figsize=(8.5, 3.9))
yrs = bt["year"]
ax.plot(yrs, 100 * bt["observed_default_rate"], color=INK, marker="o", label="observed")
ax.plot(yrs, 100 * bt["model_on_actual_inputs"], color=AQUA, marker="o", label="PD model on each December's actual inputs")
ax.plot(yrs, 100 * bt["projected_with_actual_lateness"], color=YELLOW, marker="o", label="projection + the actual lateness (hindsight)")
ax.plot(yrs, 100 * dcy["decay"], color=ORANGE, marker="o", label="projection with lateness decay (E4 challenger)")
ax.plot(yrs, 100 * bt["projected_pd"], color=BLUE, marker="o", label="projection as built (survivors reset to current)")
ax.set_xticks(yrs); ax.set_ylabel("default rate in the year (%)"); ax.set_ylim(0, 5.5)
ax.legend(fontsize=8.5, loc="upper left")
ax.set_title("Backtest: the Dec 2007 book under the actual 2008-2010 paths")
save(fig, "backtest_2007"); plt.show()
print(bt.round(4).to_string(index=False))
print(f"3-year cumulative default: projected {srun['backtest']['cumulative_default_projected']:.2%}, observed {srun['backtest']['cumulative_default_observed']:.2%}")
""")

md(r"""
**The 2007 backtest** (37,989 PD test-split loans, never used to fit the model).
- **2008** (year 1, the model on actual inputs): 1.48% predicted against 1.85% observed.
- **2009 and 2010:** the projection gives 2.2–2.3%; reality was 4.7% and 4.6%.

**Where the gap comes from.**
1. **Resetting survivors to current is most of it.** Put back the lateness that actually built up by each December and the projection jumps to 3.9% and 4.8%. That explains two-thirds of the 2009 gap and all of 2010.
2. **The decay challenger does not fix it.** It keeps old lateness alive but cannot create the *new* delinquencies a crisis generates (2009: 2.6%).
3. **The remaining 2009 gap is model error at the peak.** Even on actual inputs the model says 3.6% against 4.7% observed. This is in-sample by time, though out-of-sample by loan.

**Consequence.** As built, the projection is not fit for stress use. It needs a delinquency roll-forward (a transition-matrix model) or a documented overlay. The recalibration above is that overlay.
""")

code(r"""
cur = pd.read_csv(OUT / "stress_reverse_macro.csv")
rv = srun["reverse"]
fig, ax = plt.subplots(figsize=(7.5, 3.6))
ax.plot(cur["k"], M(cur["loss_3y"]), color=BLUE, marker="o")
ax.axhline(M(rv["target"]), color=ORANGE, lw=1.4, ls="--")
ax.text(3.3, M(rv["target"]) - 75, f"allowance + IRB capital ${M(rv['target']):.0f}M", color=ORANGE, fontsize=9)
ax.axvline(rv["macro_k"], color=INK2, lw=1, ls=":")
ax.text(rv["macro_k"] + 0.08, 700, f"k = {rv['macro_k']:.2f}", color=INK2, fontsize=9)
ax.set_xlabel("multiple of the severe (state 2008-10) shocks"); ax.set_ylabel("3-year loss ($M)")
ax.set_title("Reverse stress: how much worse than 2008 before the capacity is gone?")
save(fig, "reverse_stress"); plt.show()
print(json.dumps({k: rv[k] for k in ("macro_k", "factor_regulatory", "factor_economic", "factor_2009_mean")}, indent=1))
print("house-price and unemployment path at k*:", rv.get("macro_k_path"))
""")

md(r"""
**Reverse stress.**
- **Macro route:** losses exhaust allowance plus capital at **k = 1.95**, about twice the 2008–10 shock in every state. Weighted by the book's exposure, that is house prices −20% in year 1 and −15% in year 2 (nationally −17% and −13%; California −48% in year 1), and unemployment +5 points two years running. The curve is convex: k = 1 costs $43M, k = 2 costs $184M, because LTVs cross 100% and LGD and PD both jump.
- **Factor route:** with regulatory inputs the capacity goes at y = −2.88 (a 1-in-500 year). With the data's own inputs (PIT PD, ρ 4–8%, linked LGD) it would take y = −5.55, a 1-in-70-million year.

**The caveat.** That second number is only as good as the model behind it, and the backtest shows the macro machinery understates a crisis by half. Reverse-stress conclusions are model-dependent; the regulatory figure is the prudent one.
""")

md("## 9. Validation evidence")
code(r"""
yr = pd.read_csv(OUT / "validation_pd_by_year.csv")
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=False)
zc = {"green": AQUA, "yellow": YELLOW, "red": ORANGE}
for ax, part, title in [(axes[0], "test", "Test split (development vintages)"), (axes[1], "out_of_time", "Out-of-time vintages (2011-12)")]:
    d = yr[yr["part"].eq(part)]
    ax.plot(d["snap_year"], 100 * d["predicted"], color=BLUE, label="predicted (calibrated)")
    ax.plot(d["snap_year"], 100 * d["observed"], color=INK, lw=1.2, label="observed")
    ax.scatter(d["snap_year"], 100 * d["observed"], c=[zc[z] for z in d["zone_vasicek_residual"]], s=46, zorder=3,
               edgecolor="white", linewidth=0.8)
    ax.set_title(title); ax.set_ylabel("default rate (%)"); ax.set_xticks(d["snap_year"][::2])
axes[0].legend(fontsize=8.5)
axes[1].text(2011, 0.52, "dots: traffic light with the residual correlation\n(green / yellow / red)", fontsize=8, color=INK2)
fig.suptitle("PD calibration by year", x=0.01, ha="left", fontweight="bold", fontsize=11)
save(fig, "pd_calibration_by_year"); plt.show()
print(yr[["part", "snap_year", "n", "observed", "predicted", "auc_logit", "auc_xgb", "zone_binomial", "zone_vasicek_est", "zone_vasicek_residual"]].round(4).to_string(index=False))
print(f"residual rho {vrun['rho_residual']:.4f} vs unconditional {vrun['rho_estimated']:.4f}")
""")

md(r"""
**PD outcomes.**
- **Discrimination holds everywhere.** AUC is 0.80–0.94 in every year and both samples, including out-of-time. The XGBoost challenger is ahead by 0.01–0.03 nearly every year (not a reason to switch, P1).
- **Calibration, 2005–2019.**
  - The binomial test is red in 2007 and 2008 and yellow in four other years.
  - With the residual correlation (ρ = 0.55%: the macro inputs explain about 89% of the systemic swing) every year is green.
  - The 2007–08 misses are real (−20%, −22%) but within one year's residual noise. ρ_res is fitted on these same years, which flatters the test.
- **Out-of-time after COVID** (2021–2024): predicted 0.09–0.15% against 0.27–0.33% observed. **Red in 2021–22**, yellow after. This is genuinely out of sample, and it confirms the E6 drift.
""")

code(r"""
ps = pd.read_csv(OUT / "validation_psi.csv"); print(ps.round(3).to_string(index=False))
sh = pd.read_csv(OUT / "validation_calibration_shift.csv")
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.errorbar(sh["snap_year"], sh["shift"], yerr=2 * sh["se"], fmt="o", color=BLUE, ecolor="#9cc3f0", capsize=3)
ax.axhline(vrun["delta"], color=ORANGE, lw=1.4, ls="--"); ax.text(2014.6, vrun["delta"] - 0.30, f"approved shift {vrun['delta']:.3f} (fit 2011-16)", color=ORANGE, fontsize=9)
ax.axvspan(2019.5, 2024.5, color=GRID, alpha=0.6, zorder=0); ax.text(2020.8, -1.45, "trigger fires every year", fontsize=9, color=INK2)
ax.set_ylim(-1.6, 1.0)
ax.set_ylabel("calibration shift (log-odds)"); ax.set_xticks(sh["snap_year"])
ax.set_title("E6 monitoring: the calibration shift re-estimated each year (±2 se)")
save(fig, "calibration_shift"); plt.show()
""")

md(r"""
**Stability.**
- **PSI is "major shift" on almost everything.** The 2019 book is seasoned (age 99 months against 21), low-LTV (37% against 69%) and in a benign economy. The development population was 2005–2010. The model is used far outside its development range.
- What saves it is that ranking still works (AUC 0.80–0.87 in 2019) and the level is re-calibrated (δ). PSI here measures regime change, not a broken model, but it is why calibration must be monitored.
- **E6.** The shift re-estimated each year stays within ±0.2 of the approved −0.662 for 2011–2019: no trigger. From 2020 it jumps (−1.10, then +0.54, +0.46): odds 2–3 times the approved level. The rule (|change| > 2 se and > ln 1.25) fires every year from 2020. **Annual re-estimation works as a monitor. The current shift is stale for any post-2020 use.**
""")

code(r"""
rp = pd.read_csv(OUT / "validation_reperforming.csv"); print(rp.round(1).to_string(index=False)); print(vrun["reperforming"])
dc = pd.read_csv(OUT / "validation_decay.csv"); print(dc.round(5).to_string(index=False)); print({k: vrun["decay"][k] for k in ("lambda", "se")})
print(pd.read_csv(OUT / "validation_ecl_decay_impact.csv").round(0).to_string(index=False))
lg = pd.read_csv(OUT / "validation_lgd_challenger.csv"); print(lg[["set", "model", "n", "mean_actual", "mean_predicted", "mae", "rmse", "r2", "auc_loss_vs_cure"]].round(4).to_string(index=False))
""")

md(r"""
**The deferred challengers.**
- **E5(c), a previously-defaulted flag.** Fitted on 2012–2016 it gives a log-odds shift of +0.42 (odds ×1.53, se 0.02).
  - Out of time it under-predicts 2017 (575 vs 671) and 2018 (439 vs 507), and is exact in 2019 (298 vs 299).
  - The approved ×1.33 overlay performs almost identically. The model alone under-predicts by 25–35%.
  - The gap grows with time since the cure (observed/model rises from 1.08 in 2012 to 1.5). The flag is right; its size needs annual re-estimation.
- **E4(b), lateness decay.** λ = 0.77 (se 0.01): a year later, a late loan keeps three-quarters of its extra log-odds.
  - On the 2015–17 test books, loans late at the reporting date default at 5.8% in year 2. Reset-to-current says 0.58%; decay says 3.4%. In year 3 the figures are 4.4%, 0.55% and 2.0%.
  - Decay raises **Stage 2 lifetime ECL from $12.2M to $16.0M (+31%)** and the performing allowance by 25%. Phase 3b understated Stage 2.
- **P4, two-stage LGD.** P(loss > 0) × severity improves R² only marginally: 0.234 vs 0.230 on test, 0.303 vs 0.288 out of time. The fractional logit is adequate. The challenger's real value is diagnostic: the cure-versus-loss split is where the signal is (AUC 0.72–0.81).
""")

code(r"""
pit = pd.read_csv(OUT / "validation_vasicek_pit.csv")
print(json.dumps(vrun["vasicek"], indent=1))
print(json.dumps(vrun["independent"], indent=1))
""")

md(r"""
**Vasicek and the portfolio models.**
- **PIT test, 2000–2019.** With the estimated ρ (4.8%) the transformed default rates look uniform (KS p = 0.50). With ρ = 0.15 they do not (p = 0.007): every year sits in the middle of a distribution far too wide for the data. The regulatory ρ is conservative by design, not a description.
- **Serial correlation.** The lag-1 autocorrelation of the probit default rates is **0.81**. Bad years come in runs (2008–2011). The one-year Vasicek model treats them as independent, so it understates multi-year losses. That is why the 3-year stress matters.
- **Would IRB have covered 2009?**
  - The worst national default rate (3.14%) is a 1-in-94 year under the estimated model and 1-in-17 under ρ = 0.15.
  - The 99.9% default rates are 4.6% and 11.2%.
  - So IRB's 99.9% default rate is 3.6 times the worst year on record.
- **Independent defaults** (spec benchmark):
  - VaR 99.9% is $40.5M, against EL $36.7M: almost no unexpected loss.
  - One factor gives $192.8M and regions $187.6M.
  - So correlation accounts for about 97% of this book's unexpected loss. The choice of ρ is the capital model.
""")

md(r"""
## 10. Limitations

1. **Stress projection.** Survivors are reset to current (E4), and there is no delinquency roll-forward. The projection fails the 2007 backtest by half, and the recalibration overlay is crude (one ratio per year, taken from one crisis and a different book).
2. **Lag.** The PD model sees last year's macro change, so a one-year stress shows almost nothing in year 1. The immediate-shock sensitivity moves losses earlier and raises the 3-year total by about a quarter.
3. **One crisis.** Every severe number is calibrated to 2008–10. A different crisis (rates, pandemic, regional) could hit different loans.
4. **Static book**, no new lending, undiscounted losses. Capital consumption is compared with the starting allowance and capital, with no earnings.
5. **Validation is self-review.** SR 11-7 wants independence; here the builder validates the build. The findings register is honest but not independent.
6. **Backtests are partly in-sample by time.** The PD model was fitted on 2005–2010 snapshots (other loans). The genuinely out-of-sample evidence is the out-of-time vintages, especially 2021–24.
7. **The residual-ρ test is fitted and tested on the same years.**
""")

md(r"""
## 11. Banking applications

- **Supervisory and internal stress testing** (CCAR/DFAST, ICAAP): the scenario tables and the year-by-year losses are the credit-loss module. The 2007 backtest is the evidence a supervisor asks for.
- **Capital planning and risk appetite.** The reverse stress gives "we fail at twice 2008", a statement a board can understand and set limits around.
- **Model risk management (SR 11-7).** The findings register, each rated with a remediation and an owner, is how a bank decides whether a model may be used, with which limits and overlays, and when it must be redeveloped.
- **IFRS 9 / CECL governance.** The E4 decay and E5 flag quantify known weaknesses of the ECL engine (Stage 2 understated by about 31%), which is what an overlay committee needs.
- **Monitoring.** The E6 shift, the residual-ρ traffic light and PSI form a quarterly monitoring pack with triggers.
""")

md(r"""
## 12. After the gate: the adopted ECL (Phase 9)

Decisions S3 (lateness decay, λ = 0.768) and S4 (re-performing flag, γ = 0.422) were approved and applied by `python -m src.models.ecl_adopted`. The year-k log-odds become

$$\text{logit}\,PD^{adopted}_{ik} = z_{ik} + \mathbb 1[k\ge2]\,\lambda^{k-1} z^{late}_i + \gamma\,\mathbb 1[\text{previously defaulted}_i]$$

- Staging and Stage 3 are unchanged.
- The as-built row must reproduce Phase 3b loan by loan.
- See `reports/model_development.md` §25.
""")

code(r"""
ad = pd.read_csv(path("outputs") / "phase9" / "ecl_adopted.csv").set_index("variant")
info = json.loads((path("outputs") / "phase9" / "ecl_adopted.json").read_text())
print(f"lambda {info['lambda']:.4f}, gamma {info['gamma']:.4f}; as built vs Phase 3b, max loan difference {info['reconciliation_max_abs_diff']:.1e}")
print((ad[["stage1", "stage2", "stage2_reperforming", "stage2_other", "stage3", "ifrs9_total", "cecl_discounted"]] / 1e6).round(2).to_string())
# the synthetic hand example (walkthrough): z = -5, z_late = +2, re-performing
from src.models.ecl_adopted import adjusted_pd
pk = ecl.expit(np.full((1, 3), -5.0))
for dec, flg in [(True, False), (True, True)]:
    print("decay" + (" + flag" if flg else ""), (100 * adjusted_pd(pk, np.array([2.0]), np.array([1.0]), 0.768, 0.422, dec, flg)).round(3))
""")

md(r"""
**Reading it.**
- The IFRS 9 allowance rises from $34.63M to **$42.09M** (+22%), and Stage 2 by 61%.
- The two changes compound: together +$7.47M, against +$6.99M for the two applied separately.
- λ and γ were fitted separately, so late re-performing loans may be partly counted twice (finding F-21). A joint re-fit is the remediation.
""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks" / "08_stress_validation.ipynb"
nbf.write(nb, out)
print(out)
