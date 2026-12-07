"""Writes notebooks/01_data_exploration.ipynb (then executed with nbconvert)."""
import nbformat as nbf
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# 01 · Data exploration

**Phase 2 — data engineering.** This notebook reads the tables built by `python -m src.data.build` and shows what they contain. It changes nothing: every number comes from `data/processed/` and `data/outputs/phase2/`.

What you will see:
1. How each loan's life ended, by vintage
2. Default rates through time, and why forbearance had to be handled
3. The PD table: how it was built and what its target looks like
4. Which loan features separate defaulters, and why house prices matter
5. The LGD table: losses, cures and what is excluded
6. The macro data
7. Missing values that remain, and why
""")

code("""
import sys, pathlib
ROOT = pathlib.Path.cwd().parent if pathlib.Path.cwd().name == "notebooks" else pathlib.Path.cwd()
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.config import CFG, path
from src.data import macro

PROC, OUT2 = path("processed"), path("outputs") / "phase2"
FIG = ROOT / "reports" / "figures" / "phase2"
FIG.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 160)

# Chart style: one axis, thin lines, recessive grid, fixed colour order
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "font.size": 10, "axes.edgecolor": GRID,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titlelocation": "left", "legend.frameon": False,
    "lines.linewidth": 2,
})
pct = plt.FuncFormatter(lambda v, _: f"{v:.1%}" if v < 0.1 else f"{v:.0%}")
def save(fig, name):
    fig.tight_layout(); fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
""")

md("""
## 1. How each loan ended

Every loan in the sample ends in one of a few ways, recorded by Freddie Mac's *zero-balance code*. A **default** here means 90+ days past due (outside forbearance) or a credit-event exit. The other outcomes are a prepayment (the usual way a mortgage ends: the borrower sells or refinances), a sale of a re-performing loan, a lender repurchase, or still active at June 2026.
""")
code("""
loans = pd.read_parquet(PROC / "loans.parquet", columns=[
    "loan_id", "vintage", "sample", "outcome", "default_month", "default_month_strict",
    "zb_code", "first_period", "last_period", "is_harp", "dti_missing"])
dev = loans[loans["sample"].isin(["development", "out_of_time"])]
mix = pd.crosstab(dev["vintage"], dev["outcome"], normalize="index").mul(100).round(2)
mix
""")
md("""
**Reading it:** the 2005–2007 vintages were written at the top of the housing bubble, and 11–16% of them defaulted. Loans written in 2009–2012, after lending standards tightened, defaulted at about a fifth of that rate. Most loans of every vintage end in prepayment, which is why prepayment has to be treated as a competing exit in the PD table.
""")

md("""
## 2. Default rates through time: the forbearance lesson

The cohort default rate for a quarter is: loans that default during the quarter ÷ loans performing at its start. Two definitions are shown:

- **Approved:** months in forbearance or flagged as disaster-related do not count toward 90+ days past due. Forbearance is a pause in payments agreed with the lender, not a default.
- **Strict (sensitivity):** every 90+ days month counts.
""")
code("""
q = pd.read_parquet(PROC / "default_rates_quarterly.parquet")
qn = q[q["group_type"].eq("national")].pivot(index="quarter_end", columns="definition", values="default_rate")
qn = qn[qn.index >= "2000-01-01"]
fig, ax = plt.subplots(figsize=(9, 3.6))
# strict line first, approved on top, so the approved series is never hidden
for name, colr in [("sensitivity (forbearance counts)", ORANGE), ("approved (forbearance excluded)", BLUE)]:
    ax.plot(qn.index, qn[name], color=colr, label=name)
h, lab = ax.get_legend_handles_labels(); ax.legend(h[::-1], lab[::-1], loc="upper left")
ax.yaxis.set_major_formatter(pct)
ax.set_title("Quarterly default rate, all vintages 1999–2026")
ax.set_ylabel("share of performing loans defaulting")
peak_s = qn["sensitivity (forbearance counts)"].idxmax()
ax.annotate("COVID forbearance\\n(strict rule only)", (peak_s, qn.loc[peak_s, "sensitivity (forbearance counts)"]),
            xytext=(-120, -10), textcoords="offset points", color=INK2, fontsize=9,
            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
save(fig, "quarterly_default_rate")
print((qn.loc[qn.index.year.isin([2009, 2020])] * 100).round(2))
""")
md("""
**Reading it:** under the strict rule, 2020 Q2 looks worse than anything in 2008. Those borrowers were not failing: COVID forbearance let them pause payments, and Freddie Mac still reported them as days past due. Excluding forbearance months removes the spike, and 2009–2010 is again the worst period, as it should be. Two smaller details: the strict rule also spikes in late 2017 (the disaster flag for Hurricanes Harvey, Irma and Maria), and in 2022 the approved line sits slightly *above* the strict one. Those are borrowers who came out of forbearance and then genuinely defaulted. Under the strict rule they had already been counted in 2020, so they no longer appear in 2022. Finding this is what taught us to read the assistance-plan and disaster fields before trusting any mechanical rule.

**Limitation:** the forbearance and disaster flags only exist from January 2014. Forbearance before then (for example after Hurricane Katrina in 2005) cannot be identified and still counts as default.
""")

md("""
## 3. The PD table

**Design (approved D4):** every loan that is performing on 31 December becomes one row. The target is whether it defaults in the next 12 months. This is a *point-in-time, 12-month PD*: the same horizon IFRS 9 Stage 1 and Basel use.

How rows are kept or dropped:
""")
code("""
wf = pd.read_csv(OUT2 / "pd_waterfall.csv")
wf[["vintage", "dec_rows", "dec_rows_closed", "dec_rows_already_defaulted",
    "dropped_window_past_cutoff", "pd_rows"]]
""")
md("""
- **dec_rows:** every loan-month in a December.
- **dec_rows_closed:** the loan paid off or was sold that very month, so there is nothing left to predict.
- **already_defaulted:** the loan defaulted earlier. A PD model predicts *new* defaults, so these leave the table. A loan that defaults and later cures does not re-enter: we use the first default only (an assumption, see the report).
- **window past cutoff:** December 2025 would need data to December 2026; the data stops in June 2026.
""")
code("""
cols = ["sample", "vintage", "snap_year", "default_12m", "exit_in_window", "fico", "ltv",
        "est_current_ltv", "dti_missing", "is_harp", "times_30dpd_12m", "dlq", "ur_state", "macro_missing"]
pdt = pd.read_parquet(PROC / "pd_snapshots.parquet", columns=cols)
print(f"{len(pdt):,} rows")
pdt.groupby("sample", observed=True).agg(rows=("default_12m", "size"), default_rate=("default_12m", "mean"))
""")
code("""
by_year = pdt.groupby(["snap_year", "sample"], observed=True)["default_12m"].mean().unstack()
fig, ax = plt.subplots(figsize=(9, 3.4))
for name, colr in [("development", BLUE), ("out_of_time", ORANGE)]:
    ax.plot(by_year.index + 1, by_year[name], color=colr, marker="o", ms=4, label=name.replace("_", "-"))
ax.yaxis.set_major_formatter(pct)
ax.set_title("12-month default rate by the year being predicted")
ax.set_xlabel("year the 12-month window covers"); ax.set_ylabel("default rate")
ax.set_ylim(bottom=0); ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
ax.legend()
save(fig, "pd_target_by_year")
""")
md("""
**Reading it:** a snapshot on 31 Dec 2008 predicts 2009, so the x-axis shows the year being predicted. The development vintages (2005–2010) peak in 2009–2010 at several percent. The out-of-time vintages (2011–2012) never see the crisis, so their rate stays low throughout. That difference is exactly what an out-of-time test has to survive.
""")

md("""
## 4. What separates defaulters

Two classic mortgage risk drivers: credit score (FICO, the borrower's payment history) and loan-to-value (how much equity cushions the loan). We compare the **origination LTV** with the **estimated current LTV**: today's balance ÷ the origination value moved with the state house price index.
""")
code("""
d = pdt[pdt["sample"].eq("development")]
fico_b = pd.cut(d["fico"], [300, 620, 660, 700, 740, 780, 850], include_lowest=True,
                labels=["≤620", "621–660", "661–700", "701–740", "741–780", ">780"])
ltv_b = pd.cut(d["ltv"], [0, 60, 70, 80, 90, 100, 200],
               labels=["≤60", "61–70", "71–80", "81–90", "91–100", ">100"])
cltv_b = pd.cut(d["est_current_ltv"], [0, 60, 70, 80, 90, 100, 120, 1000],
                labels=["≤60", "60–70", "70–80", "80–90", "90–100", "100–120", ">120"])
r_fico = d.groupby(fico_b, observed=True)["default_12m"].agg(["mean", "size"])
r_ltv = d.groupby(ltv_b, observed=True)["default_12m"].agg(["mean", "size"])
r_cur = d.groupby(cltv_b, observed=True)["default_12m"].agg(["mean", "size"])

fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
for ax, r, title in [(axes[0], r_fico, "by FICO at origination"),
                     (axes[1], r_ltv, "by LTV at origination"),
                     (axes[2], r_cur, "by estimated CURRENT LTV")]:
    ax.set_axisbelow(True)
    ax.bar([str(i) for i in r.index], r["mean"], color=BLUE, width=0.7)
    ax.set_title(title); ax.tick_params(axis="x", rotation=0, labelsize=8)
    ax.yaxis.set_major_formatter(pct); ax.grid(axis="x", visible=False)
    for i, v in enumerate(r["mean"]):
        ax.text(i, v, f"{v:.1%}", ha="center", va="bottom", fontsize=8, color=INK)
axes[0].set_ylabel("12-month default rate")
fig.suptitle("Development sample (2005–2010 vintages)", x=0.01, ha="left", color=INK2, fontsize=9)
save(fig, "pd_drivers")
pd.concat({"fico": r_fico, "orig_ltv": r_ltv, "current_ltv": r_cur})
""")
md("""
**Reading it:** default falls steadily as FICO rises, from 6.0% below 620 to 0.5% above 780. Origination LTV rises with risk up to 100%. The bucket above 100% is lower only because it is almost entirely HARP refinances: the guide allows LTV above 105% only for HARP, and those borrowers had already kept paying an underwater loan. The **current** LTV separates far more sharply. Borrowers whose house is now worth less than the loan (current LTV above 100%) default many times more often than those with equity. This is why the macro data was added: the origination LTV goes stale as soon as prices fall.
""")

md("""
## 5. The LGD table

**Design (approved D6):** for every resolved default, LGD = loss ÷ exposure at default.
- A credit-event exit (foreclosure sale, short sale, REO sale, note sale) uses Freddie Mac's published Actual Loss.
- A loan that defaulted and later **paid off in full** is a cure, with loss 0.
- Excluded: reperforming sales (16) and lender repurchases (96), where no loss is published; defects whose loss is blank; loans still unresolved at the cutoff.
""")
code("""
lgd = pd.read_parquet(PROC / "lgd.parquet")
l = lgd[lgd["sample"].isin(["development", "out_of_time"])]
print(pd.crosstab(l["resolution"], l["sample"], margins=True))
pd.read_csv(OUT2 / "lgd_summary.csv")
""")
code("""
loss = l[l["in_lgd_sample"] & l["resolution"].eq("loss")]["lgd"]
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.set_axisbelow(True)
ax.hist(loss.clip(-0.2, 1.4), bins=np.arange(-0.2, 1.45, 0.05), color=BLUE, edgecolor="white", linewidth=1)
ax.set_title(f"LGD of loans that ended in a loss (n = {len(loss):,})")
ax.set_xlabel("loss ÷ exposure at default (clipped to −0.2…1.4 for display)"); ax.set_ylabel("loans")
ax.axvline(loss.median(), color=INK2, lw=1, ls="--")
ax.text(loss.median(), ax.get_ylim()[1] * 0.92, f"  median {loss.median():.0%}", color=INK2, fontsize=9)
save(fig, "lgd_hist")
n_cure = int((l["in_lgd_sample"] & l["resolution"].eq("cured")).sum())
print(f"cures (LGD 0): {n_cure:,} | losses: {len(loss):,} | share of LGD sample that cured: {n_cure / (n_cure + len(loss)):.1%}")
""")
md("""
**Reading it:** when a mortgage ends in a loss, the loss is large: roughly half the balance. That is the forced-sale discount on the house, plus months of unpaid interest, legal and upkeep costs. Some losses exceed 100% because those costs are added on top of the balance. A few are negative (the sale raised more than was owed). The many cures at LGD 0 make the distribution two-humped: this is why Phase 3 models LGD with a fractional logit (which allows values anywhere in 0–1) and must decide how to treat values outside that range.
""")

md("""
## 6. The macro data

Downloaded from FRED (public CSVs): the US and state unemployment rates (monthly, BLS) and the FHFA all-transactions house price index (quarterly). **No look-ahead:** a December snapshot uses November unemployment and the previous quarter's house prices, the latest figures a lender would have had.
""")
code("""
ur = macro.unemployment_monthly(); hpi = macro.hpi_quarterly()
u = ur[ur["state"].eq("US")].assign(date=lambda x: pd.to_datetime(x["yyyymm"].astype(str), format="%Y%m"))
u = u[u["date"] >= "2000-01-01"]
h = hpi[hpi["state"].eq("US")].sort_values("q_index")
h = h.assign(date=pd.PeriodIndex.from_fields(year=h["q_index"] // 4, quarter=h["q_index"] % 4 + 1, freq="Q").to_timestamp(),
             yoy=h["hpi"].pct_change(4))
h = h[h["date"] >= "2000-01-01"]
fig, axes = plt.subplots(1, 2, figsize=(12, 3.2))
axes[0].plot(u["date"], u["unemployment"] / 100, color=BLUE)
axes[0].yaxis.set_major_formatter(pct); axes[0].set_title("US unemployment rate")
axes[1].plot(h["date"], h["yoy"], color=BLUE); axes[1].axhline(0, color=INK2, lw=0.8)
axes[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:+.0%}"))
axes[1].set_title("US house prices, change over 12 months (FHFA)")
save(fig, "macro")
man = pd.read_csv(path("raw_macro") / "manifest.csv")
print(man["status"].str.split(":").str[0].value_counts().to_string())
""")
md("""
**Reading it:** house prices fell year-on-year from late 2007 to 2011, and unemployment peaked near 10% in late 2009: the two together explain the 2009–2010 default peak. In April 2020 unemployment jumped to 14.8%, higher than in 2009, but defaults (excluding forbearance) barely moved. Forbearance plus rising house prices meant borrowers could pause payments and keep their equity. A PD model that only sees unemployment would badly over-predict 2020, a point for the stress-testing phase. The only series FRED does not publish is a Puerto Rico house price index. Loans in Puerto Rico and Guam therefore have missing macro values; they are flagged (`macro_missing`), not filled in.
""")

md("""
## 7. Missing values that remain

Nothing has been imputed. What is missing, and why:
""")
code("""
m = pd.read_csv(OUT2 / "pd_missing.csv").query("pct_missing > 0").sort_values("pct_missing", ascending=False)
m
""")
md("""
- **default_month / upb_at_default** are missing for loans that never defaulted, which is expected.
- **DTI** is missing by design for HARP refinances (the flag `dti_missing` carries this).
- **macro columns** are missing for Puerto Rico and Guam (see above).
- A handful of FICO / LTV values were "not available" in the raw file.

Phase 3 decides how each feature enters the models, for example "DTI not available" as its own category.
""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks" / "01_data_exploration.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print(out)
