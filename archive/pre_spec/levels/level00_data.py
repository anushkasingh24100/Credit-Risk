"""Level 0 — Data pipeline: raw downloads -> clean parquet, plus first look.

US:    28 Freddie Mac sample vintages (1999-2026) -> loans, quarter-end
       snapshots, quarterly default rates (national, region, division, state)
India: L&T vehicle loans -> clean loan table

Run:   python levels/level00_data.py            (reuses parquet if already built)
       python levels/level00_data.py --rebuild  (re-reads the raw zips, ~5 min)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import config
from creditrisk.common import Log, ensure_dir
from creditrisk.data import india_lt
from creditrisk.data import us_freddie as uf

OUT_US = config.PROCESSED / "us"
OUT_IN = config.PROCESSED / "india"
RES = config.RESULTS / "level00"
DEFS = {"default_month": "D90 or credit event",
        "default_month_xfb": "same, excluding forbearance/disaster months"}


def build_us(log: Log, rebuild: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    loans_path, rates_path = OUT_US / "loans.parquet", OUT_US / "default_rates.parquet"
    if loans_path.exists() and rates_path.exists() and not rebuild:
        log.step("US: loading parquet built earlier (use --rebuild to redo)")
        return pd.read_parquet(loans_path), pd.read_parquet(rates_path)

    log.step(f"US: streaming {len(config.US_VINTAGES)} Freddie Mac vintages ({config.N_JOBS} at a time)")
    snap_dir = ensure_dir(OUT_US / "snapshots")
    results = Parallel(n_jobs=config.N_JOBS, verbose=0)(
        delayed(uf.build_year)(y, config.RAW_US_FREDDIE, snap_dir, config.DPD_DEFAULT_MONTHS,
                               config.CREDIT_EVENT_ZB_CODES, config.SNAPSHOT_MONTHS,
                               config.CSV_BLOCK_BYTES)
        for y in config.US_VINTAGES)
    loans = pd.concat([r[0] for r in results], ignore_index=True)
    stats = pd.DataFrame([r[1] for r in results])
    stats.to_csv(ensure_dir(RES) / "us_build_stats.csv", index=False)
    log.info(f"{stats.perf_rows.sum():,} loan-months read -> {len(loans):,} loans, "
             f"{stats.snapshot_rows.sum():,} quarter-end snapshot rows")
    loans.to_parquet(loans_path, index=False)

    log.step("US: quarterly default rates (national, region, division, state; two default definitions)")
    cutoff = int(stats.max_period.max())
    frames = []
    for col in DEFS:
        for by in (None, "region", "division", "state"):
            r = uf.quarterly_default_rates(loans, cutoff, default_col=col, by=by)
            r.insert(0, "definition", col)
            frames.append(r)
    rates = pd.concat(frames, ignore_index=True)
    rates.to_parquet(rates_path, index=False)
    log.info(f"data run to {cutoff // 100}-{cutoff % 100:02d}; last complete quarter = "
             f"{rates.quarter.iloc[-1]}")
    return loans, rates


def us_quality(log: Log, loans: pd.DataFrame) -> None:
    log.step("US: data quality checks")
    no_perf = loans.first_period.isna().sum()
    log.info(f"loans with no monthly rows yet: {no_perf:,} (newest vintage, not seasoned)")
    for c in ("fico", "ltv", "dti", "cltv"):
        log.info(f"{c.upper():5s} missing: {loans[c].isna().mean():6.2%}")
    lossy = loans.actual_loss.notna()
    ok = loans.loc[lossy, "loss_identity_gap"].abs() < 1.0
    log.info(f"loss accounting identity holds (to $1) on {ok.mean():.2%} of {lossy.sum():,} losses")
    log.say("Freddie stores proceeds/recoveries as negative credits; after flipping them, "
            "UPB + interest + expenses - proceeds - recoveries reproduces the reported loss.")
    if ok.mean() < 0.99:
        log.say("Some losses do NOT reconcile — LGD (Level 3) must decide how to treat them.")
    fb_only = (loans.default_month.notna() & loans.default_month_xfb.isna()).sum()
    log.info(f"loans that 'default' only while in forbearance/disaster relief: {fb_only:,}")


def vintage_table(loans: pd.DataFrame, cutoff: int) -> pd.DataFrame:
    seasoned36 = (cutoff // 100) - loans.vintage >= 4         # >=36 months of history for all
    d36 = loans.age_at_default.le(36) & loans.default_month.notna()
    g = loans.assign(d36=d36, seasoned=seasoned36).groupby("vintage")
    t = pd.DataFrame({
        "n_loans": g.size(),
        "avg_fico": g.fico.mean().round(0),
        "avg_ltv": g.ltv.mean().round(1),
        "avg_dti": g.dti.mean().round(1),
        "avg_rate": g.orig_rate.mean().round(2),
        "ever_default": g.apply(lambda x: x.default_month.notna().mean(), include_groups=False),
        "default_by_36m": g.apply(lambda x: x.d36.mean() if x.seasoned.all() else np.nan,
                                  include_groups=False),
        "prepaid": g.apply(lambda x: (x.outcome == "prepaid").mean(), include_groups=False),
        "loss_rate": g.apply(lambda x: x.actual_loss.clip(lower=0).sum() / x.orig_upb.sum(),
                             include_groups=False),
    })
    return t


def us_charts(log: Log, loans: pd.DataFrame, rates: pd.DataFrame, vint: pd.DataFrame) -> None:
    log.step("US: charts")
    ensure_dir(config.CHARTS)
    nat = rates[(rates.group_type == "national") & (rates.quarter_end >= "2000-01-01")]

    fig, ax = plt.subplots(figsize=(11, 4.5))
    for col, lab in DEFS.items():
        s = nat[nat.definition == col]
        ax.plot(s.quarter_end, s.default_rate * 100, label=lab, lw=1.6)
    ax.axvspan(pd.Timestamp("2007-12-01"), pd.Timestamp("2009-06-30"), color="grey", alpha=0.15, label="GFC recession")
    ax.axvspan(pd.Timestamp("2020-02-01"), pd.Timestamp("2020-04-30"), color="orange", alpha=0.2, label="COVID recession")
    ax.set_ylabel("% of performing loans defaulting in the quarter")
    ax.set_title("Freddie Mac sample: quarterly default rate, all vintages")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(config.CHARTS / "level00_us_quarterly_default_rate.png", dpi=130); plt.close(fig)

    reg = rates[(rates.group_type == "region") & (rates.definition == "default_month_xfb")
                & (rates.group != "Territory") & (rates.quarter_end >= "2000-01-01")]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for name, s in reg.groupby("group"):
        ax.plot(s.quarter_end, s.default_rate * 100, label=name, lw=1.4)
    ax.set_ylabel("% defaulting in the quarter"); ax.set_title("By Census region, excluding forbearance months — the factors for Level 6")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(config.CHARTS / "level00_us_region_default_rate.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4))
    v = vint["default_by_36m"].dropna() * 100
    ax.bar(v.index.astype(str), v.values, color="#4C72B0")
    ax.set_ylabel("% defaulted within 36 months"); ax.set_title("Default by vintage (origination year)")
    plt.setp(ax.get_xticklabels(), rotation=90)
    fig.tight_layout(); fig.savefig(config.CHARTS / "level00_us_vintage_default.png", dpi=130); plt.close(fig)
    log.info("charts/level00_us_quarterly_default_rate.png, _region_default_rate.png, _vintage_default.png")


def us_story(log: Log, rates: pd.DataFrame, vint: pd.DataFrame) -> None:
    log.step("US: what the data says")
    nat = rates[(rates.group_type == "national") & (rates.quarter_end >= "2000-01-01")]
    a = nat[nat.definition == "default_month"].set_index("quarter")
    b = nat[nat.definition == "default_month_xfb"].set_index("quarter")
    log.info(f"strict definition: worst quarter {a.default_rate.idxmax()} ({a.default_rate.max():.2%}); "
             f"excluding forbearance: worst quarter {b.default_rate.idxmax()} ({b.default_rate.max():.2%})")
    covid = a.loc["2020Q2":"2021Q2", "default_rate"].max()
    covid_x = b.loc["2020Q2":"2021Q2", "default_rate"].max()
    log.info(f"COVID peak: {covid:.2%} counting forbearance as default, {covid_x:.2%} excluding it")
    log.say("Under a mechanical 90-day rule COVID looks twice as bad as 2008. It wasn't: borrowers "
            "in forbearance were paused by agreement and almost all resumed. Excluding those months "
            "the COVID spike disappears, and so does a 2017 blip (hurricanes Harvey/Irma/Maria).")
    calm = b.loc["2013Q1":"2019Q4", "default_rate"].median()
    log.info(f"ex-forbearance: 2009-10 peak {b.default_rate.max():.2%} vs 2013-19 median {calm:.2%}")
    log.say(f"The GFC peak ran ~{b.default_rate.max() / calm:.0f}x a normal quarter and stayed high for "
            "years. That common swing, not the average level, is what the Vasicek ρ in Level 1 measures. "
            "Level 1 uses the ex-forbearance series as its base case and the strict one as a sensitivity.")
    v = vint["default_by_36m"].dropna()
    log.info(f"worst vintage by 36-month default: {v.idxmax()} ({v.max():.2%}); best: {v.idxmin()} ({v.min():.2%})")
    log.say("2005-07 loans were written into the bubble; vintage (when the loan was made) "
            "is as important as the calendar quarter it is observed in.")


def build_india(log: Log, rebuild: bool) -> pd.DataFrame:
    path = OUT_IN / "lt_vehicle.parquet"
    if path.exists() and not rebuild:
        log.step("India: loading L&T parquet built earlier")
        return pd.read_parquet(path)
    log.step("India: cleaning L&T vehicle loans")
    df = india_lt.load(config.RAW_INDIA_LT)
    ensure_dir(OUT_IN)
    df.to_parquet(path, index=False)
    log.info(f"{len(df):,} loans, {df.shape[1]} columns -> {path.relative_to(config.ROOT)}")
    return df


def india_story(log: Log, df: pd.DataFrame) -> None:
    log.step("India: what the data says")
    y = config.LT_TARGET
    log.info(f"disbursed {df.disbursal_date.min():%d %b %Y} to {df.disbursal_date.max():%d %b %Y}; "
             f"first-EMI default rate {df[y].mean():.1%}")
    order = ["Very low risk", "Low risk", "Medium risk", "High risk", "Very high risk",
             "Not scored", "No history"]
    band = df.groupby("bureau_band")[y].agg(n="size", default_rate="mean").reindex(order)
    emp = df.groupby("employment_type")[y].agg(n="size", default_rate="mean")
    st = df.groupby("state_id", observed=True)[y].agg(n="size", default_rate="mean")
    ensure_dir(RES)
    band.to_csv(RES / "india_lt_by_bureau_band.csv")
    emp.to_csv(RES / "india_lt_by_employment.csv")
    st.to_csv(RES / "india_lt_by_state.csv")
    for k, r in band.iterrows():
        log.info(f"{k:15s} n={r.n:>7,.0f}  default {r.default_rate:6.1%}")
    log.say(f"{(df.bureau_band == 'No history').mean():.0%} of borrowers have no bureau record — "
            "a new-to-credit book. The PD model has to work without a score for half of it.")
    log.say(f"Default rates run from {band.default_rate.min():.0%} to {band.default_rate.max():.0%} "
            "across bands, so the bureau score carries signal, but 1 in 5 defaults even in the best "
            "band: first-EMI default is partly about intent and documentation, not only credit quality.")
    log.say(f"Default by state ranges {st.default_rate.min():.0%}–{st.default_rate.max():.0%} across "
            f"{len(st)} (anonymised) states, but all loans are from one quarter, so this data "
            "cannot give a correlation over time. India's ρ comes from RBI sector data instead.")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [3, 1]})
    axes[0].bar(band.index, band.default_rate * 100, color="#C44E52")
    axes[0].set_ylabel("% first-EMI default"); axes[0].set_title("L&T vehicle loans by bureau band")
    plt.setp(axes[0].get_xticklabels(), rotation=30, ha="right")
    axes[1].bar(emp.index, emp.default_rate * 100, color="#8172B2")
    axes[1].set_title("By employment"); plt.setp(axes[1].get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout(); fig.savefig(config.CHARTS / "level00_india_lt_default.png", dpi=130); plt.close(fig)


def main() -> None:
    rebuild = "--rebuild" in sys.argv
    log = Log("Level 0 — Data pipeline (US Freddie Mac + India L&T)")
    loans, rates = build_us(log, rebuild)
    us_quality(log, loans)
    cutoff = int(loans.last_period.max())
    vint = vintage_table(loans, cutoff)
    ensure_dir(RES)
    vint.to_csv(RES / "us_vintage_summary.csv")
    rates[rates.group_type == "national"].to_csv(RES / "us_national_quarterly_default_rate.csv", index=False)
    us_charts(log, loans, rates, vint)
    us_story(log, rates, vint)
    lt = build_india(log, rebuild)
    india_story(log, lt)
    log.done()


if __name__ == "__main__":
    main()
