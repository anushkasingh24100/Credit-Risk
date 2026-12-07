"""Phase 2 -- build every modelling table from the raw files.

Run:
    python -m src.data.macro      # once: download FRED macro series to data/raw/macro/fred
    python -m src.data.build      # ~6-8 min on this machine

Reads (never modifies) data/raw/, writes to data/processed/:
    loans.parquet                   one row per loan, every vintage 1999-2026
    snapshots/vintage_YYYY.parquet  year-end performing loans (development + out-of-time vintages)
    pd_snapshots.parquet            the PD modelling table: snapshots + origination + macro features
    lgd.parquet                     one row per defaulted loan with its resolution
    default_rates_annual.parquet    cohort default rates by year (national / region, two definitions)
    default_rates_quarterly.parquet the same by quarter
and data-quality tables to data/outputs/phase2/.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.config import CFG, path
from src.data import macro
from src.data import preprocessing as pp
from src.utils import Log, ensure_dir, index_to_yyyymm, month_index

RAW = path("raw_freddie")
PROC = path("processed")
OUT = path("outputs") / "phase2"
D = CFG["default"]
P = CFG["pd"]
DEV = CFG["data"]["development_vintages"]
OOT = CFG["data"]["out_of_time_vintages"]
HIST = list(range(CFG["data"]["history_vintages"][0], CFG["data"]["history_vintages"][1] + 1))

ORIG_FEATURES = [
    "vintage", "first_pay_date", "fico", "ltv", "cltv", "dti", "dti_missing", "orig_upb",
    "orig_value", "orig_rate", "orig_term", "occupancy", "loan_purpose", "channel",
    "property_type", "n_units", "n_borrowers", "first_time_buyer", "mi_pct", "state",
    "region", "division", "is_harp", "super_conforming", "flag_id_prefix",
    "flag_late_first_pay", "missing_months",
]


def sample_of(vintage):
    return np.select([np.isin(vintage, DEV), np.isin(vintage, OOT)],
                     ["development", "out_of_time"], default="history_only")


def process_vintage(year: int, snapshots: bool) -> tuple[pd.DataFrame, dict]:
    zpath = RAW / f"sample_{year}.zip"
    orig = pp.read_orig(zpath, year)
    outs, snaps = [], []
    stats = {"vintage": year, "perf_rows": 0, "dec_rows": 0, "dec_rows_closed": 0,
             "dec_rows_already_defaulted": 0}
    blocks = pp.iter_perf_blocks(zpath, year, CFG["data"]["csv_block_bytes"])
    for c in pp.iter_loan_chunks(blocks):
        c = pp.add_flags(c, D["dpd_months"], D["credit_event_zero_balance_codes"],
                         D["exclude_forbearance_months"])
        o = pp.loan_outcomes(c)
        outs.append(o)
        stats["perf_rows"] += len(c)
        if snapshots:
            dec = c["period"] % 100 == P["snapshot_month"]
            stats["dec_rows"] += int(dec.sum())
            stats["dec_rows_closed"] += int((dec & c["zb_code"].notna()).sum())
            s = pp.year_end_snapshots(c, o, P["snapshot_month"], P["horizon_months"], P["trailing_months"])
            stats["dec_rows_already_defaulted"] += int((dec & c["zb_code"].isna()).sum()) - len(s)
            snaps.append(s)
    loans = pp.finish_loan_table(orig, pd.concat(outs, ignore_index=True))
    if snapshots:
        s = pd.concat(snaps, ignore_index=True)
        s.to_parquet(ensure_dir(PROC / "snapshots") / f"vintage_{year}.parquet", index=False)
        stats["snapshot_rows_before_window_check"] = len(s)
    return loans, stats


def default_rates(loans: pd.DataFrame, cutoff: int):
    ann, qtr = [], []
    for col, name in [("default_month", "approved (forbearance excluded)"),
                      ("default_month_strict", "sensitivity (forbearance counts)")]:
        for by in (None, "region"):
            ann.append(pp.annual_default_rates(loans, cutoff, col, by).assign(definition=name))
            qtr.append(pp.quarterly_default_rates(loans, cutoff, col, by).assign(definition=name))
    return pd.concat(ann, ignore_index=True), pd.concat(qtr, ignore_index=True)


def add_macro(s: pd.DataFrame) -> pd.DataFrame:
    """Unemployment and house prices as a lender would have known them at the snapshot."""
    ur, hpi = macro.unemployment_monthly(), macro.hpi_quarterly()
    st, per = s["state"].astype(str), s["period"]
    prev_year = pd.Series(index_to_yyyymm(month_index(per.to_numpy()) - 12), index=s.index)
    s["ur_state"] = macro.lookup_unemployment(ur, st, per)
    s["ur_state_chg_12m"] = s["ur_state"] - macro.lookup_unemployment(ur, st, prev_year)
    s["ur_us"] = macro.lookup_unemployment(ur, pd.Series("US", index=s.index), per)
    # House price index at origination (actual quarter of origination, no lag: the
    # appraisal reflects that quarter's prices) and as known at the snapshot (lagged).
    orig_month = pd.Series(index_to_yyyymm(month_index(s["first_pay_date"].to_numpy().astype("int64")) - 1),
                           index=s.index)
    hpi_orig = macro.lookup_hpi(hpi, st, orig_month, lag_quarters=0)
    hpi_now = macro.lookup_hpi(hpi, st, per)
    s["hpi_growth_since_orig"] = hpi_now / hpi_orig - 1
    s["hpi_state_chg_12m"] = hpi_now / macro.lookup_hpi(hpi, st, prev_year) - 1
    # Mark-to-market LTV: today's balance over today's estimated house value
    s["est_current_ltv"] = 100 * s["current_upb"] / (s["orig_value"] * hpi_now / hpi_orig)
    s["macro_missing"] = s[["ur_state", "hpi_growth_since_orig"]].isna().any(axis=1)
    return s


def compact(df: pd.DataFrame) -> pd.DataFrame:
    for c in df.columns:
        if df[c].dtype == "float64" and c not in ("current_upb", "orig_upb", "orig_value", "upb_at_default"):
            df[c] = df[c].astype("float32")
        elif df[c].dtype == "object":
            df[c] = df[c].astype("category")
    return df


def build_pd_table(loans: pd.DataFrame, cutoff: int, log: Log) -> tuple[pd.DataFrame, pd.DataFrame]:
    feats = loans.set_index("loan_id")[ORIG_FEATURES]
    parts, waterfall = [], []
    for y in DEV + OOT:
        s = pd.read_parquet(PROC / "snapshots" / f"vintage_{y}.parquet")
        n0 = len(s)
        s = s[s["window_end"] <= cutoff]
        waterfall.append({"vintage": y, "dropped_window_past_cutoff": n0 - len(s), "pd_rows": len(s)})
        s = s.join(feats, on="loan_id")
        parts.append(compact(add_macro(s)))
        log.info(f"{y}: {len(s):,} PD rows, 12m default rate {s['default_12m'].mean():.2%}")
    pdt = pd.concat(parts, ignore_index=True)
    for c in pdt.columns:          # concat of categoricals with different levels falls back to object
        if pdt[c].dtype == "object":
            pdt[c] = pdt[c].astype("category")
    pdt["sample"] = pd.Categorical(sample_of(pdt["vintage"]))
    return pdt, pd.DataFrame(waterfall)


def quality_tables(loans, pdt, lgd, ann, waterfall, stats):
    ensure_dir(OUT)
    st = pd.DataFrame(stats)
    wf = st.merge(waterfall, on="vintage", how="right")
    wf.to_csv(OUT / "pd_waterfall.csv", index=False)

    pdt.groupby(["sample", "snap_year"], observed=True).agg(
        rows=("default_12m", "size"), defaults=("default_12m", "sum"),
        default_rate=("default_12m", "mean")).reset_index().to_csv(OUT / "pd_target_by_year.csv", index=False)
    pdt.groupby(["vintage"], observed=True).agg(
        rows=("default_12m", "size"), default_rate=("default_12m", "mean"),
        prepaid_in_window=("exit_in_window", lambda x: (x == "prepaid").mean()),
    ).reset_index().to_csv(OUT / "pd_target_by_vintage.csv", index=False)
    miss = pdt.isna().mean().mul(100).round(3).rename("pct_missing").rename_axis("column").reset_index()
    miss.to_csv(OUT / "pd_missing.csv", index=False)
    pdt.groupby(["sample", "state"], observed=True)["macro_missing"].mean().reset_index().query(
        "macro_missing > 0").to_csv(OUT / "pd_macro_missing_by_state.csv", index=False)

    dev = loans[loans["vintage"].isin(DEV + OOT)]
    dev.groupby(["vintage", "outcome"]).size().unstack(fill_value=0).to_csv(OUT / "loan_outcomes.csv")
    lg = lgd[lgd["vintage"].isin(DEV + OOT)]
    lg.groupby(["vintage", "resolution"]).size().unstack(fill_value=0).to_csv(OUT / "lgd_resolution.csv")
    s = lg[lg["in_lgd_sample"]]
    pd.DataFrame({
        "loans": s.groupby("resolution").size(),
        "mean_lgd": s.groupby("resolution")["lgd"].mean(),
        "median_lgd": s.groupby("resolution")["lgd"].median(),
        "share_below_0": s.groupby("resolution")["lgd"].apply(lambda x: (x < 0).mean()),
        "share_above_1": s.groupby("resolution")["lgd"].apply(lambda x: (x > 1).mean()),
        "median_months_to_resolution": s.groupby("resolution")["months_to_resolution"].median(),
    }).to_csv(OUT / "lgd_summary.csv")
    gap = loans["loss_identity_gap"].dropna().abs()
    pd.DataFrame([{"losses": len(gap), "within_1usd": int((gap <= 1).sum()),
                   "max_abs_gap": float(gap.max())}]).to_csv(OUT / "loss_identity.csv", index=False)
    ann[ann["group_type"].eq("national")].pivot(index="year", columns="definition",
                                                 values="default_rate").to_csv(OUT / "annual_default_rate_national.csv")


def main():
    log = Log("Phase 2 -- build modelling tables")
    log.step(f"Reading {len(HIST)} vintages ({HIST[0]}-{HIST[-1]}); snapshots for {DEV + OOT}")
    res = Parallel(n_jobs=CFG["compute"]["n_jobs"], verbose=0)(
        delayed(process_vintage)(y, y in DEV + OOT) for y in HIST)
    loans = pd.concat([r[0] for r in res], ignore_index=True)
    stats = [r[1] for r in res]
    cutoff = int(loans["last_period"].max())
    loans["sample"] = sample_of(loans["vintage"])
    loans.to_parquet(PROC / "loans.parquet", index=False)
    log.info(f"{len(loans):,} loans; {sum(s['perf_rows'] for s in stats):,} loan-months; cutoff {cutoff}")

    log.step("Cohort default rates")
    ann, qtr = default_rates(loans, cutoff)
    ann.to_parquet(PROC / "default_rates_annual.parquet", index=False)
    qtr.to_parquet(PROC / "default_rates_quarterly.parquet", index=False)

    log.step("LGD table")
    lgd = pp.lgd_table(loans, D["credit_event_zero_balance_codes"], CFG["lgd"]["cure_codes"],
                       CFG["lgd"]["excluded_codes"])
    lgd["sample"] = sample_of(lgd["vintage"])
    lgd.to_parquet(PROC / "lgd.parquet", index=False)
    log.info(f"{len(lgd):,} defaulted loans; {int(lgd['in_lgd_sample'].sum()):,} resolved and usable")

    log.step("PD table: year-end snapshots + origination + macro")
    pdt, waterfall = build_pd_table(loans, cutoff, log)
    pdt.to_parquet(PROC / "pd_snapshots.parquet", index=False)
    log.info(f"{len(pdt):,} rows, {pdt.shape[1]} columns")

    log.step("Data-quality tables")
    quality_tables(loans, pdt, lgd, ann, waterfall, stats)
    log.say(f"Written to {PROC} and {OUT}")
    log.done()


if __name__ == "__main__":
    main()
