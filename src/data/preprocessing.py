"""Freddie Mac Single-Family Loan-Level sample files -> modelling tables.

Each sample_YYYY.zip holds two pipe-delimited files for loans originated in YYYY:
  sample_orig_YYYY.txt   one row per loan (FICO, LTV, DTI, state, ...)
  sample_perf_YYYY.txt   one row per loan per month (balance, days late, ...)

The monthly file is too big to load whole (~3-4M rows per vintage), so it is
streamed. Phase 1 confirmed the file is sorted by (loan, month), so the stream
is cut into WHOLE-LOAN chunks: the last loan of each block is held back and
joined to the next block. Every chunk therefore holds complete loan histories,
and all per-loan logic below is ordinary pandas on complete loans.

Outputs, built by src/data/build.py:
  * loan_outcomes      one row per loan: when (if ever) it defaulted, how it ended, losses
  * year_end_snapshots one row per loan per 31 December while performing (the PD table)
  * lgd_table          one row per resolved default (the LGD table)
  * annual / quarterly default rates by cohort (the Vasicek input)

Definitions (approved at the end of Phase 1, see config.yaml):
  default  = first month 90+ days past due, OR a credit-event exit
             (zero-balance code 02 third-party sale, 03 short sale, 09 REO, 15 note sale).
             A month in a forbearance plan (assistance plan 'F') or flagged as
             disaster-related does not count toward the 90+ days: the payments were
             paused by agreement. Columns:
               default_month         the approved definition (per config.yaml)
               default_month_xfb     forbearance / disaster months excluded
               default_month_strict  every 90+ month counts (sensitivity)
             Limitation: both flags start in January 2014, so forbearance before
             then (e.g. Hurricane Katrina, 2005) cannot be told apart from default.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv

from src.utils import index_to_yyyymm, month_index, quarter_label, quarter_end_date
from src.data import geo

# --- File layouts (checked against file_layout_july_2026.xlsx in Phase 1) ---
ORIG_COLS = [
    "fico", "first_pay_date", "first_time_buyer", "maturity_date", "msa", "mi_pct",
    "n_units", "occupancy", "cltv", "dti", "orig_upb", "ltv", "orig_rate", "channel",
    "ppm_flag", "amort_type", "state", "property_type", "postal_code", "loan_id",
    "loan_purpose", "orig_term", "n_borrowers", "seller", "super_conforming",
    "pre_harp_loan_id", "program", "harp", "valuation_method", "io_flag", "vantage",
]

PERF_COLS = [
    "loan_id", "period", "current_upb", "dlq_status", "loan_age", "remaining_months",
    "defect_settlement_date", "mod_flag", "zb_code", "zb_date", "current_rate",
    "non_int_upb", "ddlpi", "mi_recoveries", "net_sales_proceeds", "non_mi_recoveries",
    "total_expenses", "legal_costs", "maint_costs", "taxes_insurance", "misc_expenses",
    "actual_loss", "cum_mod_cost", "step_rate", "deferral_flag", "eltv",
    "zb_removal_upb", "dlq_accrued_interest", "disaster_dlq", "assistance_plan",
    "curr_mod_cost", "int_bearing_upb", "mi_cancel", "servicer", "cramdown_costs",
]

_STR = pa.string()
_F64 = pa.float64()
PERF_TYPES = {
    "loan_id": _STR, "period": pa.int32(), "current_upb": _F64, "dlq_status": _STR,
    "loan_age": _F64, "remaining_months": _F64, "defect_settlement_date": _F64,
    "mod_flag": _STR, "zb_code": _STR, "zb_date": _F64, "current_rate": _F64,
    "mi_recoveries": _F64, "net_sales_proceeds": _STR,   # may hold 'C' (covered) / 'U' (unknown)
    "non_mi_recoveries": _F64, "total_expenses": _F64, "actual_loss": _F64,
    "zb_removal_upb": _F64, "dlq_accrued_interest": _F64,
    "disaster_dlq": _STR, "assistance_plan": _STR,
}
PERF_USE = list(PERF_TYPES)

# "Not available" codes in the origination file (user guide, pp. 4-9)
ORIG_SENTINELS = {
    "fico": 9999, "vantage": 9999, "mi_pct": 999, "cltv": 999, "ltv": 999, "dti": 999,
    "n_units": 99, "n_borrowers": 99,
}
ORIG_CODE_SENTINELS = {
    "first_time_buyer": "9", "occupancy": "9", "channel": "9", "property_type": "99",
    "loan_purpose": "9", "valuation_method": "9",
}

TERM_COLS = ["zb_code", "zb_date", "zb_removal_upb", "dlq_accrued_interest", "mi_recoveries",
             "net_sales_proceeds", "non_mi_recoveries", "total_expenses", "actual_loss",
             "defect_settlement_date"]


# --- Reading -----------------------------------------------------------------

def parse_dlq(s: pd.Series) -> pd.Series:
    """Delinquency status -> months past due.

    '0','00' -> 0 (current), '3','03' -> 3 (90 days late), 'RA' -> 99 (REO
    acquired: the lender owns the house, i.e. long past default), blank/'XX' -> NaN.
    """
    s = s.astype("string").str.strip()
    out = pd.to_numeric(s, errors="coerce")
    out = out.mask(s.eq("RA").fillna(False).astype(bool), 99)   # blank must stay NaN, not 99
    return out.astype("float64")


def read_orig(zpath: Path, year: int) -> pd.DataFrame:
    """Origination file with 'not available' codes turned into missing values.

    Nothing is imputed. Where a value is missing for a known reason (DTI for HARP
    loans), a flag column records it so a model can treat it as its own category."""
    with zipfile.ZipFile(zpath) as z, z.open(f"sample_orig_{year}.txt") as fh:
        df = pd.read_csv(fh, sep="|", header=None, names=ORIG_COLS, dtype=str,
                         keep_default_na=False, na_values=[""])
    for c in df.columns:
        df[c] = df[c].str.strip()
    num = ["fico", "first_pay_date", "maturity_date", "msa", "mi_pct", "n_units", "cltv",
           "dti", "orig_upb", "ltv", "orig_rate", "orig_term", "n_borrowers", "vantage"]
    for c in num:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c, v in ORIG_SENTINELS.items():
        df[c] = df[c].mask(df[c] == v)
    for c, v in ORIG_CODE_SENTINELS.items():
        df[c] = df[c].mask(df[c] == v)
    df["vintage"] = year
    df["region"] = df["state"].map(geo.region)
    df["division"] = df["state"].map(geo.division)
    df["is_harp"] = df["harp"].eq("Y")
    df["dti_missing"] = df["dti"].isna()
    # property value at origination, implied by LTV = loan / value
    df["orig_value"] = df["orig_upb"] / (df["ltv"] / 100)
    # Phase 1 odd records: kept, flagged
    df["flag_id_prefix"] = ~df["loan_id"].str.startswith("F" + str(year)[2:])
    df["flag_late_first_pay"] = (df["first_pay_date"] // 100) > year + 1
    return df


def iter_perf_blocks(zpath: Path, year: int, block_bytes: int = 32 << 20):
    """Yield the monthly performance file in pandas blocks of ~block_bytes."""
    with zipfile.ZipFile(zpath) as z, z.open(f"sample_perf_{year}.txt") as fh:
        reader = pacsv.open_csv(
            fh,
            read_options=pacsv.ReadOptions(column_names=PERF_COLS, block_size=block_bytes),
            parse_options=pacsv.ParseOptions(delimiter="|", quote_char=False),
            convert_options=pacsv.ConvertOptions(
                include_columns=PERF_USE, column_types=PERF_TYPES, strings_can_be_null=True),
        )
        for batch in reader:
            yield batch.to_pandas()


def iter_loan_chunks(blocks):
    """Re-cut a stream of blocks so that no loan is split between two chunks.

    The rows of the last loan in each block are held back and put in front of
    the next block. Requires the file to be sorted by loan id (checked here,
    and in Phase 1 for every development vintage)."""
    carry = None
    for b in blocks:
        if carry is not None:
            b = pd.concat([carry, b], ignore_index=True)
        ids = b["loan_id"].to_numpy()
        if len(ids) > 1 and (ids[1:] < ids[:-1]).any():
            raise ValueError("performance file is not sorted by loan id")
        tail = ids == ids[-1]
        carry = b[tail]
        if (~tail).any():
            yield b[~tail].reset_index(drop=True)
    if carry is not None and len(carry):
        yield carry.reset_index(drop=True)


# --- Row flags ------------------------------------------------------------------

def add_flags(c: pd.DataFrame, dpd_months: int, credit_codes, exclude_forbearance: bool) -> pd.DataFrame:
    c = c.copy()
    c["dlq"] = parse_dlq(c["dlq_status"])
    zb = c["zb_code"].fillna("").astype(str).str.strip()
    c["zb_code"] = zb.where(zb != "", None)
    d90 = c["dlq"] >= dpd_months
    credit_event = zb.isin(credit_codes)
    # Forbearance (e.g. COVID): payments paused by agreement, still reported as days past due.
    c["forborne"] = c["assistance_plan"].fillna("").eq("F") | c["disaster_dlq"].fillna("").eq("Y")
    c["modified"] = c["mod_flag"].isin(["Y", "P"])
    c["is_default_xfb"] = (d90 & ~c["forborne"]) | credit_event
    c["is_default_strict"] = d90 | credit_event
    c["is_default"] = c["is_default_xfb"] if exclude_forbearance else c["is_default_strict"]
    return c


# --- One row per loan -----------------------------------------------------------

def _first(c: pd.DataFrame, mask, cols, names) -> pd.DataFrame:
    """First flagged row per loan (rows are already in month order)."""
    f = c.loc[mask, ["loan_id"] + cols].drop_duplicates("loan_id", keep="first")
    return f.rename(columns=dict(zip(cols, names))).set_index("loan_id")


def loan_outcomes(c: pd.DataFrame) -> pd.DataFrame:
    """Lifetime outcome of every loan in a chunk of complete loan histories."""
    g = c.groupby("loan_id", sort=False)
    out = pd.DataFrame({
        "first_period": g["period"].min(), "last_period": g["period"].max(),
        "n_months": g.size(), "max_dlq": g["dlq"].max(),
    })
    out["missing_months"] = (month_index(out["last_period"]) - month_index(out["first_period"])
                             + 1 - out["n_months"])
    dflt = _first(c, c["is_default"],
                  ["period", "current_upb", "dlq", "loan_age", "current_rate"],
                  ["default_month", "upb_at_default", "dlq_at_default", "age_at_default", "rate_at_default"])
    parts = [
        dflt,
        _first(c, c["is_default_xfb"], ["period"], ["default_month_xfb"]),
        _first(c, c["is_default_strict"], ["period"], ["default_month_strict"]),
        _first(c, c["modified"], ["period"], ["first_mod_month"]),
        _first(c, c["forborne"], ["period"], ["first_forbearance_month"]),
        c.loc[c["zb_code"].notna(), ["loan_id"] + TERM_COLS]
         .drop_duplicates("loan_id", keep="last").set_index("loan_id"),
        c.drop_duplicates("loan_id", keep="last").set_index("loan_id")[
            ["current_upb", "dlq", "loan_age"]].rename(
            columns={"current_upb": "last_upb", "dlq": "last_dlq", "loan_age": "last_age"}),
    ]
    out = out.join(parts, how="left")
    out.index.name = "loan_id"
    return out.reset_index()


def finish_loan_table(orig: pd.DataFrame, outcomes: pd.DataFrame) -> pd.DataFrame:
    """Join origination data to outcomes; tidy the loss fields.

    Loss fields keep Freddie Mac's signs (recoveries negative, expenses positive),
    so the user guide's formula applies as written:
      actual_loss = removal UPB + net sales proceeds + delinquent interest
                    + total expenses + MI recoveries + non-MI recoveries
    """
    df = orig.merge(outcomes, on="loan_id", how="left")
    nsp = df["net_sales_proceeds"].astype("string")
    df["nsp_flag"] = nsp.where(nsp.isin(["C", "U"]))
    df["net_sales_proceeds"] = pd.to_numeric(nsp, errors="coerce")
    df["loss_identity_gap"] = (
        df["zb_removal_upb"].fillna(0) + df["net_sales_proceeds"].fillna(0)
        + df["dlq_accrued_interest"].fillna(0) + df["total_expenses"].fillna(0)
        + df["mi_recoveries"].fillna(0) + df["non_mi_recoveries"].fillna(0)
        - df["actual_loss"]).where(df["actual_loss"].notna())
    zb = df["zb_code"]
    df["outcome"] = np.select(
        [df["default_month"].notna(), zb.eq("01"), zb.eq("96"), zb.eq("16"), zb.notna()],
        ["default", "prepaid", "repurchased", "reperforming_sale", "other_exit"],
        default="active")
    return df


# --- Year-end snapshots (the PD table) ----------------------------------------------

def trailing(values: np.ndarray, ids: np.ndarray, window: int, how: str) -> np.ndarray:
    """Sum or max over the last `window` rows of the same loan (this row included).

    Rows must be sorted by loan then month. Missing values are ignored."""
    v = np.asarray(values, dtype="float64")
    out = np.where(np.isnan(v), 0.0, v) if how == "sum" else v.copy()
    for j in range(1, window):
        if j >= len(v):
            break
        same = ids[j:] == ids[:-j]
        prev = v[:-j]
        if how == "sum":
            out[j:] += np.where(same, np.nan_to_num(prev), 0.0)
        else:
            out[j:] = np.where(same, np.fmax(out[j:], prev), out[j:])
    return out


def year_end_snapshots(c: pd.DataFrame, outcomes: pd.DataFrame, snapshot_month: int,
                       horizon: int, window: int) -> pd.DataFrame:
    """One row per loan per snapshot month while the loan is performing.

    Kept: loans observed at the snapshot, still open that month (no zero-balance
    code) and not yet in default. Target: default within the next `horizon`
    months. A loan that prepays inside the window counts as non-default: it left
    for a different reason (a competing exit). Windows that run past the data
    cutoff are removed later, in build.py, once the cutoff is known."""
    ids = c["loan_id"].to_numpy()
    c = c.assign(
        times_30dpd_12m=trailing((c["dlq"] >= 1).to_numpy(), ids, window, "sum"),
        max_dlq_12m=trailing(c["dlq"].to_numpy(), ids, window, "max"),
        ever_modified=c.groupby("loan_id", sort=False)["modified"].cummax(),
        ever_forborne=c.groupby("loan_id", sort=False)["forborne"].cummax(),
    )
    s = c.loc[(c["period"] % 100 == snapshot_month) & c["zb_code"].isna(),
              ["loan_id", "period", "loan_age", "current_upb", "current_rate", "remaining_months",
               "dlq", "times_30dpd_12m", "max_dlq_12m", "ever_modified", "forborne", "ever_forborne"]]
    s = s.rename(columns={"forborne": "in_forbearance"})
    o = outcomes.set_index("loan_id")[["default_month", "upb_at_default", "zb_code", "zb_date"]]
    s = s.join(o, on="loan_id")
    s = s[s["default_month"].isna() | (s["default_month"] > s["period"])]   # not yet defaulted
    t = month_index(s["period"])
    s["window_end"] = index_to_yyyymm(t + horizon)          # last month of the target window
    in_window = lambda m: m.notna() & (month_index(m.fillna(0)) <= t + horizon)
    s["default_12m"] = in_window(s["default_month"]).astype("int8")
    exited = ~s["default_12m"].astype(bool) & in_window(s["zb_date"])
    s["exit_in_window"] = np.select(
        [s["default_12m"].astype(bool), exited & s["zb_code"].eq("01"), exited],
        ["default", "prepaid", "other_exit_" + s["zb_code"].fillna("")], default="performing")
    s["snap_year"] = s["period"] // 100
    return s.drop(columns=["zb_code", "zb_date"]).reset_index(drop=True)


# --- LGD table ------------------------------------------------------------------------

def lgd_table(loans: pd.DataFrame, credit_codes, cure_codes, excluded_codes) -> pd.DataFrame:
    """One row per defaulted loan, with how the default was resolved.

    resolution:
      loss                credit-event exit with a published Actual Loss
      loss_not_published  credit-event exit, Actual Loss blank (defect settlement or
                          disposed in the last 3 months) -> excluded
      cured               defaulted, then paid off in full -> loss 0
      excluded_16 / _96   reperforming sale / lender repurchase: no loss published
      unresolved          still active at the cutoff (censored) -> excluded

    EAD at default = balance in the default month. When the default IS the
    credit-event exit (no earlier 90+ DPD month), that month's balance is already
    0, so the balance removed at exit (zb_removal_upb) is used.
    """
    d = loans[loans["default_month"].notna()].copy()
    zb = d["zb_code"].fillna("")
    d["resolution"] = np.select(
        [zb.isin(credit_codes) & d["actual_loss"].notna(),
         zb.isin(credit_codes),
         zb.isin(cure_codes),
         zb.isin(excluded_codes),
         zb.eq("")],
        ["loss", "loss_not_published", "cured", "excluded_" + zb, "unresolved"],
        default="other_" + zb)
    upb = d["upb_at_default"]
    d["ead_at_default"] = upb.where(upb > 0, d["zb_removal_upb"])
    d["ead_source"] = np.where(upb > 0, "balance in default month", "removal UPB at exit")
    d["loss"] = np.select([d["resolution"].eq("loss"), d["resolution"].eq("cured")],
                          [d["actual_loss"], 0.0], default=np.nan)
    d["lgd"] = d["loss"] / d["ead_at_default"]
    d["in_lgd_sample"] = d["resolution"].isin(["loss", "cured"]) & d["ead_at_default"].gt(0)
    d["months_to_resolution"] = np.where(
        d["zb_date"].notna(),
        month_index(d["zb_date"].fillna(0).astype("int64")) - month_index(d["default_month"].astype("int64")),
        np.nan)
    keep = ["loan_id", "vintage", "state", "region", "fico", "ltv", "cltv", "dti", "dti_missing",
            "is_harp", "orig_upb", "orig_value", "orig_rate", "occupancy", "loan_purpose",
            "property_type", "mi_pct", "default_month", "upb_at_default", "age_at_default",
            "rate_at_default", "zb_code", "zb_date", "zb_removal_upb", "net_sales_proceeds",
            "mi_recoveries", "non_mi_recoveries", "total_expenses", "dlq_accrued_interest",
            "actual_loss", "resolution", "ead_at_default", "ead_source", "loss", "lgd",
            "in_lgd_sample", "months_to_resolution"]
    return d[keep].reset_index(drop=True)


# --- Cohort default rates (input to Vasicek) ---------------------------------------------

def _cohort_counts(loans: pd.DataFrame, cutoff_period: int, default_col: str,
                   by: str | None, months: int):
    """Core of the cohort method for periods of `months` months (3 = quarter, 12 = year).

    A loan is in period p's cohort if it was observed by the end of p-1 and had
    neither defaulted nor left the book by then. Loans that prepay during p stay in
    p's denominator (they were alive at the start). Periods after the last
    complete one are dropped. Returns (group labels, first period index, at-risk
    matrix, default matrix), matrices shaped (groups, periods).
    """
    def pidx(yyyymm):
        return month_index(yyyymm) // months

    last_full = int(pidx(cutoff_period))
    if (cutoff_period % 100) % months != 0:          # data stops mid-period
        last_full -= 1

    df = loans[["first_period", "last_period", default_col] + ([by] if by else [])].dropna(
        subset=["first_period", "last_period"])
    entry = pidx(df["first_period"].astype("int64")) + 1
    p_last = pidx(df["last_period"].astype("int64"))
    dm = df[default_col]
    p_def = np.where(dm.notna(), pidx(dm.fillna(0).astype("int64")), np.iinfo("int64").max)
    exit_p = np.minimum(np.minimum(p_last, p_def), last_full)
    ok = entry <= exit_p
    defaulted = ok & (p_def >= entry) & (p_def <= last_full)

    p0 = int(entry[ok].min())
    n = last_full - p0 + 1
    groups = df[by].fillna("Unknown").to_numpy() if by else np.full(len(df), "US")
    labels, gidx = np.unique(groups, return_inverse=True)

    at_risk = np.zeros((len(labels), n + 1), dtype=np.int64)
    np.add.at(at_risk, (gidx[ok], entry[ok] - p0), 1)
    np.add.at(at_risk, (gidx[ok], exit_p[ok] - p0 + 1), -1)
    at_risk = at_risk.cumsum(axis=1)[:, :n]
    n_def = np.zeros((len(labels), n), dtype=np.int64)
    np.add.at(n_def, (gidx[defaulted], p_def[defaulted] - p0), 1)
    return labels, p0, at_risk, n_def


def _cohort_frame(by, labels, p0, at_risk, n_def) -> pd.DataFrame:
    n = at_risk.shape[1]
    out = pd.DataFrame({
        "group_type": by or "national",
        "group": np.repeat(labels, n),
        "p_index": np.tile(np.arange(p0, p0 + n), len(labels)),
        "n_at_risk": at_risk.ravel(),
        "n_default": n_def.ravel(),
    })
    out["default_rate"] = out["n_default"] / out["n_at_risk"].where(out["n_at_risk"] > 0)
    return out


def quarterly_default_rates(loans: pd.DataFrame, cutoff_period: int,
                            default_col: str = "default_month", by: str | None = None) -> pd.DataFrame:
    """Share of loans performing at the start of each quarter that default in it."""
    out = _cohort_frame(by, *_cohort_counts(loans, cutoff_period, default_col, by, 3))
    out = out.rename(columns={"p_index": "q_index"})
    out["quarter"] = quarter_label(out["q_index"]).to_numpy()
    out["quarter_end"] = quarter_end_date(out["q_index"]).to_numpy()
    return out[["group_type", "group", "q_index", "n_at_risk", "n_default", "quarter",
                "quarter_end", "default_rate"]]


def annual_default_rates(loans: pd.DataFrame, cutoff_period: int,
                         default_col: str = "default_month", by: str | None = None) -> pd.DataFrame:
    """Share of loans performing on 1 January that default during the year.
    This is the one-year horizon that Basel PDs and the Vasicek model use."""
    out = _cohort_frame(by, *_cohort_counts(loans, cutoff_period, default_col, by, 12))
    out = out.rename(columns={"p_index": "year"})
    return out[["group_type", "group", "year", "n_at_risk", "n_default", "default_rate"]]
