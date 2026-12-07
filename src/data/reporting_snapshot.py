"""Reporting-date snapshot of loans that defaulted BEFORE the reporting date and are still open.

Why this exists. The PD table keeps a loan only until its first default (approved A1),
which is right for estimating a PD. But for ECL at a reporting date the bank still holds
every loan that has not left the book, including ones that defaulted years ago. At that
date each is either
  * still in default (90+ days late outside forbearance)   -> Stage 3, ECL = LGD x EAD
  * paying again ("re-performing")                         -> Stage 2, lifetime ECL
and only the raw monthly file says which. This pass reads the performance files for those
loans only, and builds the same features as the PD table at the reporting date, plus
whether the loan defaulted again in the following 12 months (for the backtest).

Run:  python -m src.data.reporting_snapshot     (~3 min; writes data/processed/reporting_snapshot_<date>.parquet)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import CFG, path
from src.data import preprocessing as pp
from src.data.build import DEV, OOT, ORIG_FEATURES, RAW, add_macro
from src.utils import Log, index_to_yyyymm, month_index

PROC = path("processed")
D = CFG["default"]
WINDOW = CFG["pd"]["trailing_months"]


def candidates(reporting: int) -> pd.DataFrame:
    """Loans first in default on or before the reporting date and not exited by then."""
    L = pd.read_parquet(PROC / "loans.parquet", columns=["loan_id", "vintage", "default_month", "zb_date"])
    return L[L["vintage"].isin(DEV + OOT) & L["default_month"].le(reporting)
             & (L["zb_date"].isna() | L["zb_date"].gt(reporting))]


def snapshot_rows(c: pd.DataFrame, reporting: int) -> pd.DataFrame:
    """Features at the reporting month from one chunk of complete loan histories."""
    ids = c["loan_id"].to_numpy()
    c = c.assign(times_30dpd_12m=pp.trailing((c["dlq"] >= 1).to_numpy(), ids, WINDOW, "sum"),
                 ever_modified=c.groupby("loan_id", sort=False)["modified"].cummax())
    t = month_index(np.full(len(c), reporting))
    m = month_index(c["period"].to_numpy())
    nxt = c[(m > t) & (m <= t + 12)]
    redefault = nxt.groupby("loan_id")["is_default"].any()
    s = c[c["period"].eq(reporting) & c["zb_code"].isna()]
    s = s[["loan_id", "period", "loan_age", "current_upb", "current_rate", "remaining_months", "dlq",
           "times_30dpd_12m", "ever_modified", "forborne", "is_default"]].rename(
        columns={"forborne": "in_forbearance", "is_default": "in_default"})
    s["default_next_12m"] = s["loan_id"].map(redefault).fillna(False).astype(bool)
    return s


def build(reporting: int) -> pd.DataFrame:
    log = Log(f"Reporting snapshot {reporting}: previously defaulted, still-open loans")
    cand = candidates(reporting)
    log.info(f"{len(cand):,} candidate loans")
    keep = set(cand["loan_id"])
    lo, hi = index_to_yyyymm(month_index(reporting) - WINDOW), index_to_yyyymm(month_index(reporting) + 12)
    out = []
    for y in DEV + OOT:
        if not (cand["vintage"] == y).any():
            continue
        for b in pp.iter_loan_chunks(pp.iter_perf_blocks(RAW / f"sample_{y}.zip", y, CFG["data"]["csv_block_bytes"])):
            b = b[b["loan_id"].isin(keep)]
            if not len(b):
                continue
            b = pp.add_flags(b, D["dpd_months"], D["credit_event_zero_balance_codes"], D["exclude_forbearance_months"])
            # modification history needs every month; the trailing window and outcome need only a band
            b["modified"] = b.groupby("loan_id", sort=False)["modified"].cummax()
            b = b[b["period"].between(lo, hi)]
            out.append(snapshot_rows(b, reporting))
        log.info(f"vintage {y} read")
    s = pd.concat(out, ignore_index=True)
    feats = pd.read_parquet(PROC / "loans.parquet", columns=["loan_id", "default_month"] + ORIG_FEATURES).set_index("loan_id")
    s = add_macro(s.join(feats, on="loan_id"))
    s["sample"] = np.where(s["vintage"].isin(OOT), "out_of_time", "development")
    s["status"] = np.where(s["in_default"], "in default (Stage 3)", "re-performing (Stage 2)")
    log.info(f"open at {reporting}: {len(s):,} of {len(cand):,}\n" + s["status"].value_counts().to_string())
    s.to_parquet(PROC / f"reporting_snapshot_{reporting}.parquet", index=False)
    log.done()
    return s


if __name__ == "__main__":
    build(CFG["ecl"]["reporting_date"])
