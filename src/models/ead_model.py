"""EAD for a mortgage: the outstanding balance.

A mortgage is fully drawn on day one; there is no unused limit for the borrower to
draw before defaulting (unlike a credit card). So there is no credit conversion
factor (CCF) to model, as the spec states. What CAN differ between today's balance
and the balance at default:
  * scheduled amortisation lowers it (each payment repays some principal)
  * missed payments stop amortisation, so the balance freezes
  * a modification can capitalise arrears and raise it

Model:  EAD(t) = outstanding balance at t (current UPB). Conservative, because
        amortisation before default can only lower it.
Check:  for every loan that defaulted within 12 months of a snapshot,
        realised EAD / balance at the snapshot.
Also:   the annuity schedule, to project balances forward (needed for lifetime ECL):
          payment     P   = B0 * i / (1 - (1 + i)^-n)
          balance     B_k = B0 * (1 + i)^k - P * ((1 + i)^k - 1) / i
        with i = annual rate / 1200 and n = remaining months.

Run:  python -m src.models.ead_model     (~1 min; writes data/outputs/phase3/)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.config import path
from src.utils import Log, ensure_dir, month_index
from src.validation import model_validation as mv

PROC = path("processed")
OUT = path("outputs") / "phase3"


def scheduled_payment(balance, annual_rate_pct, months_left) -> np.ndarray:
    b = np.asarray(balance, dtype="float64")
    i = np.asarray(annual_rate_pct, dtype="float64") / 1200
    n = np.asarray(months_left, dtype="float64")
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(i > 0, b * i / (1 - (1 + i) ** -n), b / n)
    return p


def scheduled_balance(balance, annual_rate_pct, months_left, k) -> np.ndarray:
    """Balance after k more scheduled payments (never below 0).

    A loan already at or past its maturity date (months_left <= 0) has no schedule
    left: the whole balance is simply due, so it is returned unchanged."""
    b = np.asarray(balance, dtype="float64")
    i = np.asarray(annual_rate_pct, dtype="float64") / 1200
    n = np.asarray(months_left, dtype="float64")
    k = np.minimum(np.asarray(k, dtype="float64"), np.maximum(n, 0))
    p = scheduled_payment(b, annual_rate_pct, np.maximum(n, 1))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        out = np.where(i > 0, b * (1 + i) ** k - p * ((1 + i) ** k - 1) / i, b - p * k)
    return np.where(n <= 0, b, np.maximum(out, 0.0))


def ead(current_upb) -> np.ndarray:
    """The EAD model: the outstanding balance, floored at 0."""
    return np.maximum(np.asarray(current_upb, dtype="float64"), 0.0)


def main():
    log = Log("Phase 3 -- EAD check")
    ensure_dir(OUT)
    cols = ["loan_id", "period", "sample", "snap_year", "current_upb", "current_rate", "remaining_months",
            "dlq", "ever_modified", "default_month", "upb_at_default", "default_12m"]
    d = pd.read_parquet(PROC / "pd_snapshots.parquet", columns=cols, filters=[("default_12m", "==", 1)])
    d["sample"] = d["sample"].astype(str)
    d = d[d["sample"].isin(["development", "out_of_time"])]
    # Realised EAD, same rule as the LGD table: balance in the default month, or, when the
    # default IS the credit-event exit (balance already 0 that month), the balance removed at exit.
    rem = pd.read_parquet(PROC / "loans.parquet", columns=["loan_id", "zb_removal_upb"])
    d = d.merge(rem, on="loan_id", how="left")
    d["ead_realised"] = d["upb_at_default"].where(d["upb_at_default"] > 0, d["zb_removal_upb"])
    d["months_to_default"] = month_index(d["default_month"].astype("int64")) - month_index(d["period"].astype("int64"))
    d["ead_model"] = ead(d["current_upb"])
    d["ead_sched"] = scheduled_balance(d["current_upb"], d["current_rate"], d["remaining_months"], d["months_to_default"])
    d["ratio_model"] = d["ead_realised"] / d["ead_model"]
    d["ratio_sched"] = d["ead_realised"] / d["ead_sched"]
    log.info(f"{len(d):,} snapshot rows that defaulted within 12 months")

    def summary(g):
        return pd.Series({
            "n": len(g),
            "median_ratio_balance": g["ratio_model"].median(),
            "p05_ratio_balance": g["ratio_model"].quantile(0.05),
            "share_ead_above_balance": (g["ratio_model"] > 1.0005).mean(),
            "total_ead_over_total_balance": g["ead_realised"].sum() / g["ead_model"].sum(),
            "median_ratio_scheduled": g["ratio_sched"].median(),
            "total_ead_over_total_scheduled": g["ead_realised"].sum() / g["ead_sched"].sum(),
        })
    by = pd.concat({
        "all": d.groupby("sample").apply(summary),
        "late_at_snapshot": d[d["dlq"] >= 1].groupby("sample").apply(summary),
        "current_at_snapshot": d[d["dlq"] == 0].groupby("sample").apply(summary),
        "modified": d[d["ever_modified"].astype(bool)].groupby("sample").apply(summary),
    }, names=["group"])
    by.to_csv(OUT / "ead_ratio_summary.csv")
    log.info(by.round(4).to_string())
    reg = {s: {"balance": mv.regression(g["ead_realised"], g["ead_model"]),
               "scheduled": mv.regression(g.loc[g["ead_sched"].notna(), "ead_realised"],
                                          g["ead_sched"].dropna()),
               "rows_without_remaining_term": int(g["ead_sched"].isna().sum()),
               "zero_balance_default_rows_using_removal_upb": int((g["upb_at_default"] <= 0).sum())}
           for s, g in d.groupby("sample")}
    (OUT / "ead_fit_stats.json").write_text(json.dumps(reg, indent=2))
    d[["loan_id", "period", "sample", "current_upb", "current_rate", "remaining_months", "months_to_default",
       "upb_at_default", "ead_realised", "ead_model", "ead_sched", "dlq", "ever_modified"]].to_parquet(OUT / "ead_scored.parquet", index=False)
    log.say(f"Written to {OUT}")
    log.done()


if __name__ == "__main__":
    main()
