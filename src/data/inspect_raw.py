"""Phase 1 -- inspect the raw Freddie Mac sample files before any cleaning.

Nothing here changes or cleans the data. Every column is read as raw text so we
see exactly what Freddie Mac delivered: blanks, sentinel codes ('9999' = not
available), signs of the loss fields, and so on.

Run:
    python -m src.data.inspect_raw              # development vintages from config.yaml
    python -m src.data.inspect_raw 2005 2006    # chosen vintages

Writes CSV tables to data/outputs/phase1/ (one set per vintage plus combined
tables). reports/phase1_inspection.md summarises them.
"""
from __future__ import annotations

import sys
import zipfile
from collections import Counter

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv

from src.config import CFG, path
from src.data.preprocessing import (
    ORIG_COLS, PERF_COLS, ORIG_SENTINELS, ORIG_CODE_SENTINELS,
)
from src.utils import Log, ensure_dir

RAW = path("raw_freddie")
OUT = path("outputs") / "phase1"

CREDIT_EVENT_CODES = ["02", "03", "09", "15"]
LOSS_FIELDS = [
    "zb_removal_upb", "dlq_accrued_interest", "net_sales_proceeds", "mi_recoveries",
    "non_mi_recoveries", "total_expenses", "legal_costs", "maint_costs",
    "taxes_insurance", "misc_expenses", "actual_loss",
]
COUNT_FIELDS = [   # performance fields whose raw values we tally
    "dlq_status", "zb_code", "mod_flag", "assistance_plan", "disaster_dlq",
    "deferral_flag", "step_rate", "mi_cancel",
]
ORIG_CATEGORICAL = [
    "first_time_buyer", "occupancy", "channel", "ppm_flag", "amort_type", "property_type",
    "loan_purpose", "orig_term", "n_units", "n_borrowers", "super_conforming",
    "program", "harp", "valuation_method", "io_flag",
]


def ym_to_index(yyyymm) -> np.ndarray:
    v = np.asarray(yyyymm, dtype="int64")
    return (v // 100) * 12 + (v % 100) - 1


# --- 1. Layout check ---------------------------------------------------------

def layout_check() -> pd.DataFrame:
    """Put the official field names next to the short names the code uses."""
    xl = RAW / CFG["data"]["layout_file"]
    rows = []
    for sheet, ours in [("Origination Data File", ORIG_COLS),
                        ("Monthly Performance Data File", PERF_COLS)]:
        d = pd.read_excel(xl, sheet_name=sheet, header=1)
        d = d[pd.to_numeric(d["Field Position"], errors="coerce").notna()]
        official = d["Attribute Name"].astype(str).str.replace("®", "", regex=False).str.strip()
        n = max(len(official), len(ours))
        for i in range(n):
            rows.append({
                "file": "origination" if sheet.startswith("Orig") else "performance",
                "position": i + 1,
                "official_name": official.iloc[i] if i < len(official) else None,
                "code_name": ours[i] if i < len(ours) else None,
                "official_type": d["Data Type & Format"].iloc[i] if i < len(d) else None,
            })
    return pd.DataFrame(rows)


# --- 2. Origination file -----------------------------------------------------

def read_orig_raw(year: int) -> pd.DataFrame:
    with zipfile.ZipFile(RAW / f"sample_{year}.zip") as z, z.open(f"sample_orig_{year}.txt") as fh:
        return pd.read_csv(fh, sep="|", header=None, names=ORIG_COLS, dtype=str,
                           keep_default_na=False)


def profile_orig(df: pd.DataFrame, year: int):
    n = len(df)
    sentinel = {**{k: str(v) for k, v in ORIG_SENTINELS.items()}, **ORIG_CODE_SENTINELS}
    fields = []
    for c in ORIG_COLS:
        s = df[c].str.strip()
        blank = int((s == "").sum())
        sent = int((s == sentinel[c]).sum()) if c in sentinel else 0
        fields.append({"vintage": year, "field": c, "rows": n, "blank": blank,
                       "sentinel_code": sentinel.get(c), "sentinel": sent,
                       "pct_unavailable": round(100 * (blank + sent) / n, 3),
                       "n_distinct": int(s.nunique())})
    cats = []
    for c in ORIG_CATEGORICAL:
        vc = df[c].str.strip().replace("", "<blank>").value_counts()
        cats += [{"vintage": year, "field": c, "value": k, "count": int(v)} for k, v in vc.items()]
    num = {}
    for c in ["fico", "ltv", "cltv", "dti", "orig_upb", "orig_rate", "mi_pct"]:
        x = pd.to_numeric(df[c], errors="coerce")
        if c in ORIG_SENTINELS:
            x = x.mask(x == ORIG_SENTINELS[c])
        num[c] = x.describe(percentiles=[.01, .25, .5, .75, .99])
    numeric = pd.DataFrame(num).T.reset_index(names="field")
    numeric.insert(0, "vintage", year)
    ids = df["loan_id"].str.strip()
    expected_prefix = "F" + str(year)[2:]
    checks = {
        "orig_rows": n,
        "orig_unique_loans": int(ids.nunique()),
        "orig_duplicate_ids": int(ids.duplicated().sum()),
        "orig_ids_wrong_prefix": int((~ids.str.startswith(expected_prefix)).sum()),
        "first_pay_min": df["first_pay_date"].min(),
        "first_pay_max": df["first_pay_date"].max(),
    }
    return pd.DataFrame(fields), pd.DataFrame(cats), numeric, checks


# --- 3. Performance file (streamed) ------------------------------------------

def iter_perf_raw(year: int, block_bytes: int):
    """Every performance column as raw text, in blocks."""
    with zipfile.ZipFile(RAW / f"sample_{year}.zip") as z, z.open(f"sample_perf_{year}.txt") as fh:
        reader = pacsv.open_csv(
            fh,
            read_options=pacsv.ReadOptions(column_names=PERF_COLS, block_size=block_bytes),
            parse_options=pacsv.ParseOptions(delimiter="|", quote_char=False),
            convert_options=pacsv.ConvertOptions(
                column_types={c: pa.string() for c in PERF_COLS}, strings_can_be_null=False),
        )
        for batch in reader:
            yield batch.to_pandas()


def profile_perf(year: int, block_bytes: int):
    counts = {c: Counter() for c in COUNT_FIELDS}
    nsp_text = Counter()            # non-numeric net sales proceeds ('C', 'U', ...)
    per_loan, last_rows, term_rows = [], [], []
    n_rows, n_dup_in_block, unsorted_in_block, boundary_problems = 0, 0, 0, 0
    prev_key = None
    blanks = Counter()
    eltv = Counter()                # ELTV: '999' = not available; only filled from April 2017

    for b in iter_perf_raw(year, block_bytes):
        b = b.apply(lambda s: s.str.strip())
        n_rows += len(b)
        for c in PERF_COLS:
            blanks[c] += int((b[c] == "").sum())
        for c in COUNT_FIELDS:
            counts[c].update(b[c].replace("", "<blank>").value_counts().to_dict())
        nsp = b["net_sales_proceeds"]
        nsp_text.update(nsp[(nsp != "") & pd.to_numeric(nsp, errors="coerce").isna()].value_counts().to_dict())

        recent = b["period"] >= "201704"
        eltv["rows_from_201704"] += int(recent.sum())
        eltv["999_from_201704"] += int((recent & (b["eltv"] == "999")).sum())
        eltv["999_before_201704"] += int((~recent & (b["eltv"] == "999")).sum())
        eltv["rows_before_201704"] += int((~recent).sum())

        key = (b["loan_id"] + b["period"]).to_numpy()
        n_dup_in_block += int(b.duplicated(["loan_id", "period"]).sum())
        unsorted_in_block += int((key[1:] <= key[:-1]).sum())
        if prev_key is not None and key[0] <= prev_key:
            boundary_problems += 1
        prev_key = key[-1]

        p = b["period"].astype("int64")
        g = b.assign(p=p).groupby("loan_id")["p"].agg(["size", "min", "max"])
        per_loan.append(g)
        last_rows.append(b.loc[b.groupby("loan_id")["period"].idxmax(),
                               ["loan_id", "period", "dlq_status", "zb_code", "zb_date",
                                "current_upb", "defect_settlement_date"]])
        term_rows.append(b[b["zb_code"] != ""])

    pl = pd.concat(per_loan).groupby(level=0).agg({"size": "sum", "min": "min", "max": "max"})
    pl.columns = ["n_rows", "first_period", "last_period"]
    pl["span_months"] = ym_to_index(pl["last_period"]) - ym_to_index(pl["first_period"]) + 1
    pl["missing_months"] = pl["span_months"] - pl["n_rows"]
    last = pd.concat(last_rows).sort_values(["loan_id", "period"]).drop_duplicates("loan_id", keep="last")
    term = pd.concat(term_rows)
    checks = {
        "perf_rows": n_rows,
        "perf_unique_loans": len(pl),
        "period_min": int(pl["first_period"].min()),
        "period_max": int(pl["last_period"].max()),
        "dup_loan_months_within_block": n_dup_in_block,
        "rows_out_of_order_within_block": unsorted_in_block,
        "block_boundaries_out_of_order": boundary_problems,
        "loans_with_month_gaps": int((pl["missing_months"] > 0).sum()),
        "loans_with_more_rows_than_months": int((pl["missing_months"] < 0).sum()),
        "rows_with_zero_balance_code": len(term),
        "loans_with_more_than_one_zb_row": int(term["loan_id"].duplicated().sum()),
        **{f"eltv_{k}": v for k, v in eltv.items()},
    }
    blank_tbl = pd.DataFrame({"vintage": year, "field": list(blanks),
                              "blank_rows": list(blanks.values())})
    blank_tbl["pct_blank"] = (100 * blank_tbl["blank_rows"] / n_rows).round(3)
    count_tbl = pd.DataFrame([{"vintage": year, "field": c, "value": k, "rows": v}
                              for c, cnt in counts.items() for k, v in cnt.items()])
    return pl, last, term, checks, blank_tbl, count_tbl, dict(nsp_text)


def loss_field_signs(term: pd.DataFrame, year: int) -> pd.DataFrame:
    """For loans that ended in a credit event: how often is each loss field filled, and with what sign?"""
    t = term[term["zb_code"].isin(CREDIT_EVENT_CODES)]
    rows = []
    for c in LOSS_FIELDS:
        x = pd.to_numeric(t[c], errors="coerce")
        rows.append({"vintage": year, "field": c, "credit_event_loans": len(t),
                     "blank": int((t[c] == "").sum()),
                     "text": int(((t[c] != "") & x.isna()).sum()),
                     "negative": int((x < 0).sum()), "zero": int((x == 0).sum()),
                     "positive": int((x > 0).sum())})
    return pd.DataFrame(rows)


def loss_checks(term: pd.DataFrame, cutoff: int) -> dict:
    """Two questions about the credit-event loans (ZB 02/03/09/15):
    1. Why is Actual Loss blank for some of them? The guide gives two rules:
       blank if a defect settlement date is filled, or if the loan was disposed
       within the three months before the performance cutoff.
    2. Does the guide's formula reproduce Actual Loss with the signs as stored?
       actual_loss = removal UPB + net sales proceeds + delinquent interest
                     + total expenses + MI recoveries + non-MI recoveries
       (recoveries are stored negative, expenses positive)."""
    t = term[term["zb_code"].isin(CREDIT_EVENT_CODES)].copy()
    num = {c: pd.to_numeric(t[c], errors="coerce") for c in LOSS_FIELDS}
    blank = t["actual_loss"] == ""
    has_defect = t["defect_settlement_date"] != ""
    months_before_cutoff = ym_to_index([cutoff])[0] - ym_to_index(t["zb_date"].astype("int64"))
    recent = months_before_cutoff < 3
    calc = (num["zb_removal_upb"] + num["net_sales_proceeds"] + num["dlq_accrued_interest"]
            + num["total_expenses"] + num["mi_recoveries"].fillna(0) + num["non_mi_recoveries"].fillna(0))
    gap = (calc - num["actual_loss"]).abs()
    filled = ~blank
    exp_parts = (num["legal_costs"] + num["maint_costs"] + num["taxes_insurance"] + num["misc_expenses"])
    return {
        "credit_event_loans": len(t),
        "actual_loss_blank": int(blank.sum()),
        "blank_with_defect_date": int((blank & has_defect).sum()),
        "blank_disposed_last_3m": int((blank & ~has_defect & recent).sum()),
        "blank_unexplained": int((blank & ~has_defect & ~recent).sum()),
        "filled_with_defect_date": int((filled & has_defect).sum()),
        "loss_formula_within_1usd": int((filled & (gap <= 1)).sum()),
        "loss_formula_off_by_more": int((filled & (gap > 1)).sum()),
        "loss_formula_max_gap": float(gap[filled].max()) if filled.any() else np.nan,
        "expenses_equal_sum_of_parts_1usd": int((filled & ((num["total_expenses"] - exp_parts).abs() <= 1)).sum()),
        "negative_actual_loss_gains": int((num["actual_loss"] < 0).sum()),
        "loss_over_removal_upb_median": float((num["actual_loss"] / num["zb_removal_upb"])[filled].median()),
    }


def outcome_table(orig: pd.DataFrame, last: pd.DataFrame, cutoff: int, year: int) -> pd.DataFrame:
    """How each loan's history ends: by zero-balance code, or still active / stopped early."""
    m = orig[["loan_id"]].merge(last, on="loan_id", how="left", indicator=True)
    status = np.select(
        [m["_merge"] == "left_only",
         m["zb_code"].fillna("") != "",
         m["period"].astype("float") == cutoff],
        ["no performance rows", "zb_" + m["zb_code"].fillna(""), "active at cutoff"],
        default="no ZB code, history ends before cutoff")
    vc = pd.Series(status).value_counts()
    return pd.DataFrame({"vintage": year, "outcome": vc.index, "loans": vc.values})


def inspect_vintage(year: int, log: Log):
    block = CFG["data"]["csv_block_bytes"]
    log.step(f"Vintage {year}")
    orig = read_orig_raw(year)
    o_fields, o_cats, o_num, o_checks = profile_orig(orig, year)
    pl, last, term, p_checks, p_blank, p_counts, nsp_text = profile_perf(year, block)
    loss = loss_field_signs(term, year)
    lc = loss_checks(term, p_checks["period_max"])

    orig_ids = set(orig["loan_id"].str.strip())
    perf_ids = set(pl.index)
    fp = orig.set_index(orig["loan_id"].str.strip())["first_pay_date"].astype("int64")
    lag = ym_to_index(pl["first_period"]) - ym_to_index(fp.reindex(pl.index))
    checks = {"vintage": year, **o_checks, **p_checks,
              "orig_loans_without_perf": len(orig_ids - perf_ids),
              "perf_loans_without_orig": len(perf_ids - orig_ids),
              "first_perf_period_before_first_pay": int((lag < 0).sum()),
              "first_perf_lag_median_months": float(np.median(lag)),
              "first_perf_lag_p99_months": float(np.percentile(lag, 99)),
              "defect_settlement_rows": int((term["defect_settlement_date"] != "").sum()),
              "net_sales_proceeds_text": str(nsp_text),
              "harp_loans": int((orig["harp"].str.strip() == "Y").sum()),
              "harp_loans_dti_unavailable": int(((orig["harp"].str.strip() == "Y")
                                                 & (orig["dti"].str.strip() == "999")).sum()),
              "first_pay_2plus_years_after_vintage": int((fp // 100 > year + 1).sum()),
              **{f"loss_{k}": v for k, v in lc.items()}}
    odd = pl[pl["missing_months"] > 0].assign(vintage=year, issue="month gap in history")
    wrong = orig.loc[~orig["loan_id"].str.strip().str.startswith("F" + str(year)[2:]), "loan_id"]
    late = fp[fp // 100 > year + 1]
    odd = pd.concat([odd.reset_index(names="loan_id"),
                     pd.DataFrame({"loan_id": wrong.str.strip(), "vintage": year,
                                   "issue": "loan id prefix not F" + str(year)[2:]}),
                     pd.DataFrame({"loan_id": late.index, "vintage": year,
                                   "issue": "first payment " + late.astype(str).values})])
    log.info(f"{checks['orig_rows']:,} loans, {checks['perf_rows']:,} loan-months, "
             f"periods {checks['period_min']}-{checks['period_max']}")
    return dict(checks=checks, o_fields=o_fields, o_cats=o_cats, o_num=o_num,
                p_blank=p_blank, p_counts=p_counts, loss=loss,
                last=last.assign(vintage=year), orig=orig, odd=odd)


def main(years: list[int]):
    log = Log("Phase 1 -- raw data inspection")
    ensure_dir(OUT)
    lay = layout_check()
    lay.to_csv(OUT / "layout_check.csv", index=False)
    log.info(f"Layout: {(lay['file'] == 'origination').sum()} origination fields, "
             f"{(lay['file'] == 'performance').sum()} performance fields; "
             f"rows where a side is missing: {lay[['official_name', 'code_name']].isna().any(axis=1).sum()}")

    results = [inspect_vintage(y, log) for y in years]
    cutoff = max(r["checks"]["period_max"] for r in results)
    outcomes = pd.concat([outcome_table(r["orig"], r["last"], cutoff, r["checks"]["vintage"])
                          for r in results])

    def cat(key):
        return pd.concat([r[key] for r in results], ignore_index=True)

    pd.DataFrame([r["checks"] for r in results]).to_csv(OUT / "checks.csv", index=False)
    cat("o_fields").to_csv(OUT / "orig_missing.csv", index=False)
    cat("o_cats").to_csv(OUT / "orig_categories.csv", index=False)
    cat("o_num").to_csv(OUT / "orig_numeric.csv", index=False)
    cat("p_blank").to_csv(OUT / "perf_missing.csv", index=False)
    cat("p_counts").to_csv(OUT / "perf_codes.csv", index=False)
    cat("loss").to_csv(OUT / "loss_field_signs.csv", index=False)
    outcomes.to_csv(OUT / "outcomes.csv", index=False)
    cat("odd").to_csv(OUT / "odd_loans.csv", index=False)
    log.say(f"Tables written to {OUT} (performance cutoff {cutoff})")
    log.done()


if __name__ == "__main__":
    args = [int(a) for a in sys.argv[1:]]
    main(args or CFG["data"]["development_vintages"])
