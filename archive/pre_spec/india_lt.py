"""L&T vehicle (two-wheeler) loan default data -> parquet.

Source: the L&T Financial Services hackathon dataset (Kaggle), ~233k Indian
loans disbursed Aug-Oct 2018. Only train.csv has the target; test.csv has no
labels and is not used.

Target caveat: loan_default = 1 means the borrower missed the FIRST EMI on its
due date (a first-payment default). That is an application-fraud / early-default
signal, not the Basel "90+ days past due within 12 months" default the US data
uses. The PD level treats it as such and says so.
"""
from __future__ import annotations

import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

_TENURE = re.compile(r"(\d+)\s*yrs\s*(\d+)\s*mon")


def tenure_to_months(s: pd.Series) -> pd.Series:
    """'1yrs 11mon' -> 23."""
    parts = s.astype(str).str.extract(_TENURE)
    return (parts[0].astype(float) * 12 + parts[1].astype(float)).astype("Int64")


def parse_two_digit_dates(s: pd.Series, not_after: pd.Series | None = None) -> pd.Series:
    """'31-07-85' -> 1985-07-31. Two-digit years 00-68 parse as 20xx, so a date of
    birth like '01-01-60' could come out as 2060; any date after `not_after`
    (e.g. the disbursal date) is moved back 100 years."""
    d = pd.to_datetime(s, format="%d-%m-%y", errors="coerce")
    if not_after is not None:
        late = d > not_after
        d = d.where(~late, d - pd.DateOffset(years=100))
    return d


def snake(name: str) -> str:
    return re.sub(r"[^0-9a-z]+", "_", name.strip().lower()).strip("_")


BUREAU_BANDS = {  # PERFORM_CNS.SCORE.DESCRIPTION -> coarse band
    "A": "Very low risk", "B": "Very low risk", "C": "Very low risk", "D": "Very low risk",
    "E": "Low risk", "F": "Low risk", "G": "Low risk",
    "H": "Medium risk", "I": "Medium risk",
    "J": "High risk", "K": "High risk",
    "L": "Very high risk", "M": "Very high risk",
}


def bureau_band(desc: pd.Series) -> pd.Series:
    """'I-Medium Risk' -> 'Medium risk'; the 'No Bureau History' / 'Not Scored'
    families -> 'No history' / 'Not scored'."""
    d = desc.astype(str)
    letter = d.str.extract(r"^([A-M])-")[0]
    out = letter.map(BUREAU_BANDS)
    out = out.where(out.notna(), np.where(d.str.startswith("No Bureau"), "No history", "Not scored"))
    return out


def load(raw_dir: Path) -> pd.DataFrame:
    with zipfile.ZipFile(Path(raw_dir) / "archive.zip") as z, z.open("train.csv") as fh:
        df = pd.read_csv(fh)
    df.columns = [snake(c) for c in df.columns]
    df = df.rename(columns={"uniqueid": "loan_id", "current_pincode_id": "pincode_id",
                            "perform_cns_score": "bureau_score",
                            "perform_cns_score_description": "bureau_desc",
                            "no_of_inquiries": "n_inquiries"})

    df["disbursal_date"] = parse_two_digit_dates(df["disbursaldate"])
    df["date_of_birth"] = parse_two_digit_dates(df["date_of_birth"], not_after=df["disbursal_date"])
    df = df.drop(columns=["disbursaldate"])
    df["age_years"] = (df["disbursal_date"] - df["date_of_birth"]).dt.days / 365.25
    df["average_acct_age_m"] = tenure_to_months(df.pop("average_acct_age"))
    df["credit_history_length_m"] = tenure_to_months(df.pop("credit_history_length"))
    df["employment_type"] = df["employment_type"].fillna("Missing")
    df["bureau_band"] = bureau_band(df["bureau_desc"])
    df["has_bureau_score"] = (df["bureau_score"] > 0).astype(int)
    for c in ("branch_id", "supplier_id", "manufacturer_id", "pincode_id", "state_id",
              "employee_code_id"):
        df[c] = df[c].astype("category")
    return df
