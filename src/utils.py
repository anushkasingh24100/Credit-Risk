"""Shared helpers: console log, folders, and month/quarter arithmetic."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


class Log:
    """Prints numbered steps and plain-English interpretations.

    log.step("Reading files")  ->  [1] Reading files
    log.info("12,345 rows")    ->      12,345 rows
    log.say("Defaults peak in 2009") ->  ➜ Defaults peak in 2009
    """

    def __init__(self, title: str):
        self.n = 0
        self.t0 = time.time()
        print("=" * 78)
        print(title)
        print("=" * 78)

    def step(self, text: str) -> None:
        self.n += 1
        print(f"\n[{self.n}] {text}  ({time.time() - self.t0:,.0f}s)")

    def info(self, text: str) -> None:
        print(f"    {text}")

    def say(self, text: str) -> None:
        print(f"  ➜ {text}")

    def done(self) -> None:
        print(f"\nDone in {time.time() - self.t0:,.0f}s")


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


# --- Periods ---------------------------------------------------------------
# Freddie Mac stores months as integers YYYYMM. These helpers turn them into
# counters so that "months between" and "which quarter" are plain arithmetic.

def month_index(yyyymm):
    """YYYYMM -> months since year 0 (works on scalars, arrays, Series)."""
    y = np.asarray(yyyymm) // 100
    m = np.asarray(yyyymm) % 100
    return y * 12 + (m - 1)


def index_to_yyyymm(idx):
    """Inverse of month_index: months since year 0 -> YYYYMM."""
    i = np.asarray(idx, dtype="int64")
    return (i // 12) * 100 + i % 12 + 1


def quarter_index(yyyymm):
    """YYYYMM -> quarters since year 0."""
    y = np.asarray(yyyymm) // 100
    m = np.asarray(yyyymm) % 100
    return y * 4 + (m - 1) // 3


def quarter_label(qidx) -> pd.Series:
    q = pd.Series(np.asarray(qidx, dtype="int64"))
    return (q // 4).astype(str) + "Q" + (q % 4 + 1).astype(str)


def quarter_end_date(qidx) -> pd.Series:
    q = pd.Series(np.asarray(qidx, dtype="int64"))
    return pd.PeriodIndex.from_fields(year=q // 4, quarter=q % 4 + 1, freq="Q").to_timestamp(how="end").normalize()
