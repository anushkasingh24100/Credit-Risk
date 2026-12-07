"""Macro lookups must never use a figure before it would have been published.
The tables below are SYNTHETIC, made up for the test."""
import numpy as np
import pandas as pd

from src.data import macro


def test_unemployment_uses_previous_month():
    ur = pd.DataFrame({"state": ["CA"] * 3, "yyyymm": [200811, 200812, 200901],
                       "unemployment": [8.0, 9.0, 10.0]})
    got = macro.lookup_unemployment(ur, pd.Series(["CA", "CA"]), pd.Series([200812, 200901]))
    assert got.tolist() == [8.0, 9.0]          # Dec uses Nov; Jan uses Dec


def test_hpi_uses_previous_quarter_and_missing_stays_missing():
    # quarter index = month_index // 3 ; 2008Q3 and 2008Q4
    q3, q4 = (2008 * 12 + 6) // 3, (2008 * 12 + 9) // 3
    hpi = pd.DataFrame({"state": ["CA", "CA"], "q_index": [q3, q4], "hpi": [200.0, 180.0]})
    got = macro.lookup_hpi(hpi, pd.Series(["CA", "PR"]), pd.Series([200812, 200812]))
    assert got[0] == 200.0                      # Dec 2008 (Q4) sees Q3's index
    assert np.isnan(got[1])                     # no Puerto Rico index: not filled in
    same_q = macro.lookup_hpi(hpi, pd.Series(["CA"]), pd.Series([200812]), lag_quarters=0)
    assert same_q[0] == 180.0
