"""Macro data from FRED: unemployment and FHFA house price indices.

Why a mortgage credit model needs these:
  * Unemployment is the main reason people stop paying: they lose income.
  * House prices decide what happens next. A borrower with equity sells the house
    and repays; a borrower in negative equity cannot, so they default and the
    lender loses money on the sale. House prices also update the loan-to-value:
    the origination LTV is stale after a 30% price fall.

Sources (public CSVs, no registration):
  UNRATE      US unemployment rate, monthly, %, seasonally adjusted (BLS)
  {ST}UR      state unemployment rate, monthly, %, seasonally adjusted (BLS)
  USSTHPI     FHFA all-transactions house price index, US, quarterly
  {ST}STHPI   the same for each state

Raw CSVs are saved exactly as downloaded, with a manifest of URL, status and
download time. Nothing is filled in: a series FRED does not publish (e.g. a
Puerto Rico house price index) stays missing and is reported.

No look-ahead: a monthly snapshot at month t uses unemployment for t-1 and the
house price index for the quarter before the one containing t. Those are the
latest figures a lender would actually have had.
"""
from __future__ import annotations

import datetime as dt
import sys
import urllib.request

import numpy as np
import pandas as pd

from src.config import CFG, path
from src.data import geo
from src.utils import ensure_dir, month_index

RAW = path("raw_macro")
M = CFG["macro"]
STATES = sorted(geo.STATE_TO_DIVISION) + ["PR"]


def series_list() -> list[str]:
    s = [M["national_unemployment"], M["national_hpi"]]
    for st in STATES:
        s += [M["state_unemployment"].format(state=st), M["state_hpi"].format(state=st)]
    return s


def download(force: bool = False) -> pd.DataFrame:
    """Fetch every series to data/raw/macro/fred/<ID>.csv. Returns the manifest."""
    ensure_dir(RAW)
    rows = []
    for sid in series_list():
        f = RAW / f"{sid}.csv"
        url = M["fred_url"].format(series=sid)
        if f.exists() and not force:
            rows.append({"series": sid, "url": url, "status": "already on disk", "bytes": f.stat().st_size})
            continue
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "credit-risk-study/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                body = r.read()
                ctype = r.headers.get("Content-Type", "")
            if not body.startswith(b"observation_date") or "csv" not in ctype:
                raise ValueError(f"not a FRED CSV (content type {ctype})")
            f.write_bytes(body)
            status = "downloaded"
        except Exception as e:              # recorded, never silently skipped
            status, body = f"FAILED: {e}", b""
        rows.append({"series": sid, "url": url, "status": status, "bytes": len(body),
                     "downloaded_at": dt.datetime.now().isoformat(timespec="seconds")})
    man = pd.DataFrame(rows)
    old = RAW / "manifest.csv"
    if old.exists():   # keep the original download time for files already on disk
        prev = pd.read_csv(old).set_index("series")
        keep = man["status"].eq("already on disk") & man["series"].isin(prev.index)
        man.loc[keep, "downloaded_at"] = prev.loc[man.loc[keep, "series"], "downloaded_at"].to_numpy()
        man.loc[keep, "status"] = prev.loc[man.loc[keep, "series"], "status"].to_numpy()
    man.to_csv(old, index=False)
    return man


def _read(sid: str) -> pd.Series | None:
    f = RAW / f"{sid}.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    v = pd.to_numeric(d[sid], errors="coerce")       # FRED writes '.' for a missing value
    yyyymm = pd.to_datetime(d["observation_date"]).dt.strftime("%Y%m").astype("int64")
    return pd.Series(v.to_numpy(), index=yyyymm.to_numpy(), name=sid)


def unemployment_monthly() -> pd.DataFrame:
    """Long table: state ('US' for national), yyyymm, unemployment rate."""
    out = []
    for st, sid in [("US", M["national_unemployment"])] + [
            (s, M["state_unemployment"].format(state=s)) for s in STATES]:
        s = _read(sid)
        if s is not None:
            out.append(pd.DataFrame({"state": st, "yyyymm": s.index, "unemployment": s.to_numpy()}))
    return pd.concat(out, ignore_index=True)


def hpi_quarterly() -> pd.DataFrame:
    """Long table: state ('US' for national), quarter index, house price index."""
    out = []
    for st, sid in [("US", M["national_hpi"])] + [
            (s, M["state_hpi"].format(state=s)) for s in STATES]:
        s = _read(sid)
        if s is not None:      # FRED dates a quarter by its first month: 200501 = 2005Q1
            q = month_index(s.index) // 3
            out.append(pd.DataFrame({"state": st, "q_index": q, "hpi": s.to_numpy()}))
    return pd.concat(out, ignore_index=True)


def lookup_unemployment(ur: pd.DataFrame, state: pd.Series, yyyymm: pd.Series) -> np.ndarray:
    """Unemployment known at month t = the figure for t - lag."""
    m = month_index(yyyymm.to_numpy()) - M["unemployment_lag_months"]
    key = pd.DataFrame({"state": state.to_numpy(), "m": m})
    tab = ur.assign(m=month_index(ur["yyyymm"].to_numpy()))[["state", "m", "unemployment"]]
    return key.merge(tab, on=["state", "m"], how="left")["unemployment"].to_numpy()


def lookup_hpi(hpi: pd.DataFrame, state: pd.Series, yyyymm: pd.Series, lag_quarters: int | None = None) -> np.ndarray:
    """House price index known at month t = the quarter `lag` quarters before t's quarter."""
    lag = M["hpi_lag_quarters"] if lag_quarters is None else lag_quarters
    q = month_index(yyyymm.to_numpy()) // 3 - lag
    key = pd.DataFrame({"state": state.to_numpy(), "q_index": q})
    return key.merge(hpi, on=["state", "q_index"], how="left")["hpi"].to_numpy()


if __name__ == "__main__":
    man = download(force="--force" in sys.argv)
    print(man["status"].str.split(":").str[0].value_counts().to_string())
    print(man.loc[man["status"].str.startswith("FAILED"), ["series", "status"]].to_string(index=False))
