"""Raw data for the Merton case study (Phase 4, decision D9).

What Merton needs for a listed company at a date t:
  * equity market value E_t = share price x shares outstanding
  * equity volatility sigma_E = annualised st. dev. of daily log returns over the past year
  * the debt that must be repaid, D (the "default point")
  * the risk-free rate r for horizon T = 1 year

Sources (public, no registration or terms to accept):
  SEC EDGAR XBRL "company facts"  https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json
      every number a company has tagged in its 10-K / 10-Q filings since ~2009, with the
      filing it came from (accession number, form, filed date). Balance-sheet liabilities and
      shares outstanding come from here.
  yfinance (Yahoo Finance)        daily unadjusted close prices
  FRED DGS1                       1-year constant-maturity Treasury yield, % (daily)

Raw files are saved exactly as downloaded, with a manifest (URL, status, bytes, time).
Nothing is filled in. A generic client name is sent as the User-Agent.

Run:  python -m src.data.merton_data          (about 1 minute)
"""
from __future__ import annotations

import datetime as dt
import json
import sys
import urllib.request

import pandas as pd

from src.config import CFG, path
from src.utils import ensure_dir

RAW = path("raw_merton")
MC = CFG["merton"]
UA = {"User-Agent": "credit-risk-study/1.0"}
SEC_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"


def _get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
        return r.read()


def download(force: bool = False) -> pd.DataFrame:
    ensure_dir(RAW / "sec"); ensure_dir(RAW / "prices"); ensure_dir(RAW / "fred")
    rows = []

    def record(name, url, f, fetch):
        if f.exists() and not force:
            rows.append({"item": name, "url": url, "status": "already on disk", "bytes": f.stat().st_size})
            return
        try:
            body = fetch()
            f.write_bytes(body)
            status = "downloaded"
        except Exception as e:                       # recorded, never silently skipped
            status, body = f"FAILED: {e}", b""
        rows.append({"item": name, "url": url, "status": status, "bytes": len(body),
                     "downloaded_at": dt.datetime.now().isoformat(timespec="seconds")})

    for c in MC["companies"]:
        url = SEC_URL.format(cik=c["cik"])

        def sec(url=url):
            b = _get(url)
            json.loads(b)                            # must be valid JSON
            return b
        record(f"{c['ticker']} SEC company facts", url, RAW / "sec" / f"{c['ticker']}.json", sec)

        def px(t=c["ticker"]):
            import yfinance as yf
            h = yf.Ticker(t).history(start=MC["price_start"], end=MC["price_end"], auto_adjust=False)
            if h.empty:
                raise ValueError("no prices returned")
            h.index = h.index.tz_localize(None).date
            h.index.name = "date"
            return h[["Close", "Adj Close", "Volume", "Stock Splits"]].to_csv().encode()
        record(f"{c['ticker']} daily prices", f"yfinance:{c['ticker']}", RAW / "prices" / f"{c['ticker']}.csv", px)

    for sid in [MC["risk_free_series"]] + MC["spread_benchmarks"]:
        fred = CFG["macro"]["fred_url"].format(series=sid)
        record(sid, fred, RAW / "fred" / f"{sid}.csv", lambda fred=fred: _get(fred))

    man = pd.DataFrame(rows)
    man.to_csv(RAW / "manifest.csv", index=False)
    return man


if __name__ == "__main__":
    print(download(force="--force" in sys.argv).to_string(index=False))
