"""Merton (1974) structural model of default: a separate case study (Phase 4).

Idea. A company's assets V follow geometric Brownian motion. It owes D, all due at T.
At T the shareholders repay D if V_T > D and keep V_T - D; otherwise they walk away
(limited liability) and the lenders take the assets. So equity is a European call
on the assets with strike D:

    E = V N(d1) - D e^{-rT} N(d2)
    d1 = [ln(V/D) + (r + sigma_V^2/2) T] / (sigma_V sqrt T),   d2 = d1 - sigma_V sqrt T

V and sigma_V cannot be seen; E and sigma_E can (share price x shares, return volatility).
Ito's lemma links the two volatilities:

    sigma_E E = N(d1) sigma_V V

Two equations, two unknowns. Once V and sigma_V are known:
    distance to default  DD = d2 (risk-neutral) = [ln(V/D) + (r - sigma_V^2/2) T] / (sigma_V sqrt T)
    risk-neutral PD      = N(-d2)
    physical DD / PD     = the same with the asset drift mu in place of r
    credit spread        s = -(1/T) ln[ N(d2) + (V / (D e^{-rT})) N(-d1) ]

Two ways to solve:
  * two_equation: Newton's method on the two equations above (textbook);
  * iterative (KMV / Vassalou-Xing): back out a daily asset value from a year of daily
    equity values with a trial sigma_V, re-estimate sigma_V from the asset returns, repeat.

Run:  python -m src.models.merton      (about 1 minute; writes data/outputs/phase4/)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.config import CFG, path
from src.utils import Log, ensure_dir

MC = CFG["merton"]
RAW = path("raw_merton")
OUT = path("outputs") / "phase4"
FORMS = {"10-K", "10-Q", "10-K/A", "10-Q/A"}


# --- The model ----------------------------------------------------------------------

def d1d2(V, D, r, T, s):
    V, D, r, T, s = map(np.asarray, (V, D, r, T, s))
    d1 = (np.log(V / D) + (r + 0.5 * s ** 2) * T) / (s * np.sqrt(T))
    return d1, d1 - s * np.sqrt(T)


def equity_value(V, D, r, T, s):
    """E = V N(d1) - D e^{-rT} N(d2): a call on the assets."""
    d1, d2 = d1d2(V, D, r, T, s)
    return V * norm.cdf(d1) - D * np.exp(-r * T) * norm.cdf(d2)


def equity_vol(V, D, r, T, s):
    """sigma_E = N(d1) sigma_V V / E."""
    d1, _ = d1d2(V, D, r, T, s)
    return norm.cdf(d1) * s * V / equity_value(V, D, r, T, s)


def solve_two_equation(E, sigma_E, D, r, T=1.0, tol=1e-10, max_iter=100, trace=False):
    """Newton's method on
        f1 = V N(d1) - D e^{-rT} N(d2) - E          = 0
        f2 = V N(d1) sigma_V - sigma_E E             = 0
    with the analytic Jacobian
        df1/dV = N(d1)                               df1/ds = V phi(d1) sqrt T      (vega)
        df2/dV = s [N(d1) + phi(d1)/(s sqrt T)]      df2/ds = V N(d1) - V phi(d1) d2
    Start: V0 = E + D e^{-rT} (equity plus debt at its risk-free value), s0 = sigma_E E / V0.
    A step that would make V <= E or s <= 0 is halved (V can never be below E).
    """
    if not (E > 0 and sigma_E > 0 and D > 0 and T > 0):
        raise ValueError("Merton needs E > 0, sigma_E > 0, D > 0, T > 0")
    V, s = E + D * np.exp(-r * T), sigma_E * E / (E + D * np.exp(-r * T))
    rows = []
    for it in range(1, max_iter + 1):
        d1, d2 = d1d2(V, D, r, T, s)
        N1, n1 = norm.cdf(d1), norm.pdf(d1)
        f = np.array([V * N1 - D * np.exp(-r * T) * norm.cdf(d2) - E, V * N1 * s - sigma_E * E])
        J = np.array([[N1, V * n1 * np.sqrt(T)],
                      [s * (N1 + n1 / (s * np.sqrt(T))), V * N1 - V * n1 * d2]])
        step = np.linalg.solve(J, -f)
        lam = 1.0
        while (V + lam * step[0] <= E or s + lam * step[1] <= 0) and lam > 1e-8:
            lam /= 2
        if trace:
            rows.append({"iteration": it, "V": V, "sigma_V": s, "f1": f[0], "f2": f[1],
                         "step_V": lam * step[0], "step_sigma": lam * step[1]})
        V, s = V + lam * step[0], s + lam * step[1]
        if abs(step[0]) * lam < tol * max(1, V) and abs(step[1]) * lam < tol:
            break
    else:
        raise RuntimeError("Merton two-equation solver did not converge")
    out = {"V": float(V), "sigma_V": float(s), "iterations": it, "converged": True}
    if trace:
        out["trace"] = pd.DataFrame(rows)
    return out


def invert_equity(E, D, r, T, s, tol=1e-10, max_iter=100):
    """Asset value V with E = call(V), for a given sigma_V. Vectorised Newton.
    The call is increasing and convex in V, and V0 = E + D e^{-rT} lies at or above the
    root (call >= V - D e^{-rT}), so Newton steps fall monotonically onto it."""
    E, D, r = (np.asarray(x, dtype=float) for x in (E, D, r))
    V = E + D * np.exp(-r * T)
    for _ in range(max_iter):
        d1, _ = d1d2(V, D, r, T, s)
        step = (equity_value(V, D, r, T, s) - E) / norm.cdf(d1)
        V = V - step
        if np.all(np.abs(step) < tol * np.maximum(1, V)):
            return V
    raise RuntimeError("asset inversion did not converge")


def solve_iterative(E_path, D, r_path, T=1.0, tol=1e-6, max_iter=500, days=252):
    """KMV-style: sigma_V0 = sigma_E E/(E+D); back out V_t each day; sigma_V = sd of
    daily log asset returns x sqrt(252); repeat until sigma_V changes by < tol."""
    E_path, r_path = np.asarray(E_path, float), np.asarray(r_path, float)
    lr = np.diff(np.log(E_path))
    s = lr.std(ddof=1) * np.sqrt(days) * E_path[-1] / (E_path[-1] + D)
    for it in range(1, max_iter + 1):
        V = invert_equity(E_path, D, r_path, T, s)
        a = np.diff(np.log(V))
        s_new = a.std(ddof=1) * np.sqrt(days)
        if abs(s_new - s) < tol:
            s = s_new
            break
        s = s_new
    else:
        raise RuntimeError("iterative Merton did not converge")
    V = invert_equity(E_path, D, r_path, T, s)
    a = np.diff(np.log(V))
    mu = a.mean() * days + 0.5 * s ** 2          # E[dlnV] = (mu - s^2/2) dt
    return {"V": float(V[-1]), "sigma_V": float(s), "mu": float(mu), "iterations": it, "V_path": V}


def credit_measures(V, sigma_V, D, r, T=1.0, mu=None):
    d1, d2 = d1d2(V, D, r, T, sigma_V)
    out = {"leverage": D / V, "dd": d2, "pd_rn": norm.cdf(-d2),
           # floored at 0: for very safe firms the log is -1e-17, a rounding error
           "spread": np.maximum(-np.log(norm.cdf(d2) + V / (D * np.exp(-r * T)) * norm.cdf(-d1)) / T, 0.0)}
    if mu is not None:
        dd_p = (np.log(V / D) + (mu - 0.5 * sigma_V ** 2) * T) / (sigma_V * np.sqrt(T))
        out.update({"dd_physical": dd_p, "pd_physical": norm.cdf(-dd_p)})
    return out


# --- Data -----------------------------------------------------------------------------

def _facts(ticker: str) -> dict:
    return json.loads((RAW / "sec" / f"{ticker}.json").read_text())["facts"]


def sec_instant(ticker: str, tag: str, taxonomy: str = "us-gaap") -> pd.DataFrame:
    """One value per balance-sheet date: the FIRST one filed in a 10-K/10-Q (as originally
    reported, not a later restatement). Columns: end, val, filed, accn, form."""
    f = _facts(ticker).get(taxonomy, {}).get(tag)
    if f is None:
        return pd.DataFrame(columns=["end", "val", "filed", "accn", "form"])
    d = pd.DataFrame(next(iter(f["units"].values())))
    d = d[d["form"].isin(FORMS) & ~d.columns.isin(["start"]).all()]
    if "start" in d:
        d = d[d["start"].isna()]
    d = d.assign(end=pd.to_datetime(d["end"]), filed=pd.to_datetime(d["filed"]))
    return (d.sort_values(["end", "filed"]).groupby("end", as_index=False).first()
            [["end", "val", "filed", "accn", "form"]])


def balance_sheet(ticker: str) -> pd.DataFrame:
    """Current and total liabilities by balance-sheet date.
    Total liabilities = 'Liabilities' where tagged; otherwise total liabilities and equity
    minus total equity (including non-controlling interests where tagged)."""
    cl = sec_instant(ticker, "LiabilitiesCurrent").set_index("end")
    tl = sec_instant(ticker, "Liabilities").set_index("end")["val"]
    lse = sec_instant(ticker, "LiabilitiesAndStockholdersEquity").set_index("end")["val"]
    eq_nci = sec_instant(ticker, "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest").set_index("end")["val"]
    eq = sec_instant(ticker, "StockholdersEquity").set_index("end")["val"]
    b = pd.DataFrame({"current_liabilities": cl["val"], "accn": cl["accn"]})
    equity = eq_nci.combine_first(eq).reindex(b.index)
    derived = lse.reindex(b.index) - equity
    b["total_liabilities"] = tl.reindex(b.index).combine_first(derived)
    b["tl_source"] = np.where(tl.reindex(b.index).notna(), "Liabilities", "LiabilitiesAndStockholdersEquity - equity")
    b["book_equity"] = equity
    return b.dropna(subset=["current_liabilities", "total_liabilities"]).reset_index()


def shares(ticker: str) -> pd.DataFrame:
    """Shares outstanding from the cover page of each filing (as-of date, filing date)."""
    s = sec_instant(ticker, "EntityCommonStockSharesOutstanding", "dei")
    # A cover value of 0 is a tagging error (AT&T 10-K for 2010, Royal Caribbean 10-K for
    # 2011). It is dropped, not repaired: the previous filed count stays in use.
    return s[s["val"] > 0].rename(columns={"end": "asof", "val": "shares"})


def data_issues() -> pd.DataFrame:
    """Raw values that were not used, and why."""
    rows = []
    for t in MC["case_study"]:
        s = sec_instant(t, "EntityCommonStockSharesOutstanding", "dei")
        for _, x in s[s["val"] <= 0].iterrows():
            rows.append({"ticker": t, "item": "shares outstanding (cover page)", "date": x["end"].date(),
                         "value": x["val"], "filing": x["accn"], "action": "dropped; previous filed count used"})
    return pd.DataFrame(rows)


def prices(ticker: str) -> pd.DataFrame:
    p = pd.read_csv(RAW / "prices" / f"{ticker}.csv", parse_dates=["date"]).set_index("date")
    return p


def fred(series: str) -> pd.Series:
    d = pd.read_csv(RAW / "fred" / f"{series}.csv", parse_dates=["observation_date"])
    return pd.to_numeric(d[series], errors="coerce").set_axis(d["observation_date"]).dropna()


def split_factor_after(p: pd.DataFrame, when) -> float:
    """Yahoo's Close is split-adjusted to today's share basis. Product of split ratios
    after `when` converts a price back to the share basis of that date."""
    s = p.loc[p.index > when, "Stock Splits"]
    s = s[s > 0]
    return float(s.prod()) if len(s) else 1.0


def equity_on(p: pd.DataFrame, sh: pd.DataFrame, t) -> tuple[float, pd.Series]:
    """E_t = Close_t x (splits after the share-count date) x shares, using the latest
    share count already filed by t."""
    known = sh[sh["filed"] <= t]
    if known.empty:
        return np.nan, None
    last = known.iloc[-1]
    close = p.loc[:t, "Close"].iloc[-1]
    return float(close * split_factor_after(p, last["asof"]) * last["shares"]), last


def build_inputs(ticker: str, dates, rf: pd.Series) -> pd.DataFrame:
    p, sh, bs = prices(ticker), shares(ticker), balance_sheet(ticker)
    lag = pd.DateOffset(months=MC["statement_lag_months"])
    w, win = MC["default_point_long_term_weight"], MC["vol_window_days"]
    rows = []
    for t in dates:
        E, last = equity_on(p, sh, t)
        b = bs[bs["end"] + lag <= t]
        hist = p.loc[:t]
        if np.isnan(E) or b.empty or len(hist) < win + 1:
            continue
        b = b.iloc[-1]
        lr = np.log(hist["Adj Close"]).diff().iloc[-win:]
        cl, tl = b["current_liabilities"], b["total_liabilities"]
        rows.append({"ticker": ticker, "date": t, "E": E, "sigma_E": lr.std(ddof=1) * np.sqrt(252),
                     "close": hist["Close"].iloc[-1], "shares": last["shares"], "shares_asof": last["asof"],
                     "bs_date": b["end"], "bs_accn": b["accn"], "tl_source": b["tl_source"],
                     "current_liabilities": cl, "total_liabilities": tl, "book_equity": b["book_equity"],
                     "D": cl + w * (tl - cl), "r": float(rf.loc[:t].iloc[-1]) / 100})
    return pd.DataFrame(rows)


def equity_path(ticker: str, t, E_t: float, days: int) -> pd.Series:
    """Daily equity over the past year, scaled to E_t by the split-adjusted price path
    (shares held at today's count, so issuance does not look like a return)."""
    c = prices(ticker).loc[:t, "Close"].iloc[-(days + 1):]
    return E_t * c / c.iloc[-1]


# --- Case study -----------------------------------------------------------------------

def hypothetical() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, traces = [], []
    for h in MC["hypothetical"]:
        sol = solve_two_equation(h["E"], h["sigma_E"], h["D"], h["r"], h["T"], trace=True)
        m = credit_measures(sol["V"], sol["sigma_V"], h["D"], h["r"], h["T"])
        rows.append({**h, "V": sol["V"], "sigma_V": sol["sigma_V"], "iterations": sol["iterations"], **m})
        traces.append(sol["trace"].assign(name=h["name"]))
    return pd.DataFrame(rows), pd.concat(traces, ignore_index=True)


def run_company(inp: pd.DataFrame, rf: pd.Series) -> pd.DataFrame:
    T, win = MC["horizon_years"], MC["vol_window_days"]
    out = []
    for _, x in inp.iterrows():
        two = solve_two_equation(x["E"], x["sigma_E"], x["D"], x["r"], T)
        m2 = credit_measures(two["V"], two["sigma_V"], x["D"], x["r"], T)
        path_E = equity_path(x["ticker"], x["date"], x["E"], win)
        r_path = rf.reindex(path_E.index, method="ffill").to_numpy() / 100
        it = solve_iterative(path_E.to_numpy(), x["D"], r_path, T)
        mi = credit_measures(it["V"], it["sigma_V"], x["D"], x["r"], T, mu=it["mu"])
        # sensitivity: default point = current liabilities only / all liabilities
        sens = {}
        for name, D in [("cl_only", x["current_liabilities"]), ("total", x["total_liabilities"])]:
            s = solve_two_equation(x["E"], x["sigma_E"], D, x["r"], T)
            sens[f"dd_{name}"] = credit_measures(s["V"], s["sigma_V"], D, x["r"], T)["dd"]
        out.append({"ticker": x["ticker"], "date": x["date"],
                    "V": two["V"], "sigma_V": two["sigma_V"], "newton_iterations": two["iterations"],
                    **{k: m2[k] for k in ("leverage", "dd", "pd_rn", "spread")},
                    "V_iter": it["V"], "sigma_V_iter": it["sigma_V"], "mu_iter": it["mu"],
                    "iter_iterations": it["iterations"], "dd_iter": mi["dd"], "pd_rn_iter": mi["pd_rn"],
                    "dd_physical_iter": mi["dd_physical"], "pd_physical_iter": mi["pd_physical"], **sens})
    return pd.DataFrame(out)


def main():
    log = Log("Phase 4: Merton structural model")
    ensure_dir(OUT)
    log.step("Hypothetical companies (SYNTHETIC worked examples)")
    hyp, trace = hypothetical()
    hyp.to_csv(OUT / "merton_hypothetical.csv", index=False)
    trace.to_csv(OUT / "merton_newton_trace.csv", index=False)
    log.info(hyp[["name", "E", "sigma_E", "D", "V", "sigma_V", "dd", "pd_rn", "spread", "iterations"]].round(4).to_string(index=False))

    log.step("Inputs: equity, volatility, default point, risk-free rate")
    rf = fred(MC["risk_free_series"])
    dates = pd.date_range(MC["first_date"], MC["last_date"], freq="QE")
    names = {c["ticker"]: c["name"] for c in MC["companies"]}
    inp = pd.concat([build_inputs(t, dates, rf) for t in MC["case_study"]], ignore_index=True)
    inp["name"] = inp["ticker"].map(names)
    inp.to_csv(OUT / "merton_inputs.csv", index=False)
    issues = data_issues()
    issues.to_csv(OUT / "merton_data_issues.csv", index=False)
    log.info(f"raw values not used: {len(issues)}")
    log.info(issues.to_string(index=False))
    log.info(inp.groupby("ticker").agg(first=("date", "min"), last=("date", "max"), n=("date", "size"),
                                       tl_derived=("tl_source", lambda s: (s != "Liabilities").sum())).to_string())

    log.step("Solve both ways at every quarter-end")
    res = pd.concat([run_company(g, rf) for _, g in inp.groupby("ticker", sort=False)], ignore_index=True)
    res["name"] = res["ticker"].map(names)
    res.to_csv(OUT / "merton_results.csv", index=False)

    log.step("Summary")
    smry = res.groupby("ticker").agg(name=("name", "first"), median_dd=("dd", "median"), min_dd=("dd", "min"),
                                     date_min_dd=("dd", lambda s: res.loc[s.idxmin(), "date"].date()),
                                     max_pd_rn=("pd_rn", "max"), median_leverage=("leverage", "median"),
                                     median_dd_iter=("dd_iter", "median"))
    smry.to_csv(OUT / "merton_summary.csv")
    log.info(smry.round(3).to_string())
    bench = pd.DataFrame({s: fred(s).reindex(dates, method="ffill") for s in MC["spread_benchmarks"]})
    bench.index.name = "date"
    bench.to_csv(OUT / "spread_benchmarks.csv")
    log.done()
    return inp, res, hyp


if __name__ == "__main__":
    main()
