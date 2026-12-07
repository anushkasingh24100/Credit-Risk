"""Expected credit loss (Phase 3b): ECL = PD x LGD x EAD, discounted, scenario-weighted.

For each loan performing at the reporting date (31 Dec 2019), and each future year k:

  PD_k    the Phase 3 PD logit, re-applied each year with the loan aged, its balance
          amortised, its LTV moved by the scenario's house prices, and the scenario's macro
          changes. Year 1 uses the loan's actual inputs (incl. any lateness) and the macro
          changes already observed: the model is lagged, so year-1 PD is known today.
          From year 2 the loan is assumed current. Post-crisis vintages (2011+) get the
          approved P2 intercept shift.
  S_k     survival: S_0 = 1, S_k = S_{k-1} (1 - PD_k)(1 - c), c = annual prepayment rate
  m_k     marginal default probability = S_{k-1} PD_k   (default in year k, as seen today)
  EAD_k   scheduled balance at the start of year k (annuity schedule, Phase 3 EAD)
  LGD_k   the Phase 3 LGD model at the default date: LTV and house-price change from the scenario
  DF_k    discount to today at the loan's note rate (IFRS 9: effective interest rate), mid-year:
          (1 + r/1200)^-(12k - 6)

  12-month ECL  = m_1 LGD_1 EAD_1 DF_1
  lifetime ECL  = sum_k m_k LGD_k EAD_k DF_k     (until contractual maturity)
  weighted ECL  = sum_s w_s ECL_s                (scenarios base / upside / downside)

Staging (indicative IFRS 9; not a compliance claim)
  Stage 3  in default at the reporting date and not yet resolved: ECL = LGD x EAD
  Stage 2  significant increase in credit risk: 30+ days late, in forbearance, ever
           modified, or 12-month PD >= 2x its value at initial recognition and >= +0.5 pp
  Stage 1  the rest: 12-month ECL.   Stage 2: lifetime ECL.
CECL (indicative): lifetime ECL for every loan, no staging; shown discounted and undiscounted.

Run:  python -m src.models.ecl     (~2 min; writes data/outputs/phase3b/)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from src.config import CFG, path
from src.data import macro
from src.models import ead_model as em
from src.models import lgd_model as lm
from src.models import pd_model as pm
from src.utils import Log, ensure_dir, index_to_yyyymm, month_index

PROC = path("processed")
OUT3 = path("outputs") / "phase3"
OUT = path("outputs") / "phase3b"
E = CFG["ecl"]

PORT_COLS = sorted(set(pm.LOAD_COLS) | {"current_rate", "remaining_months", "mi_pct", "region", "state",
                                         "orig_value", "default_month"})


# --- Pure arithmetic (unit-tested) ---------------------------------------------------

def expit(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype="float64")))


def logit(p):
    p = np.asarray(p, dtype="float64")
    return np.log(p / (1 - p))


def calibrate_intercept(p, y) -> float:
    """[P2] The shift d that makes mean(expit(logit(p) + d)) equal the observed default rate.
    Ranking is unchanged (every log-odds moves by the same d); only the level moves."""
    z, target = logit(p), float(np.mean(y))
    return float(brentq(lambda d: expit(z + d).mean() - target, -10, 10))


def discount_factors(rate_pct, n_years: int) -> np.ndarray:
    """Mid-year discount factors (1 + r/1200)^-(12k - 6), k = 1..n_years; shape (loans, years)."""
    months = 12 * np.arange(1, n_years + 1) - 6
    return (1 + np.asarray(rate_pct, dtype="float64")[:, None] / 1200) ** -months[None, :]


def ecl_paths(pd_k, lgd_k, ead_k, df_k, prepay: float, alive=None) -> dict:
    """The ECL arithmetic on (loans x years) arrays. `alive` marks years before maturity."""
    pd_k = np.asarray(pd_k, dtype="float64")
    if alive is None:
        alive = np.ones_like(pd_k, dtype=bool)
    pd_k = np.where(alive, pd_k, 0.0)
    surv_end = np.cumprod((1 - pd_k) * (1 - prepay) * alive, axis=1)          # S_k (0 after maturity)
    surv_start = np.concatenate([np.ones((pd_k.shape[0], 1)), surv_end[:, :-1]], axis=1)   # S_{k-1}
    marginal = surv_start * pd_k                                               # m_k
    loss = marginal * np.where(alive, lgd_k * ead_k, 0.0)                      # undiscounted
    ecl_k = loss * df_k
    return {"marginal": marginal, "survival": surv_end, "ecl_year": ecl_k, "loss_year": loss,
            "ecl_12m": ecl_k[:, 0], "ecl_life": ecl_k.sum(axis=1), "loss_life": loss.sum(axis=1),
            "pd_life": marginal.sum(axis=1)}


# --- Scenarios -------------------------------------------------------------------------

def national_history() -> pd.DataFrame:
    """Calendar-year national changes: unemployment Dec-to-Dec (pp), house prices Q4-to-Q4."""
    ur = macro.unemployment_monthly()
    u = ur[ur["state"].eq("US")].set_index("yyyymm")["unemployment"]
    dec = u[u.index % 100 == 12]
    du = dec.diff()
    du.index = du.index // 100
    h = macro.hpi_quarterly()
    hu = h[h["state"].eq("US")].set_index("q_index")["hpi"]
    q4 = hu[hu.index % 4 == 3]
    g = q4.pct_change()
    g.index = q4.index // 4
    return pd.DataFrame({"ur_chg": du, "hpi_chg": g}).dropna()


def scenarios() -> tuple[pd.DataFrame, dict]:
    """Years 1..forecast_years per scenario, plus the long-run path used afterwards.
    Anchored on data published by the reporting date (history to 2018)."""
    hist = national_history()
    a, b = E["macro_history_years"]
    w = hist.loc[a:b]
    long_run = {"ur_chg": float(w["ur_chg"].mean()), "hpi_chg": float(w["hpi_chg"].mean())}
    up = {"ur_chg": float(w["ur_chg"].quantile(0.25)), "hpi_chg": float(w["hpi_chg"].quantile(0.75))}
    down = hist.loc[E["downside_years"]]
    rows = []
    for k in range(1, E["forecast_years"] + 1):
        rows.append({"scenario": "base", "year": k, **long_run})
        rows.append({"scenario": "upside", "year": k, **up})
        rows.append({"scenario": "downside", "year": k, "ur_chg": float(down["ur_chg"].iloc[k - 1]),
                     "hpi_chg": float(down["hpi_chg"].iloc[k - 1])})
    return pd.DataFrame(rows), long_run


def path_for(scen: pd.DataFrame, name: str, long_run: dict, n_years: int) -> tuple[np.ndarray, np.ndarray]:
    """Annual national changes for projection years 1..n_years (scenario, then long run)."""
    s = scen[scen["scenario"].eq(name)].sort_values("year")
    ur = np.full(n_years, long_run["ur_chg"])
    hp = np.full(n_years, long_run["hpi_chg"])
    m = min(len(s), n_years)
    ur[:m], hp[:m] = s["ur_chg"].to_numpy()[:m], s["hpi_chg"].to_numpy()[:m]
    return ur, hp


# --- Data ---------------------------------------------------------------------------

def _prep(df: pd.DataFrame) -> pd.DataFrame:
    df["rate_spread"] = df["orig_rate"] - df["first_pay_date"].map(pm.rate_medians()).astype("float32")
    for c in ("sample", "occupancy", "loan_purpose", "property_type", "first_time_buyer", "region", "state"):
        df[c] = df[c].astype(str).replace({"nan": np.nan})
    return df


def load_portfolio(reporting: int) -> tuple[pd.DataFrame, dict]:
    df = _prep(pd.read_parquet(PROC / "pd_snapshots.parquet", columns=PORT_COLS,
                               filters=[("period", "==", reporting)]))
    df = df[df["sample"].isin(["development", "out_of_time"])]
    need = pm.REQUIRED + ["current_rate", "remaining_months", "mi_pct", "region"]
    ok = df[need].notna().all(axis=1)
    return df[ok].reset_index(drop=True), {"performing_rows": int(len(df)), "excluded_missing_inputs": int((~ok).sum())}


def calibrated_pd(df: pd.DataFrame, beta: pd.Series, delta: float) -> np.ndarray:
    """Phase 3 logit PD, with the P2 shift added to the log-odds of post-crisis vintages."""
    z = pm.logit_design(df)[beta.index].to_numpy("float64") @ beta.to_numpy("float64")
    return expit(z + delta * (df["vintage"].to_numpy() >= E["calibration"]["segment_min_vintage"]))


def initial_pd(port: pd.DataFrame, beta: pd.Series, delta: float) -> np.ndarray:
    """PD at initial recognition, proxied by the loan's first year-end snapshot (the data
    has no origination-date macro snapshot). Same model, same calibration."""
    ids = port["loan_id"].unique().tolist()
    s = _prep(pd.read_parquet(PROC / "pd_snapshots.parquet", columns=PORT_COLS,
                              filters=[("loan_id", "in", ids)]))
    first = s.sort_values("period").groupby("loan_id", as_index=False).head(1)
    first = first[first[pm.REQUIRED].notna().all(axis=1)]
    p0 = pd.Series(calibrated_pd(first, beta, delta), index=first["loan_id"].to_numpy())
    return port["loan_id"].map(p0).to_numpy()


def load_previously_defaulted(reporting: int, beta_lgd: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Loans that defaulted before the reporting date and are still on the book
    (src/data/reporting_snapshot.py reads their status that month from the raw files).
      in default   -> Stage 3: ECL = LGD x EAD, both measured at the reporting date
      re-performing -> back into the performing book, Stage 2 (lifetime ECL)"""
    s = _prep(pd.read_parquet(PROC / f"reporting_snapshot_{reporting}.parquet"))
    s["snap_year"] = reporting // 100
    s["default_12m"] = s["default_next_12m"].astype("int8")      # re-default within 12 months (backtest only)
    s3 = s[s["in_default"]].copy()
    s3 = s3.assign(ltv_default=s3["est_current_ltv"], hpi_chg_12m=s3["hpi_state_chg_12m"],
                   ead_at_default=s3["current_upb"].astype("float64"))
    ok = s3[lm.REQUIRED].notna().all(axis=1) & s3["ead_at_default"].gt(0)
    s3["lgd_hat"] = np.nan
    s3.loc[ok, "lgd_hat"] = lm.predict_lgd(beta_lgd, lm.design(s3[ok]))      # missing inputs: not scored, counted
    s3["ecl"] = s3["lgd_hat"] * s3["ead_at_default"]
    s3["inputs_ok"] = ok
    rp = s[~s["in_default"]]
    need = pm.REQUIRED + ["current_rate", "remaining_months", "mi_pct", "region"]
    rp_ok = rp[need].notna().all(axis=1)
    counts = {"previously_defaulted_open": int(len(s)), "stage3_in_default": int(len(s3)),
              "stage3_excluded_missing_inputs": int((~ok).sum()), "reperforming": int(len(rp)),
              "reperforming_excluded_missing_inputs": int((~rp_ok).sum())}
    return s3, rp[rp_ok][[c for c in PORT_COLS if c in rp.columns] + ["rate_spread"]].reset_index(drop=True), counts


# --- Projection --------------------------------------------------------------------------

def _year(path_, j):
    """Year j of a macro path: a scalar from a national path (years,), a column from per-loan paths (loans x years)."""
    a = np.asarray(path_, dtype="float64")
    return a[j] if a.ndim == 1 else a[:, j]


def project(port: pd.DataFrame, beta_pd, delta, beta_lgd, ur_path, hpi_path, n_years: int, pd_lag: int = 1) -> dict:
    """PD, LGD, EAD and discount-factor paths (loans x years) under one macro path.
    Paths are national (years,) or per loan (loans x years). pd_lag = 1 (the model as estimated):
    year k's PD sees the previous year's macro change, and year 1 uses today's observed inputs.
    pd_lag = 0 (stress sensitivity): year k's PD sees year k's change, from year 1."""
    n = len(port)
    B0 = port["current_upb"].to_numpy("float64")
    rate = port["current_rate"].to_numpy("float64")
    rem = port["remaining_months"].to_numpy("float64")
    years_left = np.clip(np.ceil(rem / 12), 1, n_years).astype(int)
    alive = np.arange(n_years)[None, :] < years_left[:, None]
    value0 = B0 / (port["est_current_ltv"].to_numpy("float64") / 100)          # house value today
    pd_k, lgd_k, ead_k = (np.zeros((n, n_years)) for _ in range(3))
    hpi_index = 1.0                                                           # house prices vs today
    for k in range(n_years):
        ead = em.ead(em.scheduled_balance(B0, rate, rem, 12 * k))             # balance at start of year k+1
        value = value0 * hpi_index
        if k == 0 and pd_lag == 1:
            d = port                                                          # actual inputs today
        elif k == 0:
            d = port.assign(ur_state_chg_12m=_year(ur_path, 0), hpi_state_chg_12m=_year(hpi_path, 0))
        else:
            d = port.copy()
            d["loan_age"] = port["loan_age"] + 12 * k
            d["est_current_ltv"] = 100 * ead / value
            d["ur_state_chg_12m"] = _year(ur_path, k - pd_lag)                # last year's change (lag 1)
            d["hpi_state_chg_12m"] = _year(hpi_path, k - pd_lag)
            d["dlq"], d["times_30dpd_12m"], d["in_forbearance"] = 0, 0, False # survivors assumed current
        pd_k[:, k] = calibrated_pd(d, beta_pd, delta)
        # LGD if default happens in this year: mid-year house value, this year's price change
        h_k = _year(hpi_path, k)
        g = d.assign(ltv_default=100 * ead / (value * (1 + h_k) ** 0.5),
                     hpi_chg_12m=h_k, ead_at_default=np.maximum(ead, 1.0))
        lgd_k[:, k] = lm.predict_lgd(beta_lgd, lm.design(g))
        ead_k[:, k] = ead
        hpi_index = hpi_index * (1 + h_k)
    return {"pd": pd_k, "lgd": lgd_k, "ead": ead_k, "df": discount_factors(rate, n_years), "alive": alive}


def stage(port: pd.DataFrame, pd12: np.ndarray, pd0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Indicative IFRS 9 staging for performing loans: 1 or 2, with the first reason that applies."""
    s = E["sicr"]
    rules = [("previously defaulted, re-performing", port["prev_default"].to_numpy()),
             ("30+ days late", port["dlq"].to_numpy() >= 1),
             ("in forbearance", port["in_forbearance"].astype(bool).to_numpy()),
             ("modified", port["ever_modified"].astype(bool).to_numpy()),
             ("PD increase", (pd12 >= s["relative"] * pd0) & (pd12 - pd0 >= s["absolute"]))]
    reason = np.full(len(port), "", dtype=object)
    for name, m in reversed(rules):            # earlier rules win
        reason[m] = name
    return np.where(reason != "", 2, 1), reason


# --- Run -------------------------------------------------------------------------------

def main():
    log = Log("Phase 3b -- expected credit loss")
    ensure_dir(OUT)
    rep = E["reporting_date"]
    beta_pd = pd.read_csv(OUT3 / "pd_logit_coefficients.csv").set_index("term")["coef"]
    beta_lgd = pd.read_csv(OUT3 / "lgd_coefficients.csv").set_index("term")["coef"]

    log.step("[P2] PD calibration: intercept shift for 2011+ vintages")
    sc = pd.read_parquet(OUT3 / "pd_scored.parquet", columns=["part", "snap_year", "default_12m", "p_logit"])
    oot = sc[sc["part"].eq("out_of_time")]
    a, b = E["calibration"]["fit_snapshot_years"]
    fit = oot[oot["snap_year"].between(a, b)]
    delta = calibrate_intercept(fit["p_logit"], fit["default_12m"])
    oot = oot.assign(p_cal=expit(logit(oot["p_logit"]) + delta))
    by = oot.groupby("snap_year").agg(n=("default_12m", "size"), observed=("default_12m", "mean"),
                                      p_logit=("p_logit", "mean"), p_calibrated=("p_cal", "mean")).reset_index()
    by["window"] = np.where(by["snap_year"] <= b, "fit", "check")
    by.to_csv(OUT / "pd_calibration_by_year.csv", index=False)
    c0, c1 = E["calibration"]["check_snapshot_years"]
    chk = oot[oot["snap_year"].between(c0, c1)]
    cal = {"delta": delta, "odds_multiplier": float(np.exp(delta)),
           "fit": {"years": [a, b], "n": int(len(fit)), "observed": float(fit["default_12m"].mean()),
                   "before": float(fit["p_logit"].mean()), "after": float(expit(logit(fit["p_logit"]) + delta).mean())},
           "check": {"years": [c0, c1], "n": int(len(chk)), "observed": float(chk["default_12m"].mean()),
                     "before": float(chk["p_logit"].mean()), "after": float(chk["p_cal"].mean())}}
    (OUT / "pd_calibration.json").write_text(json.dumps(cal, indent=2))
    log.info(f"shift {delta:+.4f} (odds x{np.exp(delta):.3f}); check years: observed {cal['check']['observed']:.4%}, "
             f"before {cal['check']['before']:.4%}, after {cal['check']['after']:.4%}")
    del sc

    log.step(f"Portfolio at {rep} and scenarios")
    port, counts = load_portfolio(rep)
    s3, rp, c2 = load_previously_defaulted(rep, beta_lgd)
    counts.update(c2)
    port = pd.concat([port.assign(prev_default=False), rp.assign(prev_default=True)], ignore_index=True)
    scen, long_run = scenarios()
    scen.to_csv(OUT / "scenarios.csv", index=False)
    w = E["scenario_weights"]
    log.info(f"{len(port):,} performing loans, of which {counts['reperforming']:,} re-performing after an "
             f"earlier default; {counts['stage3_in_default']:,} in default (Stage 3). Excluded for missing "
             f"inputs: {counts['excluded_missing_inputs']} + {counts['reperforming_excluded_missing_inputs']} + "
             f"{counts['stage3_excluded_missing_inputs']}")
    log.info(scen.round(4).to_string(index=False) + f"\nlong run: {long_run}")

    log.step("Staging")
    pd12 = calibrated_pd(port, beta_pd, delta)
    pd0 = initial_pd(port, beta_pd, delta)
    st, reason = stage(port, pd12, pd0)
    port = port.assign(pd12=pd12, pd_initial=pd0, stage=st, stage_reason=reason)
    log.info(f"Stage 1 {int((st == 1).sum()):,} | Stage 2 {int((st == 2).sum()):,} | Stage 3 {len(s3):,}")

    log.step("Project PD, LGD, EAD per scenario")
    n_years = int(min(E["max_years"], np.ceil(port["remaining_months"].max() / 12)))
    paths_by = {}
    res = {}
    names = list(w) + ["weighted_average_path"]
    for name in names:
        if name == "weighted_average_path":   # the single 'average' scenario, for comparison only
            ur = sum(w[s] * path_for(scen, s, long_run, n_years)[0] for s in w)
            hp = sum(w[s] * path_for(scen, s, long_run, n_years)[1] for s in w)
        else:
            ur, hp = path_for(scen, name, long_run, n_years)
        paths_by[name] = project(port, beta_pd, delta, beta_lgd, ur, hp, n_years)
        p = paths_by[name]
        res[name] = ecl_paths(p["pd"], p["lgd"], p["ead"], p["df"], E["prepayment_rate"], p["alive"])
        log.info(f"{name:22s} 12m ECL {res[name]['ecl_12m'].sum():>12,.0f}   lifetime {res[name]['ecl_life'].sum():>12,.0f}")
    # the portfolio term structure: expected defaults, mean PD among survivors and ECL by projection year
    pd.DataFrame([{"scenario": s, "year": k + 1, "expected_defaults": res[s]["marginal"][:, k].sum(),
                   "mean_pd_survivors": np.average(paths_by[s]["pd"][:, k], weights=np.maximum(
                       np.concatenate([np.ones(len(port)), res[s]["survival"][:, k - 1]])[-len(port):] if k else np.ones(len(port)), 1e-12)),
                   "ecl": res[s]["ecl_year"][:, k].sum(), "loss_undiscounted": res[s]["loss_year"][:, k].sum()}
                  for s in names for k in range(n_years)]).to_csv(OUT / "ecl_by_year.csv", index=False)

    log.step("Weight scenarios, apply staging, CECL")
    wt = lambda key: sum(w[s] * res[s][key] for s in w)
    port["ead"] = port["current_upb"].astype("float64")
    port["ecl_12m"], port["ecl_life"], port["loss_life_undisc"], port["pd_life"] = (
        wt("ecl_12m"), wt("ecl_life"), wt("loss_life"), wt("pd_life"))
    for s in w:
        port[f"ecl_12m_{s}"], port[f"ecl_life_{s}"] = res[s]["ecl_12m"], res[s]["ecl_life"]
    port["ifrs9_ecl"] = np.where(port["stage"].eq(2), port["ecl_life"], port["ecl_12m"])
    s3v = s3[s3["inputs_ok"]]

    def row(label, d, ecl_col):
        return {"group": label, "loans": len(d), "ead": d["ead"].sum(), "ecl": d[ecl_col].sum(),
                "coverage": d[ecl_col].sum() / d["ead"].sum()}
    p1, p2 = port[port["stage"].eq(1)], port[port["stage"].eq(2)]
    s3t = s3v.assign(ead=s3v["ead_at_default"])
    summary = pd.DataFrame([
        row("Stage 1 (12-month ECL)", p1, "ifrs9_ecl"), row("Stage 2 (lifetime ECL)", p2, "ifrs9_ecl"),
        row("Stage 3 (LGD x EAD)", s3t, "ecl"),
        {"group": "IFRS 9 total", "loans": len(port) + len(s3t), "ead": port["ead"].sum() + s3t["ead"].sum(),
         "ecl": port["ifrs9_ecl"].sum() + s3t["ecl"].sum()},
        {"group": "CECL (lifetime all, discounted)", "loans": len(port) + len(s3t), "ead": port["ead"].sum() + s3t["ead"].sum(),
         "ecl": port["ecl_life"].sum() + s3t["ecl"].sum()},
        {"group": "CECL (lifetime all, undiscounted)", "loans": len(port) + len(s3t), "ead": port["ead"].sum() + s3t["ead"].sum(),
         "ecl": port["loss_life_undisc"].sum() + s3t["ecl"].sum()},
    ])
    summary["coverage"] = summary["ecl"] / summary["ead"]
    summary.to_csv(OUT / "ecl_summary.csv", index=False)
    log.info(summary.round(5).to_string(index=False))

    by_s = pd.DataFrame([{"scenario": s, "weight": w.get(s, np.nan), "pd_12m": (res[s]["marginal"][:, 0]).mean(),
                          "pd_lifetime": res[s]["pd_life"].mean(), "ecl_12m_all": res[s]["ecl_12m"].sum(),
                          "ecl_lifetime_all": res[s]["ecl_life"].sum(),
                          "ifrs9_performing": np.where(st == 2, res[s]["ecl_life"], res[s]["ecl_12m"]).sum()}
                         for s in names])
    wrow = {"scenario": "probability-weighted", "weight": 1.0,
            **{c: (by_s.loc[by_s["scenario"].isin(list(w)), c] * by_s.loc[by_s["scenario"].isin(list(w)), "weight"]).sum()
               for c in ["pd_12m", "pd_lifetime", "ecl_12m_all", "ecl_lifetime_all", "ifrs9_performing"]}}
    by_s = pd.concat([by_s, pd.DataFrame([wrow])], ignore_index=True)
    by_s.to_csv(OUT / "ecl_by_scenario.csv", index=False)
    log.info(by_s.round(5).to_string(index=False))

    pd.crosstab(port["stage_reason"].replace({"": "none (Stage 1)"}), port["stage"]).to_csv(OUT / "staging_reasons.csv")
    port.groupby(["stage", "vintage"]).agg(loans=("loan_id", "size"), ead=("ead", "sum"), ifrs9_ecl=("ifrs9_ecl", "sum"),
                                           pd12=("pd12", "mean"), pd_life=("pd_life", "mean")).reset_index().to_csv(
        OUT / "ecl_by_stage_vintage.csv", index=False)

    log.step("Prepayment sensitivity")
    sens = []
    for c in [E["prepayment_rate"]] + E["prepayment_sensitivity"]:
        r = {s: ecl_paths(paths_by[s]["pd"], paths_by[s]["lgd"], paths_by[s]["ead"], paths_by[s]["df"], c,
                          paths_by[s]["alive"]) for s in w}
        life = sum(w[s] * r[s]["ecl_life"] for s in w)
        e12 = sum(w[s] * r[s]["ecl_12m"] for s in w)
        sens.append({"prepayment_rate": c, "ecl_12m": e12.sum(), "ecl_lifetime": life.sum(),
                     "ifrs9_total": np.where(st == 2, life, e12).sum() + s3t["ecl"].sum(),
                     "pd_lifetime": sum(w[s] * r[s]["pd_life"] for s in w).mean()})
    pd.DataFrame(sens).to_csv(OUT / "ecl_prepayment_sensitivity.csv", index=False)
    log.info(pd.DataFrame(sens).round(4).to_string(index=False))

    log.step("Backtest against 2020")
    # PD: expected vs realised defaults in 2020, per segment. Loss: never-defaulted loans only
    # (the LGD table follows a loan's FIRST default), and only resolved defaults have a loss.
    lgd_all = pd.read_parquet(PROC / "lgd.parquet", columns=["loan_id", "resolution", "lgd", "months_to_resolution",
                                                              "rate_at_default", "orig_rate", "ead_at_default"])
    seg = np.where(port["prev_default"], "re-performing", "never defaulted")
    shift = delta * (port["vintage"].to_numpy() >= E["calibration"]["segment_min_vintage"])
    bt_pd = (pd.DataFrame({"segment": seg, "stage": port["stage"], "realised": port["default_12m"],
                           "expected": port["pd12"], "expected_uncalibrated": expit(logit(port["pd12"]) - shift)})
             .groupby(["segment", "stage"]).agg(loans=("realised", "size"), realised_defaults=("realised", "sum"),
                                                expected_defaults=("expected", "sum"),
                                                expected_uncalibrated=("expected_uncalibrated", "sum")).reset_index())
    bt_pd.to_csv(OUT / "ecl_backtest_pd.csv", index=False)
    nd = port[~port["prev_default"]]
    d20 = nd.loc[nd["default_12m"].eq(1), ["loan_id"]].merge(lgd_all, on="loan_id", how="left")
    d20["resolution"] = d20["resolution"].astype(str)
    resolved = d20["resolution"].isin(["loss", "cured"]).to_numpy()
    econ = lm.economic_lgd(d20["lgd"], d20["months_to_resolution"], d20["rate_at_default"].fillna(d20["orig_rate"]))
    first_year_loss = wt("loss_year")[:, 0]
    bt = {"never_defaulted_expected_12m_loss_undiscounted": float(first_year_loss[~port["prev_default"].to_numpy()].sum()),
          "never_defaulted_realised_loss_resolved_defaults": float(np.nansum(np.where(resolved, econ * d20["ead_at_default"], 0))),
          "never_defaulted_defaults_2020": int(len(d20)), "of_which_resolved": int(resolved.sum()),
          "of_which_unresolved_or_other": int((~resolved).sum())}
    (OUT / "ecl_backtest_loss.json").write_text(json.dumps(bt, indent=2))
    log.info(bt_pd.round(1).to_string(index=False) + "\n" + json.dumps(bt, indent=2))

    log.step("Save loan-level results and manual-example paths")
    keep = ["loan_id", "vintage", "state", "prev_default", "stage", "stage_reason", "dlq", "pd_initial", "pd12", "pd_life",
            "ead", "current_rate", "remaining_months", "ecl_12m", "ecl_life", "loss_life_undisc", "ifrs9_ecl",
            "default_12m"] + [f"ecl_{h}_{s}" for s in w for h in ("12m", "life")]
    port[keep].to_parquet(OUT / "ecl_loans.parquet", index=False)
    del lgd_all
    s3[["loan_id", "vintage", "default_month", "dlq", "est_current_ltv", "ead_at_default", "lgd_hat", "ecl", "inputs_ok"]].to_parquet(
        OUT / "ecl_stage3.parquet", index=False)
    # three real loans (a typical Stage 1, a Stage 2 that is 30 days late, a re-performing Stage 2), base
    # scenario, every year of the projection: the walkthrough rebuilds them by hand
    s1 = port[port["stage"].eq(1)]
    picks = [int((s1["ead"] - s1["ead"].median()).abs().idxmin()),                    # a typical Stage 1 loan
             int(port.index[port["stage_reason"].eq("30+ days late")][0]),
             int(port.index[port["stage_reason"].eq("previously defaulted, re-performing")][0])]
    rows = []
    for i in picks:
        p = paths_by["base"]
        r = res["base"]
        for k in range(n_years):
            if not p["alive"][i, k]:
                break
            rows.append({"loan_id": port.at[i, "loan_id"], "stage": int(port.at[i, "stage"]), "year": k + 1,
                         "pd": p["pd"][i, k], "survival_start": r["marginal"][i, k] / p["pd"][i, k] if p["pd"][i, k] > 0 else np.nan,
                         "marginal_pd": r["marginal"][i, k], "lgd": p["lgd"][i, k], "ead": p["ead"][i, k],
                         "discount_factor": p["df"][i, k], "ecl": r["ecl_year"][i, k]})
    pd.DataFrame(rows).to_csv(OUT / "ecl_manual_paths.csv", index=False)
    (OUT / "ecl_run.json").write_text(json.dumps({"reporting_date": rep, **counts, "n_years": n_years,
                                                   "prepayment_rate": E["prepayment_rate"], "weights": w,
                                                   "long_run": long_run,
                                                   "calibration_delta": delta}, indent=2))
    log.say(f"Written to {OUT}")
    log.done()


if __name__ == "__main__":
    main()
