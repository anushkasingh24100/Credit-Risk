"""Phase 8: stress testing of the 31 Dec 2019 book, built on the 2008 case.

Macro route (the Phase 3 PD and LGD models driven by a three-year macro path, exactly the
projection machinery of the Phase 3b ECL, ecl.project):

  baseline   long-run national changes in every state (= Phase 3b base)
  adverse    the national 2008-2010 changes in every state (= Phase 3b downside)
  severe     each state's own 2008-2010 changes: the crisis replayed state by state, so
             California, Florida, Nevada and Arizona get their actual collapse

  For each loan and projection year k:  PD_k (model, aged, LTV rolled with the scenario's house
  prices, survivors assumed current), LGD_k (model at the default date), EAD_k (amortised),
  survival S_k = S_{k-1}(1 - PD_k)(1 - c), marginal default m_k = S_{k-1} PD_k,
  loss_k = m_k LGD_k EAD_k (undiscounted: a stress loss, not an accounting provision).
  The PD model sees last year's macro change (pd_lag = 1, as estimated), so a shock that starts
  in year 1 raises defaults from year 2. pd_lag = 0 is the "immediate" sensitivity.

Factor route (Phase 6/7): the book's conditional loss at the regional factors implied by an
actual year's default rates (2009 is the worst), with regulatory and with economic inputs.

Reverse stress: how bad must things get before losses use up the performing book's allowance
plus its IRB capital? (macro route: a multiple k of the severe shocks; factor route: the factor.)

Backtest: the same machinery on the Dec 2007 book with the actual 2008-2010 state paths,
against what really happened (loans in the PD test split only: never used to fit the model).

Indicative and educational; no regulatory or supervisory compliance claim.

Run:  python -m src.portfolio.stress_testing     (~3 minutes; writes data/outputs/phase8/stress_*)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import ndtr

from src.config import CFG, path
from src.data import macro
from src.models import ecl
from src.models import lgd_model as lm
from src.portfolio import loss_engine as le
from src.utils import Log, ensure_dir

OUT = path("outputs") / "phase8"
OUT3, OUT3B = path("outputs") / "phase3", path("outputs") / "phase3b"
OUT5, OUT6, OUT7 = path("outputs") / "phase5", path("outputs") / "phase6", path("outputs") / "phase7"
PROC = path("processed")
S, E, I = CFG["stress"], CFG["ecl"], CFG["irb"]
REGIONS = le.REGIONS
SCENARIOS = ("baseline", "adverse", "severe")
HPI_FLOOR = -0.5     # a scaled-up shock is never allowed to take more than half a house's value in a year


# --- Scenarios -----------------------------------------------------------------------------

def state_history() -> pd.DataFrame:
    """Calendar-year changes by state (and 'US'): unemployment Dec-to-Dec (pp), house prices
    Q4-to-Q4 (fraction). The national rows equal ecl.national_history()."""
    u = macro.unemployment_monthly()
    d = u[u["yyyymm"] % 100 == 12].assign(year=lambda x: x["yyyymm"] // 100).sort_values(["state", "year"])
    d["ur_chg"] = d.groupby("state")["unemployment"].diff()
    h = macro.hpi_quarterly()
    q = h[h["q_index"] % 4 == 3].assign(year=lambda x: x["q_index"] // 4).sort_values(["state", "year"])
    q["hpi_chg"] = q.groupby("state")["hpi"].pct_change()
    return (d[["state", "year", "ur_chg"]].merge(q[["state", "year", "hpi_chg"]], on=["state", "year"], how="outer")
            .set_index(["state", "year"]).sort_index())


def scenario_paths(states: pd.Series, name: str, hist: pd.DataFrame, long_run: dict, n_years: int,
                   years=None, k: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Per-loan macro paths (loans x n_years). Crisis years replace the long run for the first
    len(years) projection years; `k` scales each shock's distance from the long run
    (k = 0: baseline, k = 1: the scenario itself, k > 1: worse, for the reverse stress)."""
    years = list(years or S["crisis_years"])
    n = len(states)
    lu, lh = long_run["ur_chg"], long_run["hpi_chg"]
    U, H = np.full((n, n_years), lu), np.full((n, n_years), lh)
    if name == "baseline":
        return U, H
    st = states.astype(str).to_numpy()
    for j, y in enumerate(years[:n_years]):
        us = hist.loc[("US", y)]
        if name == "adverse":
            u, h = np.full(n, us["ur_chg"]), np.full(n, us["hpi_chg"])
        elif name == "severe":
            yr = hist.xs(y, level="year")
            u = pd.Series(st).map(yr["ur_chg"]).fillna(us["ur_chg"]).to_numpy()
            h = pd.Series(st).map(yr["hpi_chg"]).fillna(us["hpi_chg"]).to_numpy()
        else:
            raise ValueError(name)
        U[:, j] = lu + k * (u - lu)
        H[:, j] = np.maximum(lh + k * (h - lh), HPI_FLOOR)
    return U, H


# --- Projection ----------------------------------------------------------------------------

def run_scenario(port, beta_pd, delta, beta_lgd, U, H, n_years: int, prepay: float, pd_lag: int = 1) -> dict:
    """Phase 3b's projection and survival arithmetic under one set of paths (undiscounted losses)."""
    p = ecl.project(port, beta_pd, delta, beta_lgd, U, H, n_years, pd_lag=pd_lag)
    r = ecl.ecl_paths(p["pd"], p["lgd"], p["ead"], p["df"], prepay, p["alive"])
    return {"pd": p["pd"], "lgd": p["lgd"], "ead": p["ead"], "marginal": r["marginal"],
            "loss": r["loss_year"], "survival": r["survival"]}


def by_year(res: dict, label: dict) -> list[dict]:
    m, loss = res["marginal"], res["loss"]
    rows, cum = [], 0.0
    for k in range(m.shape[1]):
        cum += loss[:, k].sum()
        exp_def = m[:, k].sum()
        rows.append({**label, "year": k + 1, "expected_defaults": exp_def, "default_rate": exp_def / m.shape[0],
                     "mean_pd": float(res["pd"][:, k].mean()),
                     "lgd_of_defaults": float(loss[:, k].sum() / (m[:, k] * res["ead"][:, k]).sum()),
                     "loss": float(loss[:, k].sum()), "cumulative_loss": cum})
    return rows


def load_book(rep: int):
    """The 31 Dec 2019 performing book, built exactly as Phases 3b, 5 and 7 build it
    (performing + re-performing), with the Phase 5/7 IRB fields joined on."""
    beta_pd = pd.read_csv(OUT3 / "pd_logit_coefficients.csv").set_index("term")["coef"]
    beta_lgd = pd.read_csv(OUT3 / "lgd_coefficients.csv").set_index("term")["coef"]
    delta = json.loads((OUT3B / "pd_calibration.json").read_text())["delta"]
    port, _ = ecl.load_portfolio(rep)
    _, rp, _ = ecl.load_previously_defaulted(rep, beta_lgd)
    port = pd.concat([port.assign(prev_default=False), rp.assign(prev_default=True)], ignore_index=True)
    irb = le.load_book()
    if not port["loan_id"].is_unique or len(irb) != len(port):
        raise ValueError("the Phase 3b/5 book cannot be rebuilt one-to-one")
    port = port.merge(irb[["loan_id", "pd_irb", "lgd_irb", "capital", "el_reg"]], on="loan_id", how="left",
                      validate="one_to_one")
    port["region"] = port["state"].map(le.region_of)
    return port, beta_pd, delta, beta_lgd


# --- Factor route --------------------------------------------------------------------------

def factor_losses(book: pd.DataFrame, rho: dict, factors: pd.DataFrame, lgd_link: dict | None = None) -> pd.Series:
    """One-year large-pool loss of the book at each row of `factors` (columns = regions)."""
    vals = np.unique(factors[REGIONS].to_numpy().ravel())
    g = le.loss_grid(book, rho, vals, lgd_link)                          # (regions, values)
    pos = {x: i for i, x in enumerate(vals)}
    return pd.Series([sum(g[j, pos[row[r]]] for j, r in enumerate(REGIONS)) for _, row in factors.iterrows()],
                     index=factors.index)


def one_factor_loss(book, rho, y: float, lgd_link=None) -> float:
    return float(le.loss_grid(book, rho, np.array([y]), lgd_link).sum())


# --- Backtest on the Dec 2007 book --------------------------------------------------------------

def lateness_logit(df: pd.DataFrame, beta_pd: pd.Series) -> np.ndarray:
    """The log-odds that a loan's payment record adds to its PD: z(actual) - z(reset to current,
    the projection's assumption for surviving loans from year 2)."""
    from src.models import pd_model as pm
    reset = df.assign(dlq=0, times_30dpd_12m=0, in_forbearance=False)
    b = beta_pd.to_numpy("float64")
    return (pm.logit_design(df)[beta_pd.index].to_numpy("float64") @ b
            - pm.logit_design(reset)[beta_pd.index].to_numpy("float64") @ b)


def factor_replay(book: pd.DataFrame, rho: dict, factors: pd.DataFrame, lgd_link: dict | None, prepay: float) -> pd.DataFrame:
    """A sequence of years replayed through the factor model on a static book: year k's
    conditional PD p_i(y_k) and (optionally factor-linked) LGD, with survival
    S_k = S_{k-1}(1 - p_k)(1 - c). One row per replayed year."""
    from scipy.special import ndtri
    n = len(book)
    surv, rows, cum = np.ones(n), [], 0.0
    ead = book["ead"].to_numpy("float64")
    for y, f in factors.iterrows():
        p, lgd = np.zeros(n), book["lgd"].to_numpy("float64").copy()
        for r in REGIONS:
            m = (book["region"] == r).to_numpy()
            yy = float(f[r])
            p[m] = ndtr((ndtri(book["pd"].to_numpy()[m]) - np.sqrt(rho[r]) * yy) / np.sqrt(1 - rho[r]))
            if lgd_link is not None:
                H = max(lgd_link["a"][r] + lgd_link["b"][r] * yy, -0.9)
                lgd[m] = np.maximum(le.lgd_given_h(book[m], H, lgd_link["beta"], lgd_link["g"], lgd_link["expo"])[0],
                                    lgd_link["floor"])
        marg = surv * p
        loss = float((marg * lgd * ead).sum())
        cum += loss
        rows.append({"year": y, "mean_factor": float(f[REGIONS].mean()), "expected_defaults": float(marg.sum()),
                     "default_rate_of_survivors": float(np.average(p, weights=surv)),
                     "lgd_of_defaults": float((marg * lgd * ead).sum() / (marg * ead).sum()), "loss": loss, "cumulative_loss": cum})
        surv = surv * (1 - p) * (1 - prepay)
    return pd.DataFrame(rows)


def observed_prepayment(ids, start_year: int, years) -> pd.DataFrame:
    """Annual voluntary payoff rate (zero-balance code 01 before any default) of a set of loans,
    among those still open and never defaulted at the start of each year."""
    L = pd.read_parquet(PROC / "loans.parquet", columns=["loan_id", "zb_code", "zb_date", "default_month"])
    L = L[L["loan_id"].isin(ids)]
    rows = []
    for y in years:
        start = (y - 1) * 100 + 12
        alive = L[(L["zb_date"].isna() | (L["zb_date"] > start)) & (L["default_month"].isna() | (L["default_month"] > start))]
        paid = alive["zb_code"].eq("01") & alive["zb_date"].between(y * 100 + 1, y * 100 + 12) & (
            alive["default_month"].isna() | (alive["default_month"] > alive["zb_date"]))
        dflt = alive["default_month"].between(y * 100 + 1, y * 100 + 12)
        rows.append({"year": y, "open_at_start": len(alive), "prepaid": int(paid.sum()), "prepay_rate": float(paid.mean()),
                     "defaulted": int(dflt.sum()), "default_rate": float(dflt.mean())})
    return pd.DataFrame(rows)


def backtest(rep: int, hist, long_run, beta_pd, delta, beta_lgd, log) -> tuple[pd.DataFrame, dict]:
    """Replay: the Dec `rep` book (PD test-split loans) projected with the actual state paths of
    the following three years, against the observed default rates (and the model on the actual
    inputs each December, which isolates the projection assumptions)."""
    y0 = rep // 100
    years = [y0 + 1, y0 + 2, y0 + 3]
    sc = pd.read_parquet(OUT3 / "pd_scored.parquet", columns=["loan_id", "part"])
    test_ids = set(sc.loc[sc["part"].eq("test"), "loan_id"])
    del sc
    port, _ = ecl.load_portfolio(rep)
    port = port[port["loan_id"].isin(test_ids)].reset_index(drop=True)
    U, H = scenario_paths(port["state"], "severe", hist, long_run, 3, years=years)
    pre = observed_prepayment(set(port["loan_id"]), y0, years)
    c = float(pre["prepay_rate"].mean())
    res = run_scenario(port, beta_pd, delta, beta_lgd, U, H, 3, c)
    pdk = pd.DataFrame(res["pd"], columns=years)
    pdk["loan_id"] = port["loan_id"].to_numpy()
    rows = []
    for k, y in enumerate(years):
        snap, _ = ecl.load_portfolio((y - 1) * 100 + 12)
        snap = snap[snap["loan_id"].isin(set(port["loan_id"]))]
        p_actual = ecl.calibrated_pd(snap, beta_pd, delta)
        proj = snap[["loan_id"]].merge(pdk[["loan_id", y]], on="loan_id", how="left")[y].to_numpy()
        z_late = lateness_logit(snap, beta_pd)                              # what resetting to current removes
        proj_late = proj if k == 0 else ecl.expit(ecl.logit(proj) + z_late)
        rows.append({"year": y, "loans_performing_at_start": len(snap), "observed_default_rate": float(snap["default_12m"].mean()),
                     "projected_pd": float(np.nanmean(proj)), "projected_with_actual_lateness": float(np.nanmean(proj_late)),
                     "model_on_actual_inputs": float(p_actual.mean()),
                     "share_late_at_start": float((snap["dlq"] >= 1).mean()),
                     "hpi_chg_weighted": float(np.average(H[:, k], weights=port["current_upb"])),
                     "ur_chg_weighted": float(np.average(U[:, k], weights=port["current_upb"]))})
        log.info(f"  {y}: observed {rows[-1]['observed_default_rate']:.3%}  projected {rows[-1]['projected_pd']:.3%}  "
                 f"model on actual inputs {rows[-1]['model_on_actual_inputs']:.3%}  ({len(snap):,} loans)")
    bt = pd.DataFrame(rows)
    obs_cum = float(pre["defaulted"].sum() / pre["open_at_start"].iloc[0])
    summary = {"book": rep, "loans": int(len(port)), "prepay_rate_observed": c, "prepayment": pre.to_dict("records"),
               "cumulative_default_projected": float(res["marginal"].sum(axis=1).mean()),
               "cumulative_default_observed": obs_cum}
    return bt, summary


# --- Run ---------------------------------------------------------------------------------------

def main():
    log = Log("Phase 8: stress testing (macro route, factor route, reverse stress, 2007 backtest)")
    ensure_dir(OUT)
    rep, ny = E["reporting_date"], S["horizon_years"]
    hist = state_history()
    nat = ecl.national_history()
    _, long_run = ecl.scenarios()
    port, beta_pd, delta, beta_lgd = load_book(rep)
    n, ead = len(port), port["current_upb"].to_numpy("float64")
    run5 = json.loads((OUT5 / "capital_run.json").read_text())
    run7 = json.loads((OUT7 / "loss_engine_run.json").read_text())
    ecl_sum = pd.read_csv(OUT3B / "ecl_summary.csv").set_index("group")
    allowance = float(ecl_sum.loc[["Stage 1 (12-month ECL)", "Stage 2 (lifetime ECL)"], "ecl"].sum())
    irb_k = float(run7["irb_capital_performing"])
    anchors = {"el_regulatory": float(run7["el_regulatory"]), "ifrs9_allowance_performing": allowance,
               "irb_capital_performing": irb_k, "ec_var999": float(run7["precision"]["Primary: regions, rho 0.15, TTC PD, downturn LGD"]["EC_VaR"]),
               "var999": float(run7["precision"]["Primary: regions, rho 0.15, TTC PD, downturn LGD"]["VaR99.9"]),
               "loss_capacity": allowance + irb_k}
    log.info(f"{n:,} performing loans, EAD {ead.sum() / 1e9:.3f}bn; allowance {allowance / 1e6:.2f}M + IRB capital "
             f"{irb_k / 1e6:.2f}M = capacity {anchors['loss_capacity'] / 1e6:.2f}M")
    chk = (hist.xs("US", level="state").loc[nat.index, ["ur_chg", "hpi_chg"]] - nat).abs().max().max()
    log.info(f"state_history national rows vs ecl.national_history: max diff {chk:.2e}")

    log.step("A. 2007 backtest: Dec 2007 book, actual 2008-2010 state paths (PD test-split loans)")
    bt, bts = backtest(S["backtest_book"], hist, long_run, beta_pd, delta, beta_lgd, log)
    bt.to_csv(OUT / "stress_backtest_2007.csv", index=False)
    c_crisis = bts["prepay_rate_observed"]
    log.info(f"observed prepayment 2008-10 {c_crisis:.2%}/yr; 3-year cumulative default: projected "
             f"{bts['cumulative_default_projected']:.2%}, observed {bts['cumulative_default_observed']:.2%}")

    log.step("B. Macro scenarios on the Dec 2019 book")
    prepay = {"baseline": E["prepayment_rate"], "adverse": c_crisis, "severe": c_crisis}
    rows, paths, res_by = [], [], {}
    for name in SCENARIOS:
        U, H = scenario_paths(port["state"], name, hist, long_run, ny)
        for k in range(ny):
            paths.append({"scenario": name, "year": k + 1, "ur_chg": float(np.average(U[:, k], weights=ead)),
                          "hpi_chg": float(np.average(H[:, k], weights=ead)),
                          "hpi_chg_worst_state_weighted_10pct": float(np.quantile(H[:, k], 0.10))})
        for lag in (1, 0):
            for c in sorted({prepay[name], E["prepayment_rate"]}):
                r = run_scenario(port, beta_pd, delta, beta_lgd, U, H, ny, c, pd_lag=lag)
                rows += by_year(r, {"scenario": name, "pd_lag": lag, "prepay": c})
                if lag == S["pd_lag"] and c == prepay[name]:
                    res_by[name] = r
        log.info(f"{name:9s} 3-year loss {res_by[name]['loss'].sum() / 1e6:8.2f}M  (prepay {prepay[name]:.1%})")
    ratio = (bt["observed_default_rate"] / bt["projected_pd"]).to_numpy()[:ny]
    log.info(f"backtest-calibrated stress: year-k PDs x {np.round(ratio, 3).tolist()} (observed / projected, 2007 book)")
    for name in ("adverse", "severe"):
        U, H = scenario_paths(port["state"], name, hist, long_run, ny)
        p = ecl.project(port, beta_pd, delta, beta_lgd, U, H, ny, pd_lag=S["pd_lag"])
        pk = np.minimum(p["pd"] * ratio[None, :], 1.0)
        r = ecl.ecl_paths(pk, p["lgd"], p["ead"], p["df"], prepay[name], p["alive"])
        rc = {"pd": pk, "lgd": p["lgd"], "ead": p["ead"], "marginal": r["marginal"], "loss": r["loss_year"], "survival": r["survival"]}
        rows += by_year(rc, {"scenario": f"{name}_calibrated", "pd_lag": S["pd_lag"], "prepay": prepay[name]})
        res_by[f"{name}_calibrated"] = rc
        log.info(f"{name + '_calibrated':20s} 3-year loss {rc['loss'].sum() / 1e6:8.2f}M")
    pd.DataFrame(paths).to_csv(OUT / "stress_scenarios.csv", index=False)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "stress_results.csv", index=False)

    seg = []
    bands = pd.cut(port["pd_irb"], CFG["portfolio"]["pd_bands"], include_lowest=True)
    for name, r in res_by.items():
        loss = r["loss"].sum(axis=1)
        for dim, key in (("region", port["region"]), ("pd_band", bands.astype(str)), ("prev_default", port["prev_default"].astype(str))):
            g = pd.DataFrame({"key": key.to_numpy(), "loss": loss, "ead": ead, "defaults": r["marginal"].sum(axis=1)}).groupby("key").sum()
            for kk, row in g.iterrows():
                seg.append({"scenario": name, "dimension": dim, "key": kk, "ead": row["ead"], "loss": row["loss"],
                            "loss_rate": row["loss"] / row["ead"], "cum_default_rate": row["defaults"] / (key == kk).sum()})
    pd.DataFrame(seg).to_csv(OUT / "stress_by_segment.csv", index=False)

    log.step("C. Factor route: the book at the regional factors implied by 2007-2011 default rates")
    fac = pd.read_csv(OUT6 / "copula_implied_factors.csv", index_col=0).loc[2007:2011, REGIONS]
    params = pd.read_csv(OUT6 / "copula_factor_estimates.csv", index_col=0)
    rho_reg = {r: CFG["copula"]["primary_loading"] for r in REGIONS}
    rho_est = params["rho"].to_dict()
    ib = le.load_book()
    prim = ib.assign(pd=ib["pd_irb"], lgd=ib["lgd_irb"])
    econ = ib.assign(pd=ib["pd_pit"], lgd=ib["lgd_irb"])
    link = pd.read_csv(OUT7 / "lgd_link.csv", index_col=0)
    L_link = {"beta": beta_lgd, "g": long_run["hpi_chg"], "expo": CFG["portfolio"]["house_value_exponent"],
              "a": link["a"].to_dict(), "b": link["b"].to_dict(), "floor": I["lgd_floor"]}
    fr = fac.copy()
    fr["loss_regulatory"] = factor_losses(prim, rho_reg, fac)
    fr["loss_economic"] = factor_losses(econ, rho_est, fac, L_link)
    fr["loss_economic_fixed_best_lgd"] = factor_losses(ib.assign(pd=ib["pd_pit"], lgd=np.maximum(ib["lgd_best"], I["lgd_floor"])), rho_est, fac)
    fr["mean_factor"] = fac.mean(axis=1)
    fr["probability_of_a_worse_year"] = ndtr(fr["mean_factor"])
    fr["loss_replay_ttc_estimated_rho_linked_lgd"] = factor_losses(prim, rho_est, fac, L_link)
    fr.to_csv(OUT / "stress_factor_route.csv", index_label="year")
    seq = pd.concat([factor_replay(prim, rho_est, fac.loc[S["crisis_years"]], L_link, c_crisis).assign(variant="TTC PD, estimated rho_r, linked LGD"),
                     factor_replay(prim, rho_est, fac.loc[S["crisis_years"]], None, c_crisis).assign(variant="TTC PD, estimated rho_r, downturn LGD"),
                     factor_replay(prim, rho_reg, fac.loc[S["crisis_years"]], None, c_crisis).assign(variant="regulatory: TTC PD, rho 0.15, downturn LGD")])
    seq.to_csv(OUT / "stress_factor_replay_2008_2010.csv", index=False)
    log.info("3-year factor replay of 2008-2010:\n" + seq.groupby("variant")["loss"].sum().div(1e6).round(2).to_string())
    log.info(fr[["mean_factor", "loss_regulatory", "loss_economic", "loss_economic_fixed_best_lgd"]].round(3).to_string())

    log.step("D. Reverse stress: what exhausts allowance + IRB capital?")
    target = anchors["loss_capacity"]
    def macro_loss(k):
        U, H = scenario_paths(port["state"], "severe", hist, long_run, ny, k=k)
        return float(run_scenario(port, beta_pd, delta, beta_lgd, U, H, ny, c_crisis)["loss"].sum())
    ks = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, S["reverse_k_max"]]
    curve = pd.DataFrame({"k": ks, "loss_3y": [macro_loss(k) for k in ks]})
    k_rev = np.nan
    if curve["loss_3y"].max() >= target:
        hi = float(curve.loc[curve["loss_3y"] >= target, "k"].min())
        lo = float(curve.loc[curve["k"] < hi, "k"].max())
        k_rev = brentq(lambda k: macro_loss(k) - target, lo, hi, xtol=1e-3)
    curve.to_csv(OUT / "stress_reverse_macro.csv", index=False)
    f = lambda y, b, rho, ll: one_factor_loss(b, rho, y, ll) - target
    y_reg = brentq(f, -8, 0, args=(prim, rho_reg, None), xtol=1e-6)
    y_eco = brentq(f, -8, 0, args=(econ, rho_est, L_link), xtol=1e-6)
    rev = {"target": target, "macro_k": k_rev, "macro_curve": curve.to_dict("records"),
           "factor_regulatory": {"y": y_reg, "probability": float(ndtr(y_reg))},
           "factor_economic": {"y": y_eco, "probability": float(ndtr(y_eco))},
           "factor_2009_mean": float(fac.loc[2009].mean())}
    if np.isfinite(k_rev):
        U, H = scenario_paths(port["state"], "severe", hist, long_run, ny, k=k_rev)
        rev["macro_k_path"] = {"ur_chg": [float(np.average(U[:, j], weights=ead)) for j in range(ny)],
                               "hpi_chg": [float(np.average(H[:, j], weights=ead)) for j in range(ny)]}
    log.info(f"capacity {target / 1e6:.2f}M: macro multiple of the severe shocks k = {k_rev:.3f}; one-factor y with "
             f"regulatory inputs {y_reg:.3f} (p = {ndtr(y_reg):.2e}), economic inputs {y_eco:.3f} (p = {ndtr(y_eco):.2e}); "
             f"2009 mean factor {rev['factor_2009_mean']:.3f}")

    summary = {"anchors": anchors, "n_loans": n, "ead": float(ead.sum()), "prepayment": prepay,
               "loss_3y": {s: float(r["loss"].sum()) for s, r in res_by.items()},
               "loss_by_year": {s: r["loss"].sum(axis=0).tolist() for s, r in res_by.items()},
               "defaults_3y": {s: float(r["marginal"].sum()) for s, r in res_by.items()},
               "backtest_ratio": ratio.tolist(),
               "factor_replay_3y": seq.groupby("variant")["loss"].sum().to_dict(),
               "reverse": rev, "backtest": bts, "national_rows_max_diff": float(chk)}
    (OUT / "stress_run.json").write_text(json.dumps(summary, indent=2, default=float))
    log.done()


if __name__ == "__main__":
    main()
