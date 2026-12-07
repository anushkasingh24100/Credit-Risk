"""Phase 5: Vasicek one-factor model, asset correlation, and Basel IRB capital.

Part A. How correlated are mortgage defaults?
    Fit the Vasicek distribution to 20+ years of national annual cohort default rates
    (Phase 2) with three estimators (probit MLE, method of moments, binomial MLE),
    both default definitions, regional series, and a moving-block bootstrap.

Part B. Basel IRB capital for the 31 Dec 2019 book (the Phase 3b portfolio):
    K   = LGD x [ N( (N^-1(PD) + sqrt(rho) N^-1(0.999)) / sqrt(1 - rho) ) - PD ]
    RWA = 12.5 x K x EAD,       regulatory EL = PD x LGD x EAD
    retail form (no maturity adjustment); rho = 0.15 for residential mortgages.
    Inputs: PD = Phase 3 calibrated PD scaled to a long-run (through-the-cycle) level;
    LGD = Phase 3 LGD model under a downturn house-price fall; EAD = balance; Basel III
    floors. Defaulted loans: K = max(0, downturn LGD - best-estimate LGD).

Part C. The portfolio loss distribution in the one-factor model:
    L(z) = sum_i EAD_i LGD_i p_i(z), p_i(z) = N((N^-1(PD_i) - sqrt(rho) z)/sqrt(1-rho))
    Its 99.9% quantile equals sum_i EAD_i (K_i + EL_i) exactly: IRB capital is the
    one-factor model's tail, loan by loan (portfolio invariance). Checked analytically
    and by Monte Carlo.

Indicative and educational; no regulatory compliance claim.
Run:  python -m src.models.capital      (~1 minute; writes data/outputs/phase5/)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

from src.config import CFG, path
from src.models import ecl
from src.models import lgd_model as lm
from src.models import vasicek as v
from src.utils import Log, ensure_dir

PROC = path("processed")
OUT = path("outputs") / "phase5"
OUT3, OUT3B = path("outputs") / "phase3", path("outputs") / "phase3b"
I = CFG["irb"]
N = stats.norm
APPROVED, STRICT = "approved (forbearance excluded)", "sensitivity (forbearance counts)"


# --- Formulas (unit-tested) -----------------------------------------------------------

def irb_k(pd_, lgd, rho, alpha=0.999):
    """Capital per unit of EAD for a performing retail exposure."""
    return v.basel_capital(np.asarray(pd_, float), np.asarray(lgd, float), rho, alpha)


def irb_k_defaulted(lgd_downturn, lgd_best):
    """Defaulted exposure: capital covers the gap between downturn and best-estimate loss."""
    return np.maximum(0.0, np.asarray(lgd_downturn) - np.asarray(lgd_best))


def scale_odds(p, m):
    """Multiply the odds p/(1-p) by m: a level shift that keeps every loan's ranking."""
    p = np.asarray(p, float)
    o = m * p / (1 - p)
    return o / (1 + o)


def portfolio_loss(z, ead, lgd, pd_, rho):
    """Loss given the factor z, for each z: sum_i EAD_i LGD_i p_i(z)."""
    z = np.atleast_1d(np.asarray(z, float))
    w = np.asarray(ead, float) * np.asarray(lgd, float)
    c = N.ppf(np.asarray(pd_, float))
    out = np.empty(z.size)
    for j in range(0, z.size, 200):                         # chunks keep memory small
        zz = z[j:j + 200]
        out[j:j + 200] = (N.cdf((c[None, :] - np.sqrt(rho) * zz[:, None]) / np.sqrt(1 - rho)) * w).sum(axis=1)
    return out


# --- Part A: correlation from default history ------------------------------------------

def national(definition=APPROVED, group="US") -> pd.DataFrame:
    a = pd.read_parquet(PROC / "default_rates_annual.parquet")
    return a[(a["group"] == group) & (a["definition"] == definition)].set_index("year").sort_index()


def estimate_rho(log) -> tuple[pd.DataFrame, dict]:
    rows = []
    for d in (APPROVED, STRICT):
        s = national(d)
        for label, (a, b) in [("to reporting date", I["rho_estimation_years"]), ("all years", I["rho_full_years"])]:
            x = s.loc[a:b]
            for f in (v.fit_mle(x["default_rate"]), v.fit_moments(x["default_rate"]),
                      v.fit_binomial_mle(x["n_default"], x["n_at_risk"])):
                rows.append({"definition": d, "window": f"{a}-{b} ({label})", "group": "US", **f.as_dict(),
                             "mean_rate": x["default_rate"].mean(), "worst_rate": x["default_rate"].max(),
                             "worst_year": int(x["default_rate"].idxmax())})
    for g in ("Midwest", "Northeast", "South", "West"):
        x = national(APPROVED, g).loc[slice(*I["rho_estimation_years"])]
        f = v.fit_binomial_mle(x["n_default"], x["n_at_risk"])
        rows.append({"definition": APPROVED, "window": "{}-{} (to reporting date)".format(*I["rho_estimation_years"]),
                     "group": g, **f.as_dict(), "mean_rate": x["default_rate"].mean(),
                     "worst_rate": x["default_rate"].max(), "worst_year": int(x["default_rate"].idxmax())})
    fits = pd.DataFrame(rows)

    x = national().loc[slice(*I["rho_estimation_years"])]["default_rate"]
    bs = v.block_bootstrap(x.to_numpy(), v.fit_mle, block=I["bootstrap"]["block"], n_boot=I["bootstrap"]["n"],
                           seed=CFG["compute"]["seed"])
    y = N.ppf(x.to_numpy())
    main = v.fit_mle(x)
    w09 = float(national().loc[2009, "default_rate"])
    info = {"bootstrap_rho_5_50_95": np.percentile(bs[:, 1], [5, 50, 95]).tolist(),
            "bootstrap_pd_5_50_95": np.percentile(bs[:, 0], [5, 50, 95]).tolist(),
            "lag1_autocorrelation_probit": float(np.corrcoef(y[:-1], y[1:])[0, 1]),
            "rate_2009": w09,
            "return_period_2009_fitted_rho": float(v.return_period(w09, main.pd, main.rho)),
            "return_period_2009_regulatory_rho": float(v.return_period(w09, main.pd, I["regulatory_rho"])),
            "q999_fitted": float(v.ppf(0.999, main.pd, main.rho)),
            "q999_regulatory": float(v.ppf(0.999, main.pd, I["regulatory_rho"]))}
    pd.DataFrame(bs, columns=["pd", "rho"]).to_csv(OUT / "rho_bootstrap.csv", index=False)
    return fits, info


# --- Part B: the book and its IRB inputs ---------------------------------------------------

def downturn_shock() -> dict:
    h = ecl.national_history()
    yrs = I["downturn_years"]
    cum = float(np.prod(1 + h.loc[yrs, "hpi_chg"]) - 1)
    return {"cumulative_fall": cum, "worst_annual": float(h.loc[yrs, "hpi_chg"].min()), "years": yrs}


def ttc_scalar() -> dict:
    s = national()["default_rate"]
    lr, rc = s.loc[slice(*I["ttc_long_run_years"])].mean(), s.loc[slice(*I["ttc_recent_years"])].mean()
    return {"long_run_rate": float(lr), "recent_rate": float(rc), "odds_multiplier": float(lr / rc)}


def book(rep: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Performing loans (incl. re-performing) and defaulted loans at the reporting date,
    rebuilt exactly as in Phase 3b, with best-estimate and downturn LGD."""
    beta_pd = pd.read_csv(OUT3 / "pd_logit_coefficients.csv").set_index("term")["coef"]
    beta_lgd = pd.read_csv(OUT3 / "lgd_coefficients.csv").set_index("term")["coef"]
    delta = json.loads((OUT3B / "pd_calibration.json").read_text())["delta"]
    port, _ = ecl.load_portfolio(rep)
    s3, rp, _ = ecl.load_previously_defaulted(rep, beta_lgd)
    port = pd.concat([port.assign(prev_default=False), rp.assign(prev_default=True)], ignore_index=True)
    _, long_run = ecl.scenarios()
    dt = downturn_shock()

    B = port["current_upb"].to_numpy("float64")
    value = B / (port["est_current_ltv"].to_numpy("float64") / 100)
    g = long_run["hpi_chg"]
    be = port.assign(ltv_default=100 * B / (value * (1 + g) ** 0.5), hpi_chg_12m=g, ead_at_default=np.maximum(B, 1))
    dn = port.assign(ltv_default=100 * B / (value * (1 + dt["cumulative_fall"])), hpi_chg_12m=dt["worst_annual"],
                     ead_at_default=np.maximum(B, 1))
    perf = port[["loan_id", "vintage", "state", "prev_default", "current_upb", "est_current_ltv"]].copy()
    perf["ead"] = B
    perf["pd_pit"] = ecl.calibrated_pd(port, beta_pd, delta)
    perf["lgd_best"] = lm.predict_lgd(beta_lgd, lm.design(be))
    perf["lgd_downturn"] = lm.predict_lgd(beta_lgd, lm.design(dn))

    s3 = s3[s3["inputs_ok"]].copy()
    d3 = s3.assign(ltv_default=s3["est_current_ltv"] / (1 + dt["cumulative_fall"]), hpi_chg_12m=dt["worst_annual"])
    dfl = s3[["loan_id", "vintage", "state", "est_current_ltv"]].copy()
    dfl["ead"] = s3["ead_at_default"].to_numpy()
    dfl["lgd_best"] = s3["lgd_hat"].to_numpy()
    dfl["lgd_downturn"] = lm.predict_lgd(beta_lgd, lm.design(d3))
    return perf.reset_index(drop=True), dfl.reset_index(drop=True)


def apply_irb(perf, dfl, rho, pd_col="pd_ttc", lgd_col="lgd_downturn", floors=True, alpha=None):
    alpha = alpha or I["confidence"]
    pdv = perf[pd_col].to_numpy()
    lgd = perf[lgd_col].to_numpy()
    if floors:
        pdv, lgd = np.maximum(pdv, I["pd_floor"]), np.maximum(lgd, I["lgd_floor"])
    k = irb_k(pdv, lgd, rho, alpha)
    lgd_d_dt = np.maximum(dfl["lgd_downturn"], I["lgd_floor"]) if floors else dfl["lgd_downturn"]
    kd = irb_k_defaulted(lgd_d_dt, dfl["lgd_best"])
    kd = np.asarray(kd, float)
    return {"pd": pdv, "lgd": lgd, "k": k, "k_defaulted": kd,
            "capital": float((k * perf["ead"]).sum() + (kd * dfl["ead"]).sum()),
            "capital_performing": float((k * perf["ead"]).sum()), "capital_defaulted": float((kd * dfl["ead"]).sum()),
            "el_performing": float((pdv * lgd * perf["ead"]).sum()), "el_defaulted": float((dfl["lgd_best"] * dfl["ead"]).sum())}


def main():
    log = Log("Phase 5: Vasicek one-factor model and Basel IRB capital")
    ensure_dir(OUT)

    log.step("A. Asset correlation from national annual default rates")
    fits, info = estimate_rho(log)
    fits.to_csv(OUT / "rho_estimates.csv", index=False)
    log.info(fits[["definition", "window", "group", "method", "pd", "rho"]].round(4).to_string(index=False))
    log.info(json.dumps({k: (np.round(x, 4).tolist() if isinstance(x, list) else round(x, 4)) for k, x in info.items()}))

    log.step("B. Basel IRB capital for the 31 Dec 2019 book")
    rep = CFG["ecl"]["reporting_date"]
    perf, dfl = book(rep)
    ttc = ttc_scalar()
    perf["pd_ttc"] = scale_odds(perf["pd_pit"], ttc["odds_multiplier"])
    dt = downturn_shock()
    # reconciliation with Phase 3b: same loans, same 12-month PD
    p3 = pd.read_parquet(OUT3B / "ecl_loans.parquet", columns=["loan_id", "pd12", "ifrs9_ecl", "stage"])
    chk = perf.merge(p3, on="loan_id", how="outer", indicator=True)
    recon = {"loans_phase5": int(len(perf)), "loans_phase3b": int(len(p3)),
             "unmatched": int((chk["_merge"] != "both").sum()),
             "max_abs_pd_diff": float((chk["pd_pit"] - chk["pd12"]).abs().max())}
    log.info(f"{len(perf):,} performing and {len(dfl):,} defaulted loans; reconciliation with Phase 3b: {recon}")
    log.info(f"TTC scalar: long-run {ttc['long_run_rate']:.3%} / recent {ttc['recent_rate']:.3%} = odds x{ttc['odds_multiplier']:.3f}")
    log.info(f"downturn: house values {dt['cumulative_fall']:+.1%} (cumulative {dt['years']}), HPI change {dt['worst_annual']:+.1%}")

    rho_hat = float(fits.query("group == 'US' and definition == @APPROVED and method.str.startswith('MLE (binomial')"
                               " and window.str.contains('reporting')", engine="python")["rho"].iloc[0])
    variants = [("Primary: TTC PD, downturn LGD, rho 0.15, floors", dict(rho=I["regulatory_rho"])),
                ("PIT PD instead of TTC", dict(rho=I["regulatory_rho"], pd_col="pd_pit")),
                ("Best-estimate LGD instead of downturn", dict(rho=I["regulatory_rho"], lgd_col="lgd_best")),
                (f"Estimated rho {rho_hat:.3f} instead of 0.15", dict(rho=rho_hat)),
                ("No PD / LGD floors", dict(rho=I["regulatory_rho"], floors=False))]
    ead_total = perf["ead"].sum() + dfl["ead"].sum()
    rows, prim = [], None
    for name, kw in variants:
        r = apply_irb(perf, dfl, **kw)
        prim = prim or r
        rows.append({"variant": name, "capital": r["capital"], "capital_performing": r["capital_performing"],
                     "capital_defaulted": r["capital_defaulted"], "rwa": 12.5 * r["capital"],
                     "risk_weight": 12.5 * r["capital"] / ead_total, "capital_ratio_of_ead": r["capital"] / ead_total,
                     "el_regulatory": r["el_performing"] + r["el_defaulted"],
                     "mean_pd": float(np.average(r["pd"], weights=perf["ead"])),
                     "mean_lgd": float(np.average(r["lgd"], weights=perf["ead"]))})
    var = pd.DataFrame(rows)
    var.to_csv(OUT / "irb_capital_variants.csv", index=False)
    log.info(var.assign(capital=var["capital"] / 1e6, rwa=var["rwa"] / 1e6, el_regulatory=var["el_regulatory"] / 1e6)
             .round(4).to_string(index=False))

    perf["pd_irb"], perf["lgd_irb"], perf["k"] = prim["pd"], prim["lgd"], prim["k"]
    perf["capital"] = perf["k"] * perf["ead"]
    perf["rwa"] = 12.5 * perf["capital"]
    perf["el_reg"] = perf["pd_irb"] * perf["lgd_irb"] * perf["ead"]
    dfl["k"] = prim["k_defaulted"]
    dfl["capital"], dfl["el_reg"] = dfl["k"] * dfl["ead"], dfl["lgd_best"] * dfl["ead"]
    perf.to_parquet(OUT / "irb_loans.parquet", index=False)
    dfl.to_parquet(OUT / "irb_defaulted.parquet", index=False)

    # by PD band
    bands = [0, 0.001, 0.0025, 0.005, 0.01, 0.02, 0.05, 0.2, 1]
    perf["pd_band"] = pd.cut(perf["pd_irb"], bands, right=False)
    bb = perf.groupby("pd_band", observed=True).agg(loans=("ead", "size"), ead=("ead", "sum"), mean_pd=("pd_irb", "mean"),
                                                    mean_lgd=("lgd_irb", "mean"), capital=("capital", "sum"), el=("el_reg", "sum"))
    bb["risk_weight"] = 12.5 * bb["capital"] / bb["ead"]
    bb.to_csv(OUT / "irb_by_pd_band.csv")
    log.info(bb.round(4).to_string())

    # regulatory EL vs IFRS 9 provisions (Phase 3b)
    s = pd.read_csv(OUT3B / "ecl_summary.csv").set_index("group")
    el = {"el_regulatory": float(perf["el_reg"].sum() + dfl["el_reg"].sum()),
          "ifrs9_provisions": float(s.loc["IFRS 9 total", "ecl"]), "cecl_provisions": float(s.loc["CECL (lifetime all, discounted)", "ecl"])}
    el["shortfall_vs_ifrs9"] = el["el_regulatory"] - el["ifrs9_provisions"]

    log.step("C. Portfolio loss distribution in the one-factor model")
    rho = I["regulatory_rho"]
    w = dict(ead=perf["ead"].to_numpy(), lgd=perf["lgd_irb"].to_numpy(), pd_=perf["pd_irb"].to_numpy())
    z_star = N.ppf(1 - I["confidence"])
    L_star = float(portfolio_loss(z_star, rho=rho, **w)[0])
    el_perf = float(perf["el_reg"].sum())
    k_perf = float(perf["capital"].sum())
    zg = np.linspace(-6, 6, 2401)
    Lg = portfolio_loss(zg, rho=rho, **w)                 # decreasing in z: a bad economy is z < 0
    # expected loss by quadrature: E[L(Z)] must equal sum EAD x LGD x PD
    EL_quad = float(np.trapezoid(Lg * N.pdf(zg), zg))
    rng = np.random.default_rng(CFG["compute"]["seed"])
    mc = []
    for n in (1_000, 10_000, 100_000, I["monte_carlo_draws"]):
        Z = rng.standard_normal(n)
        L = np.interp(Z, zg, Lg)                           # L(z) is smooth and monotone: interpolate
        q = float(np.quantile(L, I["confidence"]))
        mc.append({"draws": n, "mean_loss": float(L.mean()), "q999": q, "q999_rel_error": q / L_star - 1,
                   "mean_rel_error": float(L.mean()) / el_perf - 1})
    mc = pd.DataFrame(mc)
    mc.to_csv(OUT / "loss_distribution_mc.csv", index=False)
    dist = pd.DataFrame({"z": zg, "loss": Lg, "density_z": N.pdf(zg)})
    dist.to_csv(OUT / "loss_distribution_grid.csv", index=False)
    log.info(f"99.9% loss L(z*) = {L_star:,.0f};  sum(K + EL) = {k_perf + el_perf:,.0f};  "
             f"E[L] by quadrature {EL_quad:,.0f} vs sum EL {el_perf:,.0f}")
    log.info(mc.round(6).to_string(index=False))

    log.step("Manual examples")
    hand = pd.DataFrame([{"name": n, "pd": p, "lgd": l, "rho": rho} for n, p, l in
                         [("SYNTHETIC A: prime", 0.002, 0.15), ("SYNTHETIC B: average", 0.01, 0.25),
                          ("SYNTHETIC C: weak", 0.05, 0.35)]])
    hand["z_quantile"] = N.ppf(I["confidence"])
    hand["worst_case_pd"] = v.ppf(I["confidence"], hand["pd"], rho)
    hand["k"] = irb_k(hand["pd"], hand["lgd"], rho)
    hand["risk_weight"] = 12.5 * hand["k"]
    hand.to_csv(OUT / "irb_hand_examples.csv", index=False)
    real = perf[perf["loan_id"].isin(["F12Q40419884", "F05Q10024404", "F05Q10002661"])][
        ["loan_id", "prev_default", "ead", "est_current_ltv", "pd_pit", "pd_ttc", "pd_irb", "lgd_best",
         "lgd_downturn", "lgd_irb", "k", "capital", "rwa", "el_reg"]]
    real.to_csv(OUT / "irb_manual_examples.csv", index=False)
    log.info(hand.round(6).to_string(index=False))
    log.info(real.round(6).to_string(index=False))

    run = {"reporting_date": rep, "reconciliation_phase3b": recon, "ttc": ttc, "downturn": dt,
           "rho_estimated": rho_hat, "rho_info": info, "el_vs_provisions": el,
           "loss_distribution": {"z_star": z_star, "L_star": L_star, "sum_K": k_perf, "sum_EL": el_perf,
                                 "EL_quadrature": EL_quad, "ead_performing": float(perf["ead"].sum())},
           "ead_total": float(ead_total)}
    (OUT / "capital_run.json").write_text(json.dumps(run, indent=2, default=float))
    log.info(json.dumps(el, indent=1))
    log.done()


if __name__ == "__main__":
    main()
