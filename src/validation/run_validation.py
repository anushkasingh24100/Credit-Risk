"""Phase 8: SR 11-7-style validation runner (outcomes analysis, benchmarking, monitoring).

SR 11-7 asks for three things: conceptual soundness, ongoing monitoring, and outcomes analysis
(backtesting and benchmarking against alternatives). This runner computes the quantitative
evidence; reports/model_validation.md assesses it and keeps the findings register.

  PD    discrimination by year (logit vs XGBoost), calibration by year with the ordinary and the
        correlation-adjusted (Vasicek) binomial test and a traffic light, population stability
        (PSI) from development to the 2019 book, annual re-estimation of the calibration shift
        (E6), a previously-defaulted flag tested out of time (E5c), and a lateness-decay
        challenger for the projection's reset-to-current assumption (E4b)
  LGD   a two-stage (cure x severity) challenger to the fractional logit (P4)
  Vasicek  PIT test of 2000-2019 national default rates; would IRB have covered 2009?
  Portfolio  an independent-defaults benchmark for the loss distribution
  Stress  the Dec 2007 replay (from src/portfolio/stress_testing.py), with the decay challenger

Run:  python -m src.validation.run_validation     (~4 minutes; writes data/outputs/phase8/validation_*)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from src.config import CFG, path
from src.models import ecl
from src.models import lgd_model as lm
from src.models import pd_model as pm
from src.models.pd_model import split_by_loan
from src.portfolio import loss_engine as le
from src.portfolio import stress_testing as st
from src.utils import Log, ensure_dir
from src.validation import model_validation as mv

OUT = path("outputs") / "phase8"
OUT3, OUT3B, OUT5, OUT7 = (path("outputs") / p for p in ("phase3", "phase3b", "phase5", "phase7"))
PROC = path("processed")
V, E, S = CFG["validation"], CFG["ecl"], CFG["stress"]


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def expit(z):
    return 1 / (1 + np.exp(-np.asarray(z, float)))


# --- PD ------------------------------------------------------------------------------------------

def pd_by_year(sc: pd.DataFrame, delta: float, rho_est: float) -> pd.DataFrame:
    rows = []
    for (part, yr), g in sc.groupby(["part", "snap_year"]):
        y = g["default_12m"].to_numpy()
        p = g["p_cal"].to_numpy()
        d, n, ph = int(y.sum()), len(y), float(p.mean())
        up0, lo0 = mv.vasicek_pvalues(d, n, ph, 0.0)
        upe, loe = mv.vasicek_pvalues(d, n, ph, rho_est)
        upr, lor = mv.vasicek_pvalues(d, n, ph, CFG["irb"]["regulatory_rho"])
        rows.append({"part": part, "snap_year": yr, "n": n, "defaults": d, "observed": d / n, "predicted": ph,
                     "auc_logit": mv.auc(y, g["p_logit"]), "auc_xgb": mv.auc(y, g["p_xgb"]), "ks_logit": mv.ks(y, g["p_logit"]),
                     "p_upper_binomial": up0, "p_lower_binomial": lo0, "p_upper_vasicek_est": upe, "p_lower_vasicek_est": loe,
                     "p_upper_vasicek_reg": upr, "zone_binomial": mv.traffic_light(up0),
                     "zone_vasicek_est": mv.traffic_light(upe), "zone_vasicek_reg": mv.traffic_light(upr),
                     "over_prediction_zone_vasicek_est": mv.traffic_light(loe)})
    return pd.DataFrame(rows)


def psi_table(sc: pd.DataFrame) -> pd.DataFrame:
    ref = sc[sc["part"].eq("test") & sc["snap_year"].le(2010)]
    cur = sc[sc["snap_year"].eq(E["reporting_date"] // 100)]
    cols = {"p_logit": "PD score", "fico": "FICO", "est_current_ltv": "current LTV", "dti": "DTI",
            "loan_age": "loan age", "ur_state_chg_12m": "unemployment change", "hpi_state_chg_12m": "house-price change"}
    rows = []
    for c, lab in cols.items():
        a, b = ref[c].dropna(), cur[c].dropna()
        rows.append({"variable": lab, "column": c, "psi": mv.psi(a, b, V["psi_bins"]), "mean_development": a.mean(),
                     "mean_2019": b.mean(), "n_development": len(a), "n_2019": len(b)})
    t = pd.DataFrame(rows)
    t["status"] = pd.cut(t["psi"], [-np.inf, 0.10, 0.25, np.inf], labels=["stable", "some shift", "major shift"])
    return t


def shift_by_year(sc: pd.DataFrame, delta: float) -> pd.DataFrame:
    """E6: the calibration shift re-estimated each year on the out-of-time book."""
    oot = sc[sc["part"].eq("out_of_time")]
    rows = []
    for yr, g in oot.groupby("snap_year"):
        d, se = mv.offset_shift(logit(g["p_logit"]), g["default_12m"])
        rows.append({"snap_year": yr, "n": len(g), "observed": g["default_12m"].mean(), "shift": d, "se": se,
                     "shift_minus_approved": d - delta, "odds_vs_approved": float(np.exp(d - delta)),
                     "trigger": abs(d - delta) > 2 * se and abs(d - delta) > np.log(1.25)})
    return pd.DataFrame(rows)


def reperforming(beta_pd, delta, beta_lgd, log) -> tuple[pd.DataFrame, dict]:
    """E5(c): previously-defaulted, re-performing loans at each December. The flag is a shift
    in the log-odds on top of the PD model (an offset model), fitted on the early years and
    tested on the later ones against the approved x1.33 overlay."""
    rows, data = [], []
    for rep in V["reperforming_snapshots"]:
        f = PROC / f"reporting_snapshot_{rep}.parquet"
        if not f.exists():
            log.info(f"  {rep}: snapshot missing (run src.data.reporting_snapshot) - skipped")
            continue
        _, rp, _ = ecl.load_previously_defaulted(rep, beta_lgd)
        rp = rp.assign(z=logit(ecl.calibrated_pd(rp, beta_pd, delta)), year=rep // 100)
        data.append(rp[["loan_id", "year", "z", "default_12m"]])
    d = pd.concat(data, ignore_index=True)
    a, b = V["reperforming_fit_years"]
    fit = d[d["year"].between(a, b)]
    g, se = mv.offset_shift(fit["z"], fit["default_12m"])
    overlay = 299 / 224.9                                                   # E5(a), from the Phase 3b backtest
    for yr, x in d.groupby("year"):
        p0 = expit(x["z"])
        rows.append({"year": yr, "window": "fit" if a <= yr <= b else "test", "n": len(x), "observed": int(x["default_12m"].sum()),
                     "model": p0.sum(), "overlay_x1.33": np.minimum(p0 * overlay, 1).sum(),
                     "flag": expit(x["z"] + g).sum()})
    t = pd.DataFrame(rows)
    return t, {"flag_shift": g, "flag_se": se, "flag_odds": float(np.exp(g)), "overlay": overlay, "fit_years": [a, b]}


def decay(beta_pd, delta, log) -> tuple[pd.DataFrame, dict]:
    """E4(b): how much of a loan's lateness log-odds survives into the next projection years.
    Year 2 of a loan in book t is scored with its actual Dec t+1 inputs, lateness reset (the
    projection's assumption), plus l x (its Dec t lateness log-odds); year 3 uses l^2."""
    years = range(V["decay_fit_years"][0], V["decay_test_years"][1] + 3)
    books = {}
    for t in years:
        b, _ = ecl.load_portfolio(t * 100 + 12)
        if b.empty:
            continue
        reset = b.assign(dlq=0, times_30dpd_12m=0, in_forbearance=False)
        books[t] = pd.DataFrame({"loan_id": b["loan_id"].to_numpy(), "y": b["default_12m"].to_numpy(),
                                 "z_actual": logit(ecl.calibrated_pd(b, beta_pd, delta)),
                                 "z_reset": logit(ecl.calibrated_pd(reset, beta_pd, delta)),
                                 "z_late": st.lateness_logit(b, beta_pd)})
    pairs = []
    for t in books:
        for h in (1, 2):
            if t + h in books:
                m = books[t + h].merge(books[t][["loan_id", "z_late"]].rename(columns={"z_late": "z_late0"}), on="loan_id")
                pairs.append(m.assign(book=t, horizon=h + 1))
    P = pd.concat(pairs, ignore_index=True)
    f0, f1 = V["decay_fit_years"]
    fit = P[P["book"].between(f0, f1) & P["horizon"].eq(2)]
    lam, se = mv.decay_mle(fit["z_reset"], fit["z_late0"], fit["y"])
    P["p_reset"] = expit(P["z_reset"])
    P["p_decay"] = expit(P["z_reset"] + lam ** (P["horizon"] - 1) * P["z_late0"])
    P["p_actual"] = expit(P["z_actual"])
    P["late0"] = P["z_late0"].abs() > 1e-9
    t0, t1 = V["decay_test_years"]
    P["window"] = np.where(P["book"].between(f0, f1), "fit", np.where(P["book"].between(t0, t1), "test", "other"))
    P = P[P["window"].ne("other") & (P["book"] + P["horizon"] <= 2019 + 1)]   # outcomes stop before 2020 for horizon 2;
    P = P[~((P["horizon"] == 3) & (P["book"] + 2 > 2018))]                   # horizon 3 outcomes up to 2019 only
    t = (P.groupby(["window", "horizon", "late0"])
         .agg(n=("y", "size"), observed=("y", "mean"), reset=("p_reset", "mean"), decay=("p_decay", "mean"),
              model_on_actual_inputs=("p_actual", "mean")).reset_index())
    ll = {w: {k: mv._bernoulli_ll(logit(P.loc[P["window"].eq(w), c]), P.loc[P["window"].eq(w), "y"])
              for k, c in (("reset", "p_reset"), ("decay", "p_decay"))} for w in ("fit", "test")}
    log.info(f"  decay l = {lam:.3f} (se {se:.3f}); log-likelihood fit {ll['fit']}, test {ll['test']}")
    return t, {"lambda": lam, "se": se, "loglik": ll}


# --- LGD -----------------------------------------------------------------------------------------

def two_stage_lgd(log) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """P4: LGD = P(loss > 0) x E[LGD | loss > 0], each stage on the Phase 3 inputs and split."""
    l = lm.load()
    l = l[l[lm.REQUIRED].notna().all(axis=1)].reset_index(drop=True)
    dev = l["sample"].eq("development").to_numpy()
    test = dev & split_by_loan(l["loan_id"], 0.30)
    l["part"] = np.select([dev & ~test, test, l["sample"].eq("out_of_time")], ["train", "test", "out_of_time"], "unused")
    X = lm.design(l)
    beta = pd.read_csv(OUT3 / "lgd_coefficients.csv").set_index("term")["coef"]
    l["lgd_frac"] = lm.predict_lgd(beta, X)
    tr = l["part"].eq("train").to_numpy()
    pos = (l["target"] > 0).to_numpy()
    s1 = sm.GLM(pos[tr].astype(float), X[tr], family=sm.families.Binomial()).fit()
    s2 = lm.fit_fractional_logit(X[tr & pos], l.loc[tr & pos, "target"])
    l["p_loss"] = s1.predict(X)
    l["severity"] = s2.predict(X)
    l["lgd_two_stage"] = l["p_loss"] * l["severity"]
    sets = {"train": l["part"].eq("train"), "test": l["part"].eq("test"),
            f"out_of_time_to_{lm.RESOLVED_UP_TO}": l["part"].eq("out_of_time") & l["default_year"].le(lm.RESOLVED_UP_TO)}
    rows = []
    for name, m in sets.items():
        y = l.loc[m, "target"].to_numpy()
        for mod in ("lgd_frac", "lgd_two_stage"):
            q = np.clip(l.loc[m, mod].to_numpy(), 1e-9, 1 - 1e-9)
            rows.append({"set": name, "model": "fractional logit (primary)" if mod == "lgd_frac" else "two-stage challenger",
                         **mv.regression(y, q), "quasi_loglik_per_obs": float(np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))),
                         "auc_loss_vs_cure": mv.auc(y > 0, q)})
        rows.append({"set": name, "model": "stage 1 only: P(loss > 0)", "n": int(m.sum()),
                     "mean_actual": float(pos[m.to_numpy()].mean()), "mean_predicted": float(l.loc[m, "p_loss"].mean()),
                     "auc_loss_vs_cure": mv.auc(pos[m.to_numpy()], l.loc[m, "p_loss"])})
    perf = pd.DataFrame(rows)
    te = l[sets["test"]]
    band = pd.qcut(te["lgd_frac"].rank(method="first"), 10, labels=False) + 1
    cal = te.groupby(band).agg(n=("target", "size"), observed=("target", "mean"), fractional=("lgd_frac", "mean"),
                               two_stage=("lgd_two_stage", "mean"), observed_loss_share=("target", lambda x: (x > 0).mean()),
                               predicted_loss_share=("p_loss", "mean")).reset_index(names="band")
    coefs = pd.DataFrame({"stage1_p_loss": s1.params, "stage1_p": s1.pvalues, "stage2_severity": s2.params,
                          "stage2_p": s2.pvalues, "primary": beta})
    log.info(perf[["set", "model", "mae", "rmse", "r2", "auc_loss_vs_cure"]].round(4).to_string(index=False))
    return perf, cal, {"coefficients": coefs.reset_index(names="term").to_dict("records")}


# --- Vasicek and portfolio -----------------------------------------------------------------------

def vasicek_outcomes() -> tuple[pd.DataFrame, dict]:
    from src.models import capital as cap
    from src.models import vasicek as v
    s = cap.national().loc[slice(*CFG["irb"]["rho_estimation_years"])]
    fit = v.fit_binomial_mle(s["n_default"], s["n_at_risk"])
    res, rows = {}, []
    for label, rho in (("estimated", fit.rho), ("regulatory", CFG["irb"]["regulatory_rho"])):
        r = mv.pit_test(s["default_rate"], fit.pd, rho)
        res[label] = {k: v_ for k, v_ in r.items() if k != "u"} | {
            "rho": rho, "q999": float(v.ppf(0.999, fit.pd, rho)), "worst_rate": float(s["default_rate"].max()),
            "return_period_worst": float(v.return_period(float(s["default_rate"].max()), fit.pd, rho))}
        rows.append(pd.DataFrame({"year": s.index, "default_rate": s["default_rate"].to_numpy(), "u": r["u"], "rho": label}))
    res["pd"] = fit.pd
    return pd.concat(rows), res


def independent_benchmark(log) -> dict:
    """Spec: independent vs Vasicek vs copula. With no correlation the loss is a sum of independent
    Bernoullis: mean EL, variance sum (EAD LGD)^2 PD (1 - PD)."""
    b = le.load_book()
    b = b.assign(pd=b["pd_irb"], lgd=b["lgd_irb"])
    w = (b["ead"] * b["lgd"]).to_numpy()
    p = b["pd"].to_numpy()
    el, sd = float(w @ p), float(np.sqrt((w ** 2) @ (p * (1 - p))))
    sim = le.simulate_loan_level(b, {r: 0.0 for r in le.REGIONS}, None, 20_000, 250, CFG["compute"]["seed"] + 40)
    var_mc, es_mc = le.var_es(sim["loss"], 0.999)
    run7 = json.loads((OUT7 / "loss_engine_run.json").read_text())
    pr = run7["precision"]
    out = {"EL": el, "sd": sd, "VaR999_normal": el + stats.norm.ppf(0.999) * sd, "VaR999_mc_20k": var_mc, "ES999_mc_20k": es_mc,
           "VaR999_one_factor": pr["One factor, rho 0.15 (the IRB model)"]["VaR99.9"],
           "VaR999_regions": pr["Primary: regions, rho 0.15, TTC PD, downturn LGD"]["VaR99.9"]}
    log.info(f"  independent defaults: EL {el / 1e6:.2f}M, sd {sd / 1e6:.2f}M, VaR99.9 {var_mc / 1e6:.2f}M (MC) vs "
             f"{out['VaR999_one_factor'] / 1e6:.2f}M one factor")
    return out


# --- Stress backtest with the decay challenger -----------------------------------------------------

def stress_decay(beta_pd, delta, beta_lgd, lam) -> pd.DataFrame:
    """The Dec 2007 replay again, with lateness decaying at rate l instead of being reset."""
    hist = st.state_history()
    _, long_run = ecl.scenarios()
    rep = S["backtest_book"]
    y0 = rep // 100
    sc = pd.read_parquet(OUT3 / "pd_scored.parquet", columns=["loan_id", "part"])
    ids = set(sc.loc[sc["part"].eq("test"), "loan_id"])
    port, _ = ecl.load_portfolio(rep)
    port = port[port["loan_id"].isin(ids)].reset_index(drop=True)
    U, H = st.scenario_paths(port["state"], "severe", hist, long_run, 3, years=[y0 + 1, y0 + 2, y0 + 3])
    res = st.run_scenario(port, beta_pd, delta, beta_lgd, U, H, 3, 0.0)
    zl = st.lateness_logit(port, beta_pd)
    pdk = pd.DataFrame(res["pd"], columns=[0, 1, 2])
    rows = []
    for k in range(3):
        snap, _ = ecl.load_portfolio((y0 + k) * 100 + 12)
        snap = snap[snap["loan_id"].isin(set(port["loan_id"]))]
        m = port["loan_id"].isin(set(snap["loan_id"])).to_numpy()
        p = pdk[k].to_numpy()[m]
        pdec = p if k == 0 else expit(logit(p) + lam ** k * zl[m])
        rows.append({"year": y0 + 1 + k, "observed": float(snap["default_12m"].mean()), "reset": float(p.mean()),
                     "decay": float(pdec.mean())})
    return pd.DataFrame(rows)


def ecl_decay_impact(beta_pd, delta, beta_lgd, lam) -> tuple[pd.DataFrame, dict]:
    """Phase 3b's scenario-weighted IFRS 9 ECL on the 2019 book, recomputed with lateness decaying
    (year k >= 2 keeps lam^(k-1) of the loan's year-1 lateness log-odds) instead of being reset.
    Without decay it must reproduce the stored Phase 3b figures."""
    port, _, _, _ = st.load_book(E["reporting_date"])
    stored = pd.read_parquet(OUT3B / "ecl_loans.parquet", columns=["loan_id", "stage", "ecl_12m", "ecl_life", "ifrs9_ecl"])
    if not (stored["loan_id"].to_numpy() == port["loan_id"].to_numpy()).all():
        raise ValueError("loan order differs from Phase 3b")
    scen, long_run = ecl.scenarios()
    ny = int(min(E["max_years"], np.ceil(port["remaining_months"].max() / 12)))
    zl = st.lateness_logit(port, beta_pd)
    w = E["scenario_weights"]
    acc = {m: {"ecl_12m": np.zeros(len(port)), "ecl_life": np.zeros(len(port))} for m in ("reset", "decay")}
    for name, wt in w.items():
        ur, hp = ecl.path_for(scen, name, long_run, ny)
        p = ecl.project(port, beta_pd, delta, beta_lgd, ur, hp, ny)
        for mode in ("reset", "decay"):
            pk = p["pd"]
            if mode == "decay":
                fade = lam ** np.arange(ny)[None, :] * zl[:, None]
                fade[:, 0] = 0.0                                                  # year 1 already uses the actual record
                pk = expit(logit(pk) + fade)
            r = ecl.ecl_paths(pk, p["lgd"], p["ead"], p["df"], E["prepayment_rate"], p["alive"])
            acc[mode]["ecl_12m"] += wt * r["ecl_12m"]
            acc[mode]["ecl_life"] += wt * r["ecl_life"]
    rows = []
    for mode in ("reset", "decay"):
        ifrs9 = np.where(stored["stage"].eq(2), acc[mode]["ecl_life"], acc[mode]["ecl_12m"])
        for stg in (1, 2):
            m = stored["stage"].eq(stg).to_numpy()
            rows.append({"projection": mode, "stage": stg, "loans": int(m.sum()), "ifrs9_ecl": float(ifrs9[m].sum()),
                         "lifetime_ecl": float(acc[mode]["ecl_life"][m].sum())})
    t = pd.DataFrame(rows)
    recon = float(np.max(np.abs(np.where(stored["stage"].eq(2), acc["reset"]["ecl_life"], acc["reset"]["ecl_12m"]) - stored["ifrs9_ecl"])))
    return t, {"reconciliation_max_abs_diff": recon}


# --- Run -------------------------------------------------------------------------------------------

def main():
    log = Log("Phase 8: model validation (SR 11-7 style evidence)")
    ensure_dir(OUT)
    beta_pd = pd.read_csv(OUT3 / "pd_logit_coefficients.csv").set_index("term")["coef"]
    beta_lgd = pd.read_csv(OUT3 / "lgd_coefficients.csv").set_index("term")["coef"]
    delta = json.loads((OUT3B / "pd_calibration.json").read_text())["delta"]
    rho_est = json.loads((OUT5 / "capital_run.json").read_text())["rho_estimated"]
    run = {"delta": delta, "rho_estimated": rho_est}

    log.step("PD: discrimination and calibration by year (ordinary and correlation-adjusted tests)")
    sc = pd.read_parquet(OUT3 / "pd_scored.parquet")
    sc["p_cal"] = expit(logit(sc["p_logit"]) + delta * (sc["vintage"] >= E["calibration"]["segment_min_vintage"]))
    yr = pd_by_year(sc, delta, rho_est)
    pre = yr[yr["part"].eq("test") & yr["snap_year"].le(2019)]                 # pre-COVID years of the test split
    rho_res = mv.residual_rho(pre["observed"], pre["predicted"])
    run["rho_residual"] = rho_res
    pv = [mv.vasicek_pvalues(r.defaults, r.n, r.predicted, rho_res) for r in yr.itertuples()]
    yr["p_upper_vasicek_residual"] = [a for a, _ in pv]
    yr["p_lower_vasicek_residual"] = [b for _, b in pv]
    yr["zone_vasicek_residual"] = [mv.traffic_light(a) for a, _ in pv]
    yr["over_prediction_zone_vasicek_residual"] = [mv.traffic_light(b) for _, b in pv]
    log.info(f"residual rho after the PD model (test split, 2005-2019): {rho_res:.4f}")
    yr.to_csv(OUT / "validation_pd_by_year.csv", index=False)
    log.info(yr[["part", "snap_year", "observed", "predicted", "auc_logit", "auc_xgb", "zone_binomial", "zone_vasicek_est", "zone_vasicek_residual"]]
             .round(4).to_string(index=False))

    log.step("PD: population stability, development -> 2019")
    ps = psi_table(sc)
    ps.to_csv(OUT / "validation_psi.csv", index=False)
    log.info(ps.round(4).to_string(index=False))

    log.step("E6: the calibration shift re-estimated each year")
    sh = shift_by_year(sc, delta)
    sh.to_csv(OUT / "validation_calibration_shift.csv", index=False)
    log.info(sh.round(4).to_string(index=False))
    del sc

    log.step("E5(c): a previously-defaulted flag, fitted early and tested late")
    rp, run["reperforming"] = reperforming(beta_pd, delta, beta_lgd, log)
    rp.to_csv(OUT / "validation_reperforming.csv", index=False)
    log.info(rp.round(2).to_string(index=False) + f"\n  flag: {run['reperforming']}")

    log.step("E4(b): lateness decay challenger")
    dc, run["decay"] = decay(beta_pd, delta, log)
    dc.to_csv(OUT / "validation_decay.csv", index=False)
    log.info(dc.round(5).to_string(index=False))
    sd = stress_decay(beta_pd, delta, beta_lgd, run["decay"]["lambda"])
    sd.to_csv(OUT / "validation_stress_backtest_decay.csv", index=False)
    log.info("2007 replay with decay:\n" + sd.round(4).to_string(index=False))

    ei, run["ecl_decay_reconciliation"] = ecl_decay_impact(beta_pd, delta, beta_lgd, run["decay"]["lambda"])
    ei.to_csv(OUT / "validation_ecl_decay_impact.csv", index=False)
    log.info("IFRS 9 ECL on the 2019 book, reset vs decay:\n" + ei.round(0).to_string(index=False)
             + f"\n  reset reproduces Phase 3b to {run['ecl_decay_reconciliation']['reconciliation_max_abs_diff']:.2e}")

    log.step("P4: two-stage LGD challenger")
    perf, cal, run["two_stage"] = two_stage_lgd(log)
    perf.to_csv(OUT / "validation_lgd_challenger.csv", index=False)
    cal.to_csv(OUT / "validation_lgd_challenger_bands.csv", index=False)

    log.step("Vasicek: PIT test of 2000-2019 national default rates")
    pit, run["vasicek"] = vasicek_outcomes()
    pit.to_csv(OUT / "validation_vasicek_pit.csv", index=False)
    log.info(json.dumps(run["vasicek"], indent=1, default=float))

    log.step("Portfolio: independent-defaults benchmark")
    run["independent"] = independent_benchmark(log)

    (OUT / "validation_run.json").write_text(json.dumps(run, indent=2, default=float))
    log.done()


if __name__ == "__main__":
    main()
