"""Phase 8: stress testing and validation statistics.

Synthetic data (labelled) checks each new statistic against a known answer; the real-output
tests reconcile what src/portfolio/stress_testing.py and src/validation/run_validation.py wrote."""
import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.config import CFG, path
from src.models import ecl
from src.portfolio import stress_testing as st
from src.validation import model_validation as mv

OUT8 = path("outputs") / "phase8"
N = stats.norm


# --- Validation statistics (SYNTHETIC) ---------------------------------------------------------

def test_vasicek_pvalues_reduce_to_binomial_and_widen():
    n, p = 5000, 0.01
    up0, lo0 = mv.vasicek_pvalues(70, n, p, 0.0)
    assert up0 == pytest.approx(stats.binom.sf(69, n, p)) and lo0 == pytest.approx(stats.binom.cdf(70, n, p))
    assert mv.vasicek_pvalues(70, n, p, 1e-10)[0] == pytest.approx(up0, rel=1e-4)     # continuity at rho -> 0
    up, lo = mv.vasicek_pvalues(70, n, p, 0.05)
    assert up > 10 * up0                                                               # correlation widens the band
    up_next, _ = mv.vasicek_pvalues(71, n, p, 0.05)
    assert up_next + lo == pytest.approx(1, abs=1e-9)                                  # P(D >= 71) + P(D <= 70) = 1


def test_vasicek_pvalue_matches_simulation():
    rng = np.random.default_rng(1)
    n, p, rho, T = 1000, 0.02, 0.10, 200_000
    z = rng.standard_normal(T)
    D = rng.binomial(n, N.cdf((N.ppf(p) - np.sqrt(rho) * z) / np.sqrt(1 - rho)))
    for d in (30, 45, 60):
        emp = (D >= d).mean()
        assert mv.vasicek_pvalues(d, n, p, rho)[0] == pytest.approx(emp, abs=4 * np.sqrt(emp * (1 - emp) / T) + 1e-4)


def test_traffic_light():
    assert mv.traffic_light(0.2) == "green" and mv.traffic_light(0.05) == "green"
    assert mv.traffic_light(0.01) == "yellow" and mv.traffic_light(0.001) == "yellow"
    assert mv.traffic_light(0.0005) == "red"


def test_offset_shift_recovers_known_shift():
    rng = np.random.default_rng(2)
    z = rng.normal(-4, 1, 200_000)
    y = rng.random(z.size) < 1 / (1 + np.exp(-(z + 0.5)))
    g, se = mv.offset_shift(z, y)
    assert abs(g - 0.5) < 4 * se
    assert (1 / (1 + np.exp(-(z + g)))).sum() == pytest.approx(y.sum(), rel=1e-9)     # MLE balances the defaults
    assert g == pytest.approx(ecl.calibrate_intercept(1 / (1 + np.exp(-z)), y), abs=1e-6)


def test_decay_mle_recovers_lambda():
    rng = np.random.default_rng(3)
    n = 300_000
    zb = rng.normal(-5, 0.7, n)
    zl = np.where(rng.random(n) < 0.05, rng.choice([1.5, 3.4], n), 0.0)              # 5% "late" loans
    y = rng.random(n) < 1 / (1 + np.exp(-(zb + 0.4 * zl)))
    lam, se = mv.decay_mle(zb, zl, y)
    assert abs(lam - 0.4) < 4 * se and se < 0.05


def test_pit_uniform_under_the_model_and_not_otherwise():
    rng = np.random.default_rng(4)
    pd_, rho = 0.01, 0.05
    good = N.cdf((N.ppf(pd_) - np.sqrt(rho) * rng.standard_normal(3000)) / np.sqrt(1 - rho))
    assert mv.pit_test(good, pd_, rho)["ks_p"] > 0.01
    bad = N.cdf((N.ppf(pd_) - np.sqrt(0.20) * rng.standard_normal(3000)) / np.sqrt(1 - 0.20))
    r = mv.pit_test(bad, pd_, rho)
    assert r["ks_p"] < 1e-6 and r["years_above_q999"] > 3                             # too many extreme years


# --- Stress machinery ----------------------------------------------------------------------------

@pytest.fixture(scope="module")
def hist():
    return st.state_history()


def test_scenario_paths(hist):
    _, long_run = ecl.scenarios()
    states = pd.Series(["CA", "OH", "ZZ"])                                         # ZZ: no macro series -> national
    U0, H0 = st.scenario_paths(states, "baseline", hist, long_run, 3)
    assert np.allclose(U0, long_run["ur_chg"]) and np.allclose(H0, long_run["hpi_chg"])
    Uk, Hk = st.scenario_paths(states, "severe", hist, long_run, 3, k=0.0)
    assert np.allclose(Uk, U0) and np.allclose(Hk, H0)
    Ua, Ha = st.scenario_paths(states, "adverse", hist, long_run, 3)
    nat = ecl.national_history().loc[CFG["stress"]["crisis_years"]]
    assert np.allclose(Ua, nat["ur_chg"].to_numpy()[None, :]) and np.allclose(Ha, nat["hpi_chg"].to_numpy()[None, :])
    Us, Hs = st.scenario_paths(states, "severe", hist, long_run, 3)
    assert np.allclose(Hs[2], nat["hpi_chg"]) and Hs[0, 0] < Hs[1, 0] - 0.05            # California fell far more than Ohio
    assert Hs[0, 0] == pytest.approx(hist.loc[("CA", 2008), "hpi_chg"])
    _, Hbig = st.scenario_paths(states, "severe", hist, long_run, 3, k=10)
    assert Hbig.min() >= st.HPI_FLOOR


def test_project_defaults_reproduce_phase3b_and_paths_broadcast():
    port, beta_pd, delta, beta_lgd = st.load_book(CFG["ecl"]["reporting_date"])
    port = port.iloc[:3000].reset_index(drop=True)
    stored = pd.read_parquet(path("outputs") / "phase3b" / "ecl_loans.parquet",
                             columns=["loan_id", "ecl_12m_base", "ecl_life_base"]).iloc[:3000]
    assert (stored["loan_id"].to_numpy() == port["loan_id"].to_numpy()).all()
    scen, long_run = ecl.scenarios()
    ny = int(min(CFG["ecl"]["max_years"], np.ceil(port["remaining_months"].max() / 12)))
    ny = max(ny, 30)
    ur, hp = ecl.path_for(scen, "base", long_run, ny)
    p = ecl.project(port, beta_pd, delta, beta_lgd, ur, hp, ny)
    r = ecl.ecl_paths(p["pd"], p["lgd"], p["ead"], p["df"], CFG["ecl"]["prepayment_rate"], p["alive"])
    assert np.allclose(r["ecl_12m"], stored["ecl_12m_base"], rtol=1e-9)
    assert np.allclose(r["ecl_life"], stored["ecl_life_base"], rtol=1e-9)
    p2 = ecl.project(port, beta_pd, delta, beta_lgd, np.tile(ur, (len(port), 1)), np.tile(hp, (len(port), 1)), ny)
    assert np.allclose(p2["pd"], p["pd"]) and np.allclose(p2["lgd"], p["lgd"])
    p0 = ecl.project(port, beta_pd, delta, beta_lgd, ur, hp, ny, pd_lag=0)
    assert np.allclose(p0["lgd"], p["lgd"]) and not np.allclose(p0["pd"][:, 0], p["pd"][:, 0])


def test_lateness_logit_is_zero_for_current_loans():
    port, beta_pd, _, _ = st.load_book(CFG["ecl"]["reporting_date"])
    zl = st.lateness_logit(port, beta_pd)
    current = (port["dlq"].eq(0) & port["times_30dpd_12m"].eq(0) & ~port["in_forbearance"].astype(bool)).to_numpy()
    assert np.allclose(zl[current], 0)
    assert (zl[~current & (port["dlq"] >= 1).to_numpy()] > 1).all()                     # 30+ days late: odds x4 or more


def test_factor_replay_is_vasicek_on_a_static_book():
    """SYNTHETIC: one region, two loans, fixed LGD, no prepayment."""
    book = pd.DataFrame({"region": ["West", "West"], "pd": [0.01, 0.03], "lgd": [0.2, 0.4], "ead": [100.0, 50.0]})
    rho = {r: 0.05 for r in st.REGIONS}
    f = pd.DataFrame({r: [-2.0, -1.0] for r in st.REGIONS}, index=[2009, 2010])
    out = st.factor_replay(book, rho, f, None, 0.0)
    p1 = N.cdf((N.ppf(book["pd"]) + np.sqrt(0.05) * 2.0) / np.sqrt(0.95))
    p2 = N.cdf((N.ppf(book["pd"]) + np.sqrt(0.05) * 1.0) / np.sqrt(0.95))
    l1 = (p1 * book["lgd"] * book["ead"]).sum()
    l2 = ((1 - p1) * p2 * book["lgd"] * book["ead"]).sum()
    assert out["loss"].tolist() == pytest.approx([l1, l2]) and out["cumulative_loss"].iloc[-1] == pytest.approx(l1 + l2)


# --- Real outputs ------------------------------------------------------------------------------

def test_stress_outputs_reconcile():
    run = json.loads((OUT8 / "stress_run.json").read_text())
    L = run["loss_3y"]
    assert L["baseline"] < L["adverse"] < L["severe"] < L["severe_calibrated"]
    assert L["adverse"] < L["adverse_calibrated"]
    for s, v in run["loss_by_year"].items():
        assert sum(v) == pytest.approx(L[s], rel=1e-12)
    assert run["national_rows_max_diff"] < 1e-12
    res = pd.read_csv(OUT8 / "stress_results.csv")
    assert (res["lgd_of_defaults"].between(0, 1)).all() and (res["default_rate"] >= 0).all()
    base = res[res["scenario"].eq("baseline") & res["pd_lag"].eq(1) & res["prepay"].eq(CFG["ecl"]["prepayment_rate"])]
    assert base["loss"].sum() == pytest.approx(L["baseline"], rel=1e-12)
    # the lagged model's year-1 PD is the same in every scenario (the calibrated ones scale it on purpose)
    y1 = res[res["year"].eq(1) & res["pd_lag"].eq(1) & ~res["scenario"].str.endswith("calibrated")]
    assert np.allclose(y1["mean_pd"], y1["mean_pd"].iloc[0])
    rev = run["reverse"]
    curve = pd.DataFrame(rev["macro_curve"])
    assert np.all(np.diff(curve["loss_3y"]) > 0)                                       # worse shocks, larger losses
    assert curve["loss_3y"].iloc[0] == pytest.approx(L["baseline"], rel=0.02)           # k = 0 is the baseline (prepay differs)
    k = rev["macro_k"]
    lo, hi = curve.loc[curve["k"] <= k, "loss_3y"].max(), curve.loc[curve["k"] >= k, "loss_3y"].min()
    assert lo <= rev["target"] <= hi
    assert rev["factor_regulatory"]["y"] > rev["factor_economic"]["y"]                 # the regulatory model breaks first
    bt = pd.read_csv(OUT8 / "stress_backtest_2007.csv")
    assert bt["model_on_actual_inputs"].iloc[0] == pytest.approx(bt["projected_pd"].iloc[0])  # year 1: same inputs
    assert (bt["projected_with_actual_lateness"].iloc[1:] > bt["projected_pd"].iloc[1:]).all()
    b = run["backtest"]
    pre = pd.DataFrame(b["prepayment"])
    assert np.allclose(pre["default_rate"], bt["observed_default_rate"], atol=1e-12)    # two routes to the same count
    seq = pd.read_csv(OUT8 / "stress_factor_replay_2008_2010.csv")
    t = seq.groupby("variant")["loss"].sum()
    assert t["regulatory: TTC PD, rho 0.15, downturn LGD"] > t["TTC PD, estimated rho_r, downturn LGD"] > t["TTC PD, estimated rho_r, linked LGD"]


def test_validation_outputs_reconcile():
    run = json.loads((OUT8 / "validation_run.json").read_text())
    yr = pd.read_csv(OUT8 / "validation_pd_by_year.csv")
    zones = {"green", "yellow", "red"}
    assert set(yr["zone_binomial"]) <= zones and set(yr["zone_vasicek_est"]) <= zones
    tail = yr["p_upper_binomial"] < 0.05                     # correlation widens the tails (near the centre the
    assert (yr["p_upper_vasicek_est"] > yr["p_upper_binomial"])[tail].all()   # skewed mixture can sit below the binomial)
    assert (yr["p_upper_vasicek_residual"] > yr["p_upper_binomial"])[tail].all()
    assert 0 < run["rho_residual"] < run["rho_estimated"]
    assert ((yr["zone_vasicek_est"] == "red") <= (yr["zone_binomial"] == "red")).all()  # adjusting never makes it stricter
    psi = pd.read_csv(OUT8 / "validation_psi.csv")
    assert (psi["psi"] >= 0).all()
    rp = pd.read_csv(OUT8 / "validation_reperforming.csv")
    fit = rp[rp["window"].eq("fit")]
    assert fit["flag"].sum() == pytest.approx(fit["observed"].sum(), rel=1e-6)          # the flag balances its fit years
    assert 0 <= run["decay"]["lambda"] <= 1.5
    lg = pd.read_csv(OUT8 / "validation_lgd_challenger.csv")
    assert lg["r2"].dropna().between(-1, 1).all()
    ind = run["independent"]
    assert ind["VaR999_mc_20k"] < ind["VaR999_regions"] < ind["VaR999_one_factor"]
    assert ind["VaR999_normal"] == pytest.approx(ind["VaR999_mc_20k"], rel=0.05)
    pit = pd.read_csv(OUT8 / "validation_vasicek_pit.csv")
    assert pit["u"].between(0, 1).all()
    assert run["vasicek"]["regulatory"]["q999"] > run["vasicek"]["estimated"]["q999"]


def test_residual_rho_recovers_known_value():
    """SYNTHETIC: years whose default rates scatter around a known predicted PD with rho 0.004."""
    rng = np.random.default_rng(5)
    pd_t = rng.uniform(0.003, 0.03, 4000)
    obs = N.cdf((N.ppf(pd_t) - np.sqrt(0.004) * rng.standard_normal(pd_t.size)) / np.sqrt(1 - 0.004))
    assert mv.residual_rho(obs, pd_t) == pytest.approx(0.004, rel=0.08)
