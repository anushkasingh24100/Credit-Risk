"""Tests for the Phase 3b ECL engine.

Synthetic inputs here are labelled and hand-sized: they exist to test the arithmetic.
The reconciliation tests at the end check the real outputs add up; they skip, saying so,
if `python -m src.models.ecl` has not been run.
"""
import json

import numpy as np
import pandas as pd
import pytest

from src.config import CFG, path
from src.models import ecl

OUT = path("outputs") / "phase3b"

# SYNTHETIC hand example (also used in notebook 03b): two borrowers, 3-year life, 10% prepayment
HAND = {
    "pd": np.array([[0.02, 0.03, 0.04], [0.10, 0.08, 0.06]]),
    "lgd": np.array([[0.20, 0.25, 0.30], [0.40, 0.40, 0.40]]),
    "ead": np.array([[100_000.0, 95_000.0, 90_000.0], [50_000.0, 48_000.0, 46_000.0]]),
    "rate": np.array([6.0, 12.0]),
    "prepay": 0.10,
}


def hand_ecl(pd_, lgd, ead, rate, c):
    """The same ECL written as a plain loop, year by year, for one borrower."""
    s, out12, life = 1.0, None, 0.0
    for k in range(len(pd_)):
        m = s * pd_[k]                                      # default in year k+1, seen today
        df = (1 + rate / 1200) ** -(12 * (k + 1) - 6)       # discount from mid-year
        e = m * lgd[k] * ead[k] * df
        out12 = e if k == 0 else out12
        life += e
        s *= (1 - pd_[k]) * (1 - c)                         # still here: no default, no prepayment
    return out12, life


def test_hand_example_matches_engine():
    df = ecl.discount_factors(HAND["rate"], 3)
    r = ecl.ecl_paths(HAND["pd"], HAND["lgd"], HAND["ead"], df, HAND["prepay"])
    for i in range(2):
        e12, life = hand_ecl(HAND["pd"][i], HAND["lgd"][i], HAND["ead"][i], HAND["rate"][i], HAND["prepay"])
        assert r["ecl_12m"][i] == pytest.approx(e12)
        assert r["ecl_life"][i] == pytest.approx(life)
    # borrower A year 1 by hand: 0.02 x 0.20 x 100,000 x 1.005^-6 = 400 x 0.970518 = 388.21
    assert r["ecl_12m"][0] == pytest.approx(400 * 1.005 ** -6)
    assert r["ecl_12m"][0] == pytest.approx(388.21, abs=0.01)


def test_survival_and_marginal_pd():
    pd_ = np.full((1, 3), 0.10)
    r = ecl.ecl_paths(pd_, np.ones((1, 3)), np.ones((1, 3)), np.ones((1, 3)), 0.20)
    # S1 = 0.9 x 0.8 = 0.72, S2 = 0.5184; marginal = 0.10, 0.072, 0.05184
    assert np.allclose(r["survival"][0], [0.72, 0.5184, 0.373248])
    assert np.allclose(r["marginal"][0], [0.10, 0.072, 0.05184])
    assert r["pd_life"][0] == pytest.approx(0.22384)
    assert np.all(np.diff(r["survival"][0]) < 0)


def test_reconciliation_identities():
    rng = np.random.default_rng(0)
    n, t = 50, 10
    pd_, lgd = rng.uniform(0, 0.2, (n, t)), rng.uniform(0, 1, (n, t))
    ead, rate = rng.uniform(1e4, 5e5, (n, t)), rng.uniform(2, 8, n)
    alive = np.arange(t)[None, :] < rng.integers(1, t + 1, n)[:, None]
    r = ecl.ecl_paths(pd_, lgd, ead, ecl.discount_factors(rate, t), 0.15, alive)
    assert np.allclose(r["ecl_life"], r["ecl_year"].sum(axis=1))          # lifetime = sum of years
    assert np.allclose(r["ecl_12m"], r["ecl_year"][:, 0])                 # 12-month = year 1
    assert np.all(r["ecl_life"] >= r["ecl_12m"] - 1e-12)                  # lifetime >= 12-month
    assert np.all(r["ecl_year"] >= 0)
    assert np.all(r["ecl_year"][~alive] == 0)                             # nothing after maturity
    assert np.all(r["pd_life"] <= 1) and np.all(r["loss_life"] >= r["ecl_life"])   # discounting only lowers
    zero = ecl.ecl_paths(np.zeros((n, t)), lgd, ead, ecl.discount_factors(rate, t), 0.15)
    assert np.all(zero["ecl_life"] == 0)                                  # PD 0 -> ECL 0


def test_scenario_weighting_is_linear_in_ecl_not_in_inputs():
    """Probability-weighted ECL = sum_s w_s ECL_s, which differs from the ECL of the average scenario."""
    lgd, ead, df = np.full((1, 2), 0.5), np.full((1, 2), 100.0), np.ones((1, 2))
    good = ecl.ecl_paths(np.full((1, 2), 0.01), lgd, ead, df, 0.0)["ecl_life"][0]
    bad = ecl.ecl_paths(np.full((1, 2), 0.20), lgd, ead, df, 0.0)["ecl_life"][0]
    weighted = 0.8 * good + 0.2 * bad
    avg_inputs = ecl.ecl_paths(np.full((1, 2), 0.8 * 0.01 + 0.2 * 0.20), lgd, ead, df, 0.0)["ecl_life"][0]
    assert weighted == pytest.approx(0.8 * good + 0.2 * bad)
    assert weighted != pytest.approx(avg_inputs)


def test_discount_factors_by_hand():
    df = ecl.discount_factors(np.array([12.0]), 2)
    assert df[0, 0] == pytest.approx(1.01 ** -6) and df[0, 1] == pytest.approx(1.01 ** -18)


def test_calibrate_intercept_hits_the_target_and_keeps_ranking():
    """SYNTHETIC: PDs twice too high; the shift must bring the mean to the observed rate."""
    rng = np.random.default_rng(1)
    true = rng.uniform(0.001, 0.02, 100_000)
    y = rng.random(true.size) < true
    p = np.clip(2 * true, 0, 0.99)
    d = ecl.calibrate_intercept(p, y)
    after = ecl.expit(ecl.logit(p) + d)
    assert after.mean() == pytest.approx(y.mean(), rel=1e-6)
    assert d < 0
    assert (np.argsort(after) == np.argsort(p)).all()                     # ranking unchanged
    assert ecl.calibrate_intercept(after, y) == pytest.approx(0.0, abs=1e-6)


def test_path_for_uses_scenario_then_long_run():
    scen = pd.DataFrame({"scenario": ["down"] * 2, "year": [1, 2], "ur_chg": [2.0, 3.0], "hpi_chg": [-0.1, -0.05]})
    ur, hp = ecl.path_for(scen, "down", {"ur_chg": 0.0, "hpi_chg": 0.03}, 4)
    assert ur.tolist() == [2.0, 3.0, 0.0, 0.0] and hp.tolist() == [-0.1, -0.05, 0.03, 0.03]


def test_staging_rules_and_priority():
    port = pd.DataFrame({"prev_default": [False, False, False, True, False, False],
                         "dlq": [0, 1, 0, 0, 0, 0], "in_forbearance": [False, False, True, False, False, False],
                         "ever_modified": [False, False, False, False, True, False]})
    pd12 = np.array([0.002, 0.05, 0.002, 0.002, 0.002, 0.020])
    pd0 = np.array([0.002, 0.002, 0.002, 0.002, 0.002, 0.005])
    st, why = ecl.stage(port, pd12, pd0)
    assert st.tolist() == [1, 2, 2, 2, 2, 2]
    assert why.tolist() == ["", "30+ days late", "in forbearance", "previously defaulted, re-performing",
                            "modified", "PD increase"]
    # PD doubled but by under 0.5 pp: not significant
    st2, _ = ecl.stage(port.iloc[[0]], np.array([0.004]), np.array([0.002]))
    assert st2.tolist() == [1]


# --- Reconciliation of the real run -------------------------------------------------

def _need(f):
    if not (OUT / f).exists():
        pytest.skip(f"{f} not built yet: run python -m src.models.ecl first")
    return OUT / f


def test_portfolio_ecl_reconciles():
    s = pd.read_csv(_need("ecl_summary.csv")).set_index("group")
    loans = pd.read_parquet(_need("ecl_loans.parquet"))
    s3 = pd.read_parquet(_need("ecl_stage3.parquet"))
    w = CFG["ecl"]["scenario_weights"]
    # stage totals add to the IFRS 9 total, and each stage total is the sum of its loans
    stages = s.loc[["Stage 1 (12-month ECL)", "Stage 2 (lifetime ECL)", "Stage 3 (LGD x EAD)"], "ecl"]
    assert stages.sum() == pytest.approx(s.loc["IFRS 9 total", "ecl"])
    assert loans["ifrs9_ecl"].sum() + s3["ecl"].sum() == pytest.approx(s.loc["IFRS 9 total", "ecl"])
    # Stage 1 carries 12-month ECL, Stage 2 lifetime
    st1, st2 = loans["stage"].eq(1), loans["stage"].eq(2)
    assert np.allclose(loans.loc[st1, "ifrs9_ecl"], loans.loc[st1, "ecl_12m"])
    assert np.allclose(loans.loc[st2, "ifrs9_ecl"], loans.loc[st2, "ecl_life"])
    # probability weighting, loan by loan
    for h in ("12m", "life"):
        assert np.allclose(loans[f"ecl_{h}"], sum(wt * loans[f"ecl_{h}_{k}"] for k, wt in w.items()))
    assert (loans["ecl_life"] >= loans["ecl_12m"] - 1e-9).all() and (loans["ecl_12m"] >= 0).all()
    assert loans["pd12"].between(0, 1).all() and s3["lgd_hat"].dropna().between(0, 1).all()


def test_manual_paths_rebuild_lifetime_ecl():
    m = pd.read_csv(_need("ecl_manual_paths.csv"))
    loans = pd.read_parquet(_need("ecl_loans.parquet")).set_index("loan_id")
    m["rebuilt"] = m["marginal_pd"] * m["lgd"] * m["ead"] * m["discount_factor"]
    assert np.allclose(m["rebuilt"], m["ecl"])
    for lid, g in m.groupby("loan_id"):
        assert g["ecl"].sum() == pytest.approx(loans.loc[lid, "ecl_life_base"], rel=1e-9)
        assert g["ecl"].iloc[0] == pytest.approx(loans.loc[lid, "ecl_12m_base"], rel=1e-9)
        # survival: next year's starting survival = this year's x (1 - PD)(1 - prepayment)
        s = g["survival_start"].to_numpy()
        assert np.allclose(s[1:], s[:-1] * (1 - g["pd"].to_numpy()[:-1]) * (1 - CFG["ecl"]["prepayment_rate"]))


def test_calibration_output_hits_fit_window():
    c = json.loads(_need("pd_calibration.json").read_text())
    assert c["fit"]["after"] == pytest.approx(c["fit"]["observed"], rel=1e-6)
