"""Tests for the Phase 3 PD, LGD and EAD models and the shared metrics.

Data here is SYNTHETIC and labelled as such: hand-built rows with answers worked out
by hand, or simulated draws from a KNOWN model (to check the fitting code recovers it).
Nothing here is used to fit or report a real model.

The last two tests re-do the documented manual examples (real loans picked by the
model scripts) by plain arithmetic, so the hand calculation in the docs is checked
against the code. They skip, saying so, if the Phase 3 outputs have not been built.
"""
import numpy as np
import pandas as pd
import pytest

from src.config import path
from src.models import ead_model as em
from src.models import lgd_model as lm
from src.models import pd_model as pm
from src.validation import model_validation as mv

OUT = path("outputs") / "phase3"


# --- PD ------------------------------------------------------------------------

def synthetic_pd_rows():
    """Three synthetic loans that exercise every cap and hinge."""
    return pd.DataFrame({
        "fico": [500.0, 700.0, 850.0], "est_current_ltv": [50.0, 130.0, 250.0],
        "dti": [30.0, np.nan, 45.0], "dti_missing": [0, 1, 0], "loan_age": [12, 60, 300],
        "rate_spread": [0.5, -5.0, 0.0], "orig_upb": [100_000.0, 200_000.0, 50_000.0],
        "ur_state_chg_12m": [0.5, 15.0, -1.0], "hpi_state_chg_12m": [0.05, -0.5, 0.0],
        "dlq": [0, 1, 3], "times_30dpd_12m": [0, 2, 5], "in_forbearance": [0, 0, 1],
        "ever_modified": [0, 1, 0], "occupancy": ["P", "I", "S"], "loan_purpose": ["P", "C", "N"],
        "property_type": ["SF", "CO", "MH"], "n_borrowers": [2, 1, 1],
        "first_time_buyer": ["N", "Y", "N"], "is_harp": [False, True, False],
    })


def test_logit_design_caps_and_hinges():
    X = pm.logit_design(synthetic_pd_rows())
    assert list(X.columns) == pm.LOGIT_TERMS
    assert X["fico"].tolist() == [580, 700, 820]                       # capped 580-820
    assert X["ltv_cur"].tolist() == [50, 130, 200]                     # capped at 200
    assert X["ltv_cur_h80"].tolist() == [0, 50, 120]                   # max(LTV - 80, 0)
    assert X["ltv_cur_h120"].tolist() == [0, 10, 80]                   # max(LTV - 120, 0)
    assert X["dti"].tolist() == [30, 0, 45] and X["dti_missing"].tolist() == [0, 1, 0]
    assert X["loan_age"].tolist() == [12, 60, 240] and X["loan_age_h36"].tolist() == [0, 24, 204]
    assert X["rate_spread"].tolist() == [0.5, -3, 0]
    assert X["ur_chg_12m"].tolist() == [0.5, 10, -1]
    assert np.allclose(X["hpi_chg_12m"], [0.05, -0.3, 0.0])
    assert X["dlq_30"].tolist() == [0, 1, 0] and X["dlq_90_forborne"].tolist() == [0, 0, 1]
    assert X["late12_2_3"].tolist() == [0, 1, 0] and X["late12_4p"].tolist() == [0, 0, 1]
    assert X["single_borrower"].tolist() == [0, 1, 1] and X["is_harp"].tolist() == [0, 1, 0]


def test_predict_pd_is_the_logistic_formula_and_stays_in_0_1():
    X = pd.DataFrame({"const": [1.0, 1.0, 1.0, 1.0], "x": [0.0, 2.0, -800.0, 800.0]})
    beta = pd.Series({"const": -1.0, "x": 0.5})
    p = pm.predict_pd(beta, X)
    assert p[0] == pytest.approx(1 / (1 + np.exp(1.0)))               # z = -1
    assert p[1] == pytest.approx(0.5)                                   # z = -1 + 1 = 0
    assert np.all((p >= 0) & (p <= 1)) and not np.isnan(p).any()       # extreme z: no overflow NaN


def test_fit_logit_recovers_known_coefficients():
    """SYNTHETIC: draws from a known logistic model; the fit must land close to the truth."""
    rng = np.random.default_rng(0)
    n = 200_000
    X = pd.DataFrame({"const": 1.0, "a": rng.normal(size=n), "b": rng.binomial(1, 0.3, n).astype(float)})
    true = pd.Series({"const": -2.0, "a": 1.0, "b": -0.5})
    y = rng.random(n) < pm.predict_pd(true, X)
    est = pm.fit_logit(X, y).params
    assert np.allclose(est, true, atol=0.05)


def test_split_by_loan_is_deterministic_and_keeps_a_loan_together():
    ids = pd.Series([f"L{i}" for i in range(20_000)])
    a, b = pm.split_by_loan(ids, 0.30), pm.split_by_loan(ids, 0.30)
    assert (a == b).all()
    assert 0.28 < a.mean() < 0.32
    rows = pd.Series(["L5", "L5", "L5", "L7", "L7"])                   # several snapshots per loan
    s = pm.split_by_loan(rows, 0.30)
    assert len(set(s[:3])) == 1 and len(set(s[3:])) == 1
    assert not (pm.split_by_loan(ids, 0.15, salt="val") == a).all()   # a different salt, a different split


# --- LGD -----------------------------------------------------------------------

def test_economic_lgd_hand_values():
    # 20% accounting loss, recovered 12 months later at 12% a year: 1 - 0.8 / 1.01^12
    assert lm.economic_lgd(0.2, 12, 12.0) == pytest.approx(1 - 0.8 / 1.01 ** 12)
    assert lm.economic_lgd(0.2, 12, 12.0) == pytest.approx(0.29004, abs=1e-5)
    assert lm.economic_lgd(0.2, 0, 12.0) == pytest.approx(0.2)        # no delay, no discount
    assert lm.economic_lgd(0.0, 24, 6.0) == 0.0                       # a cure stays 0


def test_predict_lgd_strictly_inside_0_1():
    X = pd.DataFrame({"const": 1.0, "x": [-30.0, 0.0, 30.0]})
    p = lm.predict_lgd(pd.Series({"const": 0.0, "x": 1.0}), X)
    assert np.all((p > 0) & (p < 1)) and p[1] == pytest.approx(0.5)


def test_fractional_logit_recovers_known_mean_coefficients():
    """SYNTHETIC: fractions drawn from a Beta whose mean follows a known logistic curve."""
    rng = np.random.default_rng(1)
    n = 50_000
    X = pd.DataFrame({"const": 1.0, "a": rng.normal(size=n)})
    mu = lm.predict_lgd(pd.Series({"const": -0.5, "a": 0.8}), X)
    y = rng.beta(mu * 5, (1 - mu) * 5)                                 # mean mu, spread from precision 5
    est = lm.fit_fractional_logit(X, y).params
    assert est["const"] == pytest.approx(-0.5, abs=0.03) and est["a"] == pytest.approx(0.8, abs=0.03)


# --- EAD -----------------------------------------------------------------------

def test_ead_is_balance_floored_at_zero():
    assert em.ead([-5.0, 0.0, 100.0]).tolist() == [0.0, 0.0, 100.0]


def test_annuity_payment_and_balance_hand_values():
    # 100,000 over 360 months at 6%: the textbook payment 599.55
    assert em.scheduled_payment(100_000, 6.0, 360) == pytest.approx(599.55, abs=0.01)
    # after 12 payments: 100000*1.005^12 - 599.55*(1.005^12 - 1)/0.005 = 98,772.00
    assert em.scheduled_balance(100_000, 6.0, 360, 12) == pytest.approx(98_772.00, abs=0.5)
    # zero rate: equal principal slices
    assert em.scheduled_payment(1_200, 0.0, 12) == pytest.approx(100.0)
    assert em.scheduled_balance(1_200, 0.0, 12, 3) == pytest.approx(900.0)


def test_scheduled_balance_edge_cases():
    out = em.scheduled_balance([1_000.0, 1_000.0, 1_000.0], [6.0, 6.0, 6.0], [0, 5, 360], [12, 12, 0])
    assert out[0] == 1_000.0                    # past maturity: no schedule, balance due as is
    assert out[1] == pytest.approx(0.0, abs=1e-6)   # 5 payments left, 12 asked: paid off, not negative
    assert out[2] == pytest.approx(1_000.0)    # 0 payments: unchanged
    assert np.all(out >= 0)


# --- Metrics -------------------------------------------------------------------

def test_auc_gini_ks_by_hand():
    y = [0, 0, 1, 1]
    p = [0.10, 0.40, 0.35, 0.80]
    # 4 (defaulter, non-defaulter) pairs; defaulter ranked higher in 3 of them -> 0.75
    assert mv.auc(y, p) == pytest.approx(0.75)
    assert mv.gini(y, p) == pytest.approx(0.5)
    # at score 0.40: all non-defaulters at or below (1.0), half the defaulters (0.5) -> gap 0.5
    assert mv.ks(y, p) == pytest.approx(0.5)
    assert mv.brier([0, 1], [0.2, 0.6]) == pytest.approx((0.04 + 0.16) / 2)


def test_psi_zero_for_same_distribution_and_positive_after_a_shift():
    rng = np.random.default_rng(2)
    e = rng.normal(size=50_000)
    assert mv.psi(e, e) == pytest.approx(0.0, abs=1e-12)
    assert mv.psi(e, e + 0.5) > 0.10


def test_calibration_table_accounts_for_every_row():
    rng = np.random.default_rng(3)
    p = rng.uniform(0.01, 0.2, 5_000)
    y = rng.random(5_000) < p
    t = mv.calibration_table(y, p, bins=10)
    assert t["n"].sum() == 5_000 and t["defaults"].sum() == y.sum()
    assert t["predicted"].is_monotonic_increasing


# --- Manual reconstructions (real loans, documented by hand) -------------------

def _need(f):
    if not (OUT / f).exists():
        pytest.skip(f"{f} not built yet: run the Phase 3 model scripts first")
    return pd.read_csv(OUT / f)


def test_pd_manual_examples_rebuild_by_hand():
    ex, co = _need("pd_manual_examples.csv"), _need("pd_logit_coefficients.csv")
    beta = dict(zip(co["term"], co["coef"]))
    for _, r in ex.iterrows():
        z = sum(b * r[k] for k, b in beta.items())                    # b0 + b1 x1 + ... term by term
        assert 1 / (1 + np.exp(-z)) == pytest.approx(r["p_logit"], rel=1e-5)


def test_lgd_manual_examples_rebuild_by_hand():
    ex, co = _need("lgd_manual_examples.csv"), _need("lgd_coefficients.csv")
    beta = dict(zip(co["term"], co["coef"]))
    for _, r in ex.iterrows():
        z = sum(b * r[k] for k, b in beta.items())
        assert 1 / (1 + np.exp(-z)) == pytest.approx(r["lgd_hat"], rel=1e-6)
