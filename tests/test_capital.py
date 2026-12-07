"""Tests for Phase 5: Vasicek boundaries, Basel IRB capital, the portfolio loss
distribution and its Monte Carlo convergence.

Synthetic inputs are labelled and exist only to test the mathematics. The reconciliation
tests at the end check the real outputs and skip, saying so, if
`python -m src.models.capital` has not been run.
"""
import json

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

from src.config import CFG, path
from src.models import capital as cap
from src.models import vasicek as v

N = stats.norm
OUT = path("outputs") / "phase5"


# --- Vasicek boundaries ------------------------------------------------------------------

def test_vasicek_boundaries_in_rho():
    pd_ = 0.02
    # rho -> 0: every year has the same default rate, the PD (full diversification)
    assert v.ppf(0.999, pd_, 1e-10) == pytest.approx(pd_, rel=1e-3)
    assert v.ppf(0.001, pd_, 1e-10) == pytest.approx(pd_, rel=1e-3)
    # rho -> 1: all borrowers default together or not at all: the rate is 0 or 1
    assert v.ppf(0.999, pd_, 0.99999) > 0.999        # in the worst 0.1% of years, everyone defaults
    assert v.ppf(0.5, pd_, 0.99999) < 1e-6           # in a typical year, nobody does
    # quantiles inside [0, 1] and increasing in the confidence level
    qs = v.ppf(np.array([0.01, 0.5, 0.9, 0.99, 0.999]), pd_, 0.15)
    assert np.all((qs > 0) & (qs < 1)) and np.all(np.diff(qs) > 0)


def test_vasicek_boundaries_in_pd():
    assert v.ppf(0.999, 1e-12, 0.15) < 1e-6          # nobody risky: tail near 0
    assert v.ppf(0.999, 1 - 1e-12, 0.15) > 1 - 1e-6  # everyone defaults anyway


def test_conditional_pd_averages_to_pd_and_falls_with_z():
    pd_, rho = 0.01, 0.15
    z = np.linspace(-6, 6, 1001)
    p = v.conditional_pd(pd_, rho, z)
    assert np.all(np.diff(p) < 0)                    # a better economy (higher z) lowers PD
    avg, _ = integrate.quad(lambda x: v.conditional_pd(pd_, rho, x) * N.pdf(x), -10, 10)
    assert avg == pytest.approx(pd_, rel=1e-8)       # law of total probability: E[p(Z)] = PD


def test_large_pool_converges_to_vasicek():
    """SYNTHETIC Monte Carlo: n identical loans, many years. The finite-pool default rate
    has binomial noise on top of p(Z); its 99% quantile approaches the Vasicek quantile
    as n grows (the large-homogeneous-pool limit)."""
    pd_, rho, T = 0.02, 0.15, 200_000
    rng = np.random.default_rng(11)
    p = v.conditional_pd(pd_, rho, rng.standard_normal(T))
    target = v.ppf(0.99, pd_, rho)
    err = {n: abs(np.quantile(rng.binomial(n, p) / n, 0.99) / target - 1) for n in (50, 500, 50_000)}
    assert err[50_000] < err[500] < err[50] and err[50_000] < 0.01


# --- Basel IRB ---------------------------------------------------------------------------

def test_irb_k_by_hand():
    pd_, lgd, rho = 0.01, 0.25, 0.15
    worst = N.cdf((N.ppf(pd_) + np.sqrt(rho) * N.ppf(0.999)) / np.sqrt(1 - rho))
    assert worst == pytest.approx(0.110265, abs=1e-6)
    assert cap.irb_k(pd_, lgd, rho) == pytest.approx(lgd * (worst - pd_))
    assert cap.irb_k(pd_, lgd, rho) == pytest.approx(0.025066, abs=1e-6)
    assert 12.5 * cap.irb_k(pd_, lgd, rho) == pytest.approx(0.313327, abs=1e-6)     # risk weight 31.3%


def test_irb_k_properties():
    p = np.linspace(1e-4, 1 - 1e-4, 500)
    k = cap.irb_k(p, 0.3, 0.15)
    assert np.all(k >= 0)                                          # unexpected loss is never negative
    assert cap.irb_k(1 - 1e-12, 0.3, 0.15) < 1e-6                  # certain default: all loss is expected
    assert cap.irb_k(0.01, 0.6, 0.15) == pytest.approx(2 * cap.irb_k(0.01, 0.3, 0.15))   # linear in LGD
    assert cap.irb_k(0.01, 0.3, 0.24) > cap.irb_k(0.01, 0.3, 0.15) > cap.irb_k(0.01, 0.3, 0.05)
    assert np.all(cap.irb_k_defaulted([0.2, 0.1], [0.1, 0.3]) == [0.1, 0.0])


def test_scale_odds():
    p = np.array([0.001, 0.01, 0.2, 0.9])
    s = cap.scale_odds(p, 2.25)
    assert np.allclose(s / (1 - s), 2.25 * p / (1 - p))
    assert np.all(np.argsort(s) == np.argsort(p)) and np.all(s < 1)
    assert np.allclose(cap.scale_odds(p, 1.0), p)


def test_portfolio_loss_identities():
    """SYNTHETIC heterogeneous portfolio: the 99.9% loss of the one-factor model equals
    the sum of loan-level IRB capital plus expected loss (portfolio invariance), and the
    mean loss equals sum EAD x LGD x PD."""
    rng = np.random.default_rng(3)
    n, rho = 400, 0.15
    ead, lgd, pd_ = rng.uniform(5e4, 5e5, n), rng.uniform(0.05, 0.6, n), rng.uniform(1e-4, 0.2, n)
    z_star = N.ppf(0.001)
    L_star = cap.portfolio_loss(z_star, ead, lgd, pd_, rho)[0]
    assert L_star == pytest.approx(np.sum(ead * (cap.irb_k(pd_, lgd, rho) + lgd * pd_)), rel=1e-12)
    z = np.linspace(-8, 8, 4001)
    L = cap.portfolio_loss(z, ead, lgd, pd_, rho)
    assert np.all(np.diff(L) < 0)                                  # loss falls as the economy improves
    assert np.trapezoid(L * N.pdf(z), z) == pytest.approx(np.sum(ead * lgd * pd_), rel=1e-6)


def test_monte_carlo_quantile_converges():
    """SYNTHETIC: the Monte Carlo 99.9% loss approaches the analytic one; the error at 10^6
    draws is within ~3 standard errors of the order-statistic."""
    rng = np.random.default_rng(5)
    ead, lgd, pd_ = np.full(10, 1e5), np.full(10, 0.25), np.linspace(0.002, 0.05, 10)
    z = np.linspace(-7, 7, 2801)
    Lg = cap.portfolio_loss(z, ead, lgd, pd_, 0.15)
    exact = cap.portfolio_loss(N.ppf(0.001), ead, lgd, pd_, 0.15)[0]
    errs = []
    for n in (10_000, 1_000_000):
        L = np.interp(rng.standard_normal(n), z, Lg)
        errs.append(abs(np.quantile(L, 0.999) / exact - 1))
    assert errs[1] < errs[0] or errs[1] < 0.005
    assert errs[1] < 0.01


# --- Reconciliation of the real run ------------------------------------------------------

def _need(f):
    if not (OUT / f).exists():
        pytest.skip(f"{f} not built yet: run python -m src.models.capital first")
    return OUT / f


def test_book_reconciles_with_phase3b():
    run = json.loads(_need("capital_run.json").read_text())
    r = run["reconciliation_phase3b"]
    assert r["unmatched"] == 0 and r["loans_phase5"] == r["loans_phase3b"] and r["max_abs_pd_diff"] < 1e-12


def test_capital_outputs_reconcile():
    loans = pd.read_parquet(_need("irb_loans.parquet"))
    dfl = pd.read_parquet(_need("irb_defaulted.parquet"))
    var = pd.read_csv(_need("irb_capital_variants.csv"))
    run = json.loads(_need("capital_run.json").read_text())
    I = CFG["irb"]
    prim = var.iloc[0]
    assert prim["capital"] == pytest.approx(loans["capital"].sum() + dfl["capital"].sum(), rel=1e-10)
    assert np.allclose(var["rwa"], 12.5 * var["capital"])
    assert (loans["pd_irb"] >= I["pd_floor"]).all() and (loans["lgd_irb"] >= I["lgd_floor"]).all()
    assert loans["pd_irb"].between(0, 1).all() and loans["lgd_irb"].between(0, 1).all()
    assert np.allclose(loans["capital"], cap.irb_k(loans["pd_irb"], loans["lgd_irb"], I["regulatory_rho"]) * loans["ead"])
    assert (loans["k"] >= 0).all() and (dfl["k"] >= 0).all()
    assert (loans["lgd_downturn"] >= loans["lgd_best"] - 1e-12).all()        # a downturn never lowers LGD here
    ld = run["loss_distribution"]
    assert ld["L_star"] == pytest.approx(ld["sum_K"] + ld["sum_EL"], rel=1e-10)
    assert ld["EL_quadrature"] == pytest.approx(ld["sum_EL"], rel=1e-6)


def test_monte_carlo_on_real_book():
    mc = pd.read_csv(_need("loss_distribution_mc.csv"))
    assert abs(mc["q999_rel_error"].iloc[-1]) < 0.01 and abs(mc["mean_rel_error"].iloc[-1]) < 0.002


def test_rho_estimates_are_valid():
    f = pd.read_csv(_need("rho_estimates.csv"))
    assert f["rho"].between(0, 1).all() and f["pd"].between(0, 1).all()
    us = f[(f["group"] == "US")]
    # the three estimators agree to within a few points on the same data
    for _, g in us.groupby(["definition", "window"]):
        assert g["rho"].max() - g["rho"].min() < 0.03
