"""Tests for Phase 6: correlation matrices, Cholesky, the Gaussian copula's properties, the
regional factor model and the portfolio loss under regional factors.

Synthetic inputs are labelled and exist only to test the mathematics. The tests at the end
check the real outputs and skip, saying so, if `python -m src.models.copula` has not run.
"""
import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.config import CFG, path
from src.models import capital as cap
from src.models import copula as cp
from src.models import vasicek as v

N = stats.norm
OUT = path("outputs") / "phase6"
OUT5 = path("outputs") / "phase5"

# SYNTHETIC 4x4 correlation matrix used by several tests
S4 = np.array([[1.0, 0.6, 0.3, 0.5],
               [0.6, 1.0, 0.4, 0.2],
               [0.3, 0.4, 1.0, 0.7],
               [0.5, 0.2, 0.7, 1.0]])
BAD = np.array([[1.0, 0.9, -0.9],          # SYNTHETIC: each entry is legal, the matrix is not:
                [0.9, 1.0, 0.9],           # if A~B and B~C strongly, A and C cannot be
                [-0.9, 0.9, 1.0]])         # strongly opposite. Negative eigenvalue.


# --- Correlation matrices and Cholesky -----------------------------------------------------

def test_correlation_matrix_checks():
    assert cp.is_correlation_matrix(S4)
    assert cp.check_correlation(S4)["positive_definite"]
    asym = S4.copy(); asym[0, 1] = 0.61
    assert not cp.is_correlation_matrix(asym)
    diag = S4.copy(); diag[2, 2] = 1.1
    assert not cp.is_correlation_matrix(diag)
    c = cp.check_correlation(BAD)
    assert c["symmetric"] and c["unit_diagonal"] and c["entries_in_[-1,1]"]
    assert c["min_eigenvalue"] < 0 and not cp.is_correlation_matrix(BAD)


def test_cholesky_reconstructs_and_rejects():
    L = cp.cholesky(S4)
    assert np.allclose(L, np.tril(L)) and np.all(np.diag(L) > 0)
    assert np.allclose(L @ L.T, S4, atol=1e-14)
    r = 0.6                                        # 2x2 by hand: L = [[1, 0], [r, sqrt(1 - r^2)]]
    assert np.allclose(cp.cholesky([[1, r], [r, 1]]), [[1, 0], [r, 0.8]])
    with pytest.raises(ValueError):
        cp.cholesky(BAD)                            # not positive definite
    with pytest.raises(ValueError):
        cp.cholesky([[1, 0.5], [0.4, 1]])           # not symmetric
    with pytest.raises(ValueError):
        cp.cholesky(np.ones((3, 3)))                # singular (perfect correlation): repair or treat as one factor


def test_nearest_correlation_repairs():
    R = cp.nearest_correlation(BAD)
    c = cp.check_correlation(R)
    assert c["positive_definite"] and c["symmetric"] and c["unit_diagonal"]
    assert np.linalg.norm(R - BAD) < 1.0           # a nearby matrix, not an arbitrary one
    assert np.allclose(cp.nearest_correlation(S4), S4, atol=1e-7)   # a valid matrix is left alone
    assert np.allclose(cp.nearest_correlation(R), R, atol=1e-6)     # idempotent


# --- Gaussian copula properties ---------------------------------------------------------------

def test_simulated_factors_reproduce_sigma():
    Y = cp.sample_factors(S4, 400_000, np.random.default_rng(1))
    assert np.abs(np.corrcoef(Y.T) - S4).max() < 0.01
    assert np.abs(Y.mean(axis=0)).max() < 0.01 and np.abs(Y.std(axis=0) - 1).max() < 0.01


def test_copula_margins_uniform_and_rank_correlations():
    U = cp.sample_copula(S4, 200_000, np.random.default_rng(2))
    assert U.min() > 0 and U.max() < 1
    for j in range(4):
        assert stats.kstest(U[:, j], "uniform").pvalue > 0.001
    r = S4[0, 1]
    tau = stats.kendalltau(U[:20_000, 0], U[:20_000, 1]).statistic
    rs = stats.spearmanr(U[:, 0], U[:, 1]).statistic
    assert tau == pytest.approx(cp.kendall_tau(r), abs=0.01)      # 2/pi arcsin r
    assert rs == pytest.approx(cp.spearman_rho(r), abs=0.01)      # 6/pi arcsin(r/2)


def test_joint_default_probability_and_default_correlation():
    p1, p2, r = 0.02, 0.05, 0.3
    assert cp.joint_default_prob(p1, p2, 0.0) == pytest.approx(p1 * p2, rel=1e-12)
    # Monte Carlo of the latent variables
    rng = np.random.default_rng(3)
    X = cp.sample_factors([[1, r], [r, 1]], 2_000_000, rng)
    D = X < N.ppf([p1, p2])
    assert D[:, 0].mean() == pytest.approx(p1, rel=0.02) and D[:, 1].mean() == pytest.approx(p2, rel=0.02)
    assert (D[:, 0] & D[:, 1]).mean() == pytest.approx(cp.joint_default_prob(p1, p2, r), rel=0.03)
    assert np.corrcoef(D.T)[0, 1] == pytest.approx(cp.default_correlation(p1, p2, r), rel=0.05)
    # same-PD case agrees with the Phase 5 Vasicek function; default correlation << asset correlation
    assert cp.default_correlation(0.01, 0.01, 0.15) == pytest.approx(v.default_correlation(0.01, 0.15), rel=1e-6)
    assert cp.default_correlation(0.01, 0.01, 0.15) < 0.15 / 3


def test_no_tail_dependence():
    r = 0.9
    ratios = [cp.lower_tail_ratio(q, r) for q in (0.1, 1e-2, 1e-4, 1e-8, 1e-14)]
    assert np.all(np.diff(ratios) < 0) and ratios[-1] < 0.5        # tends to 0, slowly
    assert cp.lower_tail_ratio(0.01, 0.0) == pytest.approx(0.01, rel=1e-10)   # independence: P(U2<=q) = q
    U = cp.sample_copula([[1, r], [r, 1]], 1_000_000, np.random.default_rng(4))
    q = 0.01
    mc = np.mean((U[:, 0] <= q) & (U[:, 1] <= q)) / q
    se = np.sqrt(1e6 * q * cp.lower_tail_ratio(q, r)) / (1e6 * q)
    assert abs(mc - cp.lower_tail_ratio(q, r)) < 4 * se


# --- Estimation ------------------------------------------------------------------------------

def test_factor_model_estimation_recovers_truth():
    """SYNTHETIC: large-pool regional default rates generated from known (PD_r, rho_r, Sigma).
    Probit moments and the probit correlation matrix recover them; implied factors invert
    the rates exactly."""
    rng = np.random.default_rng(5)
    T = 20_000
    pd_r, rho_r = np.array([0.01, 0.02, 0.008, 0.015]), np.array([0.04, 0.08, 0.15, 0.10])
    Y = cp.sample_factors(S4, T, rng)
    rates = pd.DataFrame(v.conditional_pd(pd_r, rho_r, Y), columns=list("ABCD"))
    params, Sig = cp.fit_factor_model(rates)
    assert np.allclose(params["rho"], rho_r, rtol=0.05)
    assert np.allclose(params["pd"], pd_r, rtol=0.03)
    assert np.abs(Sig.to_numpy() - S4).max() < 0.03
    exact = pd.DataFrame({"pd": pd_r, "rho": rho_r}, index=list("ABCD"))
    assert np.allclose(cp.implied_factors(rates.iloc[:50], exact).to_numpy(), Y[:50], atol=1e-8)


# --- Loss with regional factors ---------------------------------------------------------------

def _book(seed=6, n=1200):
    rng = np.random.default_rng(seed)
    b = pd.DataFrame({"ead": rng.uniform(5e4, 5e5, n), "lgd": rng.uniform(0.05, 0.5, n), "pd": rng.uniform(5e-4, 0.08, n),
                      "region": rng.choice(cp.REGIONS, n)})
    return b


def test_one_factor_collapse_and_diversification_ordering():
    """SYNTHETIC book. (1) With regions almost perfectly correlated the 99.9% loss equals the
    one-factor (Phase 5) closed form, sum_r L_r(z*). (2) Lower factor correlation never
    raises the tail loss. (3) Expected loss does not depend on Sigma."""
    b = _book()
    grid = np.linspace(-8, 8, 3201)
    Lg = cp.regional_loss_grid(b, {r: 0.15 for r in cp.REGIONS}, grid)
    exact_one = float(cap.portfolio_loss(N.ppf(0.001), b["ead"], b["lgd"], b["pd"], 0.15)[0])
    assert cp.comonotone_quantile(Lg, grid, 0.999) == pytest.approx(exact_one, rel=1e-6)
    Z = np.random.default_rng(7).standard_normal((1_000_000, 4))
    qs = []
    for c in (0.0, 0.5, 0.9, 1 - 1e-9):
        S = c * np.ones((4, 4)) + (1 - c) * np.eye(4)
        L = cp.losses_from_factors(cp.sample_factors(S, 0, Z=Z), Lg, grid).sum(axis=1)
        qs.append(np.quantile(L, 0.999))
        assert L.mean() == pytest.approx(cp.expected_loss(Lg, grid), rel=0.005)
    assert np.all(np.diff(qs) > 0)
    q, lo, hi = cp.quantile_ci(L, 0.999)
    assert lo <= exact_one <= hi and q == pytest.approx(exact_one, rel=0.01)
    assert cp.expected_loss(Lg, grid) == pytest.approx(float(np.sum(b["ead"] * b["lgd"] * b["pd"])), rel=1e-6)


def test_grid_interpolation_is_accurate():
    b = _book(8, 400)
    grid = np.linspace(-8, 8, 3201)
    Lg = cp.regional_loss_grid(b, {r: 0.15 for r in cp.REGIONS}, grid)
    y = np.random.default_rng(9).normal(size=(50, 4)) * 1.5
    got = cp.losses_from_factors(y, Lg, grid)
    for j, r in enumerate(cp.REGIONS):
        bb = b[b.region == r]
        ex = cap.portfolio_loss(y[:, j], bb["ead"], bb["lgd"], bb["pd"], 0.15)
        assert np.max(np.abs(got[:, j] / ex - 1)) < 1e-4


def test_quantile_ci_covers_truth():
    """SYNTHETIC: the order-statistic interval covers the true normal quantile about 95% of the time."""
    rng = np.random.default_rng(10)
    true = N.ppf(0.999)
    hits = sum(lo <= true <= hi for _, lo, hi in (cp.quantile_ci(rng.standard_normal(50_000), 0.999) for _ in range(200)))
    assert 0.88 <= hits / 200 <= 0.995


# --- Reconciliation of the real run ----------------------------------------------------------

def _need(f):
    if not (OUT / f).exists():
        pytest.skip(f"{f} not built yet: run python -m src.models.copula first")
    return OUT / f


def test_estimated_sigma_is_valid():
    S = pd.read_csv(_need("copula_sigma.csv"), index_col=0)
    assert list(S.index) == cp.REGIONS == list(S.columns)
    assert cp.is_correlation_matrix(S.to_numpy()) and cp.check_correlation(S.to_numpy())["positive_definite"]
    L = pd.read_csv(_need("copula_cholesky.csv"), index_col=0).to_numpy()
    assert np.allclose(L @ L.T, S.to_numpy(), atol=1e-12)
    for f in ("copula_sigma_differences.csv", "copula_sigma_2000_2025.csv"):
        assert cp.is_correlation_matrix(pd.read_csv(_need(f), index_col=0).to_numpy())
    run = json.loads(_need("copula_run.json").read_text())
    assert run["checks"]["sim_corr_max_abs_error"] < 0.005
    assert min(run["checks"]["ks_pvalues_uniform"]) > 0.001


def test_estimates_consistent_with_phase5():
    p = pd.read_csv(_need("copula_factor_estimates.csv"), index_col=0)
    assert p["rho"].between(0, 1).all() and p["pd"].between(0, 1).all()
    # probit MLE vs Phase 5's binomial (noise-corrected) MLE on the same regional series
    assert np.allclose(p["rho"], p["rho_phase5_binomial"], atol=0.002)
    assert np.allclose(p["pd"], p["pd_phase5_binomial"], rtol=0.01)
    # the regional model's average pair correlation vs the national one-factor estimate:
    # well inside the national bootstrap interval (1.2%-6.6%)
    run = json.loads(_need("copula_run.json").read_text())
    assert abs(run["avg_pair_corr_regions_estimated"] - run["rho_national_phase5"]) < 0.005


def test_loss_variants_reconcile():
    var = pd.read_csv(_need("copula_loss_variants.csv")).set_index("variant")
    run = json.loads(_need("copula_run.json").read_text())
    one = var.iloc[0]
    # the one-factor case is Phase 5: closed form, and Monte Carlo interval covering it
    assert one["comonotone_q99.9"] == pytest.approx(run["phase5_L_star"], rel=1e-6)
    assert one["q99.9_ci_lo"] <= run["phase5_L_star"] <= one["q99.9_ci_hi"]
    assert np.allclose(var["EL_exact"].iloc[:5], run["book_EL"], rtol=1e-6)    # E[L] does not depend on Sigma
    assert np.allclose(var["EL_mc"], var["EL_exact"], rtol=0.005)
    assert (var["q99.9"] <= var["comonotone_q99.9"] * 1.001).all()             # diversification never adds risk
    reg = var[var["loadings"] == "regulatory"]
    prim = reg.loc["Regions, rho_r 0.15, estimated Sigma (primary)"]
    assert prim["ul99.9"] < one["ul99.9"]
    assert reg["ul99.9"].idxmin() == "Regions, rho_r 0.15, independent regions (Sigma = I)"


def test_book_and_monte_carlo():
    run = json.loads(_need("copula_run.json").read_text())
    assert run["n_loans"] == 71_750 and set(run["loans_by_region"]) == set(cp.REGIONS)
    assert run["grid_interpolation_max_rel_error"] < 1e-4
    conv = pd.read_csv(_need("copula_mc_convergence.csv"))
    assert np.all(np.diff(conv["rel_sd"]) < 0) and conv["rel_sd"].iloc[-1] < 0.005
    boot = pd.read_csv(_need("copula_bootstrap.csv"))
    assert boot.filter(like="-").abs().le(1).all().all()
    assert boot["diversification_benefit"].between(-0.05, 1).all()
