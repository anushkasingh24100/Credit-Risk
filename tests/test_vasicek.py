"""Tests for the Vasicek model and the annual cohort default rates."""
import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

from src.data import preprocessing as uf
from src.models import vasicek as v

PD, RHO = 0.02, 0.15


def test_basel_worst_case_is_the_vasicek_quantile():
    # Basel's formula written out by hand (CRE31.14, residential mortgages)
    N = stats.norm
    basel = N.cdf((N.ppf(PD) + np.sqrt(RHO) * N.ppf(0.999)) / np.sqrt(1 - RHO))
    assert v.ppf(0.999, PD, RHO) == pytest.approx(basel, rel=1e-12)
    assert v.basel_capital(PD, 0.25, RHO) == pytest.approx(0.25 * (basel - PD))


def test_cdf_and_ppf_are_inverses():
    for a in (0.01, 0.5, 0.99, 0.999):
        assert v.cdf(v.ppf(a, PD, RHO), PD, RHO) == pytest.approx(a, rel=1e-9)


def test_pdf_integrates_to_one_with_mean_pd():
    total, _ = integrate.quad(v.pdf, 0, 1, args=(PD, RHO), limit=200, points=[PD])
    mean, _ = integrate.quad(lambda x: x * v.pdf(x, PD, RHO), 0, 1, limit=200, points=[PD])
    assert total == pytest.approx(1, abs=1e-6)
    assert mean == pytest.approx(PD, rel=1e-5)


def test_zero_correlation_means_no_bad_years():
    # As rho -> 0 every year's default fraction is PD (pure diversification)
    assert v.ppf(0.999, PD, 1e-10) == pytest.approx(PD, rel=1e-3)


def test_higher_rho_means_worse_tail():
    q = [v.ppf(0.999, PD, r) for r in (0.05, 0.15, 0.30)]
    assert q[0] < q[1] < q[2]


def test_default_correlation_is_much_smaller_than_asset_correlation():
    dc = v.default_correlation(PD, RHO)
    assert 0 < dc < RHO / 3


def test_basel_rho_formulas():
    assert v.basel_rho(0.01, "mortgage") == 0.15
    assert v.basel_rho(0.0001, "corporate") == pytest.approx(0.24, abs=1e-3)   # safe firms: high rho
    assert v.basel_rho(0.5, "corporate") == pytest.approx(0.12, abs=1e-6)      # risky firms: low rho
    assert 0.03 <= v.basel_rho(0.05, "other_retail") <= 0.16


@pytest.mark.parametrize("fit", [v.fit_mle, v.fit_moments])
def test_estimators_recover_known_parameters(fit):
    x = v.sample(PD, RHO, 20_000, rng=1)
    f = fit(x)
    assert f.pd == pytest.approx(PD, rel=0.05)
    assert f.rho == pytest.approx(RHO, abs=0.01)


def test_binomial_mle_removes_small_sample_noise():
    # Many periods (so estimation error is small) but only 300 loans each, so the
    # observed rates carry a lot of pure binomial noise on top of the true p(Z).
    rng = np.random.default_rng(8)       # fixed sample; seeds 7-9 all show naive > corrected
    T, n_loans, true_rho = 400, 300, 0.08
    p = v.sample(PD, true_rho, T, rng=rng)
    n = np.full(T, n_loans)
    d = rng.binomial(n, p)
    naive = v.fit_mle(np.clip(d / n, 0.5 / n_loans, None))
    corrected = v.fit_binomial_mle(d, n, grid=1501)
    # the naive fit reads binomial noise as extra correlation; the corrected one doesn't
    assert naive.rho > true_rho + 0.02
    assert corrected.rho == pytest.approx(true_rho, abs=0.01)


def test_block_bootstrap_shape_and_centre():
    x = v.sample(PD, RHO, 200, rng=3)
    b = v.block_bootstrap(x, n_boot=200, block=3, seed=0)
    assert b.shape == (200, 2)
    assert np.median(b[:, 1]) == pytest.approx(RHO, abs=0.05)


def test_annual_cohort_rates_hand_counted():
    loans = pd.DataFrame({
        "first_period": [201906, 201906, 202003, 201910],
        "last_period": [202212, 202005, 202212, 202202],
        "default_month": [202107, np.nan, np.nan, 202202],
    })
    r = uf.annual_default_rates(loans, cutoff_period=202212).set_index("year")
    # 2020: L1, L2, L4 alive on 1 Jan (L3 starts in 2020) -> 3 at risk, 0 defaults
    # 2021: L1, L3, L4 -> L1 defaults; 2022: L3, L4 -> L4 defaults
    assert r.loc[2020, ["n_at_risk", "n_default"]].tolist() == [3, 0]
    assert r.loc[2021, ["n_at_risk", "n_default"]].tolist() == [3, 1]
    assert r.loc[2022, ["n_at_risk", "n_default"]].tolist() == [2, 1]


def test_annual_rates_drop_incomplete_year():
    loans = pd.DataFrame({"first_period": [201901], "last_period": [202206], "default_month": [np.nan]})
    assert uf.annual_default_rates(loans, cutoff_period=202206).year.max() == 2021
