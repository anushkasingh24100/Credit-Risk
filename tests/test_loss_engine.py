"""Tests for Phase 7: VaR / ES estimators, Euler allocation, the loan-level loss engine,
factor-linked LGD, and reconciliation of the real run with Phases 5 and 6.

Synthetic inputs are labelled and exist only to test the mathematics. The tests at the end
check the real outputs and skip, saying so, if `python -m src.portfolio.loss_engine` has not run.
"""
import json

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

from src.config import CFG, path
from src.models import copula as cp
from src.models import vasicek as v
from src.portfolio import loss_engine as le

N = stats.norm
OUT = path("outputs") / "phase7"
OUT5, OUT6 = path("outputs") / "phase5", path("outputs") / "phase6"


# --- Risk measures ---------------------------------------------------------------------------

def test_var_es_normal():
    """SYNTHETIC: for a normal loss, VaR = mu + sigma z_a and ES = mu + sigma phi(z_a)/(1 - a)."""
    L = 100 + 20 * np.random.default_rng(1).standard_normal(2_000_000)
    for a in (0.99, 0.999):
        var, es = le.var_es(L, a)
        z = N.ppf(a)
        assert var == pytest.approx(100 + 20 * z, rel=0.005)
        assert es == pytest.approx(100 + 20 * N.pdf(z) / (1 - a), rel=0.005)
        assert es > var
    assert le.var_es(L, 0.99)[0] < le.var_es(L, 0.999)[0]


def test_var_es_and_euler_by_hand():
    """The 20-year hand example: sorted losses ... 100, 140, 160. VaR 90% = 18th smallest = 100;
    ES 90% = average of the 2 worst = 150; contributions A 100 + B 30 + C 20 = 150."""
    A = np.zeros(20); B = np.zeros(20); C = np.zeros(20)
    A[[0, 2, 16, 17]] = 100
    B[[3, 4, 8, 10, 14, 16]] = 60
    C[[0, 3, 13, 14, 18]] = 40
    L = A + B + C
    assert le.var_es(L, 0.90) == (100.0, 150.0)
    assert np.allclose(le.es_contributions(L, np.column_stack([A, B, C]), 0.90), [100, 30, 20])


def test_euler_contributions_add_up():
    rng = np.random.default_rng(2)
    parts = rng.gamma(0.3, 10, size=(50_000, 7))
    L = parts.sum(axis=1)
    for a in (0.95, 0.999):
        c = le.es_contributions(L, parts, a)
        assert c.sum() == pytest.approx(le.var_es(L, a)[1], rel=1e-12)
        assert le.tail_mask(L, a).sum() == le.tail_count(L.size, a)


def test_exact_small_portfolio():
    """SYNTHETIC 3 loans, one factor: the 8 default patterns. Probabilities add to 1, each loan's
    default probability is its PD, the mean is sum w PD, and VaR / ES obey their definitions."""
    w, p = np.array([100.0, 60.0, 40.0]), np.array([0.10, 0.20, 0.30])
    d = le.exact_small_portfolio(w, p, 0.15)
    assert d["prob"].sum() == pytest.approx(1, abs=1e-10)
    for i, ch in enumerate("ABC"):
        assert d.loc[d["pattern"].str[i] == "D", "prob"].sum() == pytest.approx(p[i], abs=1e-9)
    assert (d["loss"] * d["prob"]).sum() == pytest.approx(w @ p, abs=1e-8)
    for a in (0.9, 0.95, 0.99):
        var, es = le.exact_var_es(d, a)
        assert d.loc[d.loss > var, "prob"].sum() <= 1 - a + 1e-12 <= d.loc[d.loss >= var, "prob"].sum() + 1e-12
        assert var <= es <= d["loss"].max()
    # correlation makes the worst case more likely than independence would
    assert d.loc[d.pattern == "DDD", "prob"].iloc[0] > np.prod(p)


# --- Loan-level engine -----------------------------------------------------------------------

def _pool(n, pd_=0.02, lgd=0.25, ead=1e5, region="Northeast"):
    return pd.DataFrame({"pd": np.full(n, pd_), "lgd": np.full(n, lgd), "ead": np.full(n, ead), "region": region})


def test_loan_level_matches_exact_binomial_mixture():
    """SYNTHETIC: 200 identical loans, one factor. The exact distribution of the number of
    defaults is a binomial mixed over the factor; the simulation reproduces its mean and its
    99% quantile."""
    n, pd_, rho = 200, 0.02, 0.15
    sim = le.simulate_loan_level(_pool(n, pd_), {r: rho for r in cp.REGIONS}, None, 100_000, 500, 3)
    k = np.arange(n + 1)
    pk = np.array([integrate.quad(lambda z: stats.binom.pmf(j, n, v.conditional_pd(pd_, rho, z)) * N.pdf(z), -9, 9)[0]
                   for j in k])
    assert pk.sum() == pytest.approx(1, abs=1e-8)
    assert sim["n_defaults"].mean() == pytest.approx(n * pd_, rel=0.02)
    q_exact = k[np.searchsorted(np.cumsum(pk), 0.99)]
    assert abs(np.quantile(sim["n_defaults"], 0.99, method="inverted_cdf") - q_exact) <= 1
    assert np.allclose(sim["loss"], sim["n_defaults"] * 0.25 * 1e5)


def test_granularity_vanishes_as_pool_grows():
    """SYNTHETIC: the same total exposure split into 50, 500 or 5,000 equal loans. On the same
    factor draws, the loan-level ES(99.9%) exceeds the large-pool (Vasicek) one by a margin
    that shrinks with the number of loans. (Compared on the same draws, because the 99.9% point
    of 60,000 scenarios carries a few per cent of factor noise, larger than the effect itself
    once there are more than a few hundred loans.)"""
    total, pd_, rho = 1e8, 0.01, 0.15
    gaps = []
    for n in (50, 500, 5000):
        sim = le.simulate_loan_level(_pool(n, pd_, ead=total / n), {r: rho for r in cp.REGIONS}, None, 60_000, 500, 4)
        lp = total * 0.25 * v.conditional_pd(pd_, rho, sim["Y"][:, 0])
        gaps.append(le.var_es(sim["loss"], 0.999)[1] / le.var_es(lp, 0.999)[1] - 1)
    assert gaps[0] > 0.15 and gaps[0] > max(gaps[1], gaps[2])
    assert abs(gaps[2]) < 0.02


def test_loan_level_with_regions_reconciles():
    """SYNTHETIC heterogeneous book in four regions: mean loss = sum EL, mean defaults = sum PD,
    segment losses add up to the total."""
    rng = np.random.default_rng(5)
    n = 3000
    b = pd.DataFrame({"pd": rng.uniform(5e-4, 0.08, n), "lgd": rng.uniform(0.05, 0.5, n), "ead": rng.uniform(5e4, 5e5, n),
                      "region": rng.choice(cp.REGIONS, n)})
    S = np.array([[1, .9, .8, .85], [.9, 1, .9, .8], [.8, .9, 1, .85], [.85, .8, .85, 1]])
    code = rng.integers(0, 5, n)
    sim = le.simulate_loan_level(b, {r: 0.15 for r in cp.REGIONS}, S, 40_000, 400, 6, {"band": code})
    el, sd = (b.ead * b.lgd * b.pd).sum(), sim["loss"].std()
    assert abs(sim["loss"].mean() - el) < 4 * sd / np.sqrt(40_000)
    assert abs(sim["n_defaults"].mean() - b.pd.sum()) < 4 * sim["n_defaults"].std() / np.sqrt(40_000)
    seg = sim["segments"]
    assert np.allclose(seg.filter(like="band").sum(axis=1), sim["loss"], rtol=1e-5)
    assert np.allclose(seg.filter(like="region").sum(axis=1), sim["loss"], rtol=1e-12)
    assert np.abs(np.corrcoef(sim["Y"].T) - S).max() < 0.02


# --- Factor-linked LGD -------------------------------------------------------------------------

def test_lgd_given_h_reproduces_best_and_falls_with_house_prices():
    beta = pd.read_csv(path("outputs") / "phase3" / "lgd_coefficients.csv").set_index("term")["coef"]
    b = pd.DataFrame({"ead": [1e5, 2e5, 3e5], "est_current_ltv": [30.0, 80.0, 120.0], "lgd_best": [0.05, 0.2, 0.45]})
    g = 0.0347
    assert np.allclose(le.lgd_given_h(b, g, beta, g, 0.5)[0], b["lgd_best"], atol=1e-14)
    H = np.linspace(-0.25, 0.25, 51)
    lg = le.lgd_given_h(b, H, beta, g, 0.5)
    assert np.all(np.diff(lg, axis=0) < 0)                   # higher house prices, lower LGD
    assert np.all((lg > 0) & (lg < 1))


def test_fit_lgd_link_recovers_line():
    rng = np.random.default_rng(8)
    Y = pd.DataFrame(rng.standard_normal((200, 4)), columns=cp.REGIONS)
    H = 0.03 + 0.04 * Y + 0.001 * rng.standard_normal((200, 4))
    f = le.fit_lgd_link(H, Y)
    assert np.allclose(f["a"], 0.03, atol=0.001) and np.allclose(f["b"], 0.04, atol=0.001)


# --- Reconciliation of the real run --------------------------------------------------------

def _need(f):
    if not (OUT / f).exists():
        pytest.skip(f"{f} not built yet: run python -m src.portfolio.loss_engine first")
    return OUT / f


def test_factor_engine_reconciles_with_phases_5_and_6():
    fv = pd.read_csv(_need("factor_engine_views.csv"))
    run = json.loads(_need("loss_engine_run.json").read_text())
    prim, one = fv.iloc[0], fv.iloc[1]
    # same draws and grid as Phase 6: same 99.9% loss (only the quantile convention differs)
    assert prim["VaR99.9"] == pytest.approx(run["phase6_primary_q999"], rel=1e-4)
    # the one-factor view brackets the Phase 5 closed form
    assert one["VaR99.9_ci_lo"] <= run["phase5_L_star"] <= one["VaR99.9_ci_hi"]
    fixed = fv[~fv["view"].str.contains("Point-in-time|Best-estimate|linked|Economic")]
    assert np.allclose(fixed["EL"], run["el_regulatory"], rtol=1e-6)
    assert np.allclose(fv["mean_loss"], fv["EL"], rtol=0.01)
    for tag in ("99", "99.9", "99.97"):
        assert (fv[f"ES{tag}"] >= fv[f"VaR{tag}"]).all()
    assert (fv["VaR99"] < fv["VaR99.9"]).all() and (fv["VaR99.9"] < fv["VaR99.97"]).all()
    assert (fv["EC_VaR"] > 0).all()
    assert run["lgd_link_recon_max_diff"] < 1e-12


def test_loan_level_engine_reconciles():
    run = json.loads(_need("loss_engine_run.json").read_text())
    lv = pd.read_csv(_need("loan_level_results.csv"))
    sc = pd.read_parquet(_need("loan_level_scenarios.parquet"))
    n = len(sc)
    ll = run["loan_level"]
    assert abs(ll["mean_defaults_mc"] - ll["sum_pd"]) < 4 * ll["sd_defaults"] / np.sqrt(n)
    assert abs(sc["loss"].mean() - run["el_regulatory"]) < 4 * sc["loss"].std() / np.sqrt(n)
    assert ll["seg_sum_max_rel_diff"] < 1e-5
    # granularity is small for 71,750 mortgages: loan-level and large-pool tails within 2%
    assert abs(run["granularity"]["primary_rel"]) < 0.02 and abs(run["granularity"]["one_factor_rel"]) < 0.02
    assert run["granularity"]["effective_number_of_loans"] > 10_000
    assert (lv["ES99.9"] >= lv["VaR99.9"]).all()
    conv = pd.read_csv(_need("loan_level_convergence.csv"))
    assert np.all(np.diff(conv["VaR_ci_rel_halfwidth"]) < 0)


def test_allocation_adds_up():
    run = json.loads(_need("loss_engine_run.json").read_text())
    a = run["allocation"]
    assert a["segments_sum"] == pytest.approx(a["ES_loan_level"], rel=1e-6)
    assert a["sum_loan_contributions"] == pytest.approx(a["ES_factor_engine"], rel=1e-5)
    ca = pd.read_csv(_need("capital_allocation_segments.csv"))
    for dim, g in ca.groupby("dimension"):
        assert g["es_contribution"].sum() == pytest.approx(a["ES_loan_level"], rel=1e-5)
    loans = pd.read_parquet(_need("capital_allocation_loans.parquet"))
    assert len(loans) == run["n_loans"] and (loans["tail_pd"] >= loans["pd_irb"]).mean() > 0.99


def test_precision_run_matches_closed_form():
    """Ten million factor scenarios: the one-factor 99.9% loss brackets Phase 5's closed form
    and is within 0.3% of it; regions sit below one factor."""
    pr = pd.read_csv(_need("precision_run.csv")).set_index("view")
    run = json.loads(_need("loss_engine_run.json").read_text())
    one = pr.loc["One factor, rho 0.15 (the IRB model)"]
    assert one["VaR99.9_ci_lo"] <= run["phase5_L_star"] <= one["VaR99.9_ci_hi"]
    assert one["VaR99.9"] == pytest.approx(run["phase5_L_star"], rel=0.003)
    assert one["EC_VaR"] == pytest.approx(run["irb_capital_performing"], rel=0.004)
    prim = pr.loc["Primary: regions, rho 0.15, TTC PD, downturn LGD"]
    assert prim["VaR99.9"] < one["VaR99.9"] and prim["ES99.9"] < one["ES99.9"]
