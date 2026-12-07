"""Tests for the Phase 4 Merton model.

Synthetic inputs are labelled and exist only to test the mathematics. The reconciliation
tests at the end check the real outputs and skip, saying so, if `python -m src.models.merton`
has not been run.
"""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from src.config import CFG, path
from src.models import merton as m

OUT = path("outputs") / "phase4"


def test_equity_is_black_scholes_call():
    # textbook value: S = K = 100, r = 5%, T = 1, sigma = 20% -> 10.4506
    assert m.equity_value(100.0, 100.0, 0.05, 1.0, 0.20) == pytest.approx(10.4506, abs=1e-4)


def test_equity_bounds():
    V = np.array([50.0, 100.0, 150.0, 400.0])
    E = m.equity_value(V, 100.0, 0.03, 1.0, 0.3)
    assert np.all(E >= np.maximum(V - 100 * np.exp(-0.03), 0) - 1e-12)   # call >= intrinsic value
    assert np.all(E <= V)                                                 # equity never worth more than the assets


@pytest.mark.parametrize("V,s,D", [(150.0, 0.25, 100.0), (1000.0, 0.10, 300.0),
                                   (110.0, 0.45, 100.0), (60.0, 0.30, 100.0)])
def test_two_equation_recovers_known_assets(V, s, D):
    """SYNTHETIC round trip: choose V and sigma_V, compute E and sigma_E, solve back."""
    r, T = 0.04, 1.0
    E, sE = m.equity_value(V, D, r, T, s), m.equity_vol(V, D, r, T, s)
    sol = m.solve_two_equation(float(E), float(sE), D, r, T)
    assert sol["V"] == pytest.approx(V, rel=1e-8) and sol["sigma_V"] == pytest.approx(s, rel=1e-8)


def test_newton_converges_quadratically():
    h = next(x for x in CFG["merton"]["hypothetical"] if x["name"].startswith("Gamma"))
    sol = m.solve_two_equation(h["E"], h["sigma_E"], h["D"], h["r"], h["T"], trace=True)
    res = np.hypot(sol["trace"]["f1"], sol["trace"]["f2"]).to_numpy()
    assert np.all(np.diff(res) < 0)                       # residual falls every step
    assert sol["iterations"] <= 8
    # quadratic convergence: each residual is roughly the square of the previous one (scaled)
    assert res[2] < res[1] ** 1.5


def test_solver_rejects_impossible_inputs():
    with pytest.raises(ValueError):
        m.solve_two_equation(0.0, 0.3, 100.0, 0.03)       # a zero share count gives E = 0


def test_invert_equity_round_trip_vectorised():
    V = np.linspace(80, 500, 50)
    E = m.equity_value(V, 100.0, 0.02, 1.0, 0.3)
    assert np.allclose(m.invert_equity(E, np.full(50, 100.0), np.full(50, 0.02), 1.0, 0.3), V, rtol=1e-9)


def test_iterative_method_recovers_asset_volatility():
    """SYNTHETIC: simulate a year of daily asset values (GBM, sigma_V = 25%), turn them into
    equity with the Merton formula, and run the KMV iteration.

    What it can promise: a FIXED POINT, i.e. a sigma_V whose backed-out daily asset path has
    exactly that volatility. On one finite year this is not the true 25% (nor the realised
    volatility of the simulated path, 23.1% here), so the test checks the fixed point
    exactly and closeness to the truth only within sampling error (sd ~ 25%/sqrt(2 x 252) = 1.1%).
    """
    rng = np.random.default_rng(7)
    s_true, D, r = 0.25, 600.0, 0.03
    V = 1000 * np.exp(np.cumsum(np.r_[0, rng.normal(0.05 / 252 - 0.5 * s_true ** 2 / 252, s_true / np.sqrt(252), 252)]))
    E = m.equity_value(V, D, r, 1.0, s_true)
    it = m.solve_iterative(E, D, np.full(V.size, r), 1.0)
    Vh = m.invert_equity(E, np.full(V.size, D), np.full(V.size, r), 1.0, it["sigma_V"])
    assert np.diff(np.log(Vh)).std(ddof=1) * np.sqrt(252) == pytest.approx(it["sigma_V"], abs=1e-5)   # fixed point
    assert abs(it["sigma_V"] - s_true) < 3 * s_true / np.sqrt(2 * 252)                                 # within 3 sd
    assert it["V"] == pytest.approx(Vh[-1])
    # The simulated firm ends with assets (516) below its debt (600), where the backed-out V
    # is sensitive to sigma: the 3 pp volatility error moves V by 3.1%. A first bound of 1% failed
    # for that reason; 5% is the documented tolerance, and at the true sigma V is exact:
    assert abs(it["V"] / V[-1] - 1) < 0.05
    assert m.invert_equity(E[-1:], np.array([D]), np.array([r]), 1.0, s_true)[0] == pytest.approx(V[-1], rel=1e-9)
    assert it["iterations"] < 50


def test_credit_measures_and_boundaries():
    V, D, r, s = 150.0, 100.0, 0.03, 0.25
    c = m.credit_measures(V, s, D, r)
    d1, d2 = m.d1d2(V, D, r, 1.0, s)
    assert c["dd"] == pytest.approx(d2) and c["pd_rn"] == pytest.approx(norm.cdf(-d2))
    # risky debt = assets - equity = D e^{-(r + spread) T}
    B = V - m.equity_value(V, D, r, 1.0, s)
    assert B == pytest.approx(D * np.exp(-(r + c["spread"])), rel=1e-10)
    # boundaries: PD -> 0 for a firm far above its debt, -> 1 far below; PD in [0, 1]
    far = m.credit_measures(np.array([1e6, 1e-3]) * D, s, D, r)
    assert far["pd_rn"][0] < 1e-12 and far["pd_rn"][1] > 1 - 1e-12
    grid = m.credit_measures(np.linspace(10, 1000, 200), s, D, r)
    assert np.all((grid["pd_rn"] >= 0) & (grid["pd_rn"] <= 1)) and np.all(grid["spread"] >= 0)
    assert np.all(np.diff(grid["dd"]) > 0)                       # more assets -> further from default
    vols = [m.credit_measures(V, x, D, r)["dd"] for x in (0.1, 0.2, 0.4)]
    assert vols[0] > vols[1] > vols[2]                           # more volatile -> closer to default


def test_split_factor_and_equity_use_latest_filed_count():
    """SYNTHETIC prices with a 2-for-1 split: Yahoo's Close is on today's share basis."""
    d = pd.to_datetime(["2020-01-02", "2020-06-01", "2020-07-01"])
    p = pd.DataFrame({"Close": [50.0, 50.0, 60.0], "Stock Splits": [0.0, 2.0, 0.0]}, index=d)
    sh = pd.DataFrame({"asof": pd.to_datetime(["2020-01-15"]), "shares": [1000.0],
                       "filed": pd.to_datetime(["2020-01-20"])})
    assert m.split_factor_after(p, pd.Timestamp("2020-01-15")) == 2.0
    E, _ = m.equity_on(p, sh, pd.Timestamp("2020-07-01"))
    assert E == pytest.approx(60 * 2 * 1000)                     # 2,000 post-split shares at $60
    E0, _ = m.equity_on(p, sh, pd.Timestamp("2020-01-10"))
    assert np.isnan(E0)                                          # nothing filed yet: no value


def test_hypothetical_beta_by_hand():
    h = next(x for x in CFG["merton"]["hypothetical"] if x["name"].startswith("Beta"))
    sol = m.solve_two_equation(h["E"], h["sigma_E"], h["D"], h["r"], h["T"])
    c = m.credit_measures(sol["V"], sol["sigma_V"], h["D"], h["r"], h["T"])
    assert sol["V"] == pytest.approx(680.1247, abs=1e-4)
    assert sol["sigma_V"] == pytest.approx(0.148181, abs=1e-6)
    assert c["dd"] == pytest.approx(2.27215, abs=1e-5) and c["pd_rn"] == pytest.approx(0.011539, abs=1e-6)
    # the two equations hold at the solution
    assert m.equity_value(sol["V"], 500, 0.04, 1, sol["sigma_V"]) == pytest.approx(200, abs=1e-8)
    assert m.equity_vol(sol["V"], 500, 0.04, 1, sol["sigma_V"]) == pytest.approx(0.5, abs=1e-10)


# --- Reconciliation of the real run --------------------------------------------------

def _need(f):
    if not (OUT / f).exists():
        pytest.skip(f"{f} not built yet: run python -m src.models.merton first")
    return OUT / f


def test_case_study_outputs_reconcile():
    inp = pd.read_csv(_need("merton_inputs.csv"), parse_dates=["date"])
    res = pd.read_csv(_need("merton_results.csv"), parse_dates=["date"])
    x = inp.merge(res, on=["ticker", "date"], validate="1:1")
    assert len(x) == len(inp) == len(res)
    assert set(x["ticker"]) == set(CFG["merton"]["case_study"])
    w = CFG["merton"]["default_point_long_term_weight"]
    assert np.allclose(x["D"], x["current_liabilities"] + w * (x["total_liabilities"] - x["current_liabilities"]))
    assert (x["E"] > 0).all() and (x["D"] > 0).all() and (x["sigma_E"] > 0).all()
    # the solved assets reproduce the observed equity value and volatility at every date
    assert np.allclose(m.equity_value(x["V"], x["D"], x["r"], 1.0, x["sigma_V"]), x["E"], rtol=1e-8)
    assert np.allclose(m.equity_vol(x["V"], x["D"], x["r"], 1.0, x["sigma_V"]), x["sigma_E"], rtol=1e-8)
    assert (x["V"] > x["E"]).all() and x["pd_rn"].between(0, 1).all() and (x["spread"] >= 0).all()
    assert np.allclose(x["pd_rn"], norm.cdf(-x["dd"]))
    # no look-ahead: a balance sheet is used only from 3 months after its date
    lag = pd.DateOffset(months=CFG["merton"]["statement_lag_months"])
    assert (pd.to_datetime(x["bs_date"]) + lag <= x["date"]).all()
    # leverage ordering the case study relies on: Microsoft is the least levered
    med = x.groupby("ticker")["leverage"].median()
    assert med.idxmin() == "MSFT"


def test_hypothetical_outputs_match_config():
    hyp = pd.read_csv(_need("merton_hypothetical.csv"))
    assert list(hyp["name"]) == [h["name"] for h in CFG["merton"]["hypothetical"]]
    assert np.allclose(m.equity_value(hyp["V"], hyp["D"], hyp["r"], hyp["T"], hyp["sigma_V"]), hyp["E"])
    assert hyp["dd"].is_monotonic_decreasing                    # Alpha > Beta > Gamma


def test_data_issues_are_recorded_not_repaired():
    iss = pd.read_csv(_need("merton_data_issues.csv"))
    assert (iss["value"] == 0).all() and len(iss) == 2
    inp = pd.read_csv(_need("merton_inputs.csv"))
    assert (inp["shares"] > 0).all()
