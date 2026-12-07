"""Model performance measures used across phases (PD, LGD, later Phase 8 validation).

Discrimination (does the model rank risky loans above safe ones?)
  AUC   probability a random defaulter scores above a random non-defaulter (0.5 = coin flip)
  Gini  2*AUC - 1, the usual banking scale (0 = no skill, 1 = perfect)
  KS    largest gap between the cumulative score distributions of defaulters and non-defaulters

Calibration (are the PD levels right?)
  Brier                mean squared error of the PD
  calibration_table    predicted vs observed default rate by score band
  binomial_test        is an observed default count consistent with the predicted PD?

Stability
  PSI   population stability index between two score distributions
        (< 0.10 stable, 0.10-0.25 some shift, > 0.25 major shift: common rule of thumb)

Regression (LGD)
  MAE, RMSE, R^2
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score


def auc(y, p) -> float:
    return float(roc_auc_score(np.asarray(y), np.asarray(p)))


def gini(y, p) -> float:
    return 2 * auc(y, p) - 1


def ks(y, p) -> float:
    y = np.asarray(y).astype(bool)
    p = np.asarray(p, dtype="float64")
    s_bad, s_good = np.sort(p[y]), np.sort(p[~y])
    grid = np.unique(p)
    cdf_bad = np.searchsorted(s_bad, grid, side="right") / len(s_bad)
    cdf_good = np.searchsorted(s_good, grid, side="right") / len(s_good)
    return float(np.max(np.abs(cdf_good - cdf_bad)))


def brier(y, p) -> float:
    y, p = np.asarray(y, dtype="float64"), np.asarray(p, dtype="float64")
    return float(np.mean((p - y) ** 2))


def calibration_table(y, p, bins: int = 10) -> pd.DataFrame:
    """Sort by predicted PD into `bins` equal-count bands; compare mean predicted and observed."""
    d = pd.DataFrame({"y": np.asarray(y, dtype="float64"), "p": np.asarray(p, dtype="float64")})
    d["band"] = pd.qcut(d["p"].rank(method="first"), bins, labels=False) + 1
    t = d.groupby("band").agg(n=("y", "size"), defaults=("y", "sum"),
                              predicted=("p", "mean"), observed=("y", "mean"))
    t["p_value"] = [binomial_test(r.defaults, r.n, r.predicted) for r in t.itertuples()]
    return t.reset_index()


def binomial_test(defaults: float, n: float, pd_hat: float) -> float:
    """Two-sided p-value that `defaults` out of `n` came from a true PD of `pd_hat`."""
    return float(stats.binomtest(int(defaults), int(n), float(pd_hat)).pvalue)


def psi(expected, actual, bins: int = 10) -> float:
    """Population stability index. Band edges are deciles of `expected`."""
    e = np.asarray(expected, dtype="float64")
    a = np.asarray(actual, dtype="float64")
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    pe = np.histogram(e, edges)[0] / len(e)
    pa = np.histogram(a, edges)[0] / len(a)
    pe, pa = np.clip(pe, 1e-6, None), np.clip(pa, 1e-6, None)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def discrimination(y, p) -> dict:
    return {"n": int(len(y)), "default_rate": float(np.mean(y)), "mean_pd": float(np.mean(p)),
            "auc": auc(y, p), "gini": gini(y, p), "ks": ks(y, p), "brier": brier(y, p)}


def regression(y, yhat) -> dict:
    y, yhat = np.asarray(y, dtype="float64"), np.asarray(yhat, dtype="float64")
    err = yhat - y
    ss_res, ss_tot = np.sum(err ** 2), np.sum((y - y.mean()) ** 2)
    return {"n": int(len(y)), "mean_actual": float(y.mean()), "mean_predicted": float(yhat.mean()),
            "mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2))),
            "r2": float(1 - ss_res / ss_tot)}


# --- Phase 8: validation statistics -------------------------------------------------------------
#
# Correlation-adjusted calibration test. With correlated defaults, a year's default count is not
# Binomial(n, PD): the economy moves every loan together. Under Vasicek, given the factor z each
# loan defaults with p(z) = N((N^-1(PD) - sqrt(rho) z) / sqrt(1 - rho)), independently, so
#     P(D >= d) = integral of P(Binomial(n, p(z)) >= d) phi(z) dz.
# rho = 0 gives the ordinary binomial test; rho > 0 widens the acceptance region.

def vasicek_pvalues(defaults: float, n: float, pd_hat: float, rho: float, grid: int = 4001) -> tuple[float, float]:
    """(P(D >= defaults), P(D <= defaults)) under the Vasicek mixture of binomials."""
    d, n = int(defaults), int(n)
    if rho <= 0:
        return float(stats.binom.sf(d - 1, n, pd_hat)), float(stats.binom.cdf(d, n, pd_hat))
    z = np.linspace(-8, 8, grid)
    w = stats.norm.pdf(z)
    w /= w.sum()
    p = stats.norm.cdf((stats.norm.ppf(pd_hat) - np.sqrt(rho) * z) / np.sqrt(1 - rho))
    return float(w @ stats.binom.sf(d - 1, n, p)), float(w @ stats.binom.cdf(d, n, p))


def traffic_light(p_upper: float, levels=(0.95, 0.999)) -> str:
    """Basel-style zone for under-prediction: green unless the count is beyond the 95% point,
    red beyond the 99.9% point."""
    eps = 1e-12                                     # 1 - 0.95 is 0.05000000000000004 in floating point
    if p_upper >= 1 - levels[0] - eps:
        return "green"
    return "yellow" if p_upper >= 1 - levels[1] - eps else "red"


def _bernoulli_ll(z, y):
    z, y = np.asarray(z, float), np.asarray(y, float)
    return float(np.sum(y * z - np.logaddexp(0, z)))


def offset_shift(z, y) -> tuple[float, float]:
    """Maximum-likelihood shift g in PD = 1 / (1 + exp(-(z + g))), with z fixed (an offset) and
    its standard error. At the optimum the shifted PDs add up to the observed defaults."""
    z, y = np.asarray(z, float), np.asarray(y, float)
    g = 0.0
    for _ in range(50):
        p = 1 / (1 + np.exp(-(z + g)))
        step = (y - p).sum() / (p * (1 - p)).sum()
        g += step
        if abs(step) < 1e-12:
            break
    p = 1 / (1 + np.exp(-(z + g)))
    return float(g), float(1 / np.sqrt((p * (1 - p)).sum()))


def decay_mle(z_base, z_late, y, bounds=(0.0, 1.5)) -> tuple[float, float]:
    """Maximum-likelihood l in PD = 1 / (1 + exp(-(z_base + l * z_late))): how much of today's
    lateness log-odds is still there a year later (l = 0: forgotten, l = 1: unchanged).
    Returns l and its standard error (from the curvature of the log-likelihood)."""
    from scipy.optimize import minimize_scalar
    zb, zl, y = (np.asarray(a, float) for a in (z_base, z_late, y))
    r = minimize_scalar(lambda l: -_bernoulli_ll(zb + l * zl, y), bounds=bounds, method="bounded",
                        options={"xatol": 1e-6})
    lam = float(r.x)
    p = 1 / (1 + np.exp(-(zb + lam * zl)))
    info = float(np.sum(p * (1 - p) * zl ** 2))
    return lam, float(1 / np.sqrt(info)) if info > 0 else np.nan


def pit_test(rates, pd_hat: float, rho: float) -> dict:
    """Probability integral transform of annual default rates under Vasicek(PD, rho): if the
    model is right, u_t = F(rate_t) is uniform on (0, 1). Kolmogorov-Smirnov test, plus the
    lag-1 autocorrelation of N^-1(u_t) (Vasicek assumes independent years)."""
    u = np.clip(np.asarray(_vcdf(np.asarray(rates, float), pd_hat, rho)), 1e-12, 1 - 1e-12)
    ks_stat, ks_p = stats.kstest(u, "uniform")
    q = stats.norm.ppf(u)
    return {"u": u.tolist(), "ks_stat": float(ks_stat), "ks_p": float(ks_p),
            "lag1_autocorrelation": float(np.corrcoef(q[:-1], q[1:])[0, 1]),
            "years_above_q99": int((u > 0.99).sum()), "years_above_q999": int((u > 0.999).sum())}


def _vcdf(x, pd_hat, rho):
    x = np.clip(x, 1e-300, 1 - 1e-16)
    return stats.norm.cdf((np.sqrt(1 - rho) * stats.norm.ppf(x) - stats.norm.ppf(pd_hat)) / np.sqrt(rho))


def residual_rho(observed, predicted) -> float:
    """Correlation left over after a point-in-time PD model: the rho for which each year's
    observed default rate is a Vasicek draw around that year's predicted PD (maximum likelihood
    over the years). This, not the unconditional rho, sets the width of a PIT model's test."""
    from scipy.optimize import minimize_scalar
    x, p = np.asarray(observed, float), np.asarray(predicted, float)
    y = stats.norm.ppf(x)

    def nll(r):
        a = (np.sqrt(1 - r) * y - stats.norm.ppf(p)) / np.sqrt(r)
        return -np.sum(0.5 * np.log((1 - r) / r) + 0.5 * y ** 2 - 0.5 * a ** 2)
    return float(minimize_scalar(nll, bounds=(1e-6, 0.5), method="bounded", options={"xatol": 1e-8}).x)
