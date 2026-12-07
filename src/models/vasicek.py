"""One-factor Vasicek model (the Gaussian base case).

Model
-----
Each borrower i has a latent "asset value"

    X_i = sqrt(rho) * Z + sqrt(1 - rho) * e_i,     Z, e_i ~ N(0, 1) independent

Z is the economy (shared by everyone), e_i is borrower-specific luck. Borrower i
defaults when X_i falls below the threshold c = Phi^-1(PD). Given the economy Z = z,
borrowers default independently with probability

    p(z) = Phi( (Phi^-1(PD) - sqrt(rho) * z) / sqrt(1 - rho) )          (conditional PD)

In a large portfolio of identical loans ("large homogeneous pool", LHP) the law of
large numbers makes the default FRACTION equal p(Z), so the fraction X has the
Vasicek distribution:

    P(X <= x) = Phi( (sqrt(1 - rho) * Phi^-1(x) - Phi^-1(PD)) / sqrt(rho) )

Its alpha-quantile (a bad year that is beaten only with probability 1 - alpha) is

    x_alpha = Phi( (Phi^-1(PD) + sqrt(rho) * Phi^-1(alpha)) / sqrt(1 - rho) )

which is exactly the "worst-case default rate" inside the Basel IRB formula.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats
from scipy.special import logsumexp

N = stats.norm


# --- The distribution ----------------------------------------------------------

def conditional_pd(pd, rho, z):
    """Default probability once the economy is known to be z (z < 0 = bad)."""
    return N.cdf((N.ppf(pd) - np.sqrt(rho) * np.asarray(z)) / np.sqrt(1 - rho))


def cdf(x, pd, rho):
    """P(default fraction <= x)."""
    x = np.clip(np.asarray(x, dtype=float), 1e-300, 1 - 1e-16)
    return N.cdf((np.sqrt(1 - rho) * N.ppf(x) - N.ppf(pd)) / np.sqrt(rho))


def ppf(alpha, pd, rho):
    """Default fraction exceeded only with probability 1 - alpha."""
    return N.cdf((N.ppf(pd) + np.sqrt(rho) * N.ppf(alpha)) / np.sqrt(1 - rho))


def pdf(x, pd, rho):
    """Density of the default fraction."""
    x = np.asarray(x, dtype=float)
    y = N.ppf(x)
    a = (np.sqrt(1 - rho) * y - N.ppf(pd)) / np.sqrt(rho)
    return np.sqrt((1 - rho) / rho) * np.exp(0.5 * y ** 2 - 0.5 * a ** 2)


def sample(pd, rho, size, rng=None):
    """Draw default fractions (one per simulated year)."""
    rng = np.random.default_rng(rng)
    return conditional_pd(pd, rho, rng.standard_normal(size))


def default_correlation(pd, rho):
    """Correlation between two borrowers' default indicators. Much smaller than rho:
    with PD 2% and rho 15% it is only ~3%, which is why 'asset correlation' and
    'default correlation' must never be mixed up."""
    c = N.ppf(pd)
    joint = stats.multivariate_normal(mean=[0, 0], cov=[[1, rho], [rho, 1]]).cdf([c, c])
    return (joint - pd ** 2) / (pd * (1 - pd))


# --- Basel IRB -------------------------------------------------------------------

def basel_rho(pd, asset_class: str):
    """Asset correlation that Basel prescribes (CRE31.5, CRE31.14-16)."""
    pd = np.asarray(pd, dtype=float)
    if asset_class == "mortgage":
        return np.full_like(pd, 0.15)
    if asset_class == "qrre":                       # credit cards etc.
        return np.full_like(pd, 0.04)
    if asset_class == "other_retail":
        w = (1 - np.exp(-35 * pd)) / (1 - np.exp(-35))
        return 0.03 * w + 0.16 * (1 - w)
    if asset_class == "corporate":
        w = (1 - np.exp(-50 * pd)) / (1 - np.exp(-50))
        return 0.12 * w + 0.24 * (1 - w)
    raise ValueError(asset_class)


def basel_capital(pd, lgd, rho, alpha=0.999):
    """Capital per unit of exposure, K = LGD * (worst-case PD - PD).
    Retail form (no maturity adjustment). Expected loss PD*LGD is covered by
    provisions; capital covers only the UNexpected part."""
    return lgd * (ppf(alpha, pd, rho) - pd)


# --- Estimating PD and rho from a history of default rates ----------------------

@dataclass
class Fit:
    pd: float
    rho: float
    method: str
    n_obs: int
    loglik: float = np.nan

    def as_dict(self):
        return {"method": self.method, "pd": self.pd, "rho": self.rho, "n_obs": self.n_obs,
                "loglik": self.loglik}


def fit_mle(rates) -> Fit:
    """Maximum likelihood on observed default fractions (closed form).

    If X ~ Vasicek(PD, rho) then Phi^-1(X) is Normal with
        mean  mu    = Phi^-1(PD) / sqrt(1 - rho)
        var   s^2   = rho / (1 - rho)
    so the MLE is just the sample mean and (population) variance of Phi^-1(X):
        rho = s^2 / (1 + s^2),   PD = Phi(mu * sqrt(1 - rho)).
    Zero rates (no defaults at all) have Phi^-1 = -inf and must be handled first.
    """
    x = np.asarray(rates, dtype=float)
    if np.any(x <= 0) or np.any(x >= 1):
        raise ValueError("rates must be strictly between 0 and 1")
    y = N.ppf(x)
    mu, s2 = y.mean(), y.var()
    rho = s2 / (1 + s2)
    pd = N.cdf(mu * np.sqrt(1 - rho))
    ll = np.sum(np.log(pdf(x, pd, rho)))
    return Fit(float(pd), float(rho), "MLE (probit)", len(x), float(ll))


def fit_moments(rates) -> Fit:
    """Method of moments: match the mean and variance of the observed rates.
    Uses E[X] = PD and Var[X] = Phi2(c, c; rho) - PD^2, where Phi2 is the
    bivariate normal CDF and c = Phi^-1(PD)."""
    x = np.asarray(rates, dtype=float)
    pd, var = x.mean(), x.var()
    c = N.ppf(pd)

    def gap(r):
        joint = stats.multivariate_normal(mean=[0, 0], cov=[[1, r], [r, 1]]).cdf([c, c])
        return joint - pd ** 2 - var

    rho = optimize.brentq(gap, 1e-6, 0.99)
    return Fit(float(pd), float(rho), "Method of moments", len(x))


def fit_binomial_mle(n_default, n_at_risk, start: Fit | None = None, grid: int = 4001) -> Fit:
    """MLE that also allows for sampling noise.

    An observed default rate d/n is noisier than the true p(Z) when n is small: a
    region with 500 loans can show 0% or 1% by chance. Ignoring that noise makes the
    rates look more volatile, so rho comes out too high. Here each period's default
    COUNT is Binomial(n, p(Z)) and Z is integrated out on a fine grid:

        L_t = integral Binom(d_t; n_t, p(z)) phi(z) dz
    """
    d = np.asarray(n_default, dtype=float)
    n = np.asarray(n_at_risk, dtype=float)
    z = np.linspace(-8, 8, grid)
    logw = N.logpdf(z) + np.log(z[1] - z[0])          # grid weights for phi(z) dz

    def negll(theta):
        pd = N.cdf(theta[0])
        rho = 1 / (1 + np.exp(-theta[1]))
        p = np.clip(conditional_pd(pd, rho, z), 1e-15, 1 - 1e-15)     # (grid,)
        lp = stats.binom.logpmf(d[:, None], n[:, None], p[None, :])    # (T, grid)
        return -np.sum(logsumexp(lp + logw[None, :], axis=1))

    if start is None:
        start = fit_mle(np.clip(d / n, 1e-6, None))
    th0 = [N.ppf(start.pd), np.log(start.rho / (1 - start.rho))]
    res = optimize.minimize(negll, th0, method="Nelder-Mead",
                            options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 4000})
    pd = float(N.cdf(res.x[0]))
    rho = float(1 / (1 + np.exp(-res.x[1])))
    return Fit(pd, rho, "MLE (binomial, noise-corrected)", len(d), float(-res.fun))


def block_bootstrap(rates, fit_fn=fit_mle, block: int = 3, n_boot: int = 2000, seed: int = 42):
    """Moving-block bootstrap of (PD, rho).

    Bad years come in runs (2008-2011), so resampling single years would break the
    runs apart and understate uncertainty. Blocks of consecutive years keep them.
    Returns an array of shape (n_boot, 2): columns PD, rho.
    """
    x = np.asarray(rates, dtype=float)
    T = len(x)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(T / block))
    out = np.empty((n_boot, 2))
    for b in range(n_boot):
        starts = rng.integers(0, T - block + 1, n_blocks)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:T]
        f = fit_fn(x[idx])
        out[b] = f.pd, f.rho
    return out


def return_period(x, pd, rho):
    """'1 in N years': how rare a default rate at least as bad as x is."""
    tail = 1 - cdf(x, pd, rho)
    return np.where(tail > 0, 1 / tail, np.inf)
