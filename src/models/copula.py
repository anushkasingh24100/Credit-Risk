"""Phase 6: the multivariate (regional multi-factor) Gaussian copula.

The one-factor model of Phase 5 puts every borrower on one national economy Z. Here the
economy has four parts, one per US Census region, and the regions are correlated:

    Y = (Y_NE, Y_MW, Y_S, Y_W) ~ N(0, Sigma),   Y = L Z,  L = chol(Sigma),  Z ~ N(0, I)
    X_i = sqrt(rho_r) Y_r + sqrt(1 - rho_r) e_i     borrower i in region r, e_i ~ N(0, 1)
    default  <=>  X_i < N^-1(PD_i)                  so P(default) = PD_i exactly

The latent X are jointly normal with corr(X_i, X_j) = sqrt(rho_r rho_s) Sigma_rs: the joint
default behaviour is a Gaussian copula with that correlation matrix. Each region on its own
is a Vasicek model, p_i(y) = N((N^-1(PD_i) - sqrt(rho_r) y) / sqrt(1 - rho_r)).

Part A. Estimate (rho_r, Sigma) from regional annual default rates, 2000-2019. If the
        region's rate follows its Vasicek distribution, N^-1(rate) is normal with variance
        rho_r/(1 - rho_r), and the correlation of the probit rates of two regions equals the
        correlation of their factors, Sigma_rs. So Sigma is the correlation matrix of the
        probit rates (the maximum-likelihood estimate under the model).
Part B. Check Sigma and the copula: symmetric, unit diagonal, positive definite, Cholesky
        L L' = Sigma; simulated factors reproduce Sigma; uniform margins; Kendall's tau and
        Spearman's rho match their closed forms; joint default probabilities match the
        bivariate normal; no tail dependence.
Part C. The 31 Dec 2019 book's loss distribution with regional factors. Within a region the
        pool is treated as large (the loss is its conditional expectation given Y_r); the
        loan-by-loan simulation with idiosyncratic defaults is Phase 7. With every region
        perfectly correlated (Sigma = 1) and rho_r = 0.15 the model collapses to Phase 5.

Indicative and educational; no regulatory compliance claim.
Run:  python -m src.models.copula      (~1-2 minutes; writes data/outputs/phase6/)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

from src.config import CFG, path
from src.data.geo import region as region_of
from src.models import capital as cap
from src.models import vasicek as v
from src.utils import Log, ensure_dir

PROC = path("processed")
OUT = path("outputs") / "phase6"
OUT5 = path("outputs") / "phase5"
C = CFG["copula"]
REGIONS = list(C["regions"])
N = stats.norm
APPROVED = "approved (forbearance excluded)"


# --- Part B tools: correlation matrices (unit-tested) ------------------------------------

def check_correlation(S, tol: float = 1e-10) -> dict:
    """What makes a matrix a valid correlation matrix, item by item."""
    S = np.asarray(S, float)
    eig = np.linalg.eigvalsh((S + S.T) / 2)
    return {"square": S.ndim == 2 and S.shape[0] == S.shape[1],
            "symmetric": bool(np.allclose(S, S.T, atol=tol)),
            "unit_diagonal": bool(np.allclose(np.diag(S), 1, atol=tol)),
            "entries_in_[-1,1]": bool(np.all(np.abs(S) <= 1 + tol)),
            "min_eigenvalue": float(eig.min()),
            "positive_definite": bool(eig.min() > tol),
            "condition_number": float(eig.max() / eig.min()) if eig.min() > 0 else np.inf}


def is_correlation_matrix(S, tol: float = 1e-10) -> bool:
    c = check_correlation(S, tol)
    return c["square"] and c["symmetric"] and c["unit_diagonal"] and c["entries_in_[-1,1]"] and c["min_eigenvalue"] >= -tol


def cholesky(S) -> np.ndarray:
    """Lower-triangular L with L L' = S. Refuses anything that is not a positive-definite
    correlation matrix, rather than letting numpy fail later or silently mis-simulate."""
    c = check_correlation(S)
    if not (c["symmetric"] and c["unit_diagonal"] and c["entries_in_[-1,1]"]):
        raise ValueError(f"not a correlation matrix: {c}")
    if not c["positive_definite"]:
        raise ValueError(f"correlation matrix is not positive definite (min eigenvalue {c['min_eigenvalue']:.3g}); "
                         "repair it first with nearest_correlation()")
    return np.linalg.cholesky(np.asarray(S, float))


def nearest_correlation(A, tol: float = 1e-10, max_iter: int = 1000, eig_floor: float = 1e-8) -> np.ndarray:
    """Higham (2002) alternating projections with Dykstra's correction: the nearest
    correlation matrix (Frobenius norm) to a symmetric A. Used when a hand-set or
    stressed matrix is not positive semi-definite; a final eigenvalue floor makes it
    strictly positive definite so that Cholesky works."""
    A = (np.asarray(A, float) + np.asarray(A, float).T) / 2
    Y, dS = A.copy(), np.zeros_like(A)
    for _ in range(max_iter):
        R = Y - dS
        w, V = np.linalg.eigh(R)
        X = (V * np.maximum(w, 0)) @ V.T                  # project onto the PSD cone
        dS = X - R
        Y_new = X.copy()
        np.fill_diagonal(Y_new, 1.0)                      # project onto unit-diagonal matrices
        if np.linalg.norm(Y_new - Y, "fro") / max(np.linalg.norm(Y, "fro"), 1) < tol:
            Y = Y_new
            break
        Y = Y_new
    w, V = np.linalg.eigh(Y)
    Y = (V * np.maximum(w, eig_floor)) @ V.T
    d = np.sqrt(np.diag(Y))
    Y = Y / np.outer(d, d)
    return (Y + Y.T) / 2


# --- The copula (unit-tested) ------------------------------------------------------------

def asset_correlation(rho, Sigma) -> np.ndarray:
    """Correlation of two different borrowers' latent asset values, by region pair:
    sqrt(rho_r rho_s) Sigma_rs (same region: rho_r)."""
    s = np.sqrt(np.asarray(rho, float))
    return np.outer(s, s) * np.asarray(Sigma, float)


def sample_factors(Sigma, n: int, rng=None, Z=None) -> np.ndarray:
    """n draws of the regional factors Y = L Z (rows are scenarios)."""
    L = cholesky(Sigma)
    if Z is None:
        rng = rng or np.random.default_rng()
        Z = rng.standard_normal((n, L.shape[0]))
    return Z @ L.T


def sample_copula(Sigma, n: int, rng=None) -> np.ndarray:
    """n draws from the Gaussian copula: U = N(Y), each column uniform on (0, 1)."""
    return N.cdf(sample_factors(Sigma, n, rng))


def bivariate_normal_cdf(a, b, r) -> float:
    if abs(r) < 1e-15:
        return float(N.cdf(a) * N.cdf(b))
    return float(stats.multivariate_normal.cdf([a, b], mean=[0, 0], cov=[[1, r], [r, 1]]))


def joint_default_prob(p1, p2, r) -> float:
    """P(both default) for two borrowers with PDs p1, p2 and asset correlation r."""
    return bivariate_normal_cdf(N.ppf(p1), N.ppf(p2), r)


def default_correlation(p1, p2, r) -> float:
    """Correlation of the two 0/1 default indicators (much smaller than r)."""
    p12 = joint_default_prob(p1, p2, r)
    return (p12 - p1 * p2) / np.sqrt(p1 * (1 - p1) * p2 * (1 - p2))


def kendall_tau(r):
    return 2 / np.pi * np.arcsin(r)


def spearman_rho(r):
    return 6 / np.pi * np.arcsin(np.asarray(r) / 2)


def lower_tail_ratio(q, r) -> float:
    """P(U2 <= q | U1 <= q) for the Gaussian copula. It tends to 0 as q -> 0 whenever
    r < 1: the Gaussian copula has no tail dependence."""
    a = N.ppf(q)
    return bivariate_normal_cdf(a, a, r) / q


# --- Part A: estimation ------------------------------------------------------------------

def regional_rates(years, definition: str = APPROVED, value: str = "default_rate") -> pd.DataFrame:
    a = pd.read_parquet(PROC / "default_rates_annual.parquet")
    a = a[(a["definition"] == definition) & a["group"].isin(REGIONS)]
    w = a.pivot(index="year", columns="group", values=value)[REGIONS]
    return w.loc[years[0]:years[1]]


def fit_factor_model(rates: pd.DataFrame, differences: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per region: probit mean and (population) variance, rho_r = s^2/(1 + s^2), and
    PD_r = N(mean x sqrt(1 - rho_r)), as the Phase 5 probit MLE. Sigma = correlation
    matrix of the probit rates (levels), or of their year-on-year changes."""
    y = pd.DataFrame(N.ppf(rates.to_numpy()), index=rates.index, columns=rates.columns)
    m, s2 = y.mean(), y.var(ddof=0)
    rho = s2 / (1 + s2)
    params = pd.DataFrame({"probit_mean": m, "probit_var": s2, "rho": rho,
                           "pd": N.cdf(m * np.sqrt(1 - rho)), "mean_rate": rates.mean(),
                           "n_years": len(rates)})
    yy = y.diff().dropna() if differences else y
    Sigma = pd.DataFrame(np.corrcoef(yy.to_numpy().T), index=rates.columns, columns=rates.columns)
    return params, Sigma


def implied_factors(rates: pd.DataFrame, params: pd.DataFrame) -> pd.DataFrame:
    """The factor value each year that reproduces the observed regional rate:
    Y_rt = (N^-1(PD_r) - sqrt(1 - rho_r) N^-1(rate_rt)) / sqrt(rho_r). Negative = a bad year."""
    p = params.loc[rates.columns]
    y = N.ppf(rates.to_numpy())
    Y = (N.ppf(p["pd"].to_numpy()) - np.sqrt(1 - p["rho"].to_numpy()) * y) / np.sqrt(p["rho"].to_numpy())
    return pd.DataFrame(Y, index=rates.index, columns=rates.columns)


def bootstrap_sigma(rates: pd.DataFrame, block: int, n_boot: int, seed: int):
    """Moving-block bootstrap over years, resampling all regions together (so the
    cross-region dependence in each year is kept). Returns the resampled Sigma's and
    rho's, and how many resampled matrices needed a positive-definite repair."""
    x = rates.to_numpy()
    T, k = x.shape
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(T / block))
    sig, rho, repaired = np.empty((n_boot, k, k)), np.empty((n_boot, k)), 0
    for b in range(n_boot):
        starts = rng.integers(0, T - block + 1, nb)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:T]
        p, S = fit_factor_model(pd.DataFrame(x[idx], columns=rates.columns))
        S = S.to_numpy()
        if not check_correlation(S)["positive_definite"]:
            S, repaired = nearest_correlation(S), repaired + 1
        sig[b], rho[b] = S, p["rho"].to_numpy()
    return sig, rho, repaired


# --- Part C: the book's loss with regional factors --------------------------------------

def regional_loss_grid(book: pd.DataFrame, rho_by_region: dict, grid: np.ndarray) -> np.ndarray:
    """L_r(y) = sum over loans in region r of EAD LGD p_i(y), on a grid of y (one row per
    region). Decreasing in y. Interpolating it is exact to grid precision and makes a
    million factor scenarios cheap."""
    out = np.zeros((len(REGIONS), grid.size))
    for j, r in enumerate(REGIONS):
        b = book[book["region"] == r]
        if len(b):
            out[j] = cap.portfolio_loss(grid, b["ead"].to_numpy(), b["lgd"].to_numpy(), b["pd"].to_numpy(),
                                        rho_by_region[r])
    return out


def losses_from_factors(Y: np.ndarray, Lgrid: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Regional losses for each scenario (n x regions)."""
    return np.column_stack([np.interp(Y[:, j], grid, Lgrid[j]) for j in range(Lgrid.shape[0])])


def expected_loss(Lgrid: np.ndarray, grid: np.ndarray) -> float:
    """E[L] = sum_r E[L_r(Y_r)] with Y_r standard normal: it does not depend on Sigma."""
    return float(sum(np.trapezoid(Lgrid[j] * N.pdf(grid), grid) for j in range(Lgrid.shape[0])))


def comonotone_quantile(Lgrid: np.ndarray, grid: np.ndarray, alpha: float) -> float:
    """No-diversification bound: all regions hit their alpha-worst year together. Because
    each L_r is decreasing in Y_r, this is sum_r L_r(N^-1(1 - alpha))."""
    z = N.ppf(1 - alpha)
    return float(sum(np.interp(z, grid, Lgrid[j]) for j in range(Lgrid.shape[0])))


def quantile_ci(L: np.ndarray, alpha: float, level: float = 0.95) -> tuple[float, float, float]:
    """The alpha-quantile and a distribution-free confidence interval from order statistics:
    the number of draws below the true quantile is Binomial(n, alpha)."""
    n = L.size
    s = np.sort(L)
    zc = N.ppf(0.5 + level / 2)
    k = n * alpha
    lo = int(np.clip(np.floor(k - zc * np.sqrt(k * (1 - alpha))), 0, n - 1))
    hi = int(np.clip(np.ceil(k + zc * np.sqrt(k * (1 - alpha))), 0, n - 1))
    return float(np.quantile(L, alpha)), float(s[lo]), float(s[hi])


def load_book() -> pd.DataFrame:
    """The Phase 5 performing book with its primary IRB inputs (TTC PD, downturn LGD)."""
    b = pd.read_parquet(OUT5 / "irb_loans.parquet", columns=["loan_id", "state", "ead", "pd_irb", "lgd_irb", "capital",
                                                              "el_reg"])
    b = b.rename(columns={"pd_irb": "pd", "lgd_irb": "lgd"})
    b["region"] = b["state"].map(region_of)
    return b


# --- Run -----------------------------------------------------------------------------------

def main():
    log = Log("Phase 6: multivariate (regional) Gaussian copula")
    ensure_dir(OUT)
    seed = CFG["compute"]["seed"]
    a, b = C["estimation_years"]

    # A -------------------------------------------------------------------------------
    log.step(f"A. Regional factor model from annual default rates {a}-{b}")
    rates = regional_rates(C["estimation_years"])
    params, Sigma = fit_factor_model(rates)
    _, Sigma_diff = fit_factor_model(rates, differences=True)
    params_full, Sigma_full = fit_factor_model(regional_rates(C["full_years"]))
    p5 = pd.read_csv(OUT5 / "rho_estimates.csv")
    p5r = p5[(p5["group"].isin(REGIONS)) & p5["method"].str.startswith("MLE (binomial")].set_index("group")
    params["rho_phase5_binomial"] = p5r.loc[REGIONS, "rho"]
    params["pd_phase5_binomial"] = p5r.loc[REGIONS, "pd"]
    rho_nat = float(p5[(p5["group"] == "US") & (p5["definition"] == APPROVED) & p5["method"].str.startswith("MLE (probit")
                       & p5["window"].str.contains("reporting")]["rho"].iloc[0])
    params.to_csv(OUT / "copula_factor_estimates.csv", index_label="region")
    Sigma.to_csv(OUT / "copula_sigma.csv")
    Sigma_diff.to_csv(OUT / "copula_sigma_differences.csv")
    Sigma_full.to_csv(OUT / "copula_sigma_2000_2025.csv")
    rates.to_csv(OUT / "regional_default_rates.csv")
    Yhat = implied_factors(rates, params)
    Yhat.to_csv(OUT / "copula_implied_factors.csv")
    log.info(params.round(5).to_string())
    log.info("Sigma (probit levels):\n" + Sigma.round(4).to_string())
    log.info("Sigma (year-on-year changes):\n" + Sigma_diff.round(4).to_string())

    # national consistency: the at-risk-weighted average pair correlation vs Phase 5's national rho
    nr = regional_rates(C["estimation_years"], value="n_at_risk").sum()
    w = (nr / nr.sum()).to_numpy()
    R_est = asset_correlation(params["rho"].to_numpy(), Sigma.to_numpy())
    avg_pair = float(w @ R_est @ w)

    # B -------------------------------------------------------------------------------
    log.step("B. Correlation-matrix and copula checks")
    S = Sigma.to_numpy()
    chk = check_correlation(S)
    L = cholesky(S)
    eig = np.linalg.eigvalsh(S)[::-1]
    pd.DataFrame(L, index=REGIONS, columns=REGIONS).to_csv(OUT / "copula_cholesky.csv")
    pd.DataFrame({"eigenvalue": eig, "share": eig / eig.sum()}).to_csv(OUT / "copula_eigen.csv", index_label="k")
    rng = np.random.default_rng(seed)
    n_chk = C["check_draws"]
    Yc = sample_factors(S, n_chk, rng)
    Uc = N.cdf(Yc)
    sim_corr = np.corrcoef(Yc.T)
    ks = [float(stats.kstest(Uc[:, j], "uniform").pvalue) for j in range(len(REGIONS))]
    i_max = np.unravel_index(np.argmax(np.where(np.eye(4) == 1, -1, S)), S.shape)
    r_max = float(S[i_max])
    sub = Uc[:20_000]
    tau_hat = float(stats.kendalltau(sub[:, i_max[0]], sub[:, i_max[1]]).statistic)
    sp_hat = float(stats.spearmanr(Uc[:, i_max[0]], Uc[:, i_max[1]]).statistic)
    tail = []
    for q in (0.1, 0.01, 0.001):
        both = np.mean((Uc[:, i_max[0]] <= q) & (Uc[:, i_max[1]] <= q)) / q
        tail.append({"q": q, "analytic": lower_tail_ratio(q, r_max), "monte_carlo": float(both)})
    for q in (1e-4, 1e-6, 1e-9, 1e-12):
        tail.append({"q": q, "analytic": lower_tail_ratio(q, r_max), "monte_carlo": np.nan})
    tail = pd.DataFrame(tail)
    tail.to_csv(OUT / "copula_tail_ratio.csv", index=False)
    checks = {**chk, "cholesky_max_abs_error": float(np.abs(L @ L.T - S).max()),
              "check_draws": n_chk, "sim_corr_max_abs_error": float(np.abs(sim_corr - S).max()),
              "ks_pvalues_uniform": ks, "most_correlated_pair": [REGIONS[i_max[0]], REGIONS[i_max[1]]],
              "r_max": r_max, "kendall_tau_formula": float(kendall_tau(r_max)), "kendall_tau_sample_20k": tau_hat,
              "spearman_formula": float(spearman_rho(r_max)), "spearman_sample": sp_hat}
    log.info(json.dumps({k: (np.round(x, 5).tolist() if isinstance(x, list) and not isinstance(x[0], str) else x)
                         for k, x in checks.items()}, default=float))
    log.info("tail ratio P(U2<=q | U1<=q):\n" + tail.round(4).to_string(index=False))

    # pair table: what Sigma means for two borrowers
    book = load_book()
    pd_reg = (book["pd"] * book["ead"]).groupby(book["region"]).sum() / book.groupby("region")["ead"].sum()
    rows = []
    for i, r in enumerate(REGIONS):
        for j, s in enumerate(REGIONS):
            if j < i:
                continue
            for lab, rr in (("regulatory 0.15", np.full(4, C["primary_loading"])), ("estimated", params["rho"].to_numpy())):
                ac = asset_correlation(rr, S)[i, j]
                p1, p2 = 0.01, 0.01
                q1, q2 = float(pd_reg[r]), float(pd_reg[s])
                rows.append({"region_1": r, "region_2": s, "loadings": lab, "factor_corr": S[i, j], "asset_corr": ac,
                             "joint_pd_1pct": joint_default_prob(p1, p2, ac), "default_corr_1pct": default_correlation(p1, p2, ac),
                             "book_pd_1": q1, "book_pd_2": q2, "joint_pd_book": joint_default_prob(q1, q2, ac),
                             "default_corr_book": default_correlation(q1, q2, ac),
                             "joint_pd_if_independent": q1 * q2})
    pairs = pd.DataFrame(rows)
    pairs.to_csv(OUT / "copula_pair_table.csv", index=False)

    # C -------------------------------------------------------------------------------
    log.step("C. Loss distribution of the 31 Dec 2019 book with regional factors")
    G = C["grid"]
    grid = np.linspace(G["lo"], G["hi"], G["n"])
    reg_rho = C["primary_loading"]
    loadings = {"regulatory": {r: reg_rho for r in REGIONS},
                "estimated": params["rho"].to_dict(),
                "national_estimate": {r: rho_nat for r in REGIONS}}
    grids = {k: regional_loss_grid(book, rr, grid) for k, rr in loadings.items()}
    np.save(OUT / "copula_loss_grid_regulatory.npy", grids["regulatory"])
    pd.DataFrame(grids["regulatory"].T, columns=REGIONS).assign(y=grid).to_csv(OUT / "copula_loss_grid_regulatory.csv",
                                                                                 index=False)
    ones, eye = np.ones((4, 4)), np.eye(4)
    variants = [
        ("One factor, rho 0.15 (Phase 5)", "regulatory", None),
        ("Regions, rho_r 0.15, estimated Sigma (primary)", "regulatory", S),
        ("Regions, rho_r 0.15, Sigma from year-on-year changes", "regulatory", Sigma_diff.to_numpy()),
        ("Regions, rho_r 0.15, Sigma 2000-2025", "regulatory", Sigma_full.to_numpy()),
        ("Regions, rho_r 0.15, independent regions (Sigma = I)", "regulatory", eye),
        (f"One factor, estimated national rho {rho_nat:.3f}", "national_estimate", None),
        ("Regions, estimated rho_r and Sigma", "estimated", S),
    ]
    rngc = np.random.default_rng(seed + 1)
    Z = rngc.standard_normal((C["factor_draws"], 4))       # common random numbers for every variant
    alphas = C["confidence"]
    el_book = float(book["el_reg"].sum())
    k_book = float(book["capital"].sum())
    rows, store = [], {}
    for name, lk, Sg in variants:
        Lg = grids[lk]
        if Sg is None:                                    # one factor: every region on the same Z
            Lr = losses_from_factors(np.repeat(Z[:, :1], 4, axis=1), Lg, grid)
        else:
            Lr = losses_from_factors(sample_factors(Sg, 0, Z=Z), Lg, grid)
        Ltot = Lr.sum(axis=1)
        store[name] = (Ltot, Lr)
        EL = expected_loss(Lg, grid)
        row = {"variant": name, "loadings": lk, "EL_exact": EL, "EL_mc": float(Ltot.mean())}
        for al in alphas:
            q, lo, hi = quantile_ci(Ltot, al)
            com = comonotone_quantile(Lg, grid, al)
            tag = f"{al * 100:g}"                          # 99, 99.9
            row.update({f"q{tag}": q, f"q{tag}_ci_lo": lo, f"q{tag}_ci_hi": hi, f"ul{tag}": q - EL,
                        f"comonotone_q{tag}": com,
                        f"diversification_benefit_{tag}": 1 - (q - EL) / (com - EL)})
        rows.append(row)
    var = pd.DataFrame(rows)
    one = var.iloc[0]
    var["ul999_vs_phase5"] = var["ul99.9"] / (one["comonotone_q99.9"] - one["EL_exact"]) - 1
    # the same comparison against the one-factor Monte Carlo on the same draws (common random
    # numbers: Y_NE = Z_1 in both), which cancels most of the simulation noise
    same = var["loadings"] == "regulatory"
    var["ul999_vs_onefactor_same_draws"] = np.where(same, var["ul99.9"] / one["ul99.9"] - 1, np.nan)
    var.to_csv(OUT / "copula_loss_variants.csv", index=False)
    show = var[["variant", "EL_exact", "q99.9", "q99.9_ci_lo", "q99.9_ci_hi", "ul99.9", "comonotone_q99.9",
                "diversification_benefit_99.9", "ul999_vs_phase5", "ul999_vs_onefactor_same_draws"]].copy()
    for c in show.columns[1:-3]:
        show[c] = show[c] / 1e6
    log.info(show.round(4).to_string(index=False))
    L_star_p5 = json.loads((OUT5 / "capital_run.json").read_text())["loss_distribution"]["L_star"]
    log.info(f"Phase 5 analytic 99.9% loss {L_star_p5:,.0f}; comonotone bound here {one['comonotone_q99.9']:,.0f}; "
             f"one-factor MC {one['q99.9']:,.0f}")

    # regional make-up of the bad scenarios (descriptive; capital allocation is Phase 7)
    Ltot, Lr = store[variants[1][0]]
    q999 = np.quantile(Ltot, 0.999)
    tailm = Ltot >= q999
    regmix = pd.DataFrame({"region": REGIONS, "ead": [book.loc[book.region == r, "ead"].sum() for r in REGIONS],
                           "el": [book.loc[book.region == r, "el_reg"].sum() for r in REGIONS],
                           "irb_capital": [book.loc[book.region == r, "capital"].sum() for r in REGIONS],
                           "mean_loss_in_worst_0.1pct": Lr[tailm].mean(axis=0),
                           "standalone_q999": [np.interp(N.ppf(0.001), grid, grids["regulatory"][j]) for j in range(4)]})
    regmix.to_csv(OUT / "copula_regional_tail.csv", index=False)
    log.info(regmix.round(0).to_string(index=False))

    # Monte Carlo convergence of the primary 99.9% quantile
    Sp = S
    conv = []
    rngm = np.random.default_rng(seed + 2)
    for n in (1_000, 10_000, 100_000, 1_000_000):
        qs = []
        for rep in range(20 if n < 1_000_000 else 5):
            Lr_ = losses_from_factors(sample_factors(Sp, n, rngm), grids["regulatory"], grid)
            qs.append(np.quantile(Lr_.sum(axis=1), 0.999))
        conv.append({"draws": n, "repeats": len(qs), "mean_q999": float(np.mean(qs)), "sd_q999": float(np.std(qs, ddof=1)),
                     "rel_sd": float(np.std(qs, ddof=1) / np.mean(qs))})
    conv = pd.DataFrame(conv)
    conv.to_csv(OUT / "copula_mc_convergence.csv", index=False)
    log.info(conv.round(5).to_string(index=False))

    # grid-interpolation accuracy: exact L_r(y) at a few points vs the interpolated value
    test_y = np.array([-3.719, -3.0902, -1.2345, 0.4321, 2.5])
    exact = cap.portfolio_loss(test_y, *[book.loc[book.region == "West", c].to_numpy() for c in ("ead", "lgd", "pd")],
                               reg_rho)
    interp = np.interp(test_y, grid, grids["regulatory"][REGIONS.index("West")])
    interp_err = float(np.max(np.abs(interp / exact - 1)))

    # bootstrap: how uncertain is Sigma, and what does that do to the 99.9% loss?
    log.step("Bootstrap of Sigma (3-year blocks, regions resampled together)")
    B = C["bootstrap"]
    sig_b, rho_b, repaired = bootstrap_sigma(rates, B["block"], B["n"], seed)
    Zb = np.random.default_rng(seed + 3).standard_normal((B["draws"], 4))
    ELr = expected_loss(grids["regulatory"], grid)
    com = comonotone_quantile(grids["regulatory"], grid, 0.999)
    qb = np.array([np.quantile(losses_from_factors(sample_factors(sig_b[k], 0, Z=Zb), grids["regulatory"], grid).sum(axis=1),
                               0.999) for k in range(B["n"])])
    iu = np.triu_indices(4, 1)
    boot = pd.DataFrame(sig_b[:, iu[0], iu[1]], columns=[f"{REGIONS[i]}-{REGIONS[j]}" for i, j in zip(*iu)])
    for j, r in enumerate(REGIONS):
        boot[f"rho_{r}"] = rho_b[:, j]
    boot["q999"] = qb
    boot["diversification_benefit"] = 1 - (qb - ELr) / (com - ELr)
    boot.to_csv(OUT / "copula_bootstrap.csv", index=False)
    q_same = float(np.quantile(losses_from_factors(sample_factors(S, 0, Z=Zb), grids["regulatory"], grid).sum(axis=1), 0.999))
    bsum = boot.quantile([0.05, 0.5, 0.95]).T
    bsum.to_csv(OUT / "copula_bootstrap_summary.csv")
    log.info(bsum.round(4).to_string())
    log.info(f"{repaired} of {B['n']} resampled matrices needed a positive-definite repair")

    # hand examples
    log.step("Manual examples")
    S2 = np.array([[1, 0.6], [0.6, 1]])
    L2 = cholesky(S2)
    z2 = np.array([-1.5, 0.5])
    y2 = L2 @ z2
    hand = []
    for name, reg, pdv, eps in (("SYNTHETIC A", 0, 0.02, 0.3), ("SYNTHETIC B", 0, 0.05, -1.2), ("SYNTHETIC C", 1, 0.03, -1.6)):
        rr = 0.15
        x = np.sqrt(rr) * y2[reg] + np.sqrt(1 - rr) * eps
        hand.append({"borrower": name, "region": reg + 1, "pd": pdv, "threshold": N.ppf(pdv), "factor": y2[reg],
                     "eps": eps, "x": x, "defaults": bool(x < N.ppf(pdv)),
                     "conditional_pd": float(v.conditional_pd(pdv, rr, y2[reg]))})
    hand = pd.DataFrame(hand)
    hand.to_csv(OUT / "copula_hand_examples.csv", index=False)
    ac_ab, ac_ac = 0.15, 0.15 * 0.6
    hand_pairs = {"L2": L2.tolist(), "z": z2.tolist(), "y": y2.tolist(),
                  "asset_corr_same_region": ac_ab, "asset_corr_cross_region": ac_ac,
                  "joint_pd_A_C": joint_default_prob(0.02, 0.03, ac_ac),
                  "joint_pd_A_C_independent": 0.02 * 0.03,
                  "default_corr_A_C": default_correlation(0.02, 0.03, ac_ac),
                  "joint_pd_A_B": joint_default_prob(0.02, 0.05, ac_ab),
                  "default_corr_A_B": default_correlation(0.02, 0.05, ac_ab)}
    loan = book[book["loan_id"] == "F12Q40419884"].iloc[0]
    y09 = Yhat.loc[2009]
    real = {"loan_id": loan["loan_id"], "state": loan["state"], "region": loan["region"], "pd": float(loan["pd"]),
            "lgd": float(loan["lgd"]), "ead": float(loan["ead"]), "implied_factors_2009": y09.to_dict(),
            "conditional_pd_2009_west_rho015": float(v.conditional_pd(loan["pd"], reg_rho, y09[loan["region"]])),
            "conditional_pd_2009_west_rho_est": float(v.conditional_pd(loan["pd"], params.loc[loan["region"], "rho"],
                                                                         y09[loan["region"]])),
            "west_loss_at_2009_factor_rho015": float(np.interp(y09["West"], grid, grids["regulatory"][3])),
            "book_loss_at_2009_factors_rho015": float(sum(np.interp(y09[r], grid, grids["regulatory"][j])
                                                          for j, r in enumerate(REGIONS)))}
    log.info(hand.round(5).to_string(index=False))
    log.info(json.dumps(hand_pairs, default=float))
    log.info(json.dumps(real, default=float))

    run = {"estimation_years": C["estimation_years"], "rho_national_phase5": rho_nat,
           "avg_pair_corr_regions_estimated": avg_pair, "at_risk_weights": dict(zip(REGIONS, w.tolist())),
           "checks": checks, "grid_interpolation_max_rel_error": interp_err,
           "phase5_L_star": L_star_p5, "phase5_sum_K_plus_EL": k_book + el_book, "book_EL": el_book,
           "book_EL_quadrature_regulatory": ELr, "comonotone_q999_regulatory": com,
           "bootstrap": {"n": B["n"], "draws": B["draws"], "repaired": repaired, "q999_point_same_draws": q_same},
           "eigen_share_first": float(eig[0] / eig.sum()),
           "hand_pairs": hand_pairs, "real_loan": real, "n_loans": int(len(book)),
           "loans_by_region": book["region"].value_counts().to_dict()}
    (OUT / "copula_run.json").write_text(json.dumps(run, indent=2, default=float))
    log.done()


if __name__ == "__main__":
    main()
