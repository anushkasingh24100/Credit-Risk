"""Phase 7: the portfolio loss engine, VaR, expected shortfall and economic capital.

The engine simulates the 31 Dec 2019 performing book (71,750 loans) for one year:

    1. draw the four regional factors   Y = L Z,  L = chol(Sigma)           (Phase 6)
    2. each loan defaults if            sqrt(rho) Y_r + sqrt(1 - rho) e_i < N^-1(PD_i)
    3. its loss is                      EAD_i x LGD_i
    4. the portfolio loss L is the sum; repeat many times.

From the simulated losses:
    VaR_a = the a-quantile of L;        ES_a = E[L | L >= VaR_a]
    EC    = VaR_99.9% - EL              (economic capital: unexpected loss at the chosen level)
    Euler ES contributions: c_j = E[L_j | L >= VaR_a], which add up exactly to ES_a.

Two engines:
  * loan level: every loan's default is drawn (steps 1-4). Captures name concentration
    (granularity). ~2 minutes per 100,000 scenarios on this machine.
  * factor level (large pool, as Phase 6): the loss given the factors is its conditional
    expectation sum_i EAD_i LGD_i p_i(Y_r). A million scenarios in seconds; used for the
    sensitivities once the loan-level engine has shown how small the granularity effect is.

Sensitivities include LGD linked to the factor through regional house prices (PD-LGD
correlation): H_r(y) = a_r + b_r y is fitted on 2000-2019 regional house-price changes against
the Phase 6 implied factors, and fed through the Phase 3 LGD model.

Indicative and educational; no regulatory compliance claim.
Run:  python -m src.portfolio.loss_engine      (~12 minutes; writes data/outputs/phase7/)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import integrate, stats
from scipy.special import ndtr, ndtri

from src.config import CFG, path
from src.data import macro
from src.data.geo import region as region_of
from src.models import capital as cap
from src.models import copula as cp
from src.models import ecl
from src.models import vasicek as v
from src.utils import Log, ensure_dir

OUT = path("outputs") / "phase7"
OUT3, OUT5, OUT6 = path("outputs") / "phase3", path("outputs") / "phase5", path("outputs") / "phase6"
P, CC, I = CFG["portfolio"], CFG["copula"], CFG["irb"]
REGIONS = cp.REGIONS
N = stats.norm


# --- Risk measures (unit-tested) ---------------------------------------------------------

def tail_count(n: int, alpha: float) -> int:
    """Number of scenarios in the (1 - alpha) tail: at least one."""
    return max(1, int(round(n * (1 - alpha))))


def var_es(L, alpha: float) -> tuple[float, float]:
    """VaR = the alpha-quantile, inf{x : F(x) >= alpha} (the ceil(n alpha)-th smallest loss);
    ES = the average of the worst n(1 - alpha) scenarios."""
    L = np.asarray(L, float)
    k = tail_count(L.size, alpha)
    worst = np.partition(L, L.size - k)[L.size - k:]
    return float(np.quantile(L, alpha, method="inverted_cdf")), float(worst.mean())


def tail_mask(L, alpha: float) -> np.ndarray:
    """The scenarios that make up ES: the n(1 - alpha) largest losses."""
    L = np.asarray(L, float)
    k = tail_count(L.size, alpha)
    m = np.zeros(L.size, bool)
    m[np.argpartition(L, L.size - k)[L.size - k:]] = True
    return m


def es_contributions(L, parts, alpha: float) -> np.ndarray:
    """Euler (ES) contributions of the columns of `parts` (which add up to L): their average
    over the ES tail scenarios. They add up to ES exactly."""
    return np.asarray(parts, float)[tail_mask(L, alpha)].mean(axis=0)


def es_standard_error(L, alpha: float) -> float:
    """Approximate standard error of the ES estimate: sd of the tail draws / sqrt(tail size)."""
    L = np.asarray(L, float)
    t = L[tail_mask(L, alpha)]
    return float(t.std(ddof=1) / np.sqrt(t.size)) if t.size > 1 else np.nan


# --- Loan-level engine ---------------------------------------------------------------------

def simulate_loan_level(book: pd.DataFrame, rho_by_region: dict, Sigma, n: int, chunk: int, seed: int,
                        segments: dict[str, np.ndarray] | None = None) -> dict:
    """Simulate n one-year scenarios loan by loan. `Sigma=None` means one factor (every region
    on the same draw). `segments` maps a name to an integer code per loan; the loss of every
    segment is kept per scenario (for Euler contributions). Returns the factors, the loss by
    region and by segment, and the number of defaults per scenario."""
    reg = book["region"].map({r: j for j, r in enumerate(REGIONS)}).to_numpy()
    rho = np.array([rho_by_region[r] for r in REGIONS])[reg].astype(np.float32)
    a, s = np.sqrt(rho), np.sqrt(1 - rho)
    c = ndtri(book["pd"].to_numpy()).astype(np.float32)
    w = (book["ead"] * book["lgd"]).to_numpy(np.float64)
    cols = [np.eye(4)[reg]]                                    # region one-hot
    names = [f"region:{r}" for r in REGIONS]
    for nm, code in (segments or {}).items():
        k = int(code.max()) + 1
        cols.append(np.eye(k)[code])
        names += [f"{nm}:{j}" for j in range(k)]
    W = (np.hstack(cols) * w[:, None]).astype(np.float32)      # loans x segments, holding EAD x LGD
    Lchol = None if Sigma is None else cp.cholesky(Sigma)
    rng = np.random.default_rng(seed)
    Ys, seg, ndef = np.empty((n, 4)), np.empty((n, W.shape[1])), np.empty(n, np.int64)
    for j in range(0, n, chunk):
        m = min(chunk, n - j)
        Z = rng.standard_normal((m, 4))
        Y = np.repeat(Z[:, :1], 4, axis=1) if Lchol is None else Z @ Lchol.T
        thr = (c[None, :] - a[None, :] * Y.astype(np.float32)[:, reg]) / s[None, :]
        D = rng.standard_normal((m, len(c)), dtype=np.float32) < thr
        seg[j:j + m] = D.astype(np.float32) @ W
        ndef[j:j + m] = D.sum(axis=1)
        Ys[j:j + m] = Y
    return {"Y": Ys, "segments": pd.DataFrame(seg, columns=names), "n_defaults": ndef,
            "loss": seg[:, :4].sum(axis=1)}


# --- Factor-linked LGD (PD-LGD correlation) -----------------------------------------------

def regional_hpi(years, weights: pd.Series) -> pd.DataFrame:
    """Q4-to-Q4 house-price change by region: states weighted by the book's exposure."""
    h = macro.hpi_quarterly()
    h = h[(h["q_index"] % 4 == 3) & h["state"].isin(weights.index)].copy()
    h["year"] = h["q_index"] // 4
    h = h.sort_values(["state", "year"])
    h["chg"] = h.groupby("state")["hpi"].pct_change()
    h["w"], h["region"] = h["state"].map(weights), h["state"].map(region_of)
    h = h.dropna(subset=["chg"])
    out = (h["chg"] * h["w"]).groupby([h["year"], h["region"]]).sum() / h.groupby(["year", "region"])["w"].sum()
    return out.unstack()[REGIONS].loc[years[0]:years[1]]


def fit_lgd_link(H: pd.DataFrame, Yhat: pd.DataFrame) -> pd.DataFrame:
    """H_rt = a_r + b_r Y_rt by least squares, region by region."""
    rows = {}
    for r in REGIONS:
        x, y = Yhat[r].loc[H.index], H[r]
        b, a = np.polyfit(x, y, 1)
        res = y - (a + b * x)
        rows[r] = {"a": a, "b": b, "corr": float(np.corrcoef(x, y)[0, 1]), "resid_sd": float(res.std(ddof=2)),
                   "n_years": len(x), "H_at_z_star": a + b * N.ppf(0.001)}
    return pd.DataFrame(rows).T


def lgd_given_h(book: pd.DataFrame, H, beta: pd.Series, g: float, expo: float) -> np.ndarray:
    """LGD of each loan (columns) for each house-price change H (rows), by moving only the two
    house-price terms of the Phase 3 LGD model away from the best-estimate point (H = g):
    the LTV at default, through the house value x (1 + H)^expo, and the 12-month HPI change.
    At H = g it returns lgd_best exactly. Unfloored."""
    H = np.atleast_1d(np.asarray(H, float))[:, None]
    B = book["ead"].to_numpy()[None, :]
    V = (book["ead"] / (book["est_current_ltv"] / 100)).to_numpy()[None, :]
    ltv = lambda h: np.clip(100 * B / (V * (1 + h) ** expo), 0, 200)
    l0, l1 = ltv(g), ltv(H)
    z0 = np.log(book["lgd_best"].to_numpy() / (1 - book["lgd_best"].to_numpy()))[None, :]
    z = (z0 + beta["ltv_default"] * (l1 - l0)
         + beta["ltv_default_h100"] * (np.maximum(l1 - 100, 0) - np.maximum(l0 - 100, 0))
         + beta["hpi_chg_12m"] * (np.clip(H, -0.3, 0.3) - np.clip(g, -0.3, 0.3)))
    return 1 / (1 + np.exp(-z))


def loss_grid(book: pd.DataFrame, rho_by_region: dict, grid: np.ndarray, lgd_link: dict | None = None) -> np.ndarray:
    """Each region's conditional loss L_r(y) = sum_i EAD_i LGD_i(y) p_i(y) on the grid. With
    lgd_link = {beta, g, expo, a, b, floor} the LGD moves with the factor; otherwise it is
    the book's fixed `lgd` column (and this is copula.regional_loss_grid)."""
    if lgd_link is None:
        return cp.regional_loss_grid(book, rho_by_region, grid)
    out = np.zeros((len(REGIONS), grid.size))
    for j, r in enumerate(REGIONS):
        b = book[book["region"] == r]
        c, ead, rho = ndtri(b["pd"].to_numpy()), b["ead"].to_numpy(), rho_by_region[r]
        for k in range(0, grid.size, 100):
            yy = grid[k:k + 100]
            H = np.maximum(lgd_link["a"][r] + lgd_link["b"][r] * yy, -0.9)
            lgd = np.maximum(lgd_given_h(b, H, lgd_link["beta"], lgd_link["g"], lgd_link["expo"]), lgd_link["floor"])
            p = ndtr((c[None, :] - np.sqrt(rho) * yy[:, None]) / np.sqrt(1 - rho))
            out[j, k:k + 100] = (p * lgd * ead[None, :]).sum(axis=1)
    return out


# --- Hand example (SYNTHETIC) -------------------------------------------------------------

def exact_small_portfolio(w, pd_, rho):
    """Exact loss distribution of a few loans in the one-factor model: every default pattern
    and its probability, integrated over the factor."""
    w, pd_ = np.asarray(w, float), np.asarray(pd_, float)
    n = len(w)
    rows = []
    for k in range(2 ** n):
        d = np.array([(k >> i) & 1 for i in range(n)])
        f = lambda z: np.prod(np.where(d == 1, v.conditional_pd(pd_, rho, z), 1 - v.conditional_pd(pd_, rho, z))) * N.pdf(z)
        prob, _ = integrate.quad(f, -10, 10, epsabs=1e-13)
        rows.append({"pattern": "".join("D" if x else "-" for x in d), "loss": float(d @ w), "prob": prob})
    return pd.DataFrame(rows).sort_values("loss").reset_index(drop=True)


def exact_var_es(dist: pd.DataFrame, alpha: float) -> tuple[float, float]:
    """VaR and ES of a discrete distribution (ES with the fractional atom at VaR)."""
    d = dist.groupby("loss")["prob"].sum().sort_index()
    cdf = d.cumsum()
    var = float(d.index[np.searchsorted(cdf.to_numpy(), alpha - 1e-12)])
    above = d[d.index > var]
    tail_p = 1 - alpha
    es = (float((above.index * above).sum()) + var * (tail_p - float(above.sum()))) / tail_p
    return var, es


# --- Run -------------------------------------------------------------------------------------

def load_book() -> pd.DataFrame:
    b = pd.read_parquet(OUT5 / "irb_loans.parquet")
    b["region"] = b["state"].map(region_of)
    b["pd_band"] = pd.cut(b["pd_irb"], P["pd_bands"], right=False, labels=False).astype(int)
    return b


def summarise(L: np.ndarray, el: float, alphas, ci: bool = True) -> dict:
    out = {"EL": el, "mean_loss": float(L.mean())}
    for al in alphas:
        tag = f"{al * 100:g}"
        var, es = var_es(L, al)
        out[f"VaR{tag}"], out[f"ES{tag}"] = var, es
        out[f"ES{tag}_se"] = es_standard_error(L, al)
        if ci:
            _, lo, hi = cp.quantile_ci(L, al)
            out[f"VaR{tag}_ci_lo"], out[f"VaR{tag}_ci_hi"] = lo, hi
    tag = f"{P['ec_confidence'] * 100:g}"
    out["EC_VaR"] = out[f"VaR{tag}"] - el
    out["EC_ES"] = out[f"ES{tag}"] - el
    return out


def main():
    log = Log("Phase 7: portfolio loss engine, VaR, ES and economic capital")
    ensure_dir(OUT)
    seed = CFG["compute"]["seed"]
    alphas = P["confidence"]
    a_ec = P["ec_confidence"]
    G = CC["grid"]
    grid = np.linspace(G["lo"], G["hi"], G["n"])

    book = load_book()
    Sigma = pd.read_csv(OUT6 / "copula_sigma.csv", index_col=0).loc[REGIONS, REGIONS].to_numpy()
    Sigma_diff = pd.read_csv(OUT6 / "copula_sigma_differences.csv", index_col=0).loc[REGIONS, REGIONS].to_numpy()
    params = pd.read_csv(OUT6 / "copula_factor_estimates.csv", index_col=0)
    run6 = json.loads((OUT6 / "copula_run.json").read_text())
    run5 = json.loads((OUT5 / "capital_run.json").read_text())
    rho_reg = {r: CC["primary_loading"] for r in REGIONS}
    rho_est = params["rho"].to_dict()
    rho_nat = {r: run6["rho_national_phase5"] for r in REGIONS}
    irb_k_perf = float(book["capital"].sum())
    log.info(f"{len(book):,} performing loans, EAD {book['ead'].sum() / 1e9:.3f}bn; IRB capital (performing) "
             f"{irb_k_perf / 1e6:.2f}M; regulatory EL {book['el_reg'].sum() / 1e6:.2f}M")

    # inputs for each view
    prim = book.assign(pd=book["pd_irb"], lgd=book["lgd_irb"])
    pit = book.assign(pd=book["pd_pit"], lgd=book["lgd_irb"])
    best = book.assign(pd=book["pd_irb"], lgd=np.maximum(book["lgd_best"], I["lgd_floor"]))

    # A. Factor-linked LGD ---------------------------------------------------------------
    log.step("A. House prices vs regional factors (for LGD that moves with the economy)")
    wts = book.groupby("state")["ead"].sum()
    H = regional_hpi(P["lgd_link_years"], wts)
    Yhat = pd.read_csv(OUT6 / "copula_implied_factors.csv", index_col=0).loc[H.index]
    link = fit_lgd_link(H, Yhat)
    H.to_csv(OUT / "regional_hpi_change.csv")
    link.to_csv(OUT / "lgd_link.csv", index_label="region")
    log.info(link.round(4).to_string())
    beta_lgd = pd.read_csv(OUT3 / "lgd_coefficients.csv").set_index("term")["coef"]
    g = ecl.scenarios()[1]["hpi_chg"]
    L_link = {"beta": beta_lgd, "g": g, "expo": P["house_value_exponent"], "a": link["a"].to_dict(),
              "b": link["b"].to_dict(), "floor": I["lgd_floor"]}
    chk_best = lgd_given_h(book.iloc[:2000], g, beta_lgd, g, P["house_value_exponent"])[0]
    link_recon = float(np.max(np.abs(chk_best - book["lgd_best"].iloc[:2000].to_numpy())))
    log.info(f"base house-price change g = {g:.4%}; LGD(H = g) vs Phase 5 best estimate: max diff {link_recon:.2e}")

    # B. Factor engine: every view on the same million draws -------------------------------
    log.step("B. Factor-level engine: 1,000,000 scenarios, all views")
    grids = {
        "primary": loss_grid(prim, rho_reg, grid),
        "pit": loss_grid(pit, rho_reg, grid),
        "best_lgd": loss_grid(best, rho_reg, grid),
        "linked_lgd": loss_grid(prim, rho_reg, grid, L_link),
        "est_rho": loss_grid(prim, rho_est, grid),
        "nat_rho": loss_grid(prim, rho_nat, grid),
        "economic": loss_grid(pit, rho_est, grid, L_link),
    }
    Z = np.random.default_rng(seed + 1).standard_normal((CC["factor_draws"], 4))   # = Phase 6's draws
    views = [("Primary: regions, rho 0.15, TTC PD, downturn LGD", "primary", Sigma),
             ("One factor, rho 0.15 (the IRB model)", "primary", None),
             ("Sigma from year-on-year changes (C2)", "primary", Sigma_diff),
             ("Estimated loadings rho_r (C3)", "est_rho", Sigma),
             (f"One factor, estimated national rho {run6['rho_national_phase5']:.3f} (V1)", "nat_rho", None),
             ("Point-in-time PD instead of TTC", "pit", Sigma),
             ("Best-estimate LGD instead of downturn (fixed)", "best_lgd", Sigma),
             ("LGD linked to the factor via house prices (PD-LGD correlation)", "linked_lgd", Sigma),
             ("Economic view: PIT PD, estimated rho_r, linked LGD", "economic", Sigma)]
    rows, keep = [], {}
    for name, gk, S in views:
        Y = np.repeat(Z[:, :1], 4, axis=1) if S is None else cp.sample_factors(S, 0, Z=Z)
        Lr = cp.losses_from_factors(Y, grids[gk], grid)
        L = Lr.sum(axis=1)
        el = cp.expected_loss(grids[gk], grid)
        rows.append({"view": name, **summarise(L, el, alphas)})
        if name.startswith("Primary"):
            keep["Y"], keep["Lr"], keep["L"] = Y, Lr, L
    fv = pd.DataFrame(rows)
    fv["EC_vs_IRB"] = fv["EC_VaR"] / irb_k_perf - 1
    fv.to_csv(OUT / "factor_engine_views.csv", index=False)
    show = fv[["view", "EL", "VaR99.9", "ES99.9", "VaR99.97", "EC_VaR", "EC_ES", "EC_vs_IRB"]].copy()
    show[show.columns[1:-1]] /= 1e6
    log.info(show.round(3).to_string(index=False))

    # B2. Precision run: the 99.9% point of a million draws still moves by ~0.5% between seeds,
    # so the headline EC uses ten million factor scenarios (common to both views)
    log.step(f"B2. Precision run: {P['precision_draws']:,} factor scenarios (primary and one factor)")
    prec = []
    for name, S in (("Primary: regions, rho 0.15, TTC PD, downturn LGD", Sigma), ("One factor, rho 0.15 (the IRB model)", None)):
        rngp, Lc = np.random.default_rng(seed + 30), []
        for _ in range(P["precision_draws"] // 1_000_000):
            Zp = rngp.standard_normal((1_000_000, 4))
            Yp = np.repeat(Zp[:, :1], 4, axis=1) if S is None else cp.sample_factors(S, 0, Z=Zp)
            Lc.append(cp.losses_from_factors(Yp, grids["primary"], grid).sum(axis=1))
        Lp = np.concatenate(Lc)
        prec.append({"view": name, "draws": Lp.size, **summarise(Lp, cp.expected_loss(grids["primary"], grid), alphas)})
        del Lc, Lp
    prec = pd.DataFrame(prec)
    prec["EC_vs_IRB"] = prec["EC_VaR"] / irb_k_perf - 1
    prec.to_csv(OUT / "precision_run.csv", index=False)
    show = prec[["view", "draws", "VaR99.9", "VaR99.9_ci_lo", "VaR99.9_ci_hi", "ES99.9", "ES99.9_se", "VaR99.97", "EC_VaR",
                 "EC_ES", "EC_vs_IRB"]].copy()
    show[show.columns[2:-1]] /= 1e6
    log.info(show.round(3).to_string(index=False))

    # C. Loan-level engine ------------------------------------------------------------------
    log.step(f"C. Loan-level engine: {P['loan_level_draws']:,} scenarios (primary)")
    segs = {"pd_band": book["pd_band"].to_numpy()}
    sim = simulate_loan_level(prim, rho_reg, Sigma, P["loan_level_draws"], P["chunk"], seed + 10, segs)
    L_lp = cp.losses_from_factors(sim["Y"], grids["primary"], grid).sum(axis=1)        # same draws, large pool
    el = float(book["el_reg"].sum())
    ll = summarise(sim["loss"], el, alphas)
    lp = summarise(L_lp, el, alphas, ci=False)
    log.step(f"C2. Loan-level engine: {P['loan_level_draws_one_factor']:,} scenarios (one factor)")
    sim1 = simulate_loan_level(prim, rho_reg, None, P["loan_level_draws_one_factor"], P["chunk"], seed + 20)
    L1_lp = cp.losses_from_factors(sim1["Y"], grids["primary"], grid).sum(axis=1)
    ll1 = summarise(sim1["loss"], el, alphas)
    lp1 = summarise(L1_lp, el, alphas, ci=False)
    lv = pd.DataFrame([{"engine": "loan level", "dependence": "regions (primary)", "draws": len(sim["loss"]), **ll},
                       {"engine": "large pool, same draws", "dependence": "regions (primary)", "draws": len(L_lp), **lp},
                       {"engine": "loan level", "dependence": "one factor", "draws": len(sim1["loss"]), **ll1},
                       {"engine": "large pool, same draws", "dependence": "one factor", "draws": len(L1_lp), **lp1}])
    lv.to_csv(OUT / "loan_level_results.csv", index=False)
    tag = f"{a_ec * 100:g}"
    gran = {"primary_VaR_loan_minus_pool": ll[f"VaR{tag}"] - lp[f"VaR{tag}"],
            "primary_ES_loan_minus_pool": ll[f"ES{tag}"] - lp[f"ES{tag}"],
            "one_factor_VaR_loan_minus_pool": ll1[f"VaR{tag}"] - lp1[f"VaR{tag}"],
            "primary_rel": ll[f"VaR{tag}"] / lp[f"VaR{tag}"] - 1,
            "one_factor_rel": ll1[f"VaR{tag}"] / lp1[f"VaR{tag}"] - 1,
            "hhi_ead": float(((book["ead"] / book["ead"].sum()) ** 2).sum()),
            "effective_number_of_loans": float(1 / ((book["ead"] / book["ead"].sum()) ** 2).sum()),
            "largest_loan_share": float(book["ead"].max() / book["ead"].sum())}
    mean_def = {"mean_defaults_mc": float(sim["n_defaults"].mean()), "sum_pd": float(book["pd_irb"].sum()),
                "sd_defaults": float(sim["n_defaults"].std()), "mean_loss_mc": float(sim["loss"].mean()),
                "seg_sum_max_rel_diff": float(np.max(np.abs(sim["segments"].filter(like="pd_band").sum(axis=1)
                                                             / sim["loss"] - 1)))}
    show = lv[["engine", "dependence", "draws", "mean_loss", "VaR99.9", "VaR99.9_ci_lo", "VaR99.9_ci_hi", "ES99.9",
               "VaR99.97", "EC_VaR", "EC_ES"]].copy()
    show[show.columns[3:]] /= 1e6
    log.info(show.round(3).to_string(index=False))
    log.info(json.dumps({**gran, **mean_def}, default=float))
    dist = pd.DataFrame({"loss": sim["loss"], "loss_large_pool": L_lp, "n_defaults": sim["n_defaults"]})
    dist.to_parquet(OUT / "loan_level_scenarios.parquet", index=False)

    # Monte Carlo convergence of the loan-level VaR / ES (nested subsamples, same run)
    conv = []
    for n in (1_000, 10_000, 50_000, len(sim["loss"])):
        s = summarise(sim["loss"][:n], el, [a_ec])
        conv.append({"draws": n, "VaR": s[f"VaR{tag}"], "VaR_ci_lo": s[f"VaR{tag}_ci_lo"], "VaR_ci_hi": s[f"VaR{tag}_ci_hi"],
                     "ES": s[f"ES{tag}"], "ES_se": s[f"ES{tag}_se"]})
    conv = pd.DataFrame(conv)
    conv["VaR_ci_rel_halfwidth"] = (conv["VaR_ci_hi"] - conv["VaR_ci_lo"]) / 2 / conv["VaR"]
    conv.to_csv(OUT / "loan_level_convergence.csv", index=False)
    log.info(conv.round(0).to_string(index=False))

    # D. Capital allocation ----------------------------------------------------------------
    log.step("D. Euler (ES 99.9%) allocation")
    seg = sim["segments"]
    contrib = es_contributions(sim["loss"], seg.to_numpy(), a_ec)
    ca = pd.DataFrame({"segment": seg.columns, "es_contribution": contrib})
    ca["dimension"] = ca["segment"].str.split(":").str[0]
    ca["key"] = ca["segment"].str.split(":").str[1]
    seg_el = {f"region:{r}": book.loc[book.region == r, "el_reg"].sum() for r in REGIONS}
    seg_el.update({f"pd_band:{j}": book.loc[book.pd_band == j, "el_reg"].sum() for j in range(len(P["pd_bands"]) - 1)})
    seg_ead = {f"region:{r}": book.loc[book.region == r, "ead"].sum() for r in REGIONS}
    seg_ead.update({f"pd_band:{j}": book.loc[book.pd_band == j, "ead"].sum() for j in range(len(P["pd_bands"]) - 1)})
    seg_irb = {f"region:{r}": book.loc[book.region == r, "capital"].sum() for r in REGIONS}
    seg_irb.update({f"pd_band:{j}": book.loc[book.pd_band == j, "capital"].sum() for j in range(len(P["pd_bands"]) - 1)})
    ca["el"], ca["ead"], ca["irb_capital"] = ca["segment"].map(seg_el), ca["segment"].map(seg_ead), ca["segment"].map(seg_irb)
    ca["ec_es"] = ca["es_contribution"] - ca["el"]
    bl = P["pd_bands"]
    ca.loc[ca.dimension == "pd_band", "key"] = [f"{bl[int(k)]:.2%}-{bl[int(k) + 1]:.2%}" for k in ca.loc[ca.dimension == "pd_band", "key"]]
    ca.to_csv(OUT / "capital_allocation_segments.csv", index=False)
    log.info(ca.assign(**{c: ca[c] / 1e6 for c in ["es_contribution", "el", "ead", "irb_capital", "ec_es"]}).round(3).to_string(index=False))

    # loan by loan, from the factor engine's tail (the idiosyncratic part is negligible, step C)
    tm = tail_mask(keep["L"], a_ec)
    Yt = keep["Y"][tm]
    regi = book["region"].map({r: j for j, r in enumerate(REGIONS)}).to_numpy()
    c = ndtri(prim["pd"].to_numpy())
    pbar = np.zeros(len(book))
    for j in range(4):
        idx = np.where(regi == j)[0]
        pbar[idx] = ndtr((c[idx][None, :] - np.sqrt(CC['primary_loading']) * Yt[:, j][:, None]) / np.sqrt(1 - CC['primary_loading'])).mean(axis=0)
    loans = book[["loan_id", "state", "region", "pd_band", "ead", "pd_irb", "lgd_irb", "el_reg", "capital"]].copy()
    loans["tail_pd"] = pbar
    loans["es_contribution"] = loans["ead"] * loans["lgd_irb"] * pbar
    loans["ec_es"] = loans["es_contribution"] - loans["el_reg"]
    loans.to_parquet(OUT / "capital_allocation_loans.parquet", index=False)
    es_lp = var_es(keep["L"], a_ec)[1]
    alloc_check = {"sum_loan_contributions": float(loans["es_contribution"].sum()), "ES_factor_engine": es_lp,
                   "corr_ec_vs_irb_loan": float(np.corrcoef(loans["ec_es"], loans["capital"])[0, 1]),
                   "segments_sum": float(ca.loc[ca.dimension == "region", "es_contribution"].sum()),
                   "ES_loan_level": var_es(sim["loss"], a_ec)[1]}
    log.info(json.dumps(alloc_check, default=float))

    # E. Hand example (SYNTHETIC) ------------------------------------------------------------
    log.step("E. Hand example: three loans, exact distribution and 20 simulated years")
    hw, hp = np.array([100.0, 60.0, 40.0]), np.array([0.10, 0.20, 0.30])
    dist3 = exact_small_portfolio(hw, hp, 0.15)
    dist3.to_csv(OUT / "hand_exact_distribution.csv", index=False)
    rng = np.random.default_rng(7)
    z20 = np.round(rng.standard_normal(20), 2)
    e20 = np.round(rng.standard_normal((20, 3)), 2)
    x20 = np.sqrt(0.15) * z20[:, None] + np.sqrt(0.85) * e20
    d20 = x20 < N.ppf(hp)[None, :]
    sc = pd.DataFrame({"year": np.arange(1, 21), "z": z20, "eps_A": e20[:, 0], "eps_B": e20[:, 1], "eps_C": e20[:, 2],
                       "default_A": d20[:, 0], "default_B": d20[:, 1], "default_C": d20[:, 2]})
    sc[["loss_A", "loss_B", "loss_C"]] = d20 * hw
    sc["loss"] = sc[["loss_A", "loss_B", "loss_C"]].sum(axis=1)
    sc.to_csv(OUT / "hand_20_years.csv", index=False)
    v90, e90 = var_es(sc["loss"], 0.90)
    hand = {"exact_EL": float((dist3["loss"] * dist3["prob"]).sum()), "EL_formula": float(hw @ hp),
            "exact_VaR95_ES95": exact_var_es(dist3, 0.95), "exact_VaR99_ES99": exact_var_es(dist3, 0.99),
            "sim20_VaR90": v90, "sim20_ES90": e90,
            "sim20_contrib90": es_contributions(sc["loss"], sc[["loss_A", "loss_B", "loss_C"]], 0.90).tolist()}
    log.info(dist3.round(6).to_string(index=False))
    log.info(json.dumps(hand, default=float))
    f12 = loans[loans.loan_id == "F12Q40419884"].iloc[0]
    real = {k: (float(f12[k]) if not isinstance(f12[k], str) else f12[k]) for k in
            ["loan_id", "region", "ead", "pd_irb", "lgd_irb", "el_reg", "capital", "tail_pd", "es_contribution", "ec_es"]}
    real["linked_lgd_at_z_star"] = float(np.maximum(lgd_given_h(book[book.loan_id == "F12Q40419884"],
                                                                 link.loc["West", "a"] + link.loc["West", "b"] * N.ppf(0.001),
                                                                 beta_lgd, g, P["house_value_exponent"]), I["lgd_floor"])[0, 0])
    log.info(json.dumps(real, default=float))

    run = {"precision": prec.set_index("view").to_dict(orient="index"), "irb_capital_performing": irb_k_perf, "el_regulatory": el, "phase5_L_star": run5["loss_distribution"]["L_star"],
           "phase6_primary_q999": float(pd.read_csv(OUT6 / "copula_loss_variants.csv").iloc[1]["q99.9"]),
           "lgd_link_base_g": g, "lgd_link_recon_max_diff": link_recon, "granularity": gran, "loan_level": mean_def,
           "allocation": alloc_check, "hand": hand, "real_loan": real, "n_loans": int(len(book))}
    (OUT / "loss_engine_run.json").write_text(json.dumps(run, indent=2, default=float))
    log.done()


if __name__ == "__main__":
    main()
