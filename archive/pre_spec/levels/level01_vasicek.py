"""Level 1 — One-factor Vasicek: closed form, Basel link, and rho from real data.

Steps
  1. The large-homogeneous-pool (LHP) loss distribution: what rho does to the tail.
  2. Basel IRB is the Vasicek 99.9% quantile (checked numerically).
  3. US annual default rates (cohort method, 2001-2025, ex-forbearance).
  4. Estimate long-run PD and rho three ways; block-bootstrap confidence interval.
  5. Sensitivities: default definition, period, quarterly data, regions.
  6. How rare was 2009? Return periods under the fitted rho and Basel's 15%.
  7. Capital: fitted rho vs Basel's 15%.
  8. India: same estimation on RBI sector slippage ratios (if the file is present).

Run:  python levels/level01_vasicek.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from creditrisk.common import Log, ensure_dir
from creditrisk.data import us_freddie as uf
from creditrisk.portfolio import vasicek as v

RES = ensure_dir(config.RESULTS / "level01")
CH = ensure_dir(config.CHARTS)
A = config.VASICEK_ALPHA
BASEL_MORTGAGE_RHO = 0.15


def pct(x, d=2):
    return f"{x * 100:.{d}f}%"


# --- 1-2. Closed form and Basel -----------------------------------------------------

def step_closed_form(log: Log) -> None:
    log.step("The Vasicek loss distribution: same average PD, different rho")
    pd_ = 0.02
    rows = []
    for rho in (0.01, 0.05, 0.15, 0.30):
        rows.append({"pd": pd_, "rho": rho, "median": v.ppf(0.5, pd_, rho),
                     "q99": v.ppf(0.99, pd_, rho), "q999": v.ppf(A, pd_, rho),
                     "default_corr": v.default_correlation(pd_, rho)})
        log.info(f"rho {rho:4.0%}: median year {pct(rows[-1]['median'])}, 1-in-100 {pct(rows[-1]['q99'])}, "
                 f"1-in-1,000 {pct(rows[-1]['q999'])}   (default correlation {rows[-1]['default_corr']:.3f})")
    pd.DataFrame(rows).to_csv(RES / "lhp_quantiles_pd2pct.csv", index=False)
    log.say("The average is 2% in every row. Rho only changes how the bad years look: at rho 30% a "
            "1-in-1,000 year has ~16x the average default rate. Capital is about that tail.")
    dc15 = v.default_correlation(pd_, 0.15)
    log.say(f"Asset correlation (rho) is not default correlation: rho 15% means two borrowers' "
            f"defaults are only {dc15:.1%} correlated. Mixing the two up is a classic interview trap.")

    x = np.linspace(1e-5, 0.15, 3000)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for rho in (0.05, 0.15, 0.30):
        ax.plot(x * 100, v.pdf(x, pd_, rho), label=f"rho = {rho:.0%}  (99.9% year: {pct(v.ppf(A, pd_, rho), 1)})")
        ax.axvline(v.ppf(A, pd_, rho) * 100, ls=":", lw=1, color=ax.lines[-1].get_color())
    ax.axvline(2, color="k", lw=0.8)
    ax.text(2.1, ax.get_ylim()[1] * 0.9, "average PD = 2%", fontsize=8)
    ax.set_xlabel("share of the portfolio defaulting in a year (%)"); ax.set_ylabel("density")
    ax.set_title("Vasicek large-pool distribution: dotted lines = 1-in-1,000-year default rate")
    ax.set_ylim(0, None); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(CH / "level01_lhp_densities.png", dpi=130); plt.close(fig)

    log.step("Basel IRB is the Vasicek 99.9% quantile")
    k = v.basel_capital(pd_, 0.25, BASEL_MORTGAGE_RHO)
    log.info(f"PD 2%, LGD 25%, rho 15%: worst-case PD {pct(v.ppf(A, pd_, BASEL_MORTGAGE_RHO))}, "
             f"capital K = 25% x ({pct(v.ppf(A, pd_, BASEL_MORTGAGE_RHO))} - 2%) = {pct(k)} of exposure")
    log.say("Basel's formula = LGD x (Vasicek 99.9% default rate - PD). Nothing more: the regulator "
            "chose the model (Vasicek), the confidence (99.9%) and, for mortgages, rho = 15%.")


# --- 3-4. US estimation -------------------------------------------------------------

def load_us():
    cols = ["first_period", "last_period", "default_month", "default_month_xfb", "region",
            "actual_loss", "zb_removal_upb"]
    loans = pd.read_parquet(config.PROCESSED / "us" / "loans.parquet", columns=cols)
    return loans, int(loans.last_period.max())


def window(df, y0, y1, col="year"):
    return df[(df[col] >= y0) & (df[col] <= y1)]


def step_us_series(log: Log, loans, cutoff) -> pd.DataFrame:
    log.step("US annual default rates (loans performing on 1 Jan that default during the year)")
    frames = []
    for col in ("default_month_xfb", "default_month"):
        a = uf.annual_default_rates(loans, cutoff, col)
        a.insert(0, "definition", col)
        frames.append(a)
    ann = pd.concat(frames, ignore_index=True)
    ann.to_csv(RES / "us_annual_default_rates.csv", index=False)
    base = window(ann[ann.definition == config.VASICEK_US_DEFINITION], *config.VASICEK_US_YEARS)
    log.info(f"{config.VASICEK_US_YEARS[0]}-{config.VASICEK_US_YEARS[1]}: {len(base)} years, "
             f"{base.n_at_risk.min():,}-{base.n_at_risk.max():,} loans at risk per year")
    for _, r in base.iterrows():
        bar = "#" * int(round(r.default_rate * 1000))
        log.info(f"{r.year}  {pct(r.default_rate)}  {bar}")
    log.say("25 annual observations, one big crisis. Everything estimated below rests on how "
            "2008-2012 compares with the other 20 years.")
    return ann


def step_us_fit(log: Log, ann: pd.DataFrame) -> tuple[v.Fit, np.ndarray, list]:
    log.step("Estimate long-run PD and rho three ways")
    base = window(ann[ann.definition == config.VASICEK_US_DEFINITION], *config.VASICEK_US_YEARS)
    x = base.default_rate.to_numpy()
    fits = [v.fit_mle(x), v.fit_moments(x), v.fit_binomial_mle(base.n_default, base.n_at_risk)]
    for f in fits:
        log.info(f"{f.method:34s} PD {pct(f.pd)}   rho {pct(f.rho, 1)}")
    mle = fits[0]
    log.say("MLE and the noise-corrected MLE agree because each year has 85k-320k loans: sampling "
            "noise is negligible at this size. Method of moments gives more weight to the single "
            "extreme year (it matches the variance, which 2009-10 dominates), so its rho is higher.")

    log.step(f"Block bootstrap: {config.N_BOOT:,} resamples of {config.BOOT_BLOCK_YEARS}-year blocks")
    boot = v.block_bootstrap(x, v.fit_mle, block=config.BOOT_BLOCK_YEARS, n_boot=config.N_BOOT,
                             seed=config.SEED)
    lo, med, hi = np.percentile(boot[:, 1], [2.5, 50, 97.5])
    share_ge_basel = (boot[:, 1] >= BASEL_MORTGAGE_RHO).mean()
    log.info(f"rho 95% interval {pct(lo, 1)} to {pct(hi, 1)} (median {pct(med, 1)}); "
             f"resamples with rho >= 15%: {share_ge_basel:.1%}")
    log.say("The interval is wide (one crisis in 25 years is thin evidence) but it does not reach "
            "Basel's 15%. Resamples that miss the crisis blocks give very low rho; that spread "
            "is itself a model-risk finding to report, not hide.")
    pd.DataFrame(boot, columns=["pd", "rho"]).to_csv(RES / "us_bootstrap.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.hist(boot[:, 1] * 100, bins=60, color="#4C72B0", alpha=0.8)
    ax.axvline(mle.rho * 100, color="k", lw=1.5, label=f"estimate {pct(mle.rho, 1)}")
    ax.axvspan(lo * 100, hi * 100, color="#4C72B0", alpha=0.12, label="95% interval")
    ax.axvline(15, color="#C44E52", lw=2, label="Basel mortgage rho 15%")
    ax.set_xlabel("rho (%)"); ax.set_title("US mortgage asset correlation: block-bootstrap distribution")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(CH / "level01_us_rho_bootstrap.png", dpi=130); plt.close(fig)
    return mle, boot, fits


def step_sensitivities(log: Log, ann, loans, cutoff, fits) -> pd.DataFrame:
    log.step("Sensitivities: does the answer survive different choices?")
    rows = [dict(f.as_dict(), case="Base: ex-forbearance, annual, 2001-2025") for f in fits]

    def add(case, x, years=None):
        f = v.fit_mle(x)
        rows.append(dict(f.as_dict(), case=case))
        log.info(f"{case:52s} PD {pct(f.pd)}  rho {pct(f.rho, 1)}")

    strict = ann[ann.definition == "default_month"]
    xfb = ann[ann.definition == "default_month_xfb"]
    add("Strict definition (COVID forbearance counted)", window(strict, *config.VASICEK_US_YEARS).default_rate)
    add("Seasoned book only, 2003-2025", window(xfb, 2003, 2025).default_rate)
    add("Pre-COVID, 2001-2019", window(xfb, 2001, 2019).default_rate)
    add("Without the crisis years 2008-2012", xfb[(xfb.year.between(2001, 2025)) & ~xfb.year.between(2008, 2012)].default_rate)

    q = uf.quarterly_default_rates(loans, cutoff, "default_month_xfb")
    q = q[(q.quarter_end >= "2001-01-01") & (q.quarter_end <= "2025-12-31")]
    fq = v.fit_mle(q.default_rate)
    rows.append(dict(fq.as_dict(), case="Quarterly data (quarterly PD and rho)"))
    log.info(f"{'Quarterly data (quarterly PD and rho)':52s} PD {pct(fq.pd)}  rho {pct(fq.rho, 1)}")

    log.say("Counting COVID forbearance as default raises rho: one fake crisis year adds variance. "
            "Dropping 2008-12 collapses rho, proving the estimate is essentially 'how bad was the GFC'.")
    log.say("Quarterly rho is lower because the GFC was spread over ~16 quarters: each single "
            "quarter is only moderately bad. Vasicek has no memory, so a slow-burning crisis looks "
            "like several mild years. That is a real limitation, and Basel's 15% partly covers it.")

    reg = uf.annual_default_rates(loans, cutoff, "default_month_xfb", by="region")
    reg = window(reg[reg.group != "Territory"], *config.VASICEK_US_YEARS)
    reg.to_csv(RES / "us_region_annual_default_rates.csv", index=False)
    reg_rows = []
    for name, g in reg.groupby("group"):
        f = v.fit_mle(g.default_rate)
        b = v.block_bootstrap(g.default_rate.to_numpy(), v.fit_mle, block=config.BOOT_BLOCK_YEARS,
                              n_boot=500, seed=config.SEED)
        lo, hi = np.percentile(b[:, 1], [2.5, 97.5])
        reg_rows.append({"region": name, "pd": f.pd, "rho": f.rho, "rho_lo": lo, "rho_hi": hi,
                         "worst_year": int(g.loc[g.default_rate.idxmax(), "year"]),
                         "worst_rate": g.default_rate.max()})
        rows.append(dict(f.as_dict(), case=f"Region: {name}"))
    rt = pd.DataFrame(reg_rows).sort_values("rho", ascending=False)
    rt.to_csv(RES / "us_region_rho.csv", index=False)
    for _, r in rt.iterrows():
        log.info(f"Region {r.region:10s} PD {pct(r.pd)}  rho {pct(r.rho, 1)} "
                 f"[{pct(r.rho_lo, 1)}-{pct(r.rho_hi, 1)}]  worst {r.worst_year} {pct(r.worst_rate)}")
    log.say(f"The {rt.iloc[0].region} has the highest rho: its housing boom and bust (CA, NV, AZ) "
            "was the most extreme. Different regions with different rhos is exactly why Level 6 "
            "moves to a multivariate (multi-factor) copula.")
    out = pd.DataFrame(rows)[["case", "method", "pd", "rho", "n_obs", "loglik"]]
    out.to_csv(RES / "us_rho_estimates.csv", index=False)
    return out


# --- 5-6. What it means -------------------------------------------------------------

def step_return_periods(log: Log, ann, fit: v.Fit) -> None:
    log.step("How rare was 2009?")
    base = window(ann[ann.definition == config.VASICEK_US_DEFINITION], *config.VASICEK_US_YEARS)
    worst = base.loc[base.default_rate.idxmax()]
    rp_fit = float(v.return_period(worst.default_rate, fit.pd, fit.rho))
    rp_basel = float(v.return_period(worst.default_rate, fit.pd, BASEL_MORTGAGE_RHO))
    q_fit, q_basel = v.ppf(A, fit.pd, fit.rho), v.ppf(A, fit.pd, BASEL_MORTGAGE_RHO)
    log.info(f"worst year {worst.year}: {pct(worst.default_rate)} of performing loans defaulted")
    log.info(f"with fitted rho {pct(fit.rho, 1)}: a 1-in-{rp_fit:,.0f}-year event; 1-in-1,000 year = {pct(q_fit)}")
    log.info(f"with Basel rho 15%:   a 1-in-{rp_basel:,.0f}-year event; 1-in-1,000 year = {pct(q_basel)}")
    log.say(f"Basel's 15% plans for a year in which {pct(q_basel, 1)} of prime mortgages default: "
            f"{q_basel / worst.default_rate:.1f}x the worst year of the worst US housing crash since the "
            "1930s. For this (prime, agency) book Basel is conservative, by design: the 15% was set for "
            "all mortgage books, including subprime, across countries.")
    pd.DataFrame([{"worst_year": worst.year, "worst_rate": worst.default_rate,
                   "return_period_fitted": rp_fit, "return_period_basel": rp_basel,
                   "q999_fitted": q_fit, "q999_basel": q_basel}]).to_csv(RES / "us_return_period.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [3, 2]})
    ax = axes[0]
    ax.bar(base.year, base.default_rate * 100, color="#4C72B0", label="observed")
    for a_, ls in ((0.5, "-"), (0.99, "--"), (A, ":")):
        ax.axhline(v.ppf(a_, fit.pd, fit.rho) * 100, color="k", ls=ls, lw=1,
                   label=f"fitted {a_:.1%} year" if a_ != 0.5 else "fitted median year")
    ax.axhline(q_basel * 100, color="#C44E52", lw=1.5, label="99.9% year with Basel rho 15%")
    ax.set_ylabel("% of performing loans defaulting"); ax.set_title("US annual default rates vs Vasicek quantiles")
    ax.legend(frameon=False, fontsize=7)
    ax = axes[1]
    x = np.linspace(1e-5, 0.06, 2000)
    ax.hist(base.default_rate * 100, bins=12, density=True, color="#4C72B0", alpha=0.5, label="observed years")
    ax.plot(x * 100, v.pdf(x, fit.pd, fit.rho) / 100, color="k", label=f"fitted rho {pct(fit.rho, 1)}")
    ax.plot(x * 100, v.pdf(x, fit.pd, BASEL_MORTGAGE_RHO) / 100, color="#C44E52", label="rho 15%")
    ax.set_xlabel("annual default rate (%)"); ax.set_title("Fit"); ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(CH / "level01_us_fit.png", dpi=130); plt.close(fig)


def step_capital(log: Log, loans, fit: v.Fit, boot: np.ndarray) -> None:
    log.step("Capital: fitted rho vs Basel's 15%")
    lossy = loans[loans.actual_loss.notna()]
    lgd = lossy.actual_loss.sum() / lossy.zb_removal_upb.sum()
    log.info(f"LGD placeholder: pooled realised severity {pct(lgd, 1)} on {len(lossy):,} resolved defaults "
             "(Level 3 replaces this with a model)")
    lo, hi = np.percentile(boot[:, 1], [2.5, 97.5])
    rows = []
    for label, rho in (("fitted rho", fit.rho), ("fitted, 2.5th pct", lo), ("fitted, 97.5th pct", hi),
                       ("Basel mortgage", BASEL_MORTGAGE_RHO)):
        k = float(v.basel_capital(fit.pd, lgd, rho, A))
        rows.append({"case": label, "pd": fit.pd, "lgd": lgd, "rho": rho, "expected_loss": fit.pd * lgd,
                     "capital_K": k, "rwa_per_100": k * 12.5 * 100})
        log.info(f"{label:20s} rho {pct(rho, 1):>6s}  EL {pct(fit.pd * lgd)}  capital K {pct(k)}  "
                 f"(RWA {k * 12.5 * 100:5.1f} per 100 lent)")
    t = pd.DataFrame(rows)
    t.to_csv(RES / "us_capital_comparison.csv", index=False)
    ratio = t.capital_K.iloc[-1] / t.capital_K.iloc[0]
    log.say(f"Same PD, same LGD: Basel's rho needs {ratio:.1f}x the capital the data supports. "
            "This is the gap the rest of the project tests: is the low rho real, or an artefact "
            "of the Gaussian copula and a one-year, memoryless model? Student-t (Level 7) and "
            "multi-factor (Level 6) versions answer that.")


# --- 7. India -----------------------------------------------------------------------

def ensure_india_template(path: Path) -> None:
    if path.exists():
        return
    ensure_dir(path.parent)
    pd.DataFrame(columns=["period_end", "sector", "slippage_ratio_pct", "annualised", "source"]).to_csv(path, index=False)


def step_india(log: Log) -> None:
    log.step("India: rho by sector from RBI fresh-slippage ratios")
    path = config.INDIA_FSR_SLIPPAGE_CSV
    ensure_india_template(path)
    df = pd.read_csv(path)
    if df.empty:
        log.info(f"no data yet in {path.relative_to(config.ROOT)} (an empty template was created)")
        log.say("Waiting for RBI FSR sector slippage data. Same code, same estimators, run per sector.")
        return
    df["period_end"] = pd.to_datetime(df["period_end"])
    h = df["slippage_ratio_pct"] / 100
    ann_flag = df["annualised"].astype(str).str.lower().isin(["yes", "y", "true", "1"])
    # a half-year rate h becomes an annual rate 1 - (1 - h)^2 if not already annualised
    df["annual_rate"] = np.where(ann_flag, h, 1 - (1 - h) ** 2)
    rows = []
    for sector, g in df.sort_values("period_end").groupby("sector"):
        x = g["annual_rate"].to_numpy()
        if len(x) < 8:
            log.info(f"{sector}: only {len(x)} points, skipped")
            continue
        f = v.fit_mle(x)
        b = v.block_bootstrap(x, v.fit_mle, block=4, n_boot=1000, seed=config.SEED)
        lo, hi = np.percentile(b[:, 1], [2.5, 97.5])
        asset_class = {"Retail": "other_retail"}.get(sector, "corporate")
        rb = float(v.basel_rho(f.pd, asset_class))
        rows.append({"sector": sector, "n_obs": len(x), "pd": f.pd, "rho": f.rho, "rho_lo": lo,
                     "rho_hi": hi, "basel_rho": rb, "basel_class": asset_class})
        log.info(f"{sector:12s} n={len(x):2d}  PD {pct(f.pd)}  rho {pct(f.rho, 1)} [{pct(lo, 1)}-{pct(hi, 1)}]  "
                 f"Basel ({asset_class}) {pct(rb, 1)}")
    pd.DataFrame(rows).to_csv(RES / "india_sector_rho.csv", index=False)


def main() -> None:
    log = Log("Level 1 — One-factor Vasicek: closed form, Basel, and rho from data")
    step_closed_form(log)
    loans, cutoff = load_us()
    ann = step_us_series(log, loans, cutoff)
    fit, boot, fits = step_us_fit(log, ann)
    step_sensitivities(log, ann, loans, cutoff, fits)
    step_return_periods(log, ann, fit)
    step_capital(log, loans, fit, boot)
    step_india(log)
    log.done()


if __name__ == "__main__":
    main()
