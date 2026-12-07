"""LGD model: share of the exposure lost when a mortgage defaults.

Model    fractional logit: a logistic curve fitted to a fraction (0-1) instead of a 0/1
         outcome. Quasi-maximum likelihood (Papke & Wooldridge 1996) with the Bernoulli
         log-likelihood, robust (sandwich) standard errors. Predictions always land in (0, 1).

Data: data/processed/lgd.parquet (Phase 2), loans in the LGD sample (approved D6):
  loss   credit-event exit with a published loss
  cured  defaulted, later paid off in full -> LGD 0

Target: ECONOMIC LGD. Money recovered months after default is worth less than money
today, so recoveries are discounted at the loan's note rate r over m months:
    recovery share  R = 1 - LGD_accounting
    LGD_economic    = 1 - R / (1 + r/1200)^m
For fitting only, values are capped to [0, 1] (approved A4); how many were capped is reported.

Run:  python -m src.models.lgd_model     (~1 min; writes data/outputs/phase3/)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.config import CFG, path
from src.data import macro
from src.models.pd_model import split_by_loan
from src.utils import Log, ensure_dir, index_to_yyyymm, month_index
from src.validation import model_validation as mv

PROC = path("processed")
OUT = path("outputs") / "phase3"
SEED = CFG["compute"]["seed"]
RESOLVED_UP_TO = 2017   # [P3] last default year with < 10% of defaults still unresolved at June 2026

TERMS = {
    "const": "intercept",
    "ltv_default": "estimated LTV % at the default month, capped 0-200",
    "ltv_default_h100": "extra slope above 100% (negative equity): max(LTV - 100, 0)",
    "mi_pct": "mortgage insurance coverage %, 0 if none",
    "log_ead": "log of exposure at default",
    "fico": "credit score at origination, capped 580-820",
    "hpi_chg_12m": "state house prices, change over the 12 months before default, capped +-30%",
    "occ_investor": "investment property",
    "occ_second": "second home",
    "purpose_cashout": "cash-out refinance",
    "purpose_refi": "no-cash-out refinance",
    "prop_condo": "condominium",
    "prop_mh": "manufactured housing",
    "prop_pud": "planned unit development",
    "region_midwest": "Midwest (base: Northeast)",
    "region_south": "South",
    "region_west": "West",
    "is_harp": "HARP refinance",
}
REQUIRED = ["ltv_default", "mi_pct", "ead_at_default", "fico", "hpi_chg_12m", "occupancy",
            "loan_purpose", "property_type", "region"]


def economic_lgd(lgd, months, rate_pct) -> np.ndarray:
    """1 - (1 - LGD) / (1 + r/1200)^m.  Cures (LGD 0) are left at 0: the borrower repaid
    in full, with interest, so nothing was lost."""
    lgd = np.asarray(lgd, dtype="float64")
    disc = (1 + np.asarray(rate_pct, dtype="float64") / 1200) ** np.asarray(months, dtype="float64")
    return np.where(lgd == 0, 0.0, 1 - (1 - lgd) / disc)


def load(lgd_sample_only: bool = True) -> pd.DataFrame:
    """Resolved defaults for fitting; with lgd_sample_only=False, every development and
    out-of-time default (the ECL engine needs unresolved ones too, for Stage 3)."""
    l = pd.read_parquet(PROC / "lgd.parquet")
    keep = l["sample"].isin(["development", "out_of_time"])
    if lgd_sample_only:
        keep &= l["in_lgd_sample"]
    l = l[keep].copy()
    fp = pd.read_parquet(PROC / "loans.parquet", columns=["loan_id", "first_pay_date"])
    l = l.merge(fp, on="loan_id", how="left")
    for c in ("state", "region", "occupancy", "loan_purpose", "property_type", "sample", "resolution"):
        l[c] = l[c].astype(str).replace({"nan": np.nan})
    # house prices at default (as known then: previous quarter) vs at origination
    hpi = macro.hpi_quarterly()
    st = l["state"]
    dm = l["default_month"].astype("int64")
    orig_m = pd.Series(index_to_yyyymm(month_index(l["first_pay_date"].astype("int64").to_numpy()) - 1), index=l.index)
    h_orig = macro.lookup_hpi(hpi, st, orig_m, lag_quarters=0)
    h_def = macro.lookup_hpi(hpi, st, dm)
    h_prev = macro.lookup_hpi(hpi, st, pd.Series(index_to_yyyymm(month_index(dm.to_numpy()) - 12), index=l.index))
    l["ltv_default"] = 100 * l["ead_at_default"] / (l["orig_value"] * h_def / h_orig)
    l["hpi_chg_12m"] = h_def / h_prev - 1
    rate = l["rate_at_default"].fillna(l["orig_rate"])
    l["lgd_econ"] = economic_lgd(l["lgd"], l["months_to_resolution"], rate)
    l["target"] = l["lgd_econ"].clip(0, 1)
    l["capped"] = np.select([l["lgd_econ"] < 0, l["lgd_econ"] > 1], ["below_0", "above_1"], "none")
    l["default_year"] = (l["default_month"] // 100).astype(int)
    return l.reset_index(drop=True)


def design(l: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=l.index)
    X["const"] = 1.0
    ltv = l["ltv_default"].clip(0, 200)
    X["ltv_default"] = ltv
    X["ltv_default_h100"] = (ltv - 100).clip(lower=0)
    X["mi_pct"] = l["mi_pct"]
    X["log_ead"] = np.log(l["ead_at_default"].astype("float64"))
    X["fico"] = l["fico"].clip(580, 820)
    X["hpi_chg_12m"] = l["hpi_chg_12m"].clip(-0.3, 0.3)
    X["occ_investor"] = l["occupancy"].eq("I")
    X["occ_second"] = l["occupancy"].eq("S")
    X["purpose_cashout"] = l["loan_purpose"].eq("C")
    X["purpose_refi"] = l["loan_purpose"].eq("N")
    X["prop_condo"] = l["property_type"].eq("CO")
    X["prop_mh"] = l["property_type"].eq("MH")
    X["prop_pud"] = l["property_type"].eq("PU")
    X["region_midwest"] = l["region"].eq("Midwest")
    X["region_south"] = l["region"].eq("South")
    X["region_west"] = l["region"].eq("West")
    X["is_harp"] = l["is_harp"].astype(bool)
    return X[list(TERMS)].astype("float64")


def fit_fractional_logit(X: pd.DataFrame, y):
    """GLM, binomial family, logit link, on a fractional response; robust standard errors."""
    return sm.GLM(np.asarray(y, dtype="float64"), X, family=sm.families.Binomial()).fit(cov_type="HC0")


def predict_lgd(beta: pd.Series, X: pd.DataFrame) -> np.ndarray:
    """LGD = 1 / (1 + exp(-x'b)): same arithmetic as the PD model."""
    z = X[beta.index].to_numpy(dtype="float64") @ beta.to_numpy(dtype="float64")
    return 1.0 / (1.0 + np.exp(-z))


def main():
    log = Log("Phase 3 -- LGD model")
    ensure_dir(OUT)
    log.step("Load resolved defaults and build features at the default date")
    l = load()
    ok = l[REQUIRED].notna().all(axis=1)
    pd.DataFrame({"rows": l.groupby("sample").size(),
                  "excluded_missing_inputs": (~ok).groupby(l["sample"]).sum()}).to_csv(OUT / "lgd_rows_used.csv")
    l = l[ok].reset_index(drop=True)
    dev = l["sample"].eq("development").to_numpy()
    test = dev & split_by_loan(l["loan_id"], 0.30)
    l["part"] = np.select([dev & ~test, test, l["sample"].eq("out_of_time")], ["train", "test", "out_of_time"], default="unused")
    log.info(l["part"].value_counts().to_string())
    caps = pd.crosstab(l["capped"], l["part"])
    caps.to_csv(OUT / "lgd_capping.csv")
    log.info("capped for fitting:\n" + caps.to_string())

    log.step("Fractional logit")
    X = design(l)
    tr = l["part"].eq("train").to_numpy()
    res = fit_fractional_logit(X[tr], l.loc[tr, "target"])
    t = pd.DataFrame({"coef": res.params, "robust_se": res.bse, "z": res.tvalues, "p_value": res.pvalues})
    t["meaning"] = [TERMS[k] for k in t.index]
    t.rename_axis("term").reset_index().to_csv(OUT / "lgd_coefficients.csv", index=False)
    l["lgd_hat"] = predict_lgd(res.params, X)
    log.info(t[["coef", "robust_se", "p_value"]].round(4).to_string())

    log.step("Performance")
    # [P3] recent default years are mostly unresolved (resolution bias): the out-of-time
    # LGD is judged on default years up to the last year with < 10% of defaults unresolved.
    oot_ok = l["part"].eq("out_of_time") & l["default_year"].le(RESOLVED_UP_TO)
    sets = {p: l["part"].eq(p) for p in ["train", "test", "out_of_time"]}
    sets[f"out_of_time_defaults_to_{RESOLVED_UP_TO}"] = oot_ok
    perf = pd.DataFrame([{"part": p, **mv.regression(l.loc[m, "target"], l.loc[m, "lgd_hat"])}
                         for p, m in sets.items()])
    perf.to_csv(OUT / "lgd_performance.csv", index=False)
    log.info(perf.round(4).to_string(index=False))
    cal = []
    for p in ["test", "out_of_time"]:
        d = l[l["part"].eq(p)]
        band = pd.qcut(d["lgd_hat"].rank(method="first"), 10, labels=False) + 1
        cal.append(d.groupby(band).agg(n=("target", "size"), predicted=("lgd_hat", "mean"),
                                       observed=("target", "mean"),
                                       cure_share=("resolution", lambda r: (r == "cured").mean()))
                   .reset_index(names="band").assign(part=p))
    pd.concat(cal).to_csv(OUT / "lgd_calibration_bands.csv", index=False)
    l.groupby(["default_year"]).agg(
        n=("target", "size"), observed=("target", "mean"), predicted=("lgd_hat", "mean"),
        cure_share=("resolution", lambda r: (r == "cured").mean()),
        loss_only_mean=("lgd_econ", lambda x: x[l.loc[x.index, "resolution"].eq("loss")].mean()),
    ).reset_index().to_csv(OUT / "lgd_by_default_year.csv", index=False)
    stats = {"n_train": int(tr.sum()), "deviance": float(res.deviance), "null_deviance": float(res.null_deviance),
             "pseudo_r2_deviance": float(1 - res.deviance / res.null_deviance),
             "mean_accounting_lgd_losses": float(l.loc[l["resolution"].eq("loss"), "lgd"].mean()),
             "mean_economic_lgd_losses": float(l.loc[l["resolution"].eq("loss"), "lgd_econ"].mean())}
    (OUT / "lgd_fit_stats.json").write_text(json.dumps(stats, indent=2))

    log.step("Save scored rows and manual examples")
    keep = ["loan_id", "part", "vintage", "state", "region", "default_month", "default_year", "resolution",
            "ead_at_default", "loss", "lgd", "lgd_econ", "target", "lgd_hat", "ltv_default", "mi_pct",
            "months_to_resolution", "rate_at_default"]
    l[keep].to_parquet(OUT / "lgd_scored.parquet", index=False)
    te = l[l["part"].eq("test")]
    picks = [te["lgd_hat"].sub(te["lgd_hat"].quantile(q)).abs().idxmin() for q in (0.1, 0.5, 0.9)]
    design(l.loc[picks]).assign(loan_id=l.loc[picks, "loan_id"].to_numpy(),
                                lgd_hat=l.loc[picks, "lgd_hat"].to_numpy(),
                                target=l.loc[picks, "target"].to_numpy(),
                                resolution=l.loc[picks, "resolution"].to_numpy()).to_csv(
        OUT / "lgd_manual_examples.csv", index=False)
    log.say(f"Written to {OUT}")
    log.done()


if __name__ == "__main__":
    main()
