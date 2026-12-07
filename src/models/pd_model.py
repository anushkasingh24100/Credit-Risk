"""PD model: 12-month probability of default for a performing mortgage.

Primary model   logistic regression (statsmodels): every coefficient can be read,
                tested and reproduced by hand.
Challenger      XGBoost (gradient-boosted trees) on the same information, explained
                with SHAP. It checks whether the simple model leaves accuracy on the table.

Data: data/processed/pd_snapshots.parquet (Phase 2). One row = a loan performing on
31 December; target default_12m = default in the next 12 months.
  development   2005-2010 vintages, split 70/30 by LOAN into train / test
                (a loan's yearly rows never sit on both sides, so the test is honest)
  out-of-time   2011-2012 vintages, never used for fitting

Run:  python -m src.models.pd_model      (~5-10 min; writes data/outputs/phase3/)
"""
from __future__ import annotations

import gc
import json

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.config import CFG, path
from src.utils import Log, ensure_dir
from src.validation import model_validation as mv

PROC = path("processed")
OUT = path("outputs") / "phase3"
SEED = CFG["compute"]["seed"]

LOAD_COLS = [
    "loan_id", "period", "snap_year", "vintage", "sample", "default_12m", "first_pay_date",
    "fico", "est_current_ltv", "dti", "dti_missing", "loan_age", "orig_rate", "orig_upb",
    "ur_state", "ur_state_chg_12m", "hpi_state_chg_12m", "dlq", "times_30dpd_12m", "in_forbearance",
    "ever_modified", "occupancy", "loan_purpose", "property_type", "n_borrowers",
    "first_time_buyer", "is_harp", "current_upb",
]
# Rows need these to be scored; rows missing any are excluded and counted (never filled in).
REQUIRED = ["fico", "est_current_ltv", "ur_state_chg_12m", "hpi_state_chg_12m", "orig_upb", "loan_age",
            "dlq", "rate_spread", "occupancy", "loan_purpose", "property_type", "n_borrowers",
            "first_time_buyer"]

# What each logistic-regression term is, for the coefficient table and the docs.
TERMS = {
    "const": "intercept",
    "fico": "credit score at origination, capped to 580-820",
    "ltv_cur": "estimated current LTV %, capped to 0-200",
    "ltv_cur_h80": "extra LTV slope above 80%: max(LTV - 80, 0)",
    "ltv_cur_h120": "extra LTV slope above 120%: max(LTV - 120, 0)",
    "dti": "debt-to-income % at origination (0 when not available)",
    "dti_missing": "1 if DTI not available (HARP loans): its own level",
    "loan_age": "months since first payment, capped at 240",
    "loan_age_h36": "extra age slope after 3 years: max(age - 36, 0)",
    "rate_spread": "note rate minus median rate of loans starting the same month, capped +-3",
    "log_upb": "log of original loan amount",
    "ur_chg_12m": "change in state unemployment rate over 12 months, % points (last month), capped +-10",
    "hpi_chg_12m": "state house prices, change over 12 months (last quarter), capped +-30%",
    "dlq_30": "30 days late at the snapshot",
    "dlq_60": "60 days late at the snapshot",
    "dlq_90_forborne": "90+ days late but in forbearance (not a default) at the snapshot",
    "late12_1": "late 30+ days in exactly 1 of the last 12 months",
    "late12_2_3": "late in 2-3 of the last 12 months",
    "late12_4p": "late in 4+ of the last 12 months",
    "in_forbearance": "in a forbearance plan at the snapshot",
    "ever_modified": "loan has been modified",
    "occ_investor": "investment property",
    "occ_second": "second home",
    "purpose_cashout": "cash-out refinance",
    "purpose_refi": "no-cash-out refinance",
    "prop_condo": "condominium",
    "prop_mh": "manufactured housing",
    "prop_pud": "planned unit development",
    "prop_coop": "co-operative",
    "single_borrower": "one borrower on the loan",
    "first_time_buyer": "first-time home buyer",
    "is_harp": "HARP refinance",
}
LOGIT_TERMS = list(TERMS)

# XGBoost gets the same information, un-transformed: trees find their own shapes.
XGB_COLS = ["fico", "est_current_ltv", "dti", "loan_age", "rate_spread", "orig_upb", "ur_state_chg_12m",
            "hpi_state_chg_12m", "dlq", "times_30dpd_12m", "in_forbearance", "ever_modified",
            "occ_investor", "occ_second", "purpose_cashout", "purpose_refi", "prop_condo",
            "prop_mh", "prop_pud", "prop_coop", "single_borrower", "first_time_buyer", "is_harp"]
# Direction the business logic demands (+1 more risk as it rises, -1 less, 0 free)
MONOTONE = {"fico": -1, "est_current_ltv": 1, "dti": 1, "times_30dpd_12m": 1, "hpi_state_chg_12m": -1,
            "ur_state_chg_12m": 1}


# --- Data ----------------------------------------------------------------------

def rate_medians() -> pd.Series:
    """Median note rate of all loans whose first payment falls in each month (all vintages)."""
    loans = pd.read_parquet(PROC / "loans.parquet", columns=["first_pay_date", "orig_rate"])
    return loans.groupby("first_pay_date")["orig_rate"].median()


def load(samples=("development", "out_of_time")) -> pd.DataFrame:
    df = pd.read_parquet(PROC / "pd_snapshots.parquet", columns=LOAD_COLS,
                         filters=[("sample", "in", list(samples))])
    df["rate_spread"] = df["orig_rate"] - df["first_pay_date"].map(rate_medians()).astype("float32")
    for c in ("sample", "occupancy", "loan_purpose", "property_type", "first_time_buyer"):
        df[c] = df[c].astype(str).replace({"nan": np.nan})
    return df


def split_by_loan(loan_id: pd.Series, share: float, salt: str = "test") -> np.ndarray:
    """Deterministic split by loan: True for about `share` of loans, all rows of a loan together."""
    h = pd.util.hash_pandas_object(loan_id.astype(str) + salt + str(SEED), index=False).to_numpy()
    return (h % 10_000) < share * 10_000


def flags(df: pd.DataFrame) -> pd.DataFrame:
    """0/1 indicators shared by both models."""
    f = pd.DataFrame(index=df.index)
    f["dlq_30"] = df["dlq"].eq(1)
    f["dlq_60"] = df["dlq"].eq(2)
    f["dlq_90_forborne"] = df["dlq"].ge(3)
    t = df["times_30dpd_12m"]
    f["late12_1"] = t.eq(1)
    f["late12_2_3"] = t.between(2, 3)
    f["late12_4p"] = t.ge(4)
    f["in_forbearance"] = df["in_forbearance"].astype(bool)
    f["ever_modified"] = df["ever_modified"].astype(bool)
    f["occ_investor"] = df["occupancy"].eq("I")
    f["occ_second"] = df["occupancy"].eq("S")
    f["purpose_cashout"] = df["loan_purpose"].eq("C")
    f["purpose_refi"] = df["loan_purpose"].eq("N")
    f["prop_condo"] = df["property_type"].eq("CO")
    f["prop_mh"] = df["property_type"].eq("MH")
    f["prop_pud"] = df["property_type"].eq("PU")
    f["prop_coop"] = df["property_type"].eq("CP")
    f["single_borrower"] = df["n_borrowers"].eq(1)
    f["first_time_buyer"] = df["first_time_buyer"].eq("Y")
    f["is_harp"] = df["is_harp"].astype(bool)
    return f.astype("float32")


def logit_design(df: pd.DataFrame) -> pd.DataFrame:
    """The logistic-regression inputs. Every transform is a cap or a hinge, so each
    coefficient still reads in the variable's own units."""
    X = pd.DataFrame(index=df.index)
    X["const"] = 1.0
    X["fico"] = df["fico"].clip(580, 820)
    ltv = df["est_current_ltv"].clip(0, 200)
    X["ltv_cur"] = ltv
    X["ltv_cur_h80"] = (ltv - 80).clip(lower=0)
    X["ltv_cur_h120"] = (ltv - 120).clip(lower=0)
    X["dti"] = df["dti"].where(~df["dti_missing"].astype(bool), 0.0)
    X["dti_missing"] = df["dti_missing"].astype("float32")
    age = df["loan_age"].clip(0, 240)
    X["loan_age"] = age
    X["loan_age_h36"] = (age - 36).clip(lower=0)
    X["rate_spread"] = df["rate_spread"].clip(-3, 3)
    X["log_upb"] = np.log(df["orig_upb"].astype("float64"))
    # The 12-month CHANGE, not the level: the level took a negative sign once house prices
    # were in the model (see pd_macro_check.py), which would make a recession lower PD.
    X["ur_chg_12m"] = df["ur_state_chg_12m"].clip(-10, 10)
    X["hpi_chg_12m"] = df["hpi_state_chg_12m"].clip(-0.3, 0.3)
    X = pd.concat([X, flags(df)], axis=1)
    return X[LOGIT_TERMS].astype("float32")


def xgb_matrix(df: pd.DataFrame) -> pd.DataFrame:
    raw = df[["fico", "est_current_ltv", "dti", "loan_age", "rate_spread", "orig_upb", "ur_state_chg_12m",
              "hpi_state_chg_12m", "dlq", "times_30dpd_12m"]].astype("float32")
    f = flags(df)
    X = pd.concat([raw, f[[c for c in XGB_COLS if c in f.columns]]], axis=1)
    return X[XGB_COLS]   # DTI stays missing for HARP loans: trees route missing values themselves


# --- Models ----------------------------------------------------------------------

def predict_pd(beta: pd.Series, X: pd.DataFrame) -> np.ndarray:
    """PD = 1 / (1 + exp(-(b0 + b1 x1 + ... + bk xk))). Pure arithmetic, reproducible by hand."""
    z = X[beta.index].to_numpy(dtype="float64") @ beta.to_numpy(dtype="float64")
    return 1.0 / (1.0 + np.exp(-z))


def fit_logit(X: pd.DataFrame, y) -> sm.discrete.discrete_model.BinaryResultsWrapper:
    """Maximum likelihood: choose b to maximise sum[y ln p + (1-y) ln(1-p)]."""
    return sm.Logit(np.asarray(y, dtype="float64"), X.astype("float64")).fit(
        method="newton", maxiter=50, disp=0)


def coef_table(res) -> pd.DataFrame:
    t = pd.DataFrame({"coef": res.params, "std_err": res.bse, "z": res.tvalues, "p_value": res.pvalues})
    t["odds_ratio"] = np.exp(t["coef"])
    t["meaning"] = [TERMS[k] for k in t.index]
    return t.rename_axis("term").reset_index()


def fit_xgb(X_fit, y_fit, X_val, y_val):
    import xgboost as xgb
    model = xgb.XGBClassifier(
        n_estimators=1500, learning_rate=0.05, max_depth=5, min_child_weight=50,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, tree_method="hist",
        monotone_constraints=tuple(MONOTONE.get(c, 0) for c in XGB_COLS),
        eval_metric="logloss", early_stopping_rounds=50, n_jobs=4, random_state=SEED)
    model.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)
    return model


# --- Run ---------------------------------------------------------------------------

def main():
    log = Log("Phase 3 -- PD model")
    ensure_dir(OUT / "models")

    log.step("Load PD table and keep scorable rows")
    df = load()
    ok = df[REQUIRED].notna().all(axis=1)
    excl = df.groupby("sample")[REQUIRED].apply(lambda g: (~g.notna().all(axis=1)).sum())
    pd.DataFrame({"rows": df.groupby("sample").size(), "excluded_missing_inputs": excl}).to_csv(
        OUT / "pd_rows_used.csv")
    df = df[ok].reset_index(drop=True)
    dev = df["sample"].eq("development").to_numpy()
    test = dev & split_by_loan(df["loan_id"], 0.30)
    train = dev & ~test
    oot = df["sample"].eq("out_of_time").to_numpy()
    df["part"] = np.select([train, test, oot], ["train", "test", "out_of_time"], default="unused")
    y = df["default_12m"].to_numpy()
    log.info(f"train {train.sum():,} | test {test.sum():,} | out-of-time {oot.sum():,} rows; "
             f"excluded for missing inputs: {int(excl.sum()):,}")

    log.step("Logistic regression (primary)")
    X = logit_design(df)
    res = fit_logit(X[train], y[train])
    coefs = coef_table(res)
    coefs.to_csv(OUT / "pd_logit_coefficients.csv", index=False)
    beta = res.params
    df["p_logit"] = np.concatenate([predict_pd(beta, X.iloc[i:i + 200_000])   # in chunks: low memory
                                    for i in range(0, len(X), 200_000)])
    log.info(f"converged: {res.mle_retvals['converged']}; pseudo R2 {res.prsquared:.3f}")
    fit_stats = {"converged": bool(res.mle_retvals["converged"]), "iterations": int(res.mle_retvals["iterations"]),
                 "log_likelihood": float(res.llf), "null_log_likelihood": float(res.llnull),
                 "pseudo_r2": float(res.prsquared), "aic": float(res.aic), "n_train": int(train.sum())}
    del res, X
    gc.collect()

    log.step("XGBoost (challenger)")
    Xg = xgb_matrix(df)
    val = train & split_by_loan(df["loan_id"], 0.15, salt="val")   # early-stopping set, inside train
    fit = train & ~val
    model = fit_xgb(Xg[fit], y[fit], Xg[val], y[val])
    model.save_model(OUT / "models" / "pd_xgb.json")
    df["p_xgb"] = model.predict_proba(Xg)[:, 1]
    fit_stats["xgb_best_iteration"] = int(model.best_iteration)
    log.info(f"best iteration {model.best_iteration}")

    log.step("Performance")
    rows = []
    for part in ["train", "test", "out_of_time"]:
        m = df["part"].eq(part)
        for name in ["p_logit", "p_xgb"]:
            rows.append({"model": name, "part": part, **mv.discrimination(y[m], df.loc[m, name])})
    perf = pd.DataFrame(rows)
    perf.to_csv(OUT / "pd_performance.csv", index=False)
    log.info(perf[["model", "part", "auc", "gini", "ks", "mean_pd", "default_rate"]].round(4).to_string(index=False))

    cal = []
    for part in ["test", "out_of_time"]:
        m = df["part"].eq(part)
        for name in ["p_logit", "p_xgb"]:
            cal.append(mv.calibration_table(y[m], df.loc[m, name]).assign(model=name, part=part))
    pd.concat(cal).to_csv(OUT / "pd_calibration_bands.csv", index=False)
    by_year = (df[df["part"].ne("train")].groupby(["part", "snap_year"])
               .agg(n=("default_12m", "size"), observed=("default_12m", "mean"),
                    p_logit=("p_logit", "mean"), p_xgb=("p_xgb", "mean")).reset_index())
    by_year.to_csv(OUT / "pd_calibration_by_year.csv", index=False)
    fit_stats["psi_train_vs_oot_logit"] = mv.psi(df.loc[train, "p_logit"], df.loc[oot, "p_logit"])
    fit_stats["psi_train_vs_test_logit"] = mv.psi(df.loc[train, "p_logit"], df.loc[test, "p_logit"])
    (OUT / "pd_fit_stats.json").write_text(json.dumps(fit_stats, indent=2))

    log.step("SHAP explanations (20,000 test rows)")
    import shap
    rng = np.random.default_rng(SEED)
    idx = rng.choice(np.flatnonzero(test), size=min(20_000, int(test.sum())), replace=False)
    sv = shap.TreeExplainer(model).shap_values(Xg.iloc[idx])
    pd.DataFrame(sv, columns=XGB_COLS).to_parquet(OUT / "pd_shap_values.parquet", index=False)
    Xg.iloc[idx].reset_index(drop=True).to_parquet(OUT / "pd_shap_features.parquet", index=False)

    log.step("Save scored test / out-of-time rows and manual examples")
    keep = ["loan_id", "period", "snap_year", "vintage", "part", "default_12m", "p_logit", "p_xgb",
            "fico", "est_current_ltv", "dti", "dlq", "loan_age", "ur_state", "ur_state_chg_12m", "hpi_state_chg_12m",
            "current_upb"]
    df.loc[df["part"].ne("train"), keep].to_parquet(OUT / "pd_scored.parquet", index=False)
    # three real test loans spanning low / middle / high PD, for the hand calculation in the docs
    t = df[df["part"].eq("test") & df["dlq"].eq(0)]
    q = t["p_logit"].quantile([0.10, 0.50, 0.99]).to_numpy()
    picks = [int((t["p_logit"] - v).abs().idxmin()) for v in q]
    ex = logit_design(df.loc[picks]).assign(loan_id=df.loc[picks, "loan_id"].to_numpy(),
                                            period=df.loc[picks, "period"].to_numpy(),
                                            p_logit=df.loc[picks, "p_logit"].to_numpy(),
                                            default_12m=df.loc[picks, "default_12m"].to_numpy())
    ex.to_csv(OUT / "pd_manual_examples.csv", index=False)
    log.say(f"Written to {OUT}")
    log.done()


if __name__ == "__main__":
    main()
