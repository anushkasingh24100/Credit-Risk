"""Look-ahead check on the PD model (finding F-22).

The Phase 3 logit was trained on every snapshot year of the training loans, up to December 2024.
The book is measured at December 2019, when outcomes after 2019 were not yet known. This refits the
logit on snapshots up to December 2018 only (outcomes to December 2019), re-estimates the calibration
shift the same way, and compares the December 2019 book under both. Adopted results are not changed.

    python -m src.validation.pd_lookahead_check      (~1 min) -> data/outputs/phase9/pd_lookahead_check.json
"""
import gc
import json

import numpy as np
import pandas as pd

from src.config import path
from src.models import ecl
from src.models import pd_model as pm
from src.validation import model_validation as mv

OUT = path("outputs") / "phase9"


def main():
    df = pm.load()
    df = df[df[pm.REQUIRED].notna().all(axis=1)].reset_index(drop=True)
    dev = df["sample"].eq("development").to_numpy()
    train = dev & ~pm.split_by_loan(df["loan_id"], 0.30)
    early = train & df["snap_year"].le(2018).to_numpy()
    y = df["default_12m"].to_numpy()
    new = pm.fit_logit(pm.logit_design(df[early]), y[early]).params
    old = pd.read_csv(path("outputs") / "phase3" / "pd_logit_coefficients.csv").set_index("term")["coef"]

    oot = df[df["sample"].eq("out_of_time") & df["snap_year"].between(2011, 2016)]
    X = pm.logit_design(oot)
    delta = {k: ecl.calibrate_intercept(pm.predict_pd(b, X), oot["default_12m"]) for k, b in (("as_built", old), ("to_2018", new))}
    test = df[dev & ~train & df["snap_year"].le(2018).to_numpy()]
    Xt = pm.logit_design(test)
    auc = {k: mv.discrimination(test["default_12m"], pm.predict_pd(b, Xt))["auc"] for k, b in (("as_built", old), ("to_2018", new))}
    info = {"train_rows": int(train.sum()), "train_rows_after_2018": int((train & ~early).sum()),
            "train_defaults": int(y[train].sum()), "train_defaults_after_2018": int(y[train & ~early].sum())}
    del df, X, Xt, oot, test
    gc.collect()

    never, _ = ecl.load_portfolio(201912)
    lgd = pd.read_csv(path("outputs") / "phase3" / "lgd_coefficients.csv").set_index("term")["coef"]
    _, rp, _ = ecl.load_previously_defaulted(201912, lgd)
    irb = pd.read_parquet(path("outputs") / "phase5" / "irb_loans.parquet").set_index("loan_id")
    for k, b in (("as_built", old), ("to_2018", new)):
        p1, p2 = ecl.calibrated_pd(never, b, delta[k]), ecl.calibrated_pd(rp, b, delta[k])
        p = pd.Series(np.r_[p1, p2], index=np.r_[never["loan_id"], rp["loan_id"]]).reindex(irb.index)
        info[k] = {"delta": float(delta[k]), "test_auc_to_2018": float(auc[k]), "expected_defaults_never": float(p1.sum()),
                   "expected_defaults_reperforming": float(p2.sum()), "missing": int(p.isna().sum()),
                   "expected_loss_1y": float((p * irb["lgd_best"] * irb["ead"]).sum())}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pd_lookahead_check.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
