"""Which unemployment measure goes into the PD logit? (Phase 3 design check)

The first fit used the state unemployment LEVEL. With house-price change also in the
model its coefficient came out NEGATIVE: a higher unemployment rate lowered the PD. That is
confounding, not economics: level and house-price change are strongly correlated (-0.59),
and the level stays high long after a recession while the surviving loans are the stronger
ones. A stress test (Phase 7) shocks unemployment UP, so a negative sign would make the
stress scenario LESS severe. This script refits the same model with each alternative on
the same training rows and records sign, AIC and AUC, so the choice is on evidence.

Run:  python -m src.models.pd_macro_check     (~2 min; writes pd_macro_spec_comparison.csv)
"""
from __future__ import annotations

import gc

import numpy as np
import pandas as pd

from src.models import pd_model as pm
from src.utils import Log
from src.validation import model_validation as mv


def main():
    log = Log("Phase 3 -- PD unemployment specification check")
    df = pm.load()
    df = df[df[pm.REQUIRED + ["ur_state"]].notna().all(axis=1)].reset_index(drop=True)
    dev = df["sample"].eq("development").to_numpy()
    test = dev & pm.split_by_loan(df["loan_id"], 0.30)
    tr, oot = dev & ~test, df["sample"].eq("out_of_time").to_numpy()
    y = df["default_12m"].to_numpy()
    X = pm.logit_design(df)
    X["ur_level"] = df["ur_state"].astype("float32")
    log.info("correlation on train rows:\n" + X.loc[tr, ["ur_level", "ur_chg_12m", "hpi_chg_12m"]].corr().round(2).to_string())
    base = [c for c in pm.LOGIT_TERMS if c != "ur_chg_12m"]
    specs = {
        "UR level (first fit)": base + ["ur_level"],
        "UR level, no HPI": [c for c in base if c != "hpi_chg_12m"] + ["ur_level"],
        "no UR": base,
        "UR 12m change (chosen)": base + ["ur_chg_12m"],
        "UR level + 12m change": base + ["ur_level", "ur_chg_12m"],
    }
    rows = []
    for name, cols in specs.items():
        r = pm.fit_logit(X.loc[tr, cols], y[tr])
        p = np.concatenate([pm.predict_pd(r.params, X[cols].iloc[i:i + 200_000]) for i in range(0, len(X), 200_000)])
        rows.append({"spec": name, **{f"coef_{k}": r.params.get(k, np.nan) for k in ("ur_level", "ur_chg_12m", "hpi_chg_12m")},
                     "aic": r.aic, "test_auc": mv.auc(y[test], p[test]), "oot_auc": mv.auc(y[oot], p[oot]),
                     "oot_mean_pd": p[oot].mean(), "oot_default_rate": y[oot].mean()})
        del r, p
        gc.collect()
    t = pd.DataFrame(rows)
    t.to_csv(pm.OUT / "pd_macro_spec_comparison.csv", index=False)
    log.info(t.round(4).to_string(index=False))
    log.done()


if __name__ == "__main__":
    main()
