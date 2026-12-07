"""Phase 9: the ECL after the approved Phase 8 decisions S3 and S4.

S3 (E4)  lateness decays instead of being reset: in projection year k >= 2 a loan keeps
         lambda^(k-1) of the log-odds its payment record added in year 1 (lambda = 0.768,
         fitted 2011-14, tested 2015-17).
S4 (E5)  re-performing loans (an earlier default) get a log-odds shift gamma in every year
         (gamma = 0.422, fitted 2012-16, tested 2017-19). It replaces the x1.33 overlay, which
         was documented in Phase 3b but never applied to the reported ECL.

Both are estimated in src/validation/run_validation.py and read from validation_run.json.
Staging is unchanged: decay leaves the 12-month PD alone, and every re-performing loan is already
Stage 2. Stage 3 (LGD x EAD on loans in default) is unchanged.

The as-built Phase 3b figures stay in data/outputs/phase3b/; this module reports the adopted
figures beside them, and the 'as built' row must reproduce Phase 3b exactly.

Run:  python -m src.models.ecl_adopted      (~30 s; writes data/outputs/phase9/ecl_adopted*)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.config import CFG, path
from src.models import ecl
from src.portfolio import stress_testing as st
from src.utils import Log, ensure_dir

OUT = path("outputs") / "phase9"
OUT3, OUT3B, OUT8 = (path("outputs") / p for p in ("phase3", "phase3b", "phase8"))
E = CFG["ecl"]
VARIANTS = {"as built (Phase 3b)": (False, False), "flag only (S4)": (False, True),
            "decay only (S3)": (True, False), "adopted (S3 + S4)": (True, True)}


def adjusted_pd(pd_k: np.ndarray, z_late: np.ndarray, prev: np.ndarray, lam: float, gamma: float,
                decay: bool, flag: bool) -> np.ndarray:
    """Year-by-year PDs with the approved adjustments. pd_k is (loans, years) from ecl.project,
    whose year 1 already uses the loan's actual payment record and later years reset it."""
    z = ecl.logit(pd_k)
    if decay:
        fade = lam ** np.arange(pd_k.shape[1])[None, :] * z_late[:, None]
        fade[:, 0] = 0.0
        z = z + fade
    if flag:
        z = z + gamma * prev[:, None]
    return ecl.expit(z)


def run(log=None) -> tuple[pd.DataFrame, dict]:
    beta_pd = pd.read_csv(OUT3 / "pd_logit_coefficients.csv").set_index("term")["coef"]
    beta_lgd = pd.read_csv(OUT3 / "lgd_coefficients.csv").set_index("term")["coef"]
    delta = json.loads((OUT3B / "pd_calibration.json").read_text())["delta"]
    vrun = json.loads((OUT8 / "validation_run.json").read_text())
    lam, gamma = vrun["decay"]["lambda"], vrun["reperforming"]["flag_shift"]

    port, _, _, _ = st.load_book(E["reporting_date"])
    stored = pd.read_parquet(OUT3B / "ecl_loans.parquet", columns=["loan_id", "stage", "ead", "ifrs9_ecl"])
    if not (stored["loan_id"].to_numpy() == port["loan_id"].to_numpy()).all():
        raise ValueError("loan order differs from Phase 3b")
    stage = stored["stage"].to_numpy()
    prev = port["prev_default"].to_numpy().astype(float)
    z_late = st.lateness_logit(port, beta_pd)
    s3 = pd.read_parquet(OUT3B / "ecl_stage3.parquet")
    s3 = s3[s3["inputs_ok"]]
    stage3 = float(s3["ecl"].sum())

    scen, long_run = ecl.scenarios()
    ny = int(min(E["max_years"], np.ceil(port["remaining_months"].max() / 12)))
    acc = {v: {k: np.zeros(len(port)) for k in ("ecl_12m", "ecl_life", "loss_life")} for v in VARIANTS}
    for name, wt in E["scenario_weights"].items():
        ur, hp = ecl.path_for(scen, name, long_run, ny)
        p = ecl.project(port, beta_pd, delta, beta_lgd, ur, hp, ny)
        for v, (dec, flg) in VARIANTS.items():
            pk = adjusted_pd(p["pd"], z_late, prev, lam, gamma, dec, flg)
            r = ecl.ecl_paths(pk, p["lgd"], p["ead"], p["df"], E["prepayment_rate"], p["alive"])
            for k in acc[v]:
                acc[v][k] += wt * r[k]

    rows = []
    for v in VARIANTS:
        ifrs9 = np.where(stage == 2, acc[v]["ecl_life"], acc[v]["ecl_12m"])
        s1, s2 = ifrs9[stage == 1].sum(), ifrs9[stage == 2].sum()
        rp = (stage == 2) & (prev == 1)
        rows.append({"variant": v, "stage1": s1, "stage2": s2, "stage2_reperforming": ifrs9[rp].sum(),
                     "stage2_other": ifrs9[(stage == 2) & (prev == 0)].sum(), "stage3": stage3,
                     "performing_allowance": s1 + s2, "ifrs9_total": s1 + s2 + stage3,
                     "cecl_discounted": acc[v]["ecl_life"].sum() + stage3,
                     "cecl_undiscounted": acc[v]["loss_life"].sum() + stage3})
    t = pd.DataFrame(rows)
    t["ifrs9_coverage"] = t["ifrs9_total"] / (stored["ead"].sum() + s3["ead_at_default"].sum())
    base_ifrs9 = np.where(stage == 2, acc["as built (Phase 3b)"]["ecl_life"], acc["as built (Phase 3b)"]["ecl_12m"])
    info = {"lambda": lam, "gamma": gamma, "reconciliation_max_abs_diff": float(np.max(np.abs(base_ifrs9 - stored["ifrs9_ecl"]))),
            "loans": int(len(port)), "reperforming": int(prev.sum())}
    if log:
        log.info(f"lambda {lam:.4f}, gamma {gamma:.4f}; as-built reconciles to Phase 3b within {info['reconciliation_max_abs_diff']:.2e}")
    return t, info


def main():
    log = Log("Phase 9: adopted ECL (approved decisions S3 lateness decay, S4 re-performing flag)")
    ensure_dir(OUT)
    t, info = run(log)
    t.to_csv(OUT / "ecl_adopted.csv", index=False)
    (OUT / "ecl_adopted.json").write_text(json.dumps(info, indent=2))
    show = t.set_index("variant")[["stage1", "stage2", "stage3", "ifrs9_total", "cecl_discounted"]] / 1e6
    log.info(show.round(2).to_string())
    log.done()


if __name__ == "__main__":
    main()
