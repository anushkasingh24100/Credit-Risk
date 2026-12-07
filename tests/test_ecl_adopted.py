"""Phase 9: the adopted ECL (approved decisions S3 lateness decay and S4 re-performing flag).

A synthetic check of the PD adjustment, then a reconciliation of what src/models/ecl_adopted.py wrote."""
import json

import numpy as np
import pandas as pd
import pytest

from src.config import path
from src.models import ecl
from src.models.ecl_adopted import adjusted_pd

OUT9 = path("outputs") / "phase9"


def test_adjusted_pd_by_hand():
    # SYNTHETIC: two loans, three years; loan 0 is late (z_late 2.0) and re-performing
    pd_k = ecl.expit(np.array([[-5.0, -5.0, -5.0], [-6.0, -6.0, -6.0]]))
    z_late, prev = np.array([2.0, 0.0]), np.array([1.0, 0.0])
    assert np.allclose(adjusted_pd(pd_k, z_late, prev, 0.768, 0.422, False, False), pd_k)
    d = adjusted_pd(pd_k, z_late, prev, 0.768, 0.422, True, False)
    assert d[0, 0] == pytest.approx(pd_k[0, 0])                                    # year 1 already has the record
    assert ecl.logit(d[0, 1]) == pytest.approx(-5.0 + 0.768 * 2.0)
    assert ecl.logit(d[0, 2]) == pytest.approx(-5.0 + 0.768 ** 2 * 2.0)
    assert d[0, 1] == pytest.approx(0.03035, abs=5e-6)                             # the walkthrough's 3.04%
    f = adjusted_pd(pd_k, z_late, prev, 0.768, 0.422, False, True)
    assert np.allclose(ecl.logit(f[0]), -5.0 + 0.422) and np.allclose(f[1], pd_k[1])
    b = adjusted_pd(pd_k, z_late, prev, 0.768, 0.422, True, True)
    assert ecl.logit(b[0, 1]) == pytest.approx(-5.0 + 0.768 * 2.0 + 0.422)


def test_adopted_ecl_reconciles():
    t = pd.read_csv(OUT9 / "ecl_adopted.csv").set_index("variant")
    info = json.loads((OUT9 / "ecl_adopted.json").read_text())
    assert info["reconciliation_max_abs_diff"] < 1e-6                              # as built = Phase 3b, loan by loan
    s = pd.read_csv(path("outputs") / "phase3b" / "ecl_summary.csv").set_index("group")["ecl"]
    base = t.loc["as built (Phase 3b)"]
    assert base["ifrs9_total"] == pytest.approx(s["IFRS 9 total"], rel=1e-9)
    assert base["cecl_discounted"] == pytest.approx(s["CECL (lifetime all, discounted)"], rel=1e-9)
    assert base["cecl_undiscounted"] == pytest.approx(s["CECL (lifetime all, undiscounted)"], rel=1e-9)
    assert t["stage1"].nunique() == 1 and t["stage3"].nunique() == 1                 # neither change touches them
    assert (t["stage2"] == t["stage2_reperforming"] + t["stage2_other"]).all() or \
        np.allclose(t["stage2"], t["stage2_reperforming"] + t["stage2_other"])
    adopted = t.loc["adopted (S3 + S4)", "stage2"]
    assert adopted > t.loc["decay only (S3)", "stage2"] > base["stage2"]
    assert adopted > t.loc["flag only (S4)", "stage2"] > base["stage2"]
    flag_only = t.loc["flag only (S4)"]
    assert flag_only["stage2_other"] == pytest.approx(base["stage2_other"], rel=1e-12)  # the flag only moves re-performers
    dec = pd.read_csv(path("outputs") / "phase8" / "validation_ecl_decay_impact.csv")
    d2 = dec[dec["projection"].eq("decay") & dec["stage"].eq(2)]["ifrs9_ecl"].iloc[0]
    assert t.loc["decay only (S3)", "stage2"] == pytest.approx(d2, rel=1e-9)        # same as the Phase 8 validation run
