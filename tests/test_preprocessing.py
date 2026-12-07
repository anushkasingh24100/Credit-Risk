"""Tests for the Freddie Mac preprocessing pipeline.

All loans here are SYNTHETIC: tiny hand-built histories with answers worked
out by hand. They exist only to test the code; no model is fitted on them.
"""
import numpy as np
import pandas as pd
import pytest

from src.data import preprocessing as pp

CREDIT = ("02", "03", "09", "15")


def perf_rows(loan_id, start, dlqs, zb=None, plan=None, upb0=100_000.0):
    """Monthly rows for one loan starting at YYYYMM `start`; the last row carries `zb`."""
    rows = []
    y, m = divmod(start, 100)
    for i, d in enumerate(dlqs):
        mm = m - 1 + i
        period = (y + mm // 12) * 100 + mm % 12 + 1
        last = i == len(dlqs) - 1
        rows.append({c: None for c in pp.PERF_USE} | {
            "loan_id": loan_id, "period": period, "current_upb": upb0 - i,
            "dlq_status": d, "loan_age": float(i), "remaining_months": 360.0 - i,
            "zb_code": zb if (last and zb) else None,
            "zb_date": float(period) if (last and zb) else None,
            "assistance_plan": (plan[i] if plan else None),
        })
    return rows


def flagged(df, exclude_forbearance=True):
    return pp.add_flags(df, 3, CREDIT, exclude_forbearance)


@pytest.fixture
def block():
    rows = (
        perf_rows("A", 202001, ["0", "0", "1", "2", "3", "4"])                      # D90 in 202005
        + perf_rows("B", 202001, ["0", "0", "0"], zb="01")                          # prepaid
        + perf_rows("C", 202001, ["0", "1", "2", "2"], zb="03")                     # short sale 202004
        + perf_rows("D", 202001, ["0", "3", "4", "0"], plan=[None, "F", "F", None]) # 90+ only while in forbearance
        + perf_rows("E", 202001, ["0", "5", "RA"], zb="09")                         # REO
    )
    return pd.DataFrame(rows)


def test_parse_dlq():
    s = pd.Series(["0", "00", "03", "RA", None, "XX", " 12"])
    got = pp.parse_dlq(s).tolist()
    assert got[:4] == [0, 0, 3, 99] and np.isnan(got[4]) and np.isnan(got[5]) and got[6] == 12


def test_default_months_approved_definition_excludes_forbearance(block):
    o = pp.loan_outcomes(flagged(block)).set_index("loan_id")
    d = o["default_month"]
    assert d["A"] == 202005          # first month 90+ days late
    assert np.isnan(d["B"])          # prepaid loans never default
    assert d["C"] == 202004          # credit event before reaching 90 days
    assert np.isnan(d["D"])          # 90+ only while in forbearance: paused payments, not a default
    assert d["E"] == 202002          # 5 months late already, before the REO month
    assert o["default_month_xfb"].equals(d)
    s = o["default_month_strict"]
    assert s["D"] == 202002          # the strict sensitivity counts the forbearance months
    assert s["A"] == 202005
    assert o.loc["D", "first_forbearance_month"] == 202002


def test_switch_in_config_moves_the_main_definition(block):
    o = pp.loan_outcomes(flagged(block, exclude_forbearance=False)).set_index("loan_id")
    assert o.loc["D", "default_month"] == 202002


def test_loan_chunks_never_split_a_loan(block):
    cuts = [0, 3, 9, 14, len(block)]                     # cuts loans A and C mid-history
    blocks = [block.iloc[a:b] for a, b in zip(cuts, cuts[1:])]
    chunks = list(pp.iter_loan_chunks(iter(blocks)))
    seen = [set(c["loan_id"]) for c in chunks]
    for i in range(len(seen)):
        for j in range(i + 1, len(seen)):
            assert not seen[i] & seen[j]
    assert sum(len(c) for c in chunks) == len(block)


def test_chunked_outcomes_equal_one_block(block):
    one = pp.loan_outcomes(flagged(block)).set_index("loan_id").sort_index()
    cuts = [0, 3, 9, 14, len(block)]
    parts = [pp.loan_outcomes(flagged(c)) for c in
             pp.iter_loan_chunks(iter([block.iloc[a:b] for a, b in zip(cuts, cuts[1:])]))]
    split = pd.concat(parts).set_index("loan_id").sort_index()
    pd.testing.assert_frame_equal(one, split, check_dtype=False)


def test_unsorted_file_is_rejected(block):
    shuffled = block.iloc[::-1].reset_index(drop=True)
    with pytest.raises(ValueError):
        list(pp.iter_loan_chunks(iter([shuffled])))


def test_trailing_sum_and_max_stop_at_loan_boundaries():
    ids = np.array(["A", "A", "A", "B", "B"])
    late = np.array([1, 0, 1, 1, 1], dtype=float)
    dlq = np.array([2, 0, 1, 0, 5], dtype=float)
    assert pp.trailing(late, ids, 2, "sum").tolist() == [1, 1, 1, 1, 2]
    assert pp.trailing(late, ids, 12, "sum").tolist() == [1, 1, 2, 1, 2]
    assert pp.trailing(dlq, ids, 2, "max").tolist() == [2, 2, 1, 0, 5]


def snapshot_loans():
    rows = (
        # P: performing Dec 2008 and Dec 2009, prepays May 2010
        perf_rows("P", 200801, ["0"] * 28 + ["0"], zb="01")
        # Q: late 30 days twice in 2008, 90+ in Feb 2009 -> Dec 2008 snapshot target = 1
        + perf_rows("Q", 200801, ["0"] * 9 + ["1", "0", "1"] + ["2", "3", "4", "5"])
        # R: already 90+ at Dec 2008 -> no snapshot (already defaulted)
        + perf_rows("R", 200801, ["0"] * 9 + ["1", "2", "3", "4"])
    )
    c = flagged(pd.DataFrame(rows))
    return c, pp.loan_outcomes(c)


def test_year_end_snapshot_targets():
    c, o = snapshot_loans()
    s = pp.year_end_snapshots(c, o, snapshot_month=12, horizon=12, window=12).set_index(["loan_id", "period"])
    assert set(s.index) == {("P", 200812), ("P", 200912), ("Q", 200812)}
    assert s.loc[("Q", 200812), "default_12m"] == 1
    assert s.loc[("Q", 200812), "times_30dpd_12m"] == 2
    assert s.loc[("Q", 200812), "max_dlq_12m"] == 1
    assert s.loc[("Q", 200812), "dlq"] == 1                   # 30 days late, still performing
    assert s.loc[("P", 200812), "default_12m"] == 0
    assert s.loc[("P", 200812), "exit_in_window"] == "performing"
    assert s.loc[("P", 200912), "exit_in_window"] == "prepaid"  # competing exit, target 0
    assert s.loc[("P", 200912), "default_12m"] == 0
    assert s.loc[("P", 200912), "window_end"] == 201012


def _loan(loan_id, zb, actual_loss=np.nan, upb_at_default=100.0, removal=100.0, dm=201001.0, zb_date=201101.0):
    return {"loan_id": loan_id, "vintage": 2006, "state": "CA", "region": "West", "fico": 700,
            "ltv": 80, "cltv": 80, "dti": 30, "dti_missing": False, "is_harp": False,
            "orig_upb": 100.0, "orig_value": 125.0, "orig_rate": 6.0, "occupancy": "P",
            "loan_purpose": "P", "property_type": "SF", "mi_pct": 0, "default_month": dm,
            "upb_at_default": upb_at_default, "age_at_default": 30, "rate_at_default": 6.0,
            "zb_code": zb, "zb_date": zb_date if zb else np.nan, "zb_removal_upb": removal,
            "net_sales_proceeds": np.nan, "mi_recoveries": np.nan, "non_mi_recoveries": np.nan,
            "total_expenses": np.nan, "dlq_accrued_interest": np.nan, "actual_loss": actual_loss}


def test_lgd_resolutions_and_values():
    loans = pd.DataFrame([
        _loan("loss", "09", actual_loss=40.0),
        _loan("cure", "01"),
        _loan("defect", "03"),                                  # loss not published
        _loan("rps", "16"),
        _loan("active", None),
        _loan("event_is_default", "03", actual_loss=30.0, upb_at_default=0.0, removal=60.0),
        _loan("never", "01", dm=np.nan),                        # not a default at all
    ])
    t = pp.lgd_table(loans, CREDIT, ["01"], ["16", "96"]).set_index("loan_id")
    assert "never" not in t.index
    assert t.loc["loss", "resolution"] == "loss" and t.loc["loss", "lgd"] == pytest.approx(0.40)
    assert t.loc["cure", "resolution"] == "cured" and t.loc["cure", "lgd"] == 0
    assert t.loc["defect", "resolution"] == "loss_not_published"
    assert t.loc["rps", "resolution"] == "excluded_16"
    assert t.loc["active", "resolution"] == "unresolved"
    assert t.loc["event_is_default", "ead_at_default"] == 60.0     # balance already 0 -> removal UPB
    assert t.loc["event_is_default", "lgd"] == pytest.approx(0.5)
    assert t["in_lgd_sample"].to_dict() == {
        "loss": True, "cure": True, "defect": False, "rps": False, "active": False, "event_is_default": True}
    assert t.loc["loss", "months_to_resolution"] == 12


def test_loss_identity_with_freddie_signs():
    # A real 2000-vintage third-party sale, values exactly as Freddie stores them.
    orig = pd.DataFrame({"loan_id": ["X"]})
    out = pd.DataFrame([{
        "loan_id": "X", "default_month": 201001.0, "zb_code": "02", "zb_date": 201411.0,
        "zb_removal_upb": 66629.91, "dlq_accrued_interest": 3502.51, "mi_recoveries": 0.0,
        "net_sales_proceeds": "-475.00", "non_mi_recoveries": -4618.37,
        "total_expenses": 8335.61, "actual_loss": 73374.66}])
    t = pp.finish_loan_table(orig, out).iloc[0]
    assert t.net_sales_proceeds == pytest.approx(-475.00)          # sign kept as stored
    assert abs(t.loss_identity_gap) < 0.01
    assert t.outcome == "default"


def test_quarterly_default_rates_hand_counted():
    loans = pd.DataFrame({
        "first_period": [202001, 202001, 202004, 202001],
        "last_period": [202012, 202005, 202012, 202003],
        "default_month": [202007, np.nan, np.nan, 202002],
    })
    r = pp.quarterly_default_rates(loans, cutoff_period=202012).set_index("quarter")
    # L1 at risk Q2-Q3, defaults Q3; L2 at risk Q2 (prepays in Q2); L3 at risk Q3-Q4;
    # L4 defaults in the quarter it was first seen, so it never enters a cohort.
    assert r.loc["2020Q2", "n_at_risk"] == 2 and r.loc["2020Q2", "n_default"] == 0
    assert r.loc["2020Q3", "n_at_risk"] == 2 and r.loc["2020Q3", "n_default"] == 1
    assert r.loc["2020Q4", "n_at_risk"] == 1 and r.loc["2020Q4", "n_default"] == 0
    assert r.loc["2020Q3", "default_rate"] == 0.5


def test_incomplete_last_quarter_dropped():
    loans = pd.DataFrame({"first_period": [202001], "last_period": [202011], "default_month": [np.nan]})
    r = pp.quarterly_default_rates(loans, cutoff_period=202011)
    assert r.quarter.iloc[-1] == "2020Q3"


def test_rates_by_group_sum_to_national():
    rng = np.random.default_rng(0)
    n = 500
    first = rng.choice([202001, 202002, 202004, 202007], n)
    loans = pd.DataFrame({
        "first_period": first,
        "last_period": rng.choice([202106, 202112], n),
        "default_month": np.where(rng.random(n) < 0.2, rng.choice([202103, 202109], n), np.nan),
        "region": rng.choice(["South", "West"], n),
    })
    nat = pp.quarterly_default_rates(loans, 202112).set_index("quarter")
    reg = pp.quarterly_default_rates(loans, 202112, by="region").groupby("quarter")[["n_at_risk", "n_default"]].sum()
    pd.testing.assert_frame_equal(nat[["n_at_risk", "n_default"]], reg.loc[nat.index], check_dtype=False)
