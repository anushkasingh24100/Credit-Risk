"""Tests for the Phase 1 raw-data inspection.

The loan rows below are SYNTHETIC, made up by hand for unit testing only. They
follow the Freddie Mac sign convention (recoveries negative, expenses positive).
"""
import pandas as pd

from src.data.inspect_raw import LOSS_FIELDS, loss_checks, ym_to_index


def test_month_index_counts_months_across_years():
    a, b = ym_to_index([200511, 200602])
    assert b - a == 3


def _row(zb_code, zb_date, defect="", **amounts):
    r = {"loan_id": "X", "zb_code": zb_code, "zb_date": str(zb_date),
         "defect_settlement_date": defect}
    r.update({c: "" for c in LOSS_FIELDS})
    r.update({k: str(v) for k, v in amounts.items()})
    return r


def test_loss_formula_and_blank_reasons():
    # Loan 1: balance 100,000; house sold for 70,000; 5,000 interest; 8,000 expenses
    # split 2,000 x 4; MI pays 10,000; other recoveries 1,000.
    # Loss = 100,000 - 70,000 + 5,000 + 8,000 - 10,000 - 1,000 = 32,000
    full = _row("09", 201001, zb_removal_upb=100000, net_sales_proceeds=-70000,
                dlq_accrued_interest=5000, total_expenses=8000, legal_costs=2000,
                maint_costs=2000, taxes_insurance=2000, misc_expenses=2000,
                mi_recoveries=-10000, non_mi_recoveries=-1000, actual_loss=32000)
    defect = _row("03", 201001, defect="201105", zb_removal_upb=50000)   # loss blank: defect
    recent = _row("02", 202605, zb_removal_upb=40000)                     # loss blank: last 3 months
    prepaid = _row("01", 201001, zb_removal_upb=90000)                    # not a credit event
    out = loss_checks(pd.DataFrame([full, defect, recent, prepaid]), cutoff=202606)

    assert out["credit_event_loans"] == 3
    assert out["actual_loss_blank"] == 2
    assert out["blank_with_defect_date"] == 1
    assert out["blank_disposed_last_3m"] == 1
    assert out["blank_unexplained"] == 0
    assert out["loss_formula_within_1usd"] == 1
    assert out["loss_formula_off_by_more"] == 0
    assert out["expenses_equal_sum_of_parts_1usd"] == 1
    assert abs(out["loss_over_removal_upb_median"] - 0.32) < 1e-12


def test_loss_formula_flags_a_mismatch():
    bad = _row("09", 201001, zb_removal_upb=100000, net_sales_proceeds=-70000,
               dlq_accrued_interest=0, total_expenses=0, mi_recoveries=0,
               non_mi_recoveries=0, actual_loss=99999)
    out = loss_checks(pd.DataFrame([bad]), cutoff=202606)
    assert out["loss_formula_off_by_more"] == 1
    assert out["loss_formula_max_gap"] == 99999 - 30000
