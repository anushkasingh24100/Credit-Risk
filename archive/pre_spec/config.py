"""Project settings. This is the only file you should need to edit.

Every level reads its inputs from here, so changing a year range, the default
definition or a scenario happens in one place.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# --- Folders --------------------------------------------------------------
RAW_US_FREDDIE = ROOT / "data" / "raw" / "US" / "freddie mac"
RAW_INDIA_LT = ROOT / "data" / "raw" / "india" / "L&T vehicle default"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
CHARTS = ROOT / "charts"

# --- US: Freddie Mac sample files ----------------------------------------
US_VINTAGES = list(range(1999, 2027))   # one sample_YYYY.zip per origination year

# Default definition (Basel-style: 90+ days past due, or a credit event).
DPD_DEFAULT_MONTHS = 3                  # 3 missed payments = 90+ days past due
# Zero-balance codes that mean the loan ended in a credit loss:
#   02 third-party sale, 03 short sale / charge-off, 09 REO disposition, 15 note sale
CREDIT_EVENT_ZB_CODES = ("02", "03", "09", "15")
# Months kept in the loan-month snapshot panel (quarter ends). Keeping every
# month would be ~35M rows; quarter ends are enough for PD, EAD and stress work.
SNAPSHOT_MONTHS = (3, 6, 9, 12)

# --- India: L&T vehicle loans --------------------------------------------
# Target in this dataset = default on the FIRST EMI (first-payment default),
# not a 12-month 90+ DPD default. See concepts/00_data_and_default.md.
LT_TARGET = "loan_default"

# --- Level 1: Vasicek ---------------------------------------------------------
VASICEK_ALPHA = 0.999                    # Basel IRB confidence level (1-in-1,000 years)
VASICEK_US_DEFINITION = "default_month_xfb"   # base case excludes forbearance months
VASICEK_US_YEARS = (2001, 2025)          # 2000 has too few seasoned loans; 2026 incomplete
BOOT_BLOCK_YEARS = 3                     # bad years come in runs; resample 3-year blocks
N_BOOT = 2000
# India: sector fresh-slippage ratios typed in from RBI Financial Stability Reports.
INDIA_FSR_SLIPPAGE_CSV = ROOT / "data" / "raw" / "india" / "rbi_fsr" / "sector_slippage.csv"

# --- Compute --------------------------------------------------------------
N_JOBS = 2              # parallel years in the Freddie build; the machine has ~5 GB RAM
CSV_BLOCK_BYTES = 32 << 20
SEED = 42
