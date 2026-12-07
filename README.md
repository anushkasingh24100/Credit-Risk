# End-to-End Credit Risk Modelling & Portfolio Capital Framework

**How much could a lender lose when people stop paying their mortgages, and how much should it keep ready?**

**No finance background?** Read the [plain-English report](reports/plain_english_report.md), or swipe through the [10-slide carousel (PDF)](reports/carousel/Credit_Risk_LinkedIn_Carousel.pdf). Abbreviations are explained in the [key](reports/plain_english_report.md#the-key).

| In plain words | Answer |
|---|---|
| Did we work out the risk of each loan? | Yes: all 71,750 loans have their own chance of default (PD), share lost (LGD) and amount owed (EAD) |
| Money to set aside now | $42M on $8.9bn of loans |
| Safety buffer under the bank rulebook | $173M |
| Cost of another 2008, over three years | about $73M |
| The main message | The average year is manageable. The year when everyone defaults together is the danger |

An educational, professional-grade Python framework for US residential mortgage credit risk. It is built on the **Freddie Mac Single-Family Loan-Level Dataset** (sample files, 2005–2010 development vintages, which cover the 2008 crisis).

Models:

- **PD:** logistic regression, with an XGBoost challenger explained by SHAP.
- **LGD:** fractional logit.
- **EAD:** outstanding balance.
- **ECL:** 12-month and lifetime, scenario-weighted; IFRS 9 staging is explained conceptually, with a CECL comparison.

Portfolio and capital:

- the **Merton** structural model, as a separate case study;
- the **Vasicek** one-factor model and Basel IRB;
- a **multivariate Gaussian copula**.

These feed VaR, ES, economic capital, stress testing and an SR 11-7-style validation.

Every model comes with:

- an explanation (problem, assumptions, intuition, derivation, variables);
- a hand-sized numeric example;
- a manual reconstruction that the Python reproduces.

## Results at a glance (book at 31 December 2019)

| Measure | Value |
|---|---|
| Book | 71,750 performing loans, $8.9bn |
| PD discrimination | AUC 0.80–0.94 in every year 2005–2024; 0.90 test, 0.88 out of time |
| IFRS 9 allowance | **$42.1M** (0.47%) after the validation fixes; $34.6M as first built |
| CECL (lifetime, discounted) | $49.0M |
| IRB capital (ρ 0.15, TTC PD, downturn LGD) | $173.1M ($156.6M performing) |
| Economic capital (VaR 99.9% − EL, 10M years, regional copula) | $150.9M, 3.6% under IRB |
| Severe 3-year stress (2008–10 state paths, backtest-calibrated) | $72.7M; factor replay $83.9M |
| Reverse stress | 1.95 × the 2008–10 shocks to exhaust allowance plus capital |

What it all means, in ten findings: [reports/findings.md](reports/findings.md). Model ratings and the 22-item findings register: [reports/model_validation.md](reports/model_validation.md).

## Phases

The work moves one phase at a time. Each phase ends with a review, and the next does not start until it is approved.

| Phase | What | Status | Report |
|---|---|---|---|
| 1 | Environment, project structure, raw dataset inspection | ✅ approved | [reports/phase1_inspection.md](reports/phase1_inspection.md) |
| 2 | Data engineering + data quality report | ✅ approved | [reports/phase2_data_quality.md](reports/phase2_data_quality.md) · [notebook 01](notebooks/01_data_exploration.ipynb) · [redo by hand](reports/walkthroughs/phase2_data_engineering.md) |
| 3 | PD, LGD, EAD models | ✅ approved (P1–P5) | [reports/model_development.md](reports/model_development.md) · [notebook 02](notebooks/02_pd_model.ipynb) · [notebook 03](notebooks/03_lgd_ead_model.ipynb) · [redo by hand](reports/walkthroughs/phase3_pd_lgd_ead.md) |
| 3b | Expected credit loss: 12-month and lifetime, scenarios, staging, CECL comparison | ✅ approved (E1–E9) | [reports/model_development.md §7–9](reports/model_development.md) · [notebook 03b](notebooks/03b_ecl.ipynb) · [redo by hand](reports/walkthroughs/phase3b_ecl.md) |
| 4 | Merton structural model: case study on 5 listed US companies | ✅ approved (M1–M5) | [reports/model_development.md §10–12](reports/model_development.md) · [notebook 04](notebooks/04_merton.ipynb) · [redo by hand](reports/walkthroughs/phase4_merton.md) |
| 5 | Vasicek one-factor model, asset correlation, Basel IRB capital | ✅ approved (V1–V5) | [reports/model_development.md §13–15](reports/model_development.md) · [notebook 05](notebooks/05_vasicek_irb.ipynb) · [redo by hand](reports/walkthroughs/phase5_vasicek_irb.md) |
| 6 | Multivariate Gaussian copula: regional factors, Σ, Cholesky, copula checks | ✅ approved (C1–C4) | [reports/model_development.md §16–18](reports/model_development.md) · [notebook 06](notebooks/06_gaussian_copula.ipynb) · [redo by hand](reports/walkthroughs/phase6_gaussian_copula.md) |
| 7 | Portfolio loss engine and capital: VaR, ES, economic capital, Euler allocation | ✅ approved (K1–K5) | [reports/model_development.md §19–21](reports/model_development.md) · [notebook 07](notebooks/07_portfolio_capital.ipynb) · [redo by hand](reports/walkthroughs/phase7_portfolio_capital.md) |
| 8 | Stress testing (2007 backtest, scenarios, factor replay, reverse stress) and SR 11-7-style validation | ✅ approved (S1–S8) | [reports/model_validation.md](reports/model_validation.md) · [reports/model_development.md §22–24](reports/model_development.md) · [notebook 08](notebooks/08_stress_validation.ipynb) · [redo by hand](reports/walkthroughs/phase8_stress_validation.md) |
| 9 | Documentation and presentation; approved ECL changes S3/S4 applied | ⏳ awaiting review | [reports/findings.md](reports/findings.md) · [reports/model_validation.md](reports/model_validation.md) · [reports/model_development.md §25](reports/model_development.md) · [plain-English report](reports/plain_english_report.md) · [carousel](reports/carousel/Credit_Risk_LinkedIn_Carousel.pdf) |

## Run

```
pip install -r requirements.txt
python -m src.data.inspect_raw     # Phase 1 raw-data inspection (~2.5 min) -> data/outputs/phase1/
python -m src.data.macro           # download FRED unemployment + house prices -> data/raw/macro/fred/
python -m src.data.build           # Phase 2 modelling tables (~6 min) -> data/processed/, data/outputs/phase2/
python -m src.models.pd_model      # Phase 3 PD logit + XGBoost/SHAP (~2 min) -> data/outputs/phase3/
python -m src.models.pd_macro_check  # unemployment specification comparison (~1 min)
python -m src.models.lgd_model     # LGD fractional logit (~1 min)
python -m src.models.ead_model     # EAD check (~1 min)
python -m src.data.reporting_snapshot  # Dec 2019 status of earlier defaults still open (~2 min)
python -m src.models.ecl           # Phase 3b ECL (~35 s) -> data/outputs/phase3b/
python -m src.data.merton_data     # Phase 4 raw data: SEC filings, prices, DGS1 (~1 min) -> data/raw/merton/
python -m src.models.merton        # Phase 4 Merton case study (~10 s) -> data/outputs/phase4/
python -m src.models.capital       # Phase 5 Vasicek rho, IRB capital, loss distribution (~25 s) -> data/outputs/phase5/
python -m src.models.copula        # Phase 6 regional Gaussian copula (~2 min) -> data/outputs/phase6/
python -m src.portfolio.loss_engine  # Phase 7 loss engine, VaR/ES/EC, allocation (~12 min) -> data/outputs/phase7/
python -c "from src.data.reporting_snapshot import build; [build(r) for r in range(201212, 201913, 100)]"  # Dec 2012-2019 snapshots for validation (~2 min each)
python -m src.portfolio.stress_testing  # Phase 8 stress testing (~1 min) -> data/outputs/phase8/stress_*
python -m src.validation.run_validation  # Phase 8 validation (~2.5 min) -> data/outputs/phase8/validation_*
python -m src.models.ecl_adopted     # Phase 9 adopted ECL, decisions S3 + S4 (~30 s) -> data/outputs/phase9/
python -m src.validation.pd_lookahead_check  # PD refit without post-2019 outcomes, finding F-22 (~1 min)
python reports/carousel/build_carousel.py  # LinkedIn carousel PDF from the outputs (needs Chrome or Edge)
python -m pytest -q
```

Settings (paths, vintages, default definition, seed) live in [config.yaml](config.yaml).

**Data.** The raw data is not included; Freddie Mac's terms don't allow redistribution. Download the sample files (`sample_YYYY.zip`), the file layout and the user guide from Freddie Mac's Clarity site, and put them in `data/raw/US/freddie mac/`. Raw files are never modified. Loan-level outputs (`.parquet` files and `odd_loans.csv`) are left out for the same reason, so a fresh copy needs the pipeline run before the notebooks, the carousel and the tests that read real outputs. The summary tables are included. The Phase 4 Merton data (SEC EDGAR filings, Yahoo Finance prices via yfinance, FRED yields) is public and is fetched by `python -m src.data.merton_data`.

## Layout

| Path | What it holds |
|---|---|
| `config.yaml`, `src/config.py` | All settings, and the loader |
| `src/data/` | Raw-file inspection (`inspect_raw.py`), preprocessing (`preprocessing.py`), macro data (`macro.py`), build runner (`build.py`), US Census regions (`geo.py`) |
| `src/models/` | PD, LGD, EAD, ECL and the adopted ECL (`ecl_adopted.py`), Merton, Vasicek and IRB capital, Gaussian copula |
| `src/portfolio/` | Loss engine: VaR, ES, economic capital, allocation (`loss_engine.py`); stress testing: scenarios, 2007 backtest, factor replay, reverse stress (`stress_testing.py`) |
| `src/validation/` | Validation statistics: correlation-adjusted calibration test, traffic light, residual ρ, PIT, offset and decay MLEs (`model_validation.py`); the validation run (`run_validation.py`) |
| `notebooks/` | `01_data_exploration` … `08_stress_validation`; `_build/` holds the scripts that generate them |
| `reports/` | Phase 1–2 reports, [model_development.md](reports/model_development.md), [model_validation.md](reports/model_validation.md), [findings.md](reports/findings.md), redo-by-hand `walkthroughs/`, `figures/`, the [plain-English report](reports/plain_english_report.md) and the LinkedIn `carousel/` |
| `tests/` | pytest suite |
| `archive/pre_spec/` | Earlier exploratory work, kept for reference only (not approved under this spec) |

## Licence

The code and documents are under the [MIT Licence](LICENSE). It doesn't cover Freddie Mac's data, which has its own terms.
