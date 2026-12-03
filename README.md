# Predicting a Way Out

Code for the MSc thesis *Predicting a Way Out: A Comparative Study of Glass-Box and Black-Box Models for Parole Recidivism Prediction* (Data Science & Society, Tilburg University, 2026).

The study compares an Explainable Boosting Machine (EBM, glass box) with XGBoost (black box) and a logistic regression baseline for predicting second-year rearrest among 17,303 Georgia parolees. Models are evaluated on static, dynamic and combined feature sets with 10 × 5 repeated nested cross-validation, compared on predictive performance (Brier score, AUC, calibration), explanation agreement (TreeSHAP vs. EBM term contributions) and racial error-rate gaps.

## Data

The data are the public NIJ Recidivism Forecasting Challenge dataset (State of Georgia, released 2021). They are **not** included in this repository. Download the full dataset from the National Institute of Justice and save it as:

```
data/fulldataset.csv
```

## Notebooks (run in this order)

| Notebook | What it does | Main output |
|---|---|---|
| `01_eda.ipynb` | Exploratory data analysis of the raw data | figures only |
| `02_data_cleaning.py` | Builds the Year-2 sample (n = 17,303) and codes all features | `data/cleaned_year2.csv` |
| `03_modelling.ipynb` | Repeated nested cross-validation (10 × 5) for LR, XGBoost and EBM on three feature sets | `outputs/final/` (fold scores, predictions, fold models) |
| `03b_pairs_sensitivity_ebm.ipynb` | Sensitivity check: EBM with 5, 10 and 15 pair terms | `outputs/sensitivity/` |
| `04_statistics_inlever.ipynb` | Corrected resampled t-tests (Nadeau & Bengio) with Holm correction (RQ1a, RQ1b) | `outputs/final/stats/` |
| `05_feature_importance.ipynb` | TreeSHAP vs. EBM importance and agreement (RQ2) | `outputs/final/rq2/` |
| `06_rq3_error_fairness.ipynb` | Error rates, calibration and term contributions by race (RQ3) | `outputs/final/rq3/` |
| `07_figures_thesis.ipynb` | All figures in the thesis (PNG and PDF, 300 dpi) | `outputs/figuresfinal/` |

Notebook 03 takes several hours. Its two largest outputs are attached to release **v1.0** of this repository because of their size: `fold_models_v1.zip` (the fitted fold models, `outputs/final/models_*.joblib`) and `predictions_v1.zip` (the out-of-fold predictions, `outputs/final/predictions_*.csv`). Unzip both into `outputs/final/` to run notebooks 04–07 without rerunning notebook 03.

Notebook 07 also draws Figure 1 (the literature-gap diagram, section 12b).

## Environment

`thesis_style_v1.py` holds the shared plot settings (colours, font, figure sizes) imported by the notebooks; the TeX Gyre Pagella font files (`.otf`) are used for the figures.


Python 3.13.9. Install the packages with:

```
pip install -r requirements.txt
```

## Licence

Code: MIT licence (see `LICENSE`). The data remain the property of the National Institute of Justice and are subject to its terms of use.
