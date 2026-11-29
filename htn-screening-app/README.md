# Hypertension Risk Screening System

**An Explainable AI Approach to Early Elevated Blood-Pressure Screening**

A Streamlit web application that runs the trained model from the Professional Master's project
*Development and Evaluation of a SHAP-Enabled Machine-Learning Model for Elevated Blood-Pressure Screening in
Young Black Adults: A Predictive Study on National Survey Data with Application to the Lagos Context*
(Miva Open University, Abuja).

> **This application is a research prototype, not a diagnostic tool.** It has been developed using US NHANES
> survey data and has not been externally validated in a Nigerian population. Its output must not be used to
> diagnose hypertension, prescribe medication or make treatment decisions. Confirmatory blood-pressure
> measurement by a qualified health professional is required.

## What it does

| Page | Contents |
|---|---|
| **Home** | Project overview, key figures, method and technology summary |
| **Screen for Risk** | Five-question form (age, waist, hip, cigarettes/day, alcohol frequency); WHR calculated live; validation; three synthetic demonstration profiles |
| **Assessment Results** | Screening category, experimental model score, gauge, individual SHAP contributions, global SHAP importance, next steps, model-transparency note |
| **Research Analytics** | Model comparison, ROC-AUC / PR-AUC, confusion matrix, precision/recall/F1/specificity, calibration, decision curve, SHAP importance, subgroups, leakage-guard tests, all read from the supplied result files |
| **About the Project** | Aim, objectives, data, population, methodology, limitations, Nigerian validation plan |

## The model

* `model/model_bundle.joblib`: the study's actual bundle (SHA-256 `7b3ad364…3b12ba`), unchanged.
* **Scoring:** `bundle['pipeline']`, an elastic net logistic regression (C = 1, L1 ratio 0.85) inside a 5-fold Platt-calibrated
  `CalibratedClassifierCV`, with median/most-frequent imputation, scaling, one-hot encoding,
  `SelectKBest(k=4)` and SMOTE.
* **Threshold and categories (Appendix G.3):** Higher if score ≥ 0.044283; Moderate if score ≥ 0.6 × threshold
  (0.026570); otherwise Lower.
* **Explanation (Appendix G.3):** SHAP `KernelExplainer` on `bundle['explain_pipeline']` (the uncalibrated
  elastic net refitted on all development data) with the 50-row background stored in the bundle.
* **Inputs used:** age, waist-to-hip ratio, cigarettes per day, alcohol "Daily or almost daily".
  No blood-pressure reading, diagnosis or medication variable is collected or accepted. The app checks the
  model's input schema against the leakage list every time it loads.

### Known model behaviours (documented in the app)

1. **Compressed scores.** After Platt calibration the test calibration slope was 2.43 and 63.8% of the test
   partition was flagged, so the screening category matters more than the exact score.
2. **Fold-level feature selection.** `SelectKBest` was refitted inside each calibration fold. The results page
   lists the features each fold kept and the typical values used for any feature the form does not ask for.

## Run locally

Requires **Python 3.13** (scikit-learn 1.6.1 must match the pickled model).

```bash
python3.13 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

There are 55 tests covering model loading, version match, feature compatibility, leakage exclusion, WHR, missing and
invalid inputs, age boundaries, determinism, Appendix G categorisation, SHAP additivity, demonstration profiles,
disclaimer presence on every page, and the end-to-end screening journey (Streamlit `AppTest`).

## Privacy and data

* No database, no accounts, no logging, no files written. Inputs live only in the browser session.
* `browser.gatherUsageStats = false`.
* **Not included in this repository:** participant-level cohort CSVs, training checkpoints and logs.
  `research_results/` contains only aggregate results. Note that the model bundle contains a 50-row SHAP
  background sample: standardised values of age, WHR, cigarettes/day and
  daily-alcohol for de-identified public-use NHANES records, with no identifiers.

## Project structure

```
app.py                 Entry point and navigation
htn/model.py           Loading, validation, WHR, scoring, categories, SHAP
htn/research.py        Loaders and Plotly charts for the supplied results
htn/ui.py              Theme, CSS, disclaimer and shared components
htn/profiles.py        Synthetic demonstration profiles
views/                 One module per page
model/                 model_bundle.joblib
research_results/      Aggregate CSV/JSON outputs from the pipeline run
tests/                 pytest + Streamlit AppTest suites
.streamlit/config.toml Theme and privacy settings
```

Deployment instructions are in **[DEPLOYMENT.md](DEPLOYMENT.md)**.
