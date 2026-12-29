# Employee Attrition Prediction & Salary Tier Forecasting

An educational machine learning project exploring two supervised classification problems using historical employee records: predicting recorded attrition labels and classifying salary tiers. Salary tier forecasting here means classification, not time-series forecasting or prediction of an actual salary amount.

## Project overview

- **Attrition:** binary classification of `LeaveOrNot`.
- **Salary tier:** multiclass classification of `PaymentTier` (tiers 1–3).
- **Stack:** Python, pandas, scikit-learn, Matplotlib and Jupyter.
- **Models:** majority-class baseline and class-weighted Random Forest.

## Evaluation design

The supplied `Dataset` is a CSV without a filename extension. It contains 4,653 records; 1,889 exact duplicate rows were removed, leaving 2,764 distinct records. The original notebook included target-derived columns as predictors; these are now excluded.

1. Select explicitly allowed predictors for each target.
2. Group identical predictor combinations and hold out the first fold of a reproducible four-fold stratified group split (seed 42).
3. Fit categorical encoding and the classifier only on training data.
4. Compare against a majority-class baseline on the same holdout using accuracy, balanced accuracy, macro F1 and confusion matrices.

Predictors include education, joining year, ever-benched status and experience in the current domain. Payment tier is included only for attrition. Age, gender, city, the opposite outcome for salary classification and target-derived normalized columns are excluded.

## Held-out results

| Task | Model | Accuracy | Balanced accuracy | Macro F1 |
|---|---|---:|---:|---:|
| Attrition | Majority baseline | 60.49% | 50.00% | 0.3769 |
| Attrition | Random Forest | 71.84% | 69.34% | 0.6972 |
| Salary tier | Majority baseline | 71.49% | 33.33% | 0.2779 |
| Salary tier | Random Forest | 60.93% | 46.87% | 0.4551 |

The attrition model improves on the baseline across these metrics. Salary tier classification trades overall accuracy for better average class recall and macro F1; it remains a challenging, imbalanced problem. These are single grouped holdout estimates, not guarantees of generalization. Full aggregate results and confusion matrices are in [evaluation_results.json](evaluation_results.json).

## Run locally

Requires Python 3.11 or newer (dependencies listed in `requirements.txt`).

```bash
git clone https://github.com/Veena2708/Employee-Attrition-Prediction-and-Salary-Tier-Forecasting.git
cd Employee-Attrition-Prediction-and-Salary-Tier-Forecasting
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python evaluate.py --output evaluation_results.json
python -m unittest discover -s tests -v
```

Open the notebook `mlproj3 (2).ipynb` in Jupyter and run all cells for a walkthrough and confusion-matrix visualizations.

## Repository layout

- `Dataset` — original dataset (unchanged).
- `evaluate.py` — reusable evaluation pipeline and CLI.
- `mlproj3 (2).ipynb` — reproducible exploratory notebook.
- `evaluation_results.json` — aggregate held-out metrics.
- `tests/test_evaluation.py` — data and leakage regression tests.
- `requirements.txt` — project dependencies.

## Limitations and responsible use

The dataset provenance, observation dates, label definitions and generalizability have not been independently verified. A grouped holdout reduces leakage from identical feature profiles, but is not an employee-level or temporal split. Removing duplicate rows could also remove distinct employees with identical records. Fairness and prospective validity have not been established. This is a portfolio learning exercise, **not for real hiring, termination, compensation or other employment decisions**. No deployed prediction service is provided.
