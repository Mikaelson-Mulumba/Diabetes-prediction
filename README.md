# Diabetes Prediction with SVM

A machine learning project that predicts whether a patient is likely diabetic based on diagnostic health measurements, using the Pima Indians Diabetes dataset.

## Problem

Given 8 clinical features (glucose level, BMI, age, blood pressure, etc.), predict whether a patient has diabetes. Beyond just building a model, this project focuses on doing it *correctly*: catching hidden data quality issues, avoiding data leakage, and optimizing for the metric that actually matters in a health-screening context (recall on the positive class, not just accuracy).

## Dataset

- Pima Indians Diabetes Dataset — 768 patients, 8 features, binary outcome (diabetic / non-diabetic)
- Class distribution: ~65% non-diabetic, ~35% diabetic

## Approach

1. **Data cleaning** — identified biologically impossible zero values (e.g. 0 blood pressure) hiding as missing data in Glucose, BloodPressure, SkinThickness, Insulin, and BMI. Insulin alone was ~49% missing. Imputed using column medians.
2. **Avoided data leakage** — caught and fixed an early mistake where imputation used the target label itself, and made sure feature scaling was fit only on training data.
3. **Model comparison** — evaluated Logistic Regression, SVM (linear & RBF), and Random Forest using 5-fold stratified cross-validation.
4. **Hyperparameter tuning** — used GridSearchCV; a linear SVM (C=0.01) came out on top.
5. **Class imbalance handling** — used `class_weight='balanced'` to improve detection of actual diabetic cases, since missing a true positive is more costly than a false alarm in a screening context.
6. **Evaluation** — accuracy, precision/recall/F1, confusion matrix, and ROC-AUC.
7. **Feature importance** — Random Forest importances used to sanity-check that the model relies on clinically sensible features.

## Results

| Metric | Score |
|---|---|
| Test accuracy | 75.3% |
| Diabetic recall | 0.65 |
| Diabetic precision | 0.65 |
| ROC-AUC | 0.8141 |

Top predictive features: **Glucose, BMI, Age** — consistent with established clinical risk factors for Type 2 diabetes.

## Limitations

- Insulin required heavy imputation (~49% missing), introducing some artificial clustering in the data
- Small dataset (768 rows) from a specific population (Pima Indian women) — results may not generalize broadly

## Next steps

- Try SMOTE as an alternative to class weighting
- Test gradient boosting models (XGBoost)
- Validate on an external dataset

## Tech stack

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn

## How to run

```bash
pip install -r requirements.txt
jupyter notebook diabetes_prediction_svm.ipynb
```
