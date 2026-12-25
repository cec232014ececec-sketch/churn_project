# Customer Churn Prediction

An end-to-end machine learning project that predicts which subscription customers are likely to cancel,
so a retention team can contact the right people first.

## Business framing
- **Goal:** rank customers by churn risk and flag the ones worth a retention offer.
- **Metric:** ROC-AUC for ranking quality, PR-AUC and F1 because churners are the minority class (~27%).
- **Decision threshold:** chosen on a validation split of the training data (max F1). In production, replace it
  with a cost-based rule: `offer_cost` vs `lifetime_value * save_rate`.

## Structure
```
data/            churn.csv (generated, or drop in your own)
src/generate_data.py   synthetic telecom-style dataset with realistic churn drivers
src/train.py           preprocessing, model comparison (CV), threshold, evaluation, plots
src/predict.py         score any CSV with the saved model
models/          churn_model.joblib (pipeline + threshold)
reports/         metrics.json, evaluation.png, feature_importance.png, lift_by_decile.csv, scored_customers.csv
```

## Run
```bash
pip install -r requirements.txt
python src/generate_data.py
python src/train.py
python src/predict.py                       # or: python src/predict.py new_customers.csv out.csv
```

## Approach
1. **Preprocessing** (inside one sklearn `Pipeline`, so there is no train/test leakage): median-impute + scale
   numerics, mode-impute + one-hot categoricals.
2. **Models compared** with stratified 5-fold CV: logistic regression, random forest, gradient boosting.
3. **Evaluation** on a held-out 20% test set: ROC, PR curve, confusion matrix, lift by risk decile.
4. **Interpretation:** permutation importance on the raw input columns.

## Results on the included synthetic data
| Metric | Value |
|---|---|
| Best model (CV) | Logistic regression |
| Test ROC-AUC | 0.807 |
| Test PR-AUC | 0.588 |
| Churn recall / precision at threshold | 0.79 / 0.47 |
| Top-decile lift | 2.7x (74% churn rate vs 27% baseline) |

Top drivers: contract type, tenure, monthly charges, support tickets.

**Caveat:** the data is synthetic and generated from a logistic relationship, so logistic regression winning is
expected and the numbers are illustrative. On real data (e.g. the Kaggle/IBM Telco Churn CSV), expect tree
ensembles to be more competitive, so re-run the comparison.

## Next steps
- Use real data and add time-based splits (train on older cohorts, test on newer) to avoid optimistic estimates.
- Add probability calibration (`CalibratedClassifierCV`) before using scores for expected-value decisions.
- Hyperparameter tuning (`RandomizedSearchCV`) and gradient-boosting libraries (XGBoost/LightGBM).
- Add SHAP for per-customer explanations; build an uplift model to target customers who are *persuadable*, not just risky.
- Wrap `predict.py` in a FastAPI endpoint or a scheduled batch job, and monitor drift.
