# IEEE-CIS Fraud Detection - Deployment Package

This directory contains the deployment-ready fraud-detection model package produced in `05_deployment_packaging.ipynb`.

## Contents

- `fraud_model.joblib`: Final trained model.
- `fraud_calibrator.joblib`: Isotonic probability calibrator.
- `fraud_numeric_imputer.joblib`: Numeric imputer, only required for XGBoost or HistGradientBoosting.
- `deployment_metadata.json`: Feature schema, threshold, and deployment notes.

## Model information

- Final model: `xgb_refined_2`
- Model family: `XGBoost`
- Selected threshold: `0.3`
- Number of features: `436`
- Number of numeric features: `399`
- Number of categorical features: `35`

## Inference contract

The model expects a dataframe containing all columns listed in `feature_columns`.

For XGBoost and HistGradientBoosting:
1. Select numeric columns.
2. Apply the saved numeric imputer.
3. Generate raw probabilities.
4. Apply the calibrator.
5. Compare calibrated probability with the selected threshold.

For CatBoost:
1. Select the full feature matrix.
2. Generate raw probabilities.
3. Apply the calibrator.
4. Compare calibrated probability with the selected threshold.

## Output fields

- `fraud_probability_raw`: Raw model probability.
- `fraud_probability_calibrated`: Calibrated fraud probability.
- `fraud_prediction`: Binary fraud decision at the selected threshold.
- `risk_band`: Low, medium, or high risk label.

## Holdout validation

- ROC-AUC: `0.8945`
- Average precision: `0.5092`
- Review rate at selected threshold: `0.0225`
