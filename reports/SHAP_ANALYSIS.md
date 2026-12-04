# SHAP Explainability Analysis

## Methodology

SHAP TreeExplainer was applied to the optimized Histogram Gradient Boosting model using 1,000 randomly sampled records and 21 features.

## Global Feature Importance

| Feature | Mean Absolute SHAP Value |
|---|---:|
| General Health | 0.6297 |
| High Blood Pressure | 0.5442 |
| Age | 0.4131 |
| BMI | 0.3767 |
| High Cholesterol | 0.3140 |

General health, blood pressure, age, BMI, and cholesterol were the most influential features in the analyzed sample.

## Individual Prediction

- Model score: 0.1658
- Classification threshold: 0.60
- Predicted class: 0 (Negative)

The waterfall plot explains how individual features contributed to the model output.

## Visualizations

- [Global Feature Importance](figures/shap_bar.png)
- [SHAP Beeswarm Plot](figures/shap_beeswarm.png)
- [Individual Waterfall Plot](figures/shap_waterfall.png)

## Limitations

- SHAP values explain model behavior, not causal relationships.
- The analysis is based on 1,000 sampled records.
- Model scores are not calibrated clinical probabilities.
- The model is intended for research and educational purposes, not medical diagnosis.