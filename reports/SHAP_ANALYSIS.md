# SHAP Explainability Analysis

## 1. Overview

This report presents the explainability analysis of DiaNexora's optimized Histogram Gradient Boosting model for diabetes classification using CDC BRFSS survey data.

The objective is to understand model behavior, compare feature attribution patterns across survey years, and investigate correct and incorrect classifications.

## 2. Methodology

SHAP TreeExplainer was applied to the saved Histogram Gradient Boosting model.

| Parameter | Value |
|---|---|
| Model | Histogram Gradient Boosting |
| Features | 21 |
| Internal evaluation dataset | BRFSS 2015 |
| External evaluation dataset | BRFSS 2017 |
| Internal SHAP sample | 1,000 records |
| External SHAP sample | 1,000 records |
| Total explained records | 2,000 |
| Decision threshold | 0.60 |
| Random state | 42 |
| SHAP version | 0.54.1 |

The internal sample was selected from the reserved 2015 test dataset rather than the training dataset. The external sample was selected from the processed 2017 dataset.

The original feature-group separation was reproduced and verified.

SHAP contributions are expressed in raw log-odds units rather than calibrated clinical probabilities.

## 3. Mathematical Verification

SHAP additivity was verified by comparing the sum of feature contributions and the expected value against the raw model output.

| Dataset | Maximum Additivity Error | Status |
|---|---:|---|
| 2015 Internal Test | 7.1054e-15 | Passed |
| 2017 External Validation | 7.9936e-15 | Passed |

These negligible numerical differences demonstrate consistency between the SHAP decomposition and the model's raw output.

Mathematical consistency does not establish clinical validity.

## 4. Global Feature Importance

Global feature importance was calculated using the mean absolute SHAP contribution of each feature.

### Top Five Features

| Feature | 2015 Importance | 2017 Importance |
|---|---:|---:|
| General Health | 0.627113 | 0.616926 |
| High Blood Pressure | 0.540680 | 0.541730 |
| Age | 0.434126 | 0.468824 |
| BMI | 0.381868 | 0.372501 |
| High Cholesterol | 0.314124 | 0.314416 |

General health, blood pressure, age, BMI, and cholesterol were the five most influential features in both analyzed samples.

These results describe the model's reliance on input features and should not be interpreted as causal medical findings.

## 5. Temporal Explainability Comparison

Feature importance rankings were compared between the internal and external evaluation samples.

| Metric | Result |
|---|---:|
| Feature rank correlation | 0.9909 |
| Shared top five features | 5/5 |
| Identical leading feature rankings | 13 |

The high rank correlation indicates strong descriptive agreement between feature importance rankings across the two survey years.

Age exhibited the largest absolute importance difference among the analyzed features, increasing from 0.434126 to 0.468824.

The observed differences may reflect changes in feature distributions, survey measurements, or sampling variability.

The results suggest stable attribution patterns within the analyzed samples but do not establish statistical equivalence or clinical generalizability.

## 6. Individual Prediction Explanation

An illustrative record from the 2015 internal test sample was selected for individual explanation.

| Parameter | Value |
|---|---:|
| Dataset row index | 148493 |
| Model score | 0.337865 |
| Decision threshold | 0.60 |
| Recorded class | 0 |
| Predicted class | 0 |
| Base value | -0.824733 |
| Raw model output | -0.672824 |

### Top Five SHAP Contributions

| Feature | SHAP Value |
|---|---:|
| High Blood Pressure | -0.508958 |
| High Cholesterol | +0.435161 |
| BMI | +0.257383 |
| General Health | -0.184263 |
| Age | +0.167887 |

Positive SHAP contributions increase the raw model output, while negative contributions decrease it.

The waterfall visualization demonstrates how individual feature contributions transform the expected model output into the final raw output.

## 7. Classification Error Analysis

The 1,000 sampled internal test records were categorized according to their recorded and predicted classes.

| Classification Outcome | Records | Percentage |
|---|---:|---:|
| True Negative | 695 | 69.5% |
| True Positive | 98 | 9.8% |
| False Positive | 167 | 16.7% |
| False Negative | 40 | 4.0% |

These percentages describe the sampled records rather than the complete internal test dataset.

### Illustrative Classification Examples

| Outcome | Model Score | Recorded Class | Predicted Class |
|---|---:|---:|---:|
| True Negative | 0.337865 | 0 | 0 |
| True Positive | 0.696876 | 1 | 1 |
| False Positive | 0.855130 | 0 | 1 |
| False Negative | 0.049417 | 1 | 0 |

### True Negative

The selected record was correctly classified as negative. The absence of reported high blood pressure provided the largest negative contribution.

### True Positive

The selected record was correctly classified as positive. High blood pressure, general health, and high cholesterol increased the raw model output.

### False Positive

The selected record received a positive prediction despite having a recorded negative class.

General health, high blood pressure, and age were among the largest positive contributors.

### False Negative

The selected record received a negative prediction despite having a recorded positive class.

General health and the absence of reported high blood pressure and high cholesterol contributed negatively to the model output.

These examples illustrate how model contributions can produce classifications that disagree with recorded survey labels.

They do not establish the underlying medical causes of classification errors.

## 8. Visualizations

### Internal Explainability

- [Global Feature Importance](figures/shap_bar.png)
- [SHAP Beeswarm Plot](figures/shap_beeswarm.png)
- [Individual Waterfall Plot](figures/shap_waterfall.png)

### External Explainability

- [External Global Feature Importance](figures/shap_external_bar.png)
- [External SHAP Beeswarm Plot](figures/shap_external_beeswarm.png)
- [Internal vs External Feature Importance](figures/shap_importance_comparison.png)

### Classification Error Explanations

- [True Negative Waterfall](figures/shap_true_negative_waterfall.png)
- [True Positive Waterfall](figures/shap_true_positive_waterfall.png)
- [False Positive Waterfall](figures/shap_false_positive_waterfall.png)
- [False Negative Waterfall](figures/shap_false_negative_waterfall.png)

## 9. Reproducibility

The explainability analysis can be reproduced by running the following command from the project root:

`python model_explainability.py`

The analysis requires the saved model artifact, the 2015 dataset, and the processed 2017 external validation dataset.

The analysis generates SHAP visualizations, numerical reports, individual explanations, and structured metadata.

- [SHAP Analysis Metadata](shap_analysis_metadata.json)

## 10. Scientific Limitations

- SHAP explains model behavior, not medical causality.
- SHAP values are expressed in raw log-odds units.
- Model scores are not calibrated clinical probabilities.
- Global importance estimates are based on sampled records.
- Random samples may not adequately represent all demographic subgroups.
- Survey weights were not used.
- Correlated features may influence attribution patterns.
- Importance differences may reflect dataset distribution shifts.
- Rank correlation does not establish statistical equivalence.
- Individual examples are illustrative rather than representative.
- Error explanations do not establish the underlying causes of classification errors.
- External data preparation uses complete-case analysis, which may introduce selection bias.
- Internal and external evaluation datasets were previously inspected during project development.
- SHAP additivity does not establish clinical validity.
- The target represents self-reported diabetes status rather than future diabetes onset.
- The application is intended for research and educational purposes only.

## 11. Conclusion

The optimized Histogram Gradient Boosting model demonstrated consistent feature importance rankings across the analyzed 2015 and 2017 samples.

SHAP additivity verification, temporal attribution comparison, and classification error explanations provide complementary insights into model behavior.

The findings support the transparency and interpretability objectives of DiaNexora while highlighting important limitations regarding calibration, classification errors, and clinical applicability.

Further research should investigate subgroup-specific attribution patterns, sampling uncertainty, and validation using independent clinical datasets.