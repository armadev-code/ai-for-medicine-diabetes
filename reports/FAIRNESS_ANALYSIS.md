# Demographic Fairness and Subgroup Performance Analysis

## 1. Objective

This analysis investigates whether the DiaNexora diabetes classification model demonstrates different performance across demographic and socioeconomic groups.

The objective is to identify model limitations rather than establish clinical fairness or prove the absence of discrimination.

## 2. Methodology

- Model: Histogram Gradient Boosting
- Number of features: 21
- Classification threshold: 0.60
- Training records: 202,944
- Internal test records (2015 BRFSS): 50,736
- External validation records (2017 BRFSS): 275,854

The same trained model and classification threshold were applied to both evaluation datasets.

### Demographic Variables

- Sex
- Age
- Education
- Income

### Evaluation Metrics

- Accuracy
- Balanced Accuracy
- Precision
- Recall
- Specificity
- F1 Score
- ROC-AUC
- Average Precision
- False Positive Rate
- False Negative Rate
- Predicted Positive Rate

Performance disparities were calculated as the difference between the maximum and minimum metric values among eligible subgroups.

## 3. Performance Disparities

All differences below are expressed in percentage points.

| Demographic | Internal Recall Gap | External Recall Gap | Internal FPR Gap | External FPR Gap |
|---|---:|---:|---:|---:|
| Sex | 3.00 | 2.54 | 5.73 | 4.29 |
| Age | 75.17 | 69.39 | 39.64 | 37.96 |
| Education | 25.08 | 24.50 | 40.80 | 31.84 |
| Income | 32.64 | 32.52 | 35.97 | 33.48 |

Age demonstrated the largest recall disparity across both datasets.

## 4. Sex-Based Analysis

| Group | Internal Recall | External Recall | Internal ROC-AUC | External ROC-AUC |
|---|---:|---:|---:|---:|
| Female | 0.6842 | 0.6806 | 0.8405 | 0.8386 |
| Male | 0.7142 | 0.7060 | 0.8175 | 0.8226 |

Recall differences were relatively small compared with other demographic variables.

However, male respondents demonstrated higher false positive rates in both datasets.

These findings do not establish fairness across sex groups.

## 5. Age-Based Analysis

| Age Group | Internal Recall | External Recall |
|---|---:|---:|
| 18-24 | 0.0000* | 0.1026 |
| 25-29 | 0.0333 | 0.0821 |
| 30-34 | 0.1096 | 0.1771 |
| 35-39 | 0.3071 | 0.3467 |
| 40-44 | 0.4503 | 0.4528 |
| 45-49 | 0.4961 | 0.5100 |
| 50-54 | 0.6785 | 0.6321 |
| 55-59 | 0.6671 | 0.6919 |
| 60-64 | 0.7662 | 0.7489 |
| 65-69 | 0.7779 | 0.7759 |
| 70-74 | 0.7850 | 0.7642 |
| 75-79 | 0.7472 | 0.7393 |
| 80+ | 0.6715 | 0.6617 |

*Insufficient internal subgroup support.

The model demonstrated substantially lower sensitivity among younger adult respondents.

For the external 25-29 age group, the false negative rate reached 91.79%.

This represents a major model limitation. Relatively strong ROC-AUC values in some younger groups do not eliminate the poor sensitivity observed at the selected classification threshold.

## 6. Education-Based Analysis

Respondents with lower educational attainment generally demonstrated higher recall but also higher false positive rates.

| Group | Internal FPR | External FPR |
|---|---:|---:|
| Grades 1-8 | 0.5381 | 0.4520 |
| College Graduate | 0.1300 | 0.1336 |

These differences may reflect subgroup prevalence, feature distributions, survey characteristics, and model behavior.

The analysis does not establish causal relationships between education and classification errors.

## 7. Income-Based Analysis

| Income Group | Internal Recall | External Recall |
|---|---:|---:|
| $10,000-$14,999 | 0.8326 | 0.8341 |
| $75,000+ | 0.5062 | 0.5089 |

Higher-income respondents generally demonstrated lower recall and lower false positive rates.

Lower-income respondents generally demonstrated higher recall and higher false positive rates.

These patterns were observed in both evaluation datasets.

## 8. Low-Support Subgroups

| Dataset | Group | Records | Positive Records | Negative Records |
|---|---|---:|---:|---:|
| 2015 Internal | Age 18-24 | 1,096 | 17 | 1,079 |
| 2015 Internal | Never attended / Kindergarten | 23 | 7 | 16 |

These groups were retained in the descriptive results but excluded from the internal performance disparity calculations because of insufficient support.

The corresponding external groups met the implemented support criteria.

Consequently, internal and external disparity calculations do not always contain identical subgroup sets. The comparative charts omit these two categories, while their external results remain available in the numerical analysis.

Minimum support criteria are heuristic and do not guarantee statistically reliable estimates.

The minimum support criteria are:

- At least 100 total records.
- At least 30 positive records.
- At least 30 negative records.

A total of 58 subgroup results were evaluated,
of which 56 met the minimum support criteria.

## 9. Temporal Consistency

Similar demographic performance patterns were observed in the 2015 internal and 2017 external datasets.

This provides descriptive evidence that several model limitations persist across survey years.

However, it does not establish statistical equivalence, clinical generalizability, or independent prospective validation.

## 10. Visualizations

### Sex

- [ROC-AUC](figures/fairness/sex_roc_auc.png)
- [Recall](figures/fairness/sex_recall.png)
- [Precision](figures/fairness/sex_precision.png)
- [False Positive Rate](figures/fairness/sex_false_positive_rate.png)
- [False Negative Rate](figures/fairness/sex_false_negative_rate.png)

### Age

- [ROC-AUC](figures/fairness/age_roc_auc.png)
- [Recall](figures/fairness/age_recall.png)
- [Precision](figures/fairness/age_precision.png)
- [False Positive Rate](figures/fairness/age_false_positive_rate.png)
- [False Negative Rate](figures/fairness/age_false_negative_rate.png)

### Education

- [ROC-AUC](figures/fairness/education_roc_auc.png)
- [Recall](figures/fairness/education_recall.png)
- [Precision](figures/fairness/education_precision.png)
- [False Positive Rate](figures/fairness/education_false_positive_rate.png)
- [False Negative Rate](figures/fairness/education_false_negative_rate.png)

### Income

- [ROC-AUC](figures/fairness/income_roc_auc.png)
- [Recall](figures/fairness/income_recall.png)
- [Precision](figures/fairness/income_precision.png)
- [False Positive Rate](figures/fairness/income_false_positive_rate.png)
- [False Negative Rate](figures/fairness/income_false_negative_rate.png)

### Performance Disparity Heatmaps

- [2015 Internal Disparities](figures/fairness/disparity_heatmap_2015_internal.png)
- [2017 External Disparities](figures/fairness/disparity_heatmap_2017_external.png)

## 11. Reproducibility

Run the demographic analysis using:

```bash
python fairness_analysis.py
```

Analysis metadata is available in:

- [Fairness Analysis Metadata](fairness_analysis_metadata.json)

## 12. Scientific and Ethical Limitations

- Performance disparities do not independently establish discrimination.
- Similar subgroup metrics do not establish fairness.
- Subgroup prevalence differences may affect evaluation metrics.
- Bootstrap confidence intervals for eligible subgroup
  metrics are provided in the separate
  [Confidence Interval Analysis](CONFIDENCE_INTERVAL_ANALYSIS.md).
- Confidence intervals do not account for complex survey design.
- Multiple comparison adjustments were not performed.
- Formal statistical tests of subgroup differences were not performed.
- Small subgroup sizes may produce unstable estimates.
- Intersectional demographic groups were not evaluated.
- Survey weights were not used.
- The datasets contain self-reported survey information.
- The datasets represent adult US survey respondents.
- The sex variable follows the original survey's binary coding.
- External validation uses complete-case analysis, which may introduce selection bias.
- Model scores are not calibrated clinical probabilities.
- The same decision threshold was applied to all groups.
- Subgroup-specific threshold optimization was not performed.
- Internal and external datasets were previously inspected.
- The model classifies recorded diabetes status rather than predicting future disease onset.
- Clinical validity has not been established.

## 13. Future Improvements

## 13. Future Improvements

- Estimate confidence intervals for subgroup performance disparities.
- Investigate uncertainty using survey-aware statistical methods.
- Evaluate intersectional demographic groups.
- Investigate subgroup calibration.
- Evaluate the impact of survey weighting.
- Investigate potential sources of performance disparities.
- Evaluate fairness-aware training methods using independent validation data.
- Conduct formal statistical comparisons between subgroups.
- Conduct independent clinical validation before considering real-world medical applications.

## 14. Conclusion

DiaNexora demonstrates measurable demographic and socioeconomic performance disparities, particularly across age groups.

The analysis identifies important limitations that would not be apparent from aggregate performance metrics alone.

These findings support transparent and responsible machine learning research while highlighting the need for further investigation.

**DiaNexora is intended exclusively for research and educational purposes. It is not a medical diagnostic or clinical decision-making system.**