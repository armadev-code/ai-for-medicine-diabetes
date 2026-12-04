# Confidence Interval Analysis

## 1. Objective

This analysis evaluates the statistical uncertainty associated with DiaNexora's model performance using bootstrap confidence intervals.

The objective is to provide uncertainty estimates alongside overall and demographic subgroup performance metrics.

## 2. Methodology

| Parameter | Value |
|---|---|
| Model | Histogram Gradient Boosting |
| Decision Threshold | 0.60 |
| Bootstrap Iterations | 1,000 |
| Confidence Level | 95% |
| Random State | 42 |
| Internal Test Records | 50,736 |
| External Validation Records | 275,854 |
| Minimum Subgroup Size | 100 |
| Minimum Records per Class | 30 |

Two bootstrap approaches were implemented:

- Multinomial bootstrap for confusion-matrix-based metrics.
- Record-level bootstrap for ROC-AUC, Average Precision, and Brier Score.

Confidence intervals were calculated using the 2.5th and 97.5th percentiles of the bootstrap distributions.

The trained model and classification threshold remained unchanged.

## 3. Reproducibility and Validation

The following verification procedures were completed successfully:

- SHA-256 dataset fingerprint verification.
- Original training and test split fingerprint verification.
- Training and test feature-group separation.
- Dataset integrity validation.
- Model score validation.
- Confidence interval boundary validation.

## 4. Internal Evaluation Results (2015)

| Metric | Estimate | 95% CI Lower | 95% CI Upper |
|---|---:|---:|---:|
| Accuracy | 0.7766 | 0.7729 | 0.7801 |
| Balanced Accuracy | 0.7439 | 0.7382 | 0.7495 |
| Precision | 0.3492 | 0.3412 | 0.3571 |
| Recall | 0.6985 | 0.6883 | 0.7091 |
| Specificity | 0.7892 | 0.7852 | 0.7929 |
| F1 | 0.4656 | 0.4571 | 0.4740 |
| False Positive Rate | 0.2108 | 0.2071 | 0.2148 |
| False Negative Rate | 0.3015 | 0.2909 | 0.3117 |
| ROC-AUC | 0.8306 | 0.8260 | 0.8349 |
| Average Precision | 0.4299 | 0.4179 | 0.4420 |
| Brier Score | 0.1759 | 0.1742 | 0.1777 |

## 5. External Evaluation Results (2017)

| Metric | Estimate | 95% CI Lower | 95% CI Upper |
|---|---:|---:|---:|
| Accuracy | 0.7799 | 0.7784 | 0.7814 |
| Balanced Accuracy | 0.7435 | 0.7411 | 0.7458 |
| Precision | 0.3557 | 0.3522 | 0.3590 |
| Recall | 0.6929 | 0.6881 | 0.6972 |
| Specificity | 0.7942 | 0.7925 | 0.7958 |
| F1 | 0.4701 | 0.4667 | 0.4735 |
| False Positive Rate | 0.2058 | 0.2042 | 0.2075 |
| False Negative Rate | 0.3071 | 0.3028 | 0.3119 |
| ROC-AUC | 0.8314 | 0.8293 | 0.8333 |
| Average Precision | 0.4375 | 0.4327 | 0.4425 |
| Brier Score | 0.1731 | 0.1724 | 0.1739 |

## 6. Temporal Performance Comparison

The model achieved similar aggregate performance across both evaluation datasets.

The external dataset demonstrated narrower confidence intervals, consistent with its larger sample size.

The ROC-AUC estimates were:

- 2015 Internal: 0.8306 (95% CI: 0.8260–0.8349).
- 2017 External: 0.8314 (95% CI: 0.8293–0.8333).

These results provide descriptive evidence of similar discrimination across survey years.

However, overlapping confidence intervals do not establish statistical equivalence or clinical generalizability.

## 7. Demographic Subgroup Analysis

Confidence intervals were estimated across four demographic variables:

- Sex
- Age
- Education
- Income

A total of 56 eligible dataset-subgroup combinations were evaluated using eight classification metrics.

### 7.1 Age-Based Performance

Selected external recall results:

| Age Group | Recall | 95% CI Lower | 95% CI Upper |
|---|---:|---:|---:|
| 18–24 | 0.1026 | 0.0522 | 0.1563 |
| 25–29 | 0.0821 | 0.0476 | 0.1238 |
| 30–34 | 0.1771 | 0.1382 | 0.2192 |
| 45–49 | 0.5100 | 0.4887 | 0.5327 |
| 60–64 | 0.7489 | 0.7386 | 0.7593 |
| 65–69 | 0.7759 | 0.7658 | 0.7859 |
| 80+ | 0.6617 | 0.6456 | 0.6773 |

Younger adult groups demonstrated substantially lower recall.

These results reinforce the limitations identified in the demographic fairness analysis.

### 7.2 Sex-Based Performance

| Group | External Recall | 95% Confidence Interval |
|---|---:|---|
| Female | 0.6806 | 0.6739–0.6870 |
| Male | 0.7060 | 0.6991–0.7129 |

### 7.3 Education-Based Performance

| Group | External Recall | 95% Confidence Interval |
|---|---:|---|
| Grades 1–8 | 0.8386 | 0.8158–0.8589 |
| College Graduate | 0.5936 | 0.5850–0.6020 |

### 7.4 Income-Based Performance

| Group | External Recall | 95% Confidence Interval |
|---|---:|---|
| $10,000–$14,999 | 0.8341 | 0.8212–0.8466 |
| $75,000+ | 0.5089 | 0.4980–0.5198 |

These subgroup estimates describe model behavior and do not establish causal relationships or discrimination.

## 8. Excluded Subgroups

| Dataset | Group | Records | Positive Records |
|---|---|---:|---:|
| 2015 Internal | Age 18–24 | 1,096 | 17 |
| 2015 Internal | Never attended / Kindergarten | 23 | 7 |

These groups were excluded from confidence interval estimation because they did not satisfy the minimum support requirements.

Minimum support requirements are heuristic and do not guarantee reliable statistical coverage.

## 9. Generated Outputs

| Output | Count |
|---|---:|
| Overall Metric Intervals | 22 |
| Subgroup Metric Intervals | 448 |
| Valid Confidence Intervals | 470 |
| Excluded Dataset-Subgroup Combinations | 2 |
| Figures | 17 |
| CSV Reports | 4 |
| JSON Metadata Files | 1 |

The recorded execution time was approximately 158.52 seconds in the development environment.

## 10. Visualizations

### Overall Performance

- [Overall Confidence Intervals](figures/confidence_intervals/overall_confidence_intervals.png)

### Sex

- [Recall](figures/confidence_intervals/sex_recall_ci.png)
- [Precision](figures/confidence_intervals/sex_precision_ci.png)
- [False Positive Rate](figures/confidence_intervals/sex_false_positive_rate_ci.png)
- [False Negative Rate](figures/confidence_intervals/sex_false_negative_rate_ci.png)

### Age

- [Recall](figures/confidence_intervals/age_recall_ci.png)
- [Precision](figures/confidence_intervals/age_precision_ci.png)
- [False Positive Rate](figures/confidence_intervals/age_false_positive_rate_ci.png)
- [False Negative Rate](figures/confidence_intervals/age_false_negative_rate_ci.png)

### Education

- [Recall](figures/confidence_intervals/education_recall_ci.png)
- [Precision](figures/confidence_intervals/education_precision_ci.png)
- [False Positive Rate](figures/confidence_intervals/education_false_positive_rate_ci.png)
- [False Negative Rate](figures/confidence_intervals/education_false_negative_rate_ci.png)

### Income

- [Recall](figures/confidence_intervals/income_recall_ci.png)
- [Precision](figures/confidence_intervals/income_precision_ci.png)
- [False Positive Rate](figures/confidence_intervals/income_false_positive_rate_ci.png)
- [False Negative Rate](figures/confidence_intervals/income_false_negative_rate_ci.png)

## 11. Reproduction

Run the analysis using:

```bash
python confidence_interval_analysis.py
```

Generated reports:

- [Overall Confidence Intervals](confidence_intervals_overall.csv)
- [Subgroup Confidence Intervals](confidence_intervals_subgroups.csv)
- [All Confidence Intervals](confidence_intervals_all.csv)
- [Excluded Subgroups](confidence_intervals_skipped_groups.csv)
- [Analysis Metadata](confidence_interval_metadata.json)

## 12. Scientific Limitations

- Confidence intervals describe conditional evaluation-sample uncertainty.
- Model training and hyperparameter selection uncertainty are not included.
- Bootstrap resampling assumes independent evaluation records.
- Complex BRFSS survey design and survey weights are not incorporated.
- Feature-identical records may represent distinct or dependent observations.
- Percentile bootstrap intervals may have imperfect statistical coverage, particularly for rare outcomes.
- Small subgroup estimates may remain unstable.
- Subgroup ROC-AUC, Average Precision, and Brier Score intervals were not calculated.
- Multiple-comparison adjustments were not applied.
- Individual confidence intervals do not constitute formal tests of subgroup differences.
- Internal and external evaluation datasets were previously inspected.
- External data preparation uses complete-case analysis.
- Model scores are not calibrated clinical probabilities.
- Clinical validity has not been established.

## 13. Future Improvements

- Implement survey-design-aware bootstrap methods.
- Incorporate BRFSS survey weights into statistical analyses.
- Estimate confidence intervals for subgroup performance disparities.
- Investigate uncertainty associated with model training and hyperparameter selection.
- Apply multiple-comparison adjustments.
- Evaluate alternative confidence interval estimation methods.
- Investigate model calibration using independent datasets.
- Conduct independent clinical validation.

## 14. Conclusion

DiaNexora's bootstrap analysis produced 470 valid confidence intervals covering overall and demographic subgroup performance across the 2015 and 2017 evaluation datasets.

The results demonstrate similar aggregate discrimination across survey years while highlighting substantial demographic performance disparities, particularly among younger adult groups.

The analysis strengthens the scientific transparency of the project by providing uncertainty estimates alongside point estimates.

However, these findings remain conditional on the selected model, evaluation datasets, and statistical assumptions. They do not establish clinical validity or population-level generalizability.

**DiaNexora is intended exclusively for research and educational purposes. It must not be used for medical diagnosis or clinical decision-making.**