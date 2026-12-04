# References and Acknowledgments

This document provides attribution for the datasets, algorithms, scientific methods, software libraries, and AI-assisted development resources associated with DiaNexora.

## 1. Datasets and Data Documentation

### CDC Behavioral Risk Factor Surveillance System (BRFSS)

Centers for Disease Control and Prevention (CDC).

- [BRFSS Official Website](https://www.cdc.gov/brfss/)
- [2015 Annual Survey Data and Documentation](https://www.cdc.gov/brfss/annual_data/annual_2015.html)
- [2017 Annual Survey Data and Documentation](https://www.cdc.gov/brfss/annual_data/annual_2017.html)

**Project usage:** Original survey data, variable definitions, demographic categories, and external dataset preparation.

### Diabetes Health Indicators Dataset

Alex Teboul (2021). Diabetes Health Indicators Dataset. Kaggle.

- [Dataset](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset)
- [Dataset Preparation Notebook](https://www.kaggle.com/code/alexteboul/diabetes-health-indicators-dataset-notebook)
- [CC0 1.0 License](https://creativecommons.org/publicdomain/zero/1.0/)

**Project usage:** The processed BRFSS 2015 dataset was used for model training, exploratory analysis, cross-validation, and internal evaluation. The preparation notebook informed the interpretation of variable encoding and preprocessing conventions.

**Dataset file:** `diabetes_binary_health_indicators_BRFSS2015.csv`

### CDC BRFSS 2017 Dataset

Centers for Disease Control and Prevention (CDC). 2017 BRFSS Survey Data.

- [Official Dataset and Codebook](https://www.cdc.gov/brfss/annual_data/annual_2017.html)

**Project usage:** Temporal external evaluation, explainability comparison, demographic subgroup analysis, and statistical uncertainty estimation.

**Original file:** `LLCP2017.XPT`

**Processed file:** `diabetes_external_2017.csv`

### Related Dataset Repository

- [UCI Machine Learning Repository — CDC Diabetes Health Indicators](https://doi.org/10.24432/C53919)

Provided as an additional reference for the related dataset collection, rather than as a separate evaluation dataset.

Detailed dataset provenance, preprocessing, licensing, and limitations are documented in [DATA_SOURCES.md](DATA_SOURCES.md).

## 2. Machine Learning Algorithms

### Scikit-learn

Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825–2830.

- [Original Publication](https://jmlr.org/papers/v12/pedregosa11a.html)
- [Official Documentation](https://scikit-learn.org/stable/)

**Project usage:** Model training, preprocessing, cross-validation, hyperparameter optimization, and performance evaluation.

### Model Implementations

| Algorithm | Project usage | Reference |
|---|---|---|
| Dummy Classifier | Majority-class baseline | [Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyClassifier.html) |
| Logistic Regression | Standard and balanced classifiers | [Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html) |
| Decision Tree | Comparative evaluation | [Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html) |
| Random Forest | Model comparison and optimization | [Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html) |
| Histogram Gradient Boosting | Final selected classifier | [Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html) |

### Additional Algorithm References

- Breiman, L. (2001). *Random Forests*. Machine Learning, 45, 5–32. [DOI](https://doi.org/10.1023/A:1010933404324)
- Friedman, J. H. (2001). *Greedy Function Approximation: A Gradient Boosting Machine*. The Annals of Statistics, 29(5), 1189–1232. [DOI](https://doi.org/10.1214/aos/1013203451)

The project uses existing scikit-learn algorithm implementations. It does not claim to introduce a new machine learning algorithm.

The final classifier was trained within the project rather than obtained as an externally pretrained model.

## 3. Model Selection and Evaluation

### Cross-Validation and Optimization

- [StratifiedGroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html)
- [RandomizedSearchCV](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.RandomizedSearchCV.html)
- [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)
- [Scikit-learn Model Evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [Probability Calibration](https://scikit-learn.org/stable/modules/calibration.html)

**Project usage:** Group-aware data splitting, five-fold cross-validation, feature scaling, hyperparameter search, classification threshold analysis, and model evaluation.

### Evaluation of Imbalanced Classification

Saito, T., & Rehmsmeier, M. (2015). *The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets*. PLOS ONE, 10(3), e0118432.

- [DOI](https://doi.org/10.1371/journal.pone.0118432)

**Relevance:** Scientific background for precision-recall evaluation and the use of Average Precision in imbalanced classification.

### Related Project Files

- `train_eval.py`
- `model_comparison.py`
- `model_optimization.py`
- `external_validation.py`

## 4. Explainable Artificial Intelligence

### SHAP

Lundberg, S. M., & Lee, S. I. (2017). *A Unified Approach to Interpreting Model Predictions*. Advances in Neural Information Processing Systems, 30.

- [Original Publication](https://arxiv.org/abs/1705.07874)

Lundberg, S. M., et al. (2020). *From Local Explanations to Global Understanding with Explainable AI for Trees*. Nature Machine Intelligence, 2, 56–67.

- [DOI](https://doi.org/10.1038/s42256-019-0138-9)

### SHAP Software Documentation

- [Official SHAP Documentation](https://shap.readthedocs.io/)
- [TreeExplainer](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html)
- [SHAP Plotting Documentation](https://shap.readthedocs.io/en/latest/api.html)

**Project usage:**

- Global feature importance.
- Individual prediction explanations.
- SHAP additivity verification.
- Temporal feature importance comparison.
- Classification error analysis.
- Bar, beeswarm, and waterfall visualizations.

SHAP contributions explain model behavior and should not be interpreted as causal medical relationships.

### Related Project Files

- `model_explainability.py`
- `prediction_explainer.py`
- [SHAP Analysis Report](reports/SHAP_ANALYSIS.md)

## 5. Demographic Performance Analysis

### Methodological Resources

- [Scikit-learn Classification Metrics](https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics)
- [CDC BRFSS Survey Documentation](https://www.cdc.gov/brfss/annual_data/annual_data.htm)

**Project usage:** Performance comparisons across sex, age, education, and income categories, including recall, precision, false-positive rates, and false-negative rates.

The minimum subgroup support requirements and disparity summaries are project-specific analytical choices.

The analysis is descriptive and does not establish clinical fairness, causal discrimination, or statistically significant differences between groups.

### Related Project Files

- `fairness_analysis.py`
- [Demographic Fairness Analysis Report](reports/FAIRNESS_ANALYSIS.md)

## 6. Statistical Uncertainty and Bootstrap Methods

Efron, B. (1979). *Bootstrap Methods: Another Look at the Jackknife*. The Annals of Statistics, 7(1), 1–26.

- [DOI](https://doi.org/10.1214/aos/1176344552)

### Computational Resources

- [NumPy Random Sampling](https://numpy.org/doc/stable/reference/random/index.html)
- [NumPy Percentile](https://numpy.org/doc/stable/reference/generated/numpy.percentile.html)

**Project usage:** Bootstrap resampling, percentile-based 95% confidence intervals, standard error estimation, and uncertainty analysis for overall and demographic performance metrics.

The project uses 1,000 bootstrap iterations. Its intervals are conditional on a fixed trained model and do not incorporate the complex BRFSS survey design.

### Related Project Files

- `confidence_interval_analysis.py`
- [Confidence Interval Analysis Report](reports/CONFIDENCE_INTERVAL_ANALYSIS.md)

## 7. Software Libraries and Development Resources

| Resource | Version | Project usage | Official source |
|---|---|---|---|
| Python | 3.14.6 | Programming language | [Website](https://www.python.org/) |
| pandas | 3.1.2 | Data processing | [Documentation](https://pandas.pydata.org/docs/) |
| NumPy | 2.5.5 | Numerical computation | [Documentation](https://numpy.org/doc/) |
| scikit-learn | 1.9.1 | Machine learning | [Documentation](https://scikit-learn.org/) |
| SHAP | 0.54.1 | Model explainability | [Documentation](https://shap.readthedocs.io/) |
| Matplotlib | 3.11.2 | Scientific visualization | [Documentation](https://matplotlib.org/) |
| Seaborn | 0.13.2 | Statistical visualization | [Documentation](https://seaborn.pydata.org/) |
| Streamlit | 1.68.0 | Interactive dashboard | [Documentation](https://docs.streamlit.io/) |
| joblib | 1.6.0 | Model serialization | [Documentation](https://joblib.readthedocs.io/) |

### Additional Resources

- [Python unittest](https://docs.python.org/3/library/unittest.html) — Automated software testing.
- [Python hashlib](https://docs.python.org/3/library/hashlib.html) — SHA-256 integrity verification.
- [Git](https://git-scm.com/) — Version control.
- [GitHub](https://github.com/) — Repository hosting.
- [Shields.io](https://shields.io/) — README badges.

Direct dependency versions are specified in [requirements.txt](requirements.txt).

Third-party software remains subject to its respective licenses.

## 8. Artificial Intelligence Usage Disclosure

**AI provider:** OpenAI

**AI tool:** ChatGPT

**Official website:** [ChatGPT](https://chatgpt.com/)

ChatGPT was used as an AI-assisted development tool for:

- Research planning and methodology discussions.
- Python code generation and debugging.
- Machine learning pipeline development.
- Statistical analysis implementation.
- Automated test development.
- Streamlit dashboard development.
- Documentation and technical writing.
- DiaNexora logo generation.

The project developer executed the research pipeline, reviewed the generated results, performed manual functionality checks, and managed the repository.

Reported performance metrics were obtained from executed evaluation scripts rather than generated as hypothetical results by ChatGPT.

The final classifier and deterministic SHAP-based explanations do not require an external generative AI API during execution.

## 9. Code and Asset Attribution

The project combines project-specific implementation, AI-assisted development, existing open-source library functionality, and publicly documented scientific methods.

External algorithm implementations are attributed to their respective libraries and authors.

The DiaNexora logo was generated with OpenAI's image generation capabilities and is stored at `assets/logo.png`.

Any directly copied or adapted third-party code must retain its required attribution and applicable license notices.

## 10. Acknowledgments

The project acknowledges:

- The CDC and BRFSS survey participants for the underlying research data.
- Alex Teboul for preparing and publishing the BRFSS 2015 Diabetes Health Indicators dataset.
- The researchers and open-source contributors behind scikit-learn, SHAP, and the scientific Python ecosystem.
- OpenAI for AI-assisted development tools.

---

**DiaNexora — Explainable AI for Diabetes Classification**

Developed for the AI for Medicine Hackathon 2026.

All third-party resources remain subject to their respective licensing and attribution requirements.