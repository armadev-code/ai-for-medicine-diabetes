# DiaNexora

![DiaNexora Logo](assets/logo.png)

### Explainable AI for Diabetes Classification

**AI for Medicine Hackathon 2026**

![Python](https://img.shields.io/badge/Python-3.14.6-blue)
![Machine Learning](https://img.shields.io/badge/ML-scikit--learn-orange)
![Explainability](https://img.shields.io/badge/Explainability-SHAP-purple)
![Streamlit](https://img.shields.io/badge/Interface-Streamlit-red)
![Tests](https://img.shields.io/badge/Tests-132%20Passed-brightgreen)

## 1. Project Overview

DiaNexora is an explainable machine learning research platform that investigates diabetes classification using historical health indicators from the CDC Behavioral Risk Factor Surveillance System (BRFSS).

The project aims to go beyond predictive accuracy by combining model optimization, temporal external validation, explainability, demographic performance analysis, and statistical uncertainty estimation.

It is designed for public health researchers, medical AI researchers, data scientists, and educators investigating the reliability and limitations of machine learning in healthcare.

### Key Highlights

- **529,534** processed survey records across two survey years.
- **21** health, behavioral, demographic, and socioeconomic features.
- **0.8314** external ROC-AUC.
- **2,000** records analyzed using SHAP.
- **58** demographic subgroup results.
- **470** bootstrap confidence intervals.
- **132** successfully executed automated tests.
- **7** interactive research dashboard pages.

> **Research and educational use only.** DiaNexora classifies recorded self-reported diabetes status. It does not diagnose diabetes, predict future disease onset, or provide clinical recommendations.

## 2. Datasets

The project uses two datasets derived from CDC BRFSS surveys.

| Property | BRFSS 2015 | BRFSS 2017 |
|---|---:|---:|
| Processed records | 253,680 | 275,854 |
| Input features | 21 | 21 |
| Positive class prevalence | 13.93% | 14.09% |
| Purpose | Training and internal evaluation | Temporal external evaluation |

The 2015 dataset was divided into 202,944 training records and 50,736 internal test records using stratified group-aware splitting.

The 2017 dataset was independently prepared from 450,016 raw survey records. Complete-case preprocessing retained 61.30% of the original records.

The target variable, `Diabetes_binary`, represents self-reported diabetes status rather than laboratory-confirmed diagnosis.

**Data sources:**

- [Diabetes Health Indicators Dataset — Kaggle](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset)
- [CDC BRFSS 2017 Survey Data](https://www.cdc.gov/brfss/annual_data/annual_2017.html)
- [Detailed Dataset Documentation](DATA_SOURCES.md)

## 3. Methodology

The research pipeline consists of the following stages:

1. Data quality assessment and exploratory analysis.
2. Stratified group-aware training and test splitting.
3. Baseline evaluation and comparison of six model configurations.
4. Five-fold cross-validation and randomized hyperparameter optimization.
5. Classification threshold selection.
6. Internal and temporal external evaluation.
7. SHAP explainability and demographic subgroup analysis.
8. Bootstrap confidence interval estimation.
9. Automated verification and interactive visualization.

Identical feature combinations were grouped to prevent them from crossing training and internal test partitions.

A majority-class Dummy Classifier was used as the baseline. Average Precision was selected as the primary model selection metric because of class imbalance.

### Selected Model

| Configuration | Value |
|---|---|
| Algorithm | Histogram Gradient Boosting |
| Maximum iterations | 200 |
| Learning rate | 0.1 |
| Maximum leaf nodes | 31 |
| Minimum samples per leaf | 50 |
| L2 regularization | 1.0 |
| Class weight | Balanced |
| Classification threshold | 0.60 |
| Random state | 42 |

The final model was fitted exclusively on the 2015 training partition. Model parameters and the classification threshold remained unchanged during external evaluation.

![Model Comparison](reports/figures/model_comparison.png)

## 4. Evaluation and Results

Performance was measured using complementary classification, discrimination, and calibration metrics.

| Metric | 2015 Internal | 2017 External |
|---|---:|---:|
| Accuracy | 0.7766 | 0.7799 |
| Balanced Accuracy | 0.7439 | 0.7435 |
| Precision | 0.3492 | 0.3557 |
| Recall | 0.6985 | 0.6929 |
| Specificity | 0.7892 | 0.7942 |
| F1 Score | 0.4656 | 0.4701 |
| ROC-AUC | 0.8306 | 0.8314 |
| Average Precision | 0.4299 | 0.4375 |
| Brier Score | 0.1759 | 0.1731 |

The majority-class baseline achieved approximately 86% accuracy but zero positive-class recall and a ROC-AUC of 0.50.

The selected model sacrifices raw accuracy to identify more positive cases while demonstrating substantially stronger discrimination.

![Temporal ROC Curve Comparison](reports/figures/external_roc_curve.png)

### Explainability, Fairness and Statistical Uncertainty

SHAP analysis identified general health, high blood pressure, age, BMI, and high cholesterol as the five most influential features in both evaluated samples.

Demographic analysis revealed substantial performance disparities, particularly across age groups. External recall was only 8.21% among respondents aged 25–29.

Statistical uncertainty was investigated using 1,000 bootstrap iterations and 95% confidence intervals.

The external ROC-AUC confidence interval was **0.8293–0.8333**.

![SHAP Feature Importance](reports/figures/shap_bar.png)

### Detailed Research Reports

- [External Validation Results](reports/external_validation_results.csv)
- [SHAP Explainability Analysis](reports/SHAP_ANALYSIS.md)
- [Demographic Fairness Analysis](reports/FAIRNESS_ANALYSIS.md)
- [Bootstrap Confidence Interval Analysis](reports/CONFIDENCE_INTERVAL_ANALYSIS.md)

### Scientific Limitations

The datasets contain historical, self-reported, cross-sectional survey responses. Survey weights were not incorporated, and external complete-case selection may introduce selection bias.

Both datasets were previously inspected during development. Threshold selection was retrospective, and model scores are not calibrated clinical probabilities.

Limited precision, substantial false negatives, and demographic performance disparities prevent the model from being considered suitable for clinical deployment.

Bootstrap intervals describe evaluation uncertainty for a fixed model rather than total model development uncertainty.

## 5. Interactive Research Dashboard

The Streamlit application provides seven interactive research pages.

| Page | Functionality |
|---|---|
| Dashboard | Research overview and key performance metrics |
| Research Explorer | Historical record classification and individual explanations |
| Explainable AI | SHAP visualizations and classification error analysis |
| Model Performance | Internal and external evaluation comparisons |
| Demographic Analysis | Subgroup performance and disparity analysis |
| Confidence Intervals | Statistical uncertainty visualization |
| About | Methodology, sources, limitations, and AI disclosure |

The application includes downloadable evaluation reports, interactive filters, and deterministic SHAP-based explanations.

No external AI API or personal medical information is required.

## 6. Installation and Configuration

### Prerequisites

- Python 3.14.6 (development environment).
- Git.
- Internet access for dependency installation and dataset acquisition.
- Sufficient memory and storage for data processing and model evaluation.

### Step 1 — Clone the Repository

```bash
git clone <REPOSITORY_URL>
cd ai-for-medicine-diabetes
```

Replace `<REPOSITORY_URL>` with the GitHub repository URL.

### Step 2 — Create a Virtual Environment

```bash
python -m venv .venv
```

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### Step 3 — Install Dependencies

```bash
python -m pip install -r requirements.txt
python -m pip check
```

The project's direct dependencies are version-pinned in `requirements.txt`.

| Dependency | Version |
|---|---|
| pandas | 3.1.2 |
| NumPy | 2.5.5 |
| scikit-learn | 1.9.1 |
| SHAP | 0.54.1 |
| Matplotlib | 3.11.2 |
| Seaborn | 0.13.2 |
| Streamlit | 1.68.0 |
| joblib | 1.6.0 |

### Step 4 — Prepare the External Dataset

The processed 2015 dataset is included in the repository.

The raw and processed 2017 datasets are excluded from version control.

1. Download the 2017 SAS Transport Format dataset from the [official CDC website](https://www.cdc.gov/brfss/annual_data/annual_2017.html).
2. Extract `LLCP2017.XPT`.
3. Place the file inside the `data/` directory.
4. Execute:

```bash
python external_data_preparation.py
```

This generates `data/diabetes_external_2017.csv`.

### Step 5 — Run the Application

```bash
python -m streamlit run app.py
```

Open the application at:

**http://localhost:8501**

### Configuration

Streamlit configuration is stored in `.streamlit/config.toml`.

The application uses the saved model in `models/diabetes_model.joblib` and the generated research reports.

No API keys, database credentials, or external AI service accounts are required.

## 7. Reproducing the Evaluation

After installing the dependencies and obtaining the required datasets, run the following commands from the project root in the specified order:

```bash
python data_analysis.py
python train_eval.py
python model_comparison.py
python model_optimization.py
python external_data_preparation.py
python external_validation.py
python model_explainability.py
python fairness_analysis.py
python confidence_interval_analysis.py
```

These scripts reproduce the data analysis, baseline evaluation, model comparison, optimization, external validation, SHAP analysis, demographic evaluation, and bootstrap confidence intervals.

Generated outputs are stored in `reports/` and `models/`.

Reproducibility is supported through:

- Fixed random seeds and explicit feature definitions.
- Group-aware data splitting.
- SHA-256 dataset and split fingerprints.
- Saved model parameters and evaluation metadata.
- Version-pinned direct dependencies.

Full reproduction may require substantial computation time. Running the pipeline may overwrite existing generated artifacts.

Exact reproduction across different operating systems and clean environments has not yet been independently verified.

## 8. Testing and Verification

The project includes 132 automated tests.

| Test Category | Passed |
|---|---:|
| Data integrity | 20/20 |
| Explainability | 31/31 |
| Model verification | 21/21 |
| Prediction behavior | 22/22 |
| Research reports | 38/38 |
| **Total** | **132/132** |

Run the complete test suite:

```bash
python -m unittest discover -s tests -v
```

Recorded development-environment result:

```text
Ran 132 tests in 29.553s

OK
```

Additionally, 17 manual dashboard functionality checks were successfully completed.

The full automated test suite requires the processed 2017 dataset.

These tests verify implemented software behavior and result consistency, not clinical validity.

## 9. Project Structure

```text
ai-for-medicine-diabetes/
├── .streamlit/
│   └── config.toml
├── assets/
│   └── logo.png
├── data/
├── models/
│   └── diabetes_model.joblib
├── reports/
│   ├── figures/
│   ├── SHAP_ANALYSIS.md
│   ├── FAIRNESS_ANALYSIS.md
│   └── CONFIDENCE_INTERVAL_ANALYSIS.md
├── tests/
├── app.py
├── train_eval.py
├── data_analysis.py
├── model_comparison.py
├── model_optimization.py
├── external_data_preparation.py
├── external_validation.py
├── model_explainability.py
├── fairness_analysis.py
├── confidence_interval_analysis.py
├── prediction_explainer.py
├── DATA_SOURCES.md
├── requirements.txt
├── README.md
└── .gitignore
```

## 10. References and AI Disclosure

### Data Sources

- [CDC BRFSS 2015 Survey Data and Documentation](https://www.cdc.gov/brfss/annual_data/annual_2015.html)
- [CDC BRFSS 2017 Survey Data and Documentation](https://www.cdc.gov/brfss/annual_data/annual_2017.html)
- [Alex Teboul — Diabetes Health Indicators Dataset](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset)
- [Alex Teboul — Dataset Preparation Notebook](https://www.kaggle.com/code/alexteboul/diabetes-health-indicators-dataset-notebook)
- [UCI — CDC Diabetes Health Indicators](https://doi.org/10.24432/C53919)

### Scientific References

- Pedregosa et al. (2011). [Scikit-learn: Machine Learning in Python](https://jmlr.org/papers/v12/pedregosa11a.html).
- Friedman (2001). [Greedy Function Approximation: A Gradient Boosting Machine](https://doi.org/10.1214/aos/1013203451).
- Lundberg & Lee (2017). [A Unified Approach to Interpreting Model Predictions](https://arxiv.org/abs/1705.07874).
- Lundberg et al. (2020). [From Local Explanations to Global Understanding with Explainable AI for Trees](https://doi.org/10.1038/s42256-019-0138-9).
- Saito & Rehmsmeier (2015). [Precision-Recall Evaluation for Imbalanced Datasets](https://doi.org/10.1371/journal.pone.0118432).
- Efron (1979). [Bootstrap Methods: Another Look at the Jackknife](https://doi.org/10.1214/aos/1176344552).

### Software and Model Implementations

All machine learning algorithms use existing [scikit-learn](https://scikit-learn.org/) implementations.

Other software resources include [Python](https://www.python.org/), [pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/), [SHAP](https://shap.readthedocs.io/), [Streamlit](https://streamlit.io/), [Matplotlib](https://matplotlib.org/), [Seaborn](https://seaborn.pydata.org/), [joblib](https://joblib.readthedocs.io/), and [Shields.io](https://shields.io/).

### AI Usage Disclosure

OpenAI ChatGPT was used to assist with research planning, code generation, debugging, statistical analysis implementation, testing, documentation, dashboard development, and logo generation.

The developer executed the research pipeline, inspected the results, performed manual application checks, and managed the repository.

Reported metrics originate from executed evaluation scripts. The trained classifier and deterministic SHAP explanations do not depend on an external generative AI service.

### Data Licensing

The processed 2015 dataset is listed under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) on Kaggle.

The 2017 dataset must be obtained directly from the CDC. Redistribution permissions for the processed 2017 dataset have not been independently verified.

Third-party software remains subject to its respective licenses.

---

**DiaNexora — Explainable AI for Diabetes Classification**

*Research. Explainability. Reproducibility. Responsibility.*

Developed for the AI for Medicine Hackathon 2026.

**Disclaimer:** This project is exclusively intended for research and educational purposes. It is not a medical device or clinical decision-support system.