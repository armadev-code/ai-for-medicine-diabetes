# Data Sources

This document describes the datasets, preprocessing procedures, licensing information, and scientific limitations of the DiaNexora research project.

## 1. Training and Internal Evaluation Dataset

- **Name:** Diabetes Health Indicators Dataset
- **Source:** CDC BRFSS 2015
- **Prepared by:** Alex Teboul
- **Total records:** 253,680
- **Input features:** 21
- **Target variable:** `Diabetes_binary`
- **Purpose:** Model development, optimization, and internal evaluation

### Dataset Distribution

| Category | Records |
|---|---:|
| Total records | 253,680 |
| Negative class | 218,334 |
| Positive class | 35,346 |
| Training set | 202,944 |
| Internal test set | 50,736 |

### License

The processed dataset is listed on Kaggle under the CC0 1.0 Universal Public Domain Dedication.

https://creativecommons.org/publicdomain/zero/1.0/

### Sources

- [Kaggle Dataset](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset)
- [CDC BRFSS 2015](https://www.cdc.gov/brfss/annual_data/annual_2015.html)
- [Original Data Preparation Notebook](https://www.kaggle.com/code/alexteboul/diabetes-health-indicators-dataset-notebook)

### File Location

The processed dataset is included in the repository:

`data/diabetes_binary_health_indicators_BRFSS2015.csv`

### Data Quality and Splitting

- No missing values were identified in the processed dataset.
- Identical feature combinations were grouped during dataset splitting to prevent identical feature vectors from appearing across training and internal test sets.
- Stratified group-based splitting was performed using a fixed random seed of 42.
- Duplicate survey response patterns were retained because identical responses do not necessarily represent duplicate individuals.
- Dataset and split fingerprints are used to support reproducibility.

### Limitations

- The dataset contains self-reported survey responses.
- The positive class represents self-reported diabetes.
- Prediabetes and pregnancy-only diabetes are included in the negative class.
- The dataset is cross-sectional rather than longitudinal.
- Laboratory-confirmed diagnostic outcomes are unavailable.
- The internal test dataset was previously inspected during project development.

---

## 2. External Validation Dataset

- **Name:** Behavioral Risk Factor Surveillance System (BRFSS)
- **Source:** Centers for Disease Control and Prevention (CDC)
- **Year:** 2017
- **Raw records:** 450,016
- **Raw variables:** 358
- **Processed records:** 275,854
- **Purpose:** Temporal external validation

### Data Preparation Results

| Category | Records |
|---|---:|
| Raw records | 450,016 |
| Retained records | 275,854 |
| Excluded records | 174,162 |
| Negative class | 236,992 |
| Positive class | 38,862 |

- **Retention rate:** 61.30%
- **Exclusion rate:** 38.70%
- **Positive class prevalence:** 14.09%
- **Missing values after preprocessing:** 0

### Download

Official CDC data source:

https://www.cdc.gov/brfss/annual_data/annual_2017.html

Download the SAS Transport Format dataset, extract the archive, and place the following file in the `data/` directory:

`data/LLCP2017.XPT`

### Documentation

- **Document:** 2017 BRFSS Codebook
- **Publisher:** CDC
- **Purpose:** Variable definitions, value mappings, and preprocessing

The codebook is available through the official CDC dataset page.

### Preprocessing

The external dataset preparation pipeline performs:

- Source variable validation
- Feature selection and harmonization
- Target variable mapping
- Missing and invalid value handling
- Complete-case selection
- Feature range validation
- Dataset compatibility checks
- Record retention and exclusion analysis

To reproduce the processed external dataset, run the following command from the project root:

```bash
python external_data_preparation.py
```

Generated file:

`data/diabetes_external_2017.csv`

### Distribution Policy

The raw and processed 2017 datasets are excluded from version control.

Users should obtain the original dataset directly from the CDC and reproduce the processed dataset using the provided preprocessing script.

Redistribution permissions for the processed 2017 dataset have not been independently verified.

### External Validation Status

Temporal external validation has been completed using the trained Histogram Gradient Boosting model.

The external dataset was not used to fit the final model or select its decision threshold.

Additional analyses include:

- Classification performance evaluation
- ROC and precision-recall analysis
- Calibration assessment
- SHAP-based explainability
- Demographic subgroup performance analysis
- Bootstrap confidence intervals

### Limitations

- Feature definitions and survey question wording may differ between survey years.
- Complete-case selection excluded 38.70% of the original records, introducing potential selection bias.
- Survey responses are self-reported.
- Survey weights and complex survey design were not incorporated.
- The external dataset was previously inspected during project development.
- Temporal external validation does not constitute prospective clinical validation.

---

## 3. Reproducibility

The project supports reproducibility through:

- Fixed random seeds
- Explicit feature definitions
- Group-based dataset splitting
- Dataset and model fingerprints
- Saved preprocessing and evaluation metadata
- Version-pinned Python dependencies
- Automated software verification tests

The external dataset must be prepared locally before running tests that depend on the 2017 data.

---

## 4. Scientific and Clinical Disclaimer

DiaNexora is intended exclusively for research and educational purposes.

The model estimates classification scores for recorded diabetes status rather than predicting future diabetes onset.

Model scores are not clinically calibrated probabilities. The system has not undergone prospective clinical validation and must not be used for medical diagnosis, treatment decisions, or individual clinical risk assessment.