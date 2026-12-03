
# Data Sources

## Training Dataset

- **Name:** Diabetes Health Indicators Dataset
- **Source:** CDC BRFSS 2015
- **Prepared by:** Alex Teboul
- **Records:** 253,680
- **Purpose:** Model training, evaluation, and optimization

### License

The processed dataset is listed on Kaggle under the
CC0 1.0 Universal (Public Domain Dedication).

https://creativecommons.org/publicdomain/zero/1.0/

### Download

https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset

Place `diabetes_binary_health_indicators_BRFSS2015.csv`
in the `data/` directory.

### Limitations

The dataset is based on self-reported survey responses
The positive class represents self-reported diabetes.
Prediabetes and pregnancy-only diabetes are included
in the negative class.

The model is intended for research purposes, not
clinical diagnosis or prediction of future diabetes onset.

---

## External Validation Dataset

- **Name:** Behavioral Risk Factor Surveillance System (BRFSS)
- **Source:** CDC
- **Year:** 2017
- **Records:** 450,016 (raw data)
- **Variables:** 358 (raw data)
- **Purpose:** Temporal external validation

### Download

https://www.cdc.gov/brfss/annual_data/annual_2017.html

Place `LLCP2017.XPT` in the `data/` directory.

### Documentation

- **Document:** 2017 BRFSS Codebook
- **Publisher:** CDC
- **Purpose:** Variable definitions, value mappings,
  and data preprocessing
- **Source:** https://www.cdc.gov/brfss/annual_data/annual_2017.html

### Limitations

Feature definitions and coding differences between
the 2015 and 2017 datasets must be verified before
external validation.

External validation is currently in progress.
