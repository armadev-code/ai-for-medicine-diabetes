
from pathlib import Path
import json

import pandas as pd
import matplotlib.pyplot as plt


# 1. Configuration

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data/LLCP2017.XPT"

TRAIN_PATH = (
    BASE_DIR / "data/diabetes_binary_health_indicators_BRFSS2015.csv"
)

OUTPUT_PATH = BASE_DIR / "data/diabetes_external_2017.csv"

REPORT_DIR = BASE_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL = "Diabetes_binary"

SOURCE_COLUMNS = [
    "DIABETE3",
    "_RFHYPE5",
    "TOLDHI2",
    "_CHOLCH1",
    "_BMI5",
    "SMOKE100",
    "CVDSTRK3",
    "_MICHD",
    "_TOTINDA",
    "_FRTLT1A",
    "_VEGLT1A",
    "_RFDRHV5",
    "HLTHPLN1",
    "MEDCOST",
    "GENHLTH",
    "MENTHLTH",
    "PHYSHLTH",
    "DIFFWALK",
    "SEX",
    "_AGEG5YR",
    "EDUCA",
    "INCOME2"
]


# 2. File validation

for path in [DATA_PATH, TRAIN_PATH]:

    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")


# 3. Load raw dataset

print("\nLoading 2017 BRFSS dataset...", flush=True)

df = pd.read_sas(
    DATA_PATH,
    format="xport",
    encoding="infer"
)

print("\n--- Raw Dataset Summary ---")

print("Raw dataset shape:", df.shape)
print("Raw records:", len(df))
print("Raw columns:", len(df.columns))

if df.empty:
    raise ValueError("Raw dataset is empty.")

missing_columns = [
    column for column in SOURCE_COLUMNS
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing source columns: {missing_columns}"
    )

print("Required source columns validated.")


# 4. Binary mappings

yes_no = {1: 1, 2: 0}
no_yes = {1: 0, 2: 1}


# 5. Convert source variables

# Target definition:
# 1 = reported diabetes
# 0 = no reported diabetes, pregnancy-only diabetes
#     or prediabetes

external = pd.DataFrame({

    "Diabetes_binary": df["DIABETE3"].map({
        1: 1,
        2: 0,
        3: 0,
        4: 0
    }),

    "HighBP": df["_RFHYPE5"].map(no_yes),

    "HighChol": df["TOLDHI2"].map(yes_no),

    "CholCheck": df["_CHOLCH1"].map({
        1: 1,
        2: 0,
        3: 0
    }),

    "BMI": df["_BMI5"].div(100).round(0),

    "Smoker": df["SMOKE100"].map(yes_no),

    "Stroke": df["CVDSTRK3"].map(yes_no),

    "HeartDiseaseorAttack": df["_MICHD"].map(yes_no),

    "PhysActivity": df["_TOTINDA"].map(yes_no),

    "Fruits": df["_FRTLT1A"].map(yes_no),

    "Veggies": df["_VEGLT1A"].map(yes_no),

    "HvyAlcoholConsump": df["_RFDRHV5"].map(no_yes),

    "AnyHealthcare": df["HLTHPLN1"].map(yes_no),

    "NoDocbcCost": df["MEDCOST"].map(yes_no),

    "GenHlth": df["GENHLTH"].where(
        df["GENHLTH"].between(1, 5)
    ),

    "MentHlth": df["MENTHLTH"].replace({88: 0}),

    "PhysHlth": df["PHYSHLTH"].replace({88: 0}),

    "DiffWalk": df["DIFFWALK"].map(yes_no),

    "Sex": df["SEX"].map(yes_no),

    "Age": df["_AGEG5YR"].where(
        df["_AGEG5YR"].between(1, 13)
    ),

    "Education": df["EDUCA"].where(
        df["EDUCA"].between(1, 6)
    ),

    "Income": df["INCOME2"].where(
        df["INCOME2"].between(1, 8)
    )
})


# 6. Validate numerical and ordinal values

# Exclude invalid raw BMI codes before rounding.

valid_raw_bmi = df["_BMI5"].between(1200, 9998)

external["BMI"] = external["BMI"].where(
    valid_raw_bmi
)

feature_ranges = {
    "BMI": (12, 100),
    "MentHlth": (0, 30),
    "PhysHlth": (0, 30),
    "GenHlth": (1, 5),
    "Age": (1, 13),
    "Education": (1, 6),
    "Income": (1, 8)
}

for column, (minimum, maximum) in feature_ranges.items():

    valid = (
        external[column].between(minimum, maximum)
        & (external[column] % 1 == 0)
    )

    external[column] = external[column].where(valid)


# 7. Missing value analysis

missing_counts = external.isna().sum()

missing_report = pd.DataFrame({

    "Feature": missing_counts.index,

    "Missing_or_Invalid": missing_counts.values,

    "Percentage": (
        missing_counts.values / len(external) * 100
    )
})

missing_report = missing_report.sort_values(
    by="Missing_or_Invalid",
    ascending=False
)

print("\n--- Missing or Invalid Values ---")

print(
    missing_report.round(4).to_string(index=False)
)

missing_report_path = (
    REPORT_DIR / "external_missing_values.csv"
)

missing_report.to_csv(
    missing_report_path,
    index=False
)


# 8. Complete-case selection analysis

complete_mask = external.notna().all(axis=1)

retained = external.loc[complete_mask]

excluded = external.loc[~complete_mask]

print("\n--- Record Selection ---")

print("Original records:", len(external))
print("Retained records:", len(retained))
print("Excluded records:", len(excluded))

retention_rate = (
    len(retained) / len(external) * 100
)

print(f"Retention rate: {retention_rate:.2f}%")

selection_results = []

for name, subset in [
    ("Before Cleaning", external),
    ("Retained", retained),
    ("Excluded", excluded)
]:

    known_targets = subset[TARGET_COL].dropna()

    positive_count = int(
        (known_targets == 1).sum()
    )

    negative_count = int(
        (known_targets == 0).sum()
    )

    positive_percentage = (
        positive_count / len(known_targets) * 100
        if len(known_targets) > 0
        else None
    )

    selection_results.append({

        "Group": name,

        "Records": len(subset),

        "Known_Targets": len(known_targets),

        "Missing_Targets": int(
            subset[TARGET_COL].isna().sum()
        ),

        "Negative": negative_count,

        "Positive": positive_count,

        "Positive_Percentage": positive_percentage
    })

selection_report = pd.DataFrame(selection_results)

print("\n--- Selection Bias Analysis ---")

print(
    selection_report.round(4).to_string(index=False)
)

selection_path = (
    REPORT_DIR / "external_selection_analysis.csv"
)

selection_report.to_csv(
    selection_path,
    index=False
)


# 9. Remove incomplete records

external = retained.copy()

if external.empty:
    raise ValueError(
        "No valid records remain after cleaning."
    )


# 10. Verify training dataset compatibility

train_columns = pd.read_csv(
    TRAIN_PATH,
    nrows=0
).columns.tolist()

if set(external.columns) != set(train_columns):

    missing = set(train_columns) - set(external.columns)

    unexpected = set(external.columns) - set(train_columns)

    raise ValueError(
        f"Column mismatch. Missing: {missing}, "
        f"Unexpected: {unexpected}"
    )

external = external[train_columns]

print("\nTraining column compatibility check passed.")


# 11. Final data validation

if external.isna().any().any():
    raise ValueError("Missing values remain.")

if set(external[TARGET_COL].unique()) != {0, 1}:
    raise ValueError("Invalid target classes.")

for column in external.columns:

    if column in feature_ranges:

        minimum, maximum = feature_ranges[column]

        valid = (
            external[column].between(minimum, maximum)
            & (external[column] % 1 == 0)
        )

    else:

        valid = external[column].isin([0, 1])

    if not valid.all():

        raise ValueError(
            f"Invalid values remain in {column}"
        )

print("Final data validation passed.")


# 12. Compare training and external distributions

training = pd.read_csv(
    TRAIN_PATH,
    usecols=train_columns
)

comparison = pd.DataFrame({

    "Feature": train_columns,

    "2015_Min": training.min().values,

    "2015_Max": training.max().values,

    "2015_Mean": training.mean().values,

    "2017_Min": external.min().values,

    "2017_Max": external.max().values,

    "2017_Mean": external.mean().values
})

comparison_path = (
    REPORT_DIR / "external_feature_comparison.csv"
)

comparison.to_csv(
    comparison_path,
    index=False
)

print("\n--- Dataset Comparison ---")

print(comparison.round(4).to_string(index=False))


# 13. Check values outside observed 2015 ranges

range_results = []

for column in train_columns:

    if column == TARGET_COL:
        continue

    minimum = training[column].min()
    maximum = training[column].max()

    outside_range = (
        ~external[column].between(minimum, maximum)
    )

    range_results.append({

        "Feature": column,

        "2015_Min": minimum,

        "2015_Max": maximum,

        "Outside_2015_Range": int(
            outside_range.sum()
        )
    })

range_report = pd.DataFrame(range_results)

print("\n--- External Range Compatibility ---")

print(range_report.to_string(index=False))

range_report.to_csv(
    REPORT_DIR / "external_range_analysis.csv",
    index=False
)

# Valid external values are not removed solely because
# they were not observed in the 2015 dataset.


# 14. Final dataset summary

class_counts = (
    external[TARGET_COL]
    .value_counts()
    .reindex([0, 1], fill_value=0)
)

class_percentages = (
    class_counts / len(external) * 100
)

duplicate_rows = int(
    external.duplicated().sum()
)

duplicate_features = int(
    external.drop(columns=[TARGET_COL])
    .duplicated().sum()
)

print("\n--- Final Dataset Summary ---")

print("Cleaned dataset shape:", external.shape)
print("Removed records:", len(df) - len(external))
print(f"Retention rate: {retention_rate:.2f}%")

print("\nClass distribution:")
print(class_counts)

print("\nClass percentages:")
print(class_percentages.round(4))

print("\nRemaining missing values:", external.isna().sum().sum())

print("Duplicate records:", duplicate_rows)

print("Duplicate feature rows:", duplicate_features)


# 15. Save external validation dataset

external.to_csv(
    OUTPUT_PATH,
    index=False
)

# Verify saved dataset

saved = pd.read_csv(OUTPUT_PATH)

pd.testing.assert_frame_equal(
    external.reset_index(drop=True),
    saved,
    check_dtype=False
)

print("\nDataset saved:", OUTPUT_PATH)
print("Saved dataset verification passed.")


# 16. Save preparation metadata

metadata = {

    "source": "CDC BRFSS 2017",

    "source_url": (
        "https://www.cdc.gov/brfss/annual_data/annual_2017.html"
    ),

    "codebook_url": (
        "https://www.cdc.gov/brfss/annual_data/2017/pdf/"
        "codebook17_llcp-v2-508.pdf"
    ),

    "source_records": len(df),

    "retained_records": len(external),

    "excluded_records": len(df) - len(external),

    "retention_percentage": retention_rate,

    "feature_count": len(external.columns) - 1,

    "target_column": TARGET_COL,

    "target_definition": {
        "0": "No reported diabetes, pregnancy-only diabetes or prediabetes",
        "1": "Reported diabetes"
    },

    "negative_records": int(class_counts.loc[0]),

    "positive_records": int(class_counts.loc[1]),

    "duplicate_records": duplicate_rows,

    "duplicate_feature_rows": duplicate_features,

    "duplicate_removal": False,

    "missing_data_strategy": "Complete-case analysis",

    "survey_weights_used": False,

    "bmi_conversion": "Divide by 100 and round to integer",

    "bmi_raw_range": [1200, 9998],

    "columns": external.columns.tolist()
}

metadata_path = (
    REPORT_DIR / "external_preparation_metadata.json"
)

with open(metadata_path, "w", encoding="utf-8") as file:

    json.dump(metadata, file, indent=4)

print("Metadata saved:", metadata_path)


# 17. Missing value visualization

plot_data = missing_report.sort_values(
    "Missing_or_Invalid"
)

fig, ax = plt.subplots(figsize=(11, 9))

ax.barh(
    plot_data["Feature"],
    plot_data["Percentage"],
    color="steelblue"
)

ax.set_title("2017 BRFSS Missing or Invalid Values")

ax.set_xlabel("Percentage of Raw Records")

ax.set_ylabel("Features")

ax.grid(axis="x", alpha=0.3)

fig.tight_layout()

missing_figure_path = (
    FIGURE_DIR / "external_missing_values.png"
)

fig.savefig(
    missing_figure_path,
    dpi=300,
    bbox_inches="tight"
)

print("Figure saved:", missing_figure_path)

plt.show()
plt.close(fig)


# 18. Record retention visualization

fig, ax = plt.subplots(figsize=(8, 6))

counts = [
    len(external),
    len(df) - len(external)
]

bars = ax.bar(
    ["Retained", "Excluded"],
    counts,
    color=["steelblue", "darkorange"]
)

labels = [
    f"{count:,} ({count / len(df) * 100:.2f}%)"
    for count in counts
]

ax.bar_label(
    bars,
    labels=labels,
    padding=5
)

ax.set_title("2017 BRFSS Record Retention")

ax.set_ylabel("Number of Records")

ax.set_ylim(0, max(counts) * 1.15)

fig.tight_layout()

retention_figure_path = (
    FIGURE_DIR / "external_record_retention.png"
)

fig.savefig(
    retention_figure_path,
    dpi=300,
    bbox_inches="tight"
)

print("Figure saved:", retention_figure_path)

plt.show()
plt.close(fig)


# 19. Class distribution comparison

training_distribution = (
    training[TARGET_COL]
    .value_counts(normalize=True)
    .reindex([0, 1], fill_value=0) * 100
)

distribution = pd.DataFrame({

    "2015": training_distribution.values,

    "2017": class_percentages.values

}, index=["Negative (0)", "Positive (1)"])

ax = distribution.plot(
    kind="bar",
    figsize=(9, 6),
    color=["steelblue", "darkorange"],
    rot=0
)

for container in ax.containers:

    ax.bar_label(
        container,
        fmt="%.2f%%",
        padding=3
    )

ax.set_title("Recorded Diabetes Class Distribution")

ax.set_ylabel("Percentage of Records")

ax.set_ylim(0, 105)

ax.legend(title="Dataset")

fig = ax.get_figure()

fig.tight_layout()

distribution_figure_path = (
    FIGURE_DIR / "external_class_comparison.png"
)

fig.savefig(
    distribution_figure_path,
    dpi=300,
    bbox_inches="tight"
)

print("Figure saved:", distribution_figure_path)

plt.show()
plt.close(fig)


# 20. Scientific limitations

print("\n--- Scientific Limitations ---")

limitations = [

    "The datasets contain self-reported survey information.",

    "Complete-case analysis may introduce selection bias.",

    "Excluded records may differ from retained records.",

    "Identical survey responses may represent different people.",

    "Duplicate records were retained.",

    "Survey weights were not used.",

    "Class percentages are unweighted dataset proportions.",

    "Survey question wording may differ between years.",

    "Fruit and vegetable questionnaire items differ across years.",

    "Column compatibility does not guarantee measurement equivalence.",

    "The 2017 dataset is a later release of the same survey system.",

    "External validation does not establish clinical validity.",

    "The target represents recorded diabetes status, not future onset."

]

for limitation in limitations:

    print(f"- {limitation}")

print("\nExternal data preparation completed successfully.")
