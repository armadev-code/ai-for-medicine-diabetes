
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# 1. Configuration

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = (
    BASE_DIR / "data/diabetes_binary_health_indicators_BRFSS2015.csv"
)

FIGURE_DIR = BASE_DIR / "reports/figures/eda"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL = "Diabetes_binary"

SHOW_PLOTS = True

sns.set_theme(style="whitegrid")

numerical_columns = [
    "BMI",
    "MentHlth",
    "PhysHlth",
]

ordinal_columns = [
    "GenHlth",
    "Age",
    "Education",
    "Income",
]

binary_columns = [
    "HighBP",
    "HighChol",
    "CholCheck",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "DiffWalk",
    "Sex",
]

FEATURE_COLS = (
    numerical_columns
    + ordinal_columns
    + binary_columns
)

required_columns = FEATURE_COLS + [TARGET_COL]


# 2. Figure Saving Function

def save_figure(filename):

    plt.tight_layout()

    output_path = FIGURE_DIR / filename

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    print(f"Figure saved: {output_path}")

    if SHOW_PLOTS:
        plt.show()

    plt.close()


# 3. Load Dataset

df = pd.read_csv(DATA_PATH)

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

df = df[required_columns].copy()

print("\n--- First 5 Rows ---")
print(df.head())

print("\n--- Dataset Shape ---")
print(df.shape)

print("\n--- Dataset Info ---")
df.info()

print("\n--- Statistical Summary ---")
print(df.describe().T)


# 4. Data Quality Analysis

print("\n--- Missing Values ---")
print(df.isnull().sum())

print("\n--- Duplicate Rows ---")
print(df.duplicated().sum())

print("\n--- Duplicate Percentage ---")
print(f"{df.duplicated().mean() * 100:.2f}%")

print("\n--- Duplicate Feature Rows ---")
print(df.duplicated(subset=FEATURE_COLS).sum())

print("\n--- Unique Value Counts ---")
print(df.nunique())

if df.isnull().any().any():
    raise ValueError("Missing values detected.")

for column in required_columns:

    if not pd.api.types.is_numeric_dtype(df[column]):
        raise ValueError(
            f"Non-numeric column: {column}"
        )

    if not np.isfinite(df[column]).all():
        raise ValueError(
            f"Non-finite values in {column}"
        )


# 5. Feature Value Validation

feature_ranges = {
    "BMI": (12, 98),
    "MentHlth": (0, 30),
    "PhysHlth": (0, 30),
    "GenHlth": (1, 5),
    "Age": (1, 13),
    "Education": (1, 6),
    "Income": (1, 8),
}

for feature, limits in feature_ranges.items():

    minimum, maximum = limits

    valid = (
        df[feature].between(minimum, maximum)
        & (df[feature] % 1 == 0)
    )

    if not valid.all():
        raise ValueError(
            f"Invalid values detected in {feature}"
        )

for feature in binary_columns:

    if not df[feature].isin([0, 1]).all():
        raise ValueError(
            f"Invalid binary values in {feature}"
        )

if set(df[TARGET_COL].unique()) != {0, 1}:
    raise ValueError("Invalid target classes.")

print("\nData validation completed successfully.")


# 6. Numerical Feature Distributions

plt.figure(figsize=(15, 5))

for i, column in enumerate(numerical_columns, 1):

    plt.subplot(1, 3, i)

    sns.histplot(
        df[column],
        discrete=True
    )

    plt.title(f"{column} Distribution")
    plt.xlabel(column)
    plt.ylabel("Frequency")

save_figure("numerical_distributions.png")


# 7. Ordinal Feature Distributions

plt.figure(figsize=(14, 9))

for i, column in enumerate(ordinal_columns, 1):

    plt.subplot(2, 2, i)

    sns.countplot(data=df, x=column)

    plt.title(f"{column} Distribution")
    plt.xlabel(column)
    plt.ylabel("Count")

save_figure("ordinal_distributions.png")


# 8. Binary Feature Distributions

fig, axes = plt.subplots(
    4, 4,
    figsize=(18, 14)
)

axes = axes.flatten()

for i, column in enumerate(binary_columns):

    counts = (
        df[column]
        .value_counts()
        .reindex([0, 1], fill_value=0)
    )

    bars = axes[i].bar(
        ["0", "1"],
        counts.values,
        color="steelblue"
    )

    axes[i].bar_label(bars, padding=3)
    axes[i].set_title(column)
    axes[i].set_ylabel("Count")
    axes[i].margins(y=0.15)

for i in range(len(binary_columns), len(axes)):
    axes[i].set_visible(False)

save_figure("binary_distributions.png")

# 9. Pearson Correlation Analysis

pearson_matrix = df.corr(method="pearson")

plt.figure(figsize=(18, 14))

sns.heatmap(
    pearson_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    vmin=-1,
    vmax=1,
    annot_kws={"size": 8}
)

plt.title("Pearson Correlation Matrix")

save_figure("pearson_correlation_matrix.png")


# 10. Spearman Correlation Analysis

spearman_matrix = df.corr(method="spearman")

plt.figure(figsize=(18, 14))

sns.heatmap(
    spearman_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    vmin=-1,
    vmax=1,
    annot_kws={"size": 8}
)

plt.title("Spearman Correlation Matrix")

save_figure("spearman_correlation_matrix.png")


# 11. Target Correlation Comparison

target_correlations = pd.DataFrame({
    "Pearson": pearson_matrix[TARGET_COL],
    "Spearman": spearman_matrix[TARGET_COL]
})

target_correlations = (
    target_correlations
    .drop(TARGET_COL)
    .sort_values("Pearson")
)

print("\n--- Target Correlations ---")
print(target_correlations.round(4))

target_correlations.plot(
    kind="barh",
    figsize=(12, 10),
    color=["steelblue", "darkorange"]
)

plt.title(
    "Feature Correlations with Recorded Diabetes Status"
)

plt.xlabel("Correlation Coefficient")
plt.ylabel("Features")
plt.axvline(0, color="black")

save_figure("target_correlation_comparison.png")


# 12. Numerical Feature Boxplots

plt.figure(figsize=(12, 5))

for i, column in enumerate(numerical_columns, 1):

    plt.subplot(1, 3, i)

    sns.boxplot(y=df[column])

    plt.title(f"{column} Boxplot")
    plt.ylabel(column)

save_figure("numerical_boxplots.png")

print("\n--- Numerical Feature Ranges ---")
print(df[numerical_columns].agg(["min", "max"]))


# 13. Class Distribution Analysis

class_counts = (
    df[TARGET_COL]
    .value_counts()
    .reindex([0, 1], fill_value=0)
)

class_percentages = (
    class_counts / len(df) * 100
)

print("\n--- Class Distribution ---")
print(class_counts)

print("\n--- Class Percentages ---")
print(class_percentages.round(4))

fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(
    ["Negative (0)", "Positive (1)"],
    class_counts.values,
    color=["steelblue", "darkorange"]
)

labels = [
    f"{count:,} ({percentage:.2f}%)"
    for count, percentage in zip(
        class_counts.values,
        class_percentages.values
    )
]

ax.bar_label(bars, labels=labels, padding=5)
ax.margins(y=0.15)

plt.title("Recorded Diabetes Class Distribution")
plt.xlabel("Recorded Class")
plt.ylabel("Count")

save_figure("class_distribution.png")

# 14. Scientific Limitations

print("\n--- Scientific Limitations ---")

print(
    "- Correlation does not establish causality."
)

print(
    "- Pearson measures linear association."
)

print(
    "- Spearman measures rank-based association."
)

print(
    "- Boxplot outliers are not necessarily invalid records."
)

print(
    "- Identical survey responses may represent different people."
)

print(
    "- Duplicate rows were retained."
)

print(
    "- The dataset contains self-reported survey information."
)

print(
    "- Class percentages are unweighted dataset proportions."
)

print(
    "- Exploratory analysis includes the full 2015 dataset."
)

print(
    "- The analysis includes records used in internal testing."
)

print(
    "- These results do not establish clinical validity."
)

print("\nData analysis completed successfully.")
print(f"Figures directory: {FIGURE_DIR}")
