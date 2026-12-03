from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# 1. Configuration

DATA_PATH = Path(
    "data/diabetes_binary_health_indicators_BRFSS2015.csv"
)

TARGET_COL = "Diabetes_binary"


# 2. Load Dataset

df = pd.read_csv(DATA_PATH)

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Info:")
df.info()

print("\nStatistical Summary:")
print(df.describe().T)


# 3. Data Quality Analysis

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

print("\nDuplicate Percentage:")
print(f"{df.duplicated().mean() * 100:.2f}%")

print("\nUnique Value Counts:")
print(df.nunique())


# 4. Feature Groups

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
    column for column in df.columns
    if column != TARGET_COL
    and df[column].nunique() == 2
]


# 5. Numerical Feature Distributions

plt.figure(figsize=(15, 5))

for i, column in enumerate(numerical_columns, 1):

    plt.subplot(1, 3, i)

    sns.histplot(df[column], bins=30)

    plt.title(f"{column} Distribution")
    plt.xlabel(column)
    plt.ylabel("Frequency")

plt.tight_layout()
plt.show()


# 6. Ordinal Feature Distributions

plt.figure(figsize=(12, 8))

for i, column in enumerate(ordinal_columns, 1):

    plt.subplot(2, 2, i)

    sns.countplot(data=df, x=column)

    plt.title(f"{column} Distribution")
    plt.xlabel(column)
    plt.ylabel("Count")

plt.tight_layout()
plt.show()


# 7. Binary Feature Distributions

plt.figure(figsize=(16, 14))

for i, column in enumerate(binary_columns, 1):

    plt.subplot(4, 4, i)

    sns.countplot(data=df, x=column)

    plt.title(column)
    plt.xlabel("Value")
    plt.ylabel("Count")

plt.tight_layout()
plt.show()


# 8. Correlation Analysis

correlation_matrix = df.corr()

plt.figure(figsize=(18, 14))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    vmin=-1,
    vmax=1,
    annot_kws={"size": 8}
)

plt.title("Correlation Matrix")
plt.tight_layout()
plt.show()


# 9. Target Correlation Analysis

target_correlations = (
    correlation_matrix[TARGET_COL]
    .drop(TARGET_COL)
    .sort_values()
)

print("\nTarget Correlations:")
print(target_correlations)

plt.figure(figsize=(10, 9))

target_correlations.plot(
    kind="barh",
    color="steelblue"
)

plt.title("Feature Correlations with Diabetes Status")
plt.xlabel("Pearson Correlation")
plt.ylabel("Features")
plt.axvline(0, color="black")
plt.tight_layout()
plt.show()


# 10. Outlier Analysis

plt.figure(figsize=(12, 5))

for i, column in enumerate(numerical_columns, 1):

    plt.subplot(1, 3, i)

    sns.boxplot(y=df[column])

    plt.title(f"{column} Boxplot")
    plt.ylabel(column)

plt.tight_layout()
plt.show()


# 11. Class Distribution Analysis

print("\nClass Distribution:")
print(df[TARGET_COL].value_counts())

print("\nClass Percentages:")
print(df[TARGET_COL].value_counts(normalize=True) * 100)

plt.figure(figsize=(7, 5))

ax = sns.countplot(data=df, x=TARGET_COL)

for container in ax.containers:
    ax.bar_label(container)

plt.title("Diabetes Class Distribution")
plt.xlabel("Diabetes Status")
plt.ylabel("Count")

plt.xticks(
    [0, 1],
    ["Negative", "Positive"]
)

plt.tight_layout()
plt.show()