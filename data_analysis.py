import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Veri setini yükle
df = pd.read_csv("data/VBT_Diyabet_Veriler2.csv")

# Veri setinin ilk 5 satırı
print(df.head())

# Veri setinin boyutu
print("\nDataset Shape:")
print(df.shape)

# Sütunların veri tipleri
print("\nDataset Info:")
print(df.info())

# Temel istatistikler
print("\nStatistical Summary:")
print(df.describe())


# Missing Values Analysis
print("\nMissing Values:")
print(df.isnull().sum())

# Zero Values Analysis
print("\nZero Values:")
print((df == 0).sum())




# Numerical Features
columns = ["Pregnancies", "Glucose", "Insulin", "BMI", "Age"]

# Histogram Plots
plt.figure(figsize=(15, 10))

for i, column in enumerate(columns, 1):
    plt.subplot(2, 3, i)

    sns.histplot(df[column], bins=20, kde=True)

    plt.title(f"{column} Distribution")
    plt.xlabel(column)
    plt.ylabel("Frequency")

plt.tight_layout()
plt.show()




# Correlation Analysis
correlation_df = df.copy()

correlation_df[["Insulin", "BMI"]] = (
    correlation_df[["Insulin", "BMI"]]
    .replace(0, float("nan"))
)

correlation_matrix = correlation_df.corr()

plt.figure(figsize=(10, 7))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    vmin=-1,
    vmax=1
)

plt.title("Correlation Matrix")
plt.tight_layout()

# Outlier Analysis
plt.figure(figsize=(15, 10))

for i, column in enumerate(columns, 1):
    plt.subplot(2, 3, i)

    sns.boxplot(y=correlation_df[column])

    plt.title(f"{column} Boxplot")
    plt.ylabel(column)

plt.tight_layout()
plt.show()

plt.show()



# Class Distribution Analysis
plt.figure(figsize=(7, 5))

sns.countplot(data=df, x="Outcome")

plt.title("Diabetes Class Distribution")
plt.xlabel("Outcome")
plt.ylabel("Count")
plt.xticks([0, 1], ["Negative", "Positive"])

plt.tight_layout()
plt.show()