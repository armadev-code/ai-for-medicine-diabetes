import pandas as pd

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