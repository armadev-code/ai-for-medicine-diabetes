from pathlib import Path
import pandas as pd

DATA_PATH = Path("data/LLCP2017.XPT")
TRAIN_PATH = Path("data/diabetes_binary_health_indicators_BRFSS2015.csv")
OUTPUT_PATH = Path("data/diabetes_external_2017.csv")

df = pd.read_sas(DATA_PATH, format="xport", encoding="infer")

# Binary variable mappings
yes_no = {1: 1, 2: 0}
no_yes = {1: 0, 2: 1}

# Convert variables to the training dataset format
external = pd.DataFrame({
    "Diabetes_binary": df["DIABETE3"].map({1: 1, 2: 0, 3: 0, 4: 0}),
    "HighBP": df["_RFHYPE5"].map(no_yes),
    "HighChol": df["TOLDHI2"].map(yes_no),
    "CholCheck": df["_CHOLCH1"].map({1: 1, 2: 0, 3: 0}),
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
    "GenHlth": df["GENHLTH"].where(df["GENHLTH"].between(1, 5)),
    "MentHlth": df["MENTHLTH"].replace({88: 0}),
    "PhysHlth": df["PHYSHLTH"].replace({88: 0}),
    "DiffWalk": df["DIFFWALK"].map(yes_no),
    "Sex": df["SEX"].map(yes_no),
    "Age": df["_AGEG5YR"].where(df["_AGEG5YR"].between(1, 13)),
    "Education": df["EDUCA"].where(df["EDUCA"].between(1, 6)),
    "Income": df["INCOME2"].where(df["INCOME2"].between(1, 8))
})

# Remove invalid health-day values
for column in ["MentHlth", "PhysHlth"]:
    external[column] = external[column].where(
        external[column].between(0, 30)
    )

# Check missing values before cleaning
print("Raw dataset shape:", df.shape)
print("\nMissing or invalid values:")
print(external.isna().sum())

# Remove incomplete records
external = external.dropna().copy()

# Verify column compatibility
train_columns = pd.read_csv(TRAIN_PATH, nrows=0).columns.tolist()

assert set(external.columns) == set(train_columns)

external = external[train_columns]

# Display final dataset information
print("\nCleaned dataset shape:", external.shape)
print("Removed records:", len(df) - len(external))
print("Retention rate:", round(len(external) / len(df) * 100, 2), "%")

print("\nClass distribution:")
print(external["Diabetes_binary"].value_counts())

print("\nClass percentages:")
print(external["Diabetes_binary"].value_counts(normalize=True) * 100)

print("\nRemaining missing values:", external.isna().sum().sum())

print("\nDuplicate records:", external.duplicated().sum())

print("\nFirst 5 rows:")
print(external.head())

# Save external validation dataset
external.to_csv(OUTPUT_PATH, index=False)

print("\nDataset saved:", OUTPUT_PATH)