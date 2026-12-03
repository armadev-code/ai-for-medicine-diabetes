from pathlib import Path
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path("data/VBT_Diyabet_Veriler2.csv")
TARGET_COL = "Outcome"
FEATURE_COLS = ["Pregnancies", "Glucose", "Insulin", "BMI", "Age"]

df = pd.read_csv(DATA_PATH)
df = df.dropna(subset=FEATURE_COLS + [TARGET_COL]).copy()
df[TARGET_COL] = df[TARGET_COL].round().astype(int)

X = df[FEATURE_COLS]
y = df[TARGET_COL]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 1) Baseline: Simple glucose threshold rule
baseline_pred = (X_test["Glucose"] >= 126).astype(int)
baseline_acc = accuracy_score(y_test, baseline_pred)

# 2) Model: Standardized Logistic Regression
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
model.fit(X_train, y_train)

model_pred = model.predict(X_test)
model_prob = model.predict_proba(X_test)[:, 1]
model_acc = accuracy_score(y_test, model_pred)

print(f"Rows used: {len(df)} | Train: {len(X_train)} | Test: {len(X_test)}")
print(f"Baseline Accuracy (Glucose >= 126): {baseline_acc:.4f}")
print(f"Model Accuracy (Logistic Regression): {model_acc:.4f}\n")

print("--- Classification Report (Test Set) ---")
print(classification_report(y_test, model_pred, digits=4))

results = X_test.copy()
results["actual"] = y_test.values
results["prob_1"] = model_prob.round(4)
results["pred"] = model_pred
results["baseline_pred"] = baseline_pred.values
results["correct"] = results["actual"] == results["pred"]

borderline = results[(results["prob_1"] >= 0.40) & (results["prob_1"] <= 0.60)]
print(f"--- Borderline Cases (0.40 <= prob <= 0.60): {len(borderline)} ---")
print(borderline.head(8).to_string(index=False))

errors = results[~results["correct"]]
print(f"\n--- Misclassified Cases: {len(errors)} ---")
print(errors.head(8).to_string(index=False))