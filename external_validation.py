import joblib
import sklearn
from pathlib import Path
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

TRAIN_PATH = Path("data/diabetes_binary_health_indicators_BRFSS2015.csv")
EXTERNAL_PATH = Path("data/diabetes_external_2017.csv")

TARGET_COL = "Diabetes_binary"
RANDOM_STATE = 42
THRESHOLD = 0.60

# Load datasets
df = pd.read_csv(TRAIN_PATH)
external = pd.read_csv(EXTERNAL_PATH)

X = df.drop(columns=[TARGET_COL])
y = df[TARGET_COL].astype(int)

X_external = external[X.columns]
y_external = external[TARGET_COL].astype(int)

# Reproduce the original train-test split
groups = pd.util.hash_pandas_object(X, index=False)

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

train_idx, test_idx = next(splitter.split(X, y, groups))

X_train = X.iloc[train_idx]
y_train = y.iloc[train_idx]

X_test = X.iloc[test_idx]
y_test = y.iloc[test_idx]

assert set(groups.iloc[train_idx]).isdisjoint(
    set(groups.iloc[test_idx])
)

# Initialize the optimized model
model = HistGradientBoostingClassifier(
    min_samples_leaf=50,
    max_leaf_nodes=31,
    max_iter=200,
    learning_rate=0.1,
    l2_regularization=1.0,
    class_weight="balanced",
    random_state=RANDOM_STATE
)

# Train using only the 2015 training data
model.fit(X_train, y_train)


# Model evaluation function
def evaluate_model(name, X_data, y_data):

    probabilities = model.predict_proba(X_data)[:, 1]
    predictions = (probabilities >= THRESHOLD).astype(int)

    print(f"\n===== {name} =====")
    print("Samples:", len(y_data))
    print("Threshold:", THRESHOLD)

    print(f"Accuracy: {accuracy_score(y_data, predictions):.4f}")
    print(f"Precision: {precision_score(y_data, predictions):.4f}")
    print(f"Recall: {recall_score(y_data, predictions):.4f}")
    print(f"F1 Score: {f1_score(y_data, predictions):.4f}")
    print(f"ROC-AUC: {roc_auc_score(y_data, probabilities):.4f}")
    print(f"Average Precision: {average_precision_score(y_data, probabilities):.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_data, predictions))

    print("\nClassification Report:")
    print(classification_report(y_data, predictions, digits=4))


# Internal validation
evaluate_model("2015 Internal Test", X_test, y_test)

# Temporal external validation
evaluate_model("2017 External Validation", X_external, y_external)


# Create model directory
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Store model and metadata
model_artifact = {
    "model": model,
    "model_name": "Histogram Gradient Boosting",
    "threshold": THRESHOLD,
    "feature_names": X_train.columns.tolist(),
    "target_column": TARGET_COL,
    "training_year": 2015,
    "external_validation_year": 2017,
    "random_state": RANDOM_STATE,
    "sklearn_version": sklearn.__version__
}

# Save trained model
MODEL_PATH = MODEL_DIR / "diabetes_model.joblib"
joblib.dump(model_artifact, MODEL_PATH)

# Verify saved model
loaded_artifact = joblib.load(MODEL_PATH)

original_predictions = model.predict_proba(X_test)
loaded_predictions = loaded_artifact["model"].predict_proba(X_test)

assert (original_predictions == loaded_predictions).all()

print("\nModel saved:", MODEL_PATH)
print("Model verification: Successful")
print("Decision threshold:", loaded_artifact["threshold"])
print("Feature count:", len(loaded_artifact["feature_names"]))