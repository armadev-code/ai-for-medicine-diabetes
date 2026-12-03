
from pathlib import Path
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier
)
from sklearn.model_selection import (
    StratifiedGroupKFold,
    cross_validate
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

DATA_PATH = Path("data/diabetes_binary_health_indicators_BRFSS2015.csv")
TARGET_COL = "Diabetes_binary"
RANDOM_STATE = 42

# Load dataset
df = pd.read_csv(DATA_PATH).dropna()

X = df.drop(columns=[TARGET_COL])
y = df[TARGET_COL].astype(int)

# Group identical feature rows
groups = pd.util.hash_pandas_object(X, index=False)

# Separate training and test sets
splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

train_idx, test_idx = next(splitter.split(X, y, groups))

X_train = X.iloc[train_idx]
y_train = y.iloc[train_idx]
groups_train = groups.iloc[train_idx]

# Check group separation
assert set(groups_train).isdisjoint(
    set(groups.iloc[test_idx])
)

# Define models
models = {
    "Dummy Classifier": DummyClassifier(
        strategy="most_frequent"
    ),

    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE
        )
    ),

    "Balanced Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        )
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=10,
        class_weight="balanced",
        random_state=RANDOM_STATE
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "Histogram Gradient Boosting": HistGradientBoostingClassifier(
        max_iter=100,
        class_weight="balanced",
        random_state=RANDOM_STATE
    )
}

# Cross-validation metrics
scoring = {
    "Accuracy": "accuracy",
    "Precision": "precision",
    "Recall": "recall",
    "F1": "f1",
    "ROC_AUC": "roc_auc",
    "Average_Precision": "average_precision"
}

results = []

# Evaluate each model
for name, model in models.items():

    print(f"\nEvaluating: {name}", flush=True)

    scores = cross_validate(
        model,
        X_train,
        y_train,
        groups=groups_train,
        cv=splitter,
        scoring=scoring,
        n_jobs=1
    )

    result = {"Model": name}

    for metric in scoring:
        result[metric] = scores[f"test_{metric}"].mean()

    result["ROC_AUC_STD"] = scores["test_ROC_AUC"].std()
    result["AP_STD"] = scores["test_Average_Precision"].std()

    results.append(result)

# Compare results
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Average_Precision",
    ascending=False
)

print("\n===== MODEL COMPARISON =====")
print(results_df.round(4).to_string(index=False))
