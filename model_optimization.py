
from pathlib import Path
import pandas as pd

from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier
)
from sklearn.model_selection import (
    StratifiedGroupKFold,
    RandomizedSearchCV,
    cross_val_predict
)
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score
)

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

assert set(groups_train).isdisjoint(
    set(groups.iloc[test_idx])
)

# Define models and parameter spaces
models = {
    "Histogram Gradient Boosting": {
        "model": HistGradientBoostingClassifier(
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),
        "params": {
            "max_iter": [100, 150, 200],
            "learning_rate": [0.03, 0.05, 0.1],
            "max_leaf_nodes": [15, 31, 63],
            "min_samples_leaf": [20, 50, 100],
            "l2_regularization": [0.0, 0.1, 1.0]
        }
    },

    "Random Forest": {
        "model": RandomForestClassifier(
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),
        "params": {
            "n_estimators": [100, 150, 200],
            "max_depth": [10, 15, 20],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 5, 10],
            "max_features": ["sqrt", "log2"]
        }
    }
}

best_models = {}
results = []

# Hyperparameter optimization
for name, config in models.items():

    print(f"\nOptimizing: {name}", flush=True)

    search = RandomizedSearchCV(
        estimator=config["model"],
        param_distributions=config["params"],
        n_iter=10,
        scoring="average_precision",
        cv=splitter,
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbose=1
    )

    search.fit(
        X_train,
        y_train,
        groups=groups_train
    )

    best_models[name] = search.best_estimator_

    results.append({
        "Model": name,
        "Average_Precision": search.best_score_
    })

    print("Best parameters:", search.best_params_)
    print("Best CV score:", round(search.best_score_, 4))

# Compare optimized models
results_df = pd.DataFrame(results).sort_values(
    by="Average_Precision",
    ascending=False
)

print("\n===== OPTIMIZED MODELS =====")
print(results_df.round(4).to_string(index=False))

# Select candidate model
best_name = results_df.iloc[0]["Model"]
best_model = best_models[best_name]

print("\nBest candidate:", best_name)

# Generate out-of-fold probabilities
probabilities = cross_val_predict(
    best_model,
    X_train,
    y_train,
    groups=groups_train,
    cv=splitter,
    method="predict_proba",
    n_jobs=1
)[:, 1]

# Threshold optimization
threshold_results = []

for threshold in [0.3, 0.4, 0.5, 0.6, 0.7]:

    predictions = (probabilities >= threshold).astype(int)

    threshold_results.append({
        "Threshold": threshold,
        "Precision": precision_score(
            y_train, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_train, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_train, predictions, zero_division=0
        )
    })

threshold_df = pd.DataFrame(threshold_results)

print("\n===== THRESHOLD COMPARISON =====")
print(threshold_df.round(4).to_string(index=False))

best_threshold = threshold_df.loc[
    threshold_df["F1"].idxmax(), "Threshold"
]

print("\nBest F1 threshold:", best_threshold)
