
from pathlib import Path
import json

import pandas as pd
import matplotlib.pyplot as plt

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
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# 1. Configuration

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = (
    BASE_DIR / "data/diabetes_binary_health_indicators_BRFSS2015.csv"
)

REPORT_DIR = BASE_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL = "Diabetes_binary"
RANDOM_STATE = 42

FEATURE_COLS = [
    "HighBP",
    "HighChol",
    "CholCheck",
    "BMI",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "GenHlth",
    "MentHlth",
    "PhysHlth",
    "DiffWalk",
    "Sex",
    "Age",
    "Education",
    "Income"
]

THRESHOLDS = [0.30, 0.40, 0.50, 0.60, 0.70]

F1_TOLERANCE = 0.005


# 2. Load and validate dataset

df = pd.read_csv(DATA_PATH)

required_columns = FEATURE_COLS + [TARGET_COL]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

print("\n--- Missing Values ---")
print(df[required_columns].isnull().sum())

initial_rows = len(df)

df = df.dropna(subset=required_columns).copy()

print(f"\nRemoved rows: {initial_rows - len(df)}")

if set(df[TARGET_COL].unique()) != {0, 1}:
    raise ValueError("Invalid target classes detected.")

df[TARGET_COL] = df[TARGET_COL].astype(int)

feature_ranges = {
    "BMI": (12, 98),
    "MentHlth": (0, 30),
    "PhysHlth": (0, 30),
    "GenHlth": (1, 5),
    "Age": (1, 13),
    "Education": (1, 6),
    "Income": (1, 8)
}

for feature in FEATURE_COLS:

    if feature in feature_ranges:

        minimum, maximum = feature_ranges[feature]

        valid = (
            df[feature].between(minimum, maximum)
            & (df[feature] % 1 == 0)
        )

    else:
        valid = df[feature].isin([0, 1])

    if not valid.all():
        raise ValueError(
            f"Invalid values detected in {feature}"
        )

print("\nData validation completed successfully.")

X = df[FEATURE_COLS]
y = df[TARGET_COL]


# 3. Group-based train-test separation

groups = pd.util.hash_pandas_object(X, index=False)

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

X_train = X.iloc[train_idx]
y_train = y.iloc[train_idx]

groups_train = groups.iloc[train_idx]
groups_test = groups.iloc[test_idx]

if not set(groups_train).isdisjoint(set(groups_test)):
    raise RuntimeError("Train-test group overlap detected.")

print("\n--- Dataset Summary ---")
print(f"Total records: {len(df)}")
print(f"Training records: {len(train_idx)}")
print(f"Reserved test records: {len(test_idx)}")
print(f"Features: {len(FEATURE_COLS)}")

print("Feature-group separation check passed.")


# 4. Cross-validation group checks

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

cv_splits = list(
    cv.split(X_train, y_train, groups_train)
)

for fold, (fold_train, fold_val) in enumerate(cv_splits, 1):

    train_groups = groups_train.iloc[fold_train]
    val_groups = groups_train.iloc[fold_val]

    if not set(train_groups).isdisjoint(set(val_groups)):
        raise RuntimeError(f"Group overlap in fold {fold}")

    print(
        f"Fold {fold}: "
        f"Training={len(fold_train)}, "
        f"Validation={len(fold_val)}"
    )

print("All cross-validation group checks passed.")


# 5. Define models and parameter spaces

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
best_parameters = {}
results = []
search_results = []


# 6. Hyperparameter optimization

for name, config in models.items():

    print(f"\nOptimizing: {name}", flush=True)

    search = RandomizedSearchCV(
        estimator=config["model"],
        param_distributions=config["params"],
        n_iter=10,
        scoring="average_precision",
        cv=cv_splits,
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbose=1,
        error_score="raise",
        refit=True
    )

    search.fit(X_train, y_train)

    best_models[name] = search.best_estimator_
    best_parameters[name] = search.best_params_

    results.append({
        "Model": name,
        "Average_Precision": search.best_score_,
        "AP_STD": search.cv_results_[
            "std_test_score"
        ][search.best_index_]
    })

    search_df = pd.DataFrame(search.cv_results_)
    search_df.insert(0, "Model", name)

    search_results.append(search_df)

    print("Best parameters:", search.best_params_)
    print("Best CV score:", round(search.best_score_, 4))


# 7. Compare optimized models

results_df = pd.DataFrame(results).sort_values(
    by="Average_Precision",
    ascending=False
)

print("\n===== OPTIMIZED MODELS =====")
print(results_df.round(4).to_string(index=False))

best_name = results_df.iloc[0]["Model"]
best_model = best_models[best_name]

print("\nBest candidate:", best_name)

results_path = REPORT_DIR / "optimized_models.csv"

results_df.to_csv(results_path, index=False)

all_search_results = pd.concat(
    search_results,
    ignore_index=True
)

search_path = REPORT_DIR / "hyperparameter_search_results.csv"

all_search_results.to_csv(search_path, index=False)

print(f"\nResults saved: {results_path}")
print(f"Search results saved: {search_path}")


# 8. Generate out-of-fold model scores

probabilities = cross_val_predict(
    best_model,
    X_train,
    y_train,
    cv=cv_splits,
    method="predict_proba",
    n_jobs=1
)[:, 1]


# 9. Threshold comparison

threshold_results = []

for threshold in THRESHOLDS:

    predictions = (probabilities >= threshold).astype(int)

    threshold_results.append({
        "Threshold": threshold,

        "Accuracy": accuracy_score(
            y_train, predictions
        ),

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


# 10. Decision threshold selection

# Prefer higher recall when F1 scores are nearly equivalent.
# This is a retrospective research selection rule,
# not a clinically validated decision threshold.

best_f1 = threshold_df["F1"].max()

best_f1_row = threshold_df.loc[
    threshold_df["F1"].idxmax()
]

eligible_thresholds = threshold_df[
    threshold_df["F1"] >= best_f1 - F1_TOLERANCE
]

selected_row = eligible_thresholds.sort_values(
    by=["Recall", "F1", "Threshold"],
    ascending=[False, False, True]
).iloc[0]

selected_threshold = float(selected_row["Threshold"])

print("\n--- Threshold Selection ---")

print(f"Highest F1: {best_f1:.4f}")

print(
    f"Highest F1 threshold: "
    f"{best_f1_row['Threshold']:.2f}"
)

print(f"F1 tolerance: {F1_TOLERANCE}")

print(f"Selected threshold: {selected_threshold:.2f}")

print(f"Selected precision: {selected_row['Precision']:.4f}")
print(f"Selected recall: {selected_row['Recall']:.4f}")
print(f"Selected F1: {selected_row['F1']:.4f}")

print(
    "Selection rationale: Higher recall among thresholds "
    "with F1 scores close to the maximum."
)

threshold_path = REPORT_DIR / "threshold_comparison.csv"

threshold_df.to_csv(threshold_path, index=False)

print(f"\nThreshold results saved: {threshold_path}")


# 11. Save optimization metadata

metadata = {
    "selected_model": best_name,
    "best_parameters": best_parameters[best_name],
    "all_best_parameters": best_parameters,
    "selection_metric": "average_precision",
    "best_cv_average_precision": float(
        results_df.iloc[0]["Average_Precision"]
    ),
    "selected_threshold": selected_threshold,
    "highest_f1_threshold": float(best_f1_row["Threshold"]),
    "highest_f1": float(best_f1),
    "f1_tolerance": F1_TOLERANCE,
    "threshold_selection_rule": (
        "Highest recall among thresholds within "
        "0.005 of the maximum F1 score"
    ),
    "threshold_rule_retrospective": True,
    "selected_threshold_metrics": {
        "accuracy": float(selected_row["Accuracy"]),
        "precision": float(selected_row["Precision"]),
        "recall": float(selected_row["Recall"]),
        "f1": float(selected_row["F1"])
    },
    "random_state": RANDOM_STATE,
    "cv_folds": 5,
    "search_iterations_per_model": 10,
    "training_records": len(X_train),
    "reserved_test_records": len(test_idx),
    "feature_names": FEATURE_COLS,
    "target_column": TARGET_COL
}

metadata_path = REPORT_DIR / "optimization_metadata.json"

with open(metadata_path, "w", encoding="utf-8") as file:

    json.dump(metadata, file, indent=4)

print(f"Optimization metadata saved: {metadata_path}")


# 12. Threshold visualization

fig, ax = plt.subplots(figsize=(11, 6))

for metric in ["Accuracy", "Precision", "Recall", "F1"]:

    ax.plot(
        threshold_df["Threshold"],
        threshold_df[metric],
        marker="o",
        linewidth=2,
        label=metric
    )

ax.axvline(
    selected_threshold,
    color="black",
    linestyle="--",
    label=f"Selected threshold ({selected_threshold:.2f})"
)

ax.set_title("Decision Threshold Performance Comparison")
ax.set_xlabel("Decision Threshold")
ax.set_ylabel("Cross-Validation Score")

ax.set_xticks(THRESHOLDS)
ax.set_ylim(0, 1.05)

ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()

figure_path = FIGURE_DIR / "threshold_comparison.png"

fig.savefig(
    figure_path,
    dpi=300,
    bbox_inches="tight"
)

print(f"Figure saved: {figure_path}")

plt.show()
plt.close(fig)


# 13. Scientific limitations

print("\n--- Scientific Limitations ---")

limitations = [
    "Optimization uses training-set cross-validation only.",
    "Reserved test records are not used by this script.",
    "Identical feature rows are kept within the same fold.",
    "Randomized search evaluates a limited parameter space.",
    "Hyperparameter and threshold selection reuse CV folds.",
    "Optimization scores may therefore be optimistic.",
    "Threshold comparison is limited to five candidate values.",
    "The F1 tolerance rule was defined retrospectively.",
    "Higher recall may increase false positive classifications.",
    "Model scores are not calibrated clinical probabilities.",
    "The selected threshold is not clinically validated.",
    "Results are intended for research and educational use."
]

for limitation in limitations:
    print(f"- {limitation}")

print("\nModel optimization completed successfully.")
