
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.model_selection import (
    StratifiedGroupKFold,
    cross_validate,
)
from sklearn.metrics import (
    make_scorer,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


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
    "Income",
]

RANDOM_STATE = 42
SHOW_PLOTS = True


# 2. Load and validate dataset

df = pd.read_csv(DATA_PATH)

required_columns = FEATURE_COLS + [TARGET_COL]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

df = df[required_columns].copy()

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

if set(df[TARGET_COL].unique()) != {0, 1}:
    raise ValueError("Invalid target classes.")

feature_ranges = {
    "BMI": (12, 98),
    "MentHlth": (0, 30),
    "PhysHlth": (0, 30),
    "GenHlth": (1, 5),
    "Age": (1, 13),
    "Education": (1, 6),
    "Income": (1, 8),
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
            f"Invalid values in {feature}"
        )

print("Data validation completed successfully.")

X = df[FEATURE_COLS]
y = df[TARGET_COL].astype(int)


# 3. Group identical feature rows

groups = pd.util.hash_pandas_object(
    X,
    index=False
)


# 4. Separate training and test sets

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE,
)

train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

X_train = X.iloc[train_idx]
y_train = y.iloc[train_idx]

groups_train = groups.iloc[train_idx]
groups_test = groups.iloc[test_idx]

if not set(groups_train).isdisjoint(groups_test):
    raise ValueError("Feature group overlap detected.")

print("\n--- Dataset Summary ---")
print(f"Total records: {len(df)}")
print(f"Training records: {len(train_idx)}")
print(f"Reserved test records: {len(test_idx)}")
print(f"Features: {len(FEATURE_COLS)}")

print("Feature-group separation check passed.")


# 5. Cross-validation configuration

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE,
)

cv_splits = list(
    cv.split(X_train, y_train, groups_train)
)

for fold, (fit_idx, val_idx) in enumerate(cv_splits, 1):

    fit_groups = groups_train.iloc[fit_idx]
    val_groups = groups_train.iloc[val_idx]

    if not set(fit_groups).isdisjoint(val_groups):
        raise ValueError(
            f"Group overlap detected in fold {fold}"
        )

    print(
        f"Fold {fold}: "
        f"Training={len(fit_idx)}, "
        f"Validation={len(val_idx)}"
    )

print("All cross-validation group checks passed.")


# 6. Define models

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


# 7. Cross-validation metrics

scoring = {
    "Accuracy": "accuracy",

    "Precision": make_scorer(
        precision_score,
        zero_division=0
    ),

    "Recall": make_scorer(
        recall_score,
        zero_division=0
    ),

    "F1": make_scorer(
        f1_score,
        zero_division=0
    ),

    "ROC_AUC": "roc_auc",

    "Average_Precision": "average_precision"
}

results = []
fold_results = []


# 8. Evaluate each model

for name, model in models.items():

    print(f"\nEvaluating: {name}", flush=True)

    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv_splits,
        scoring=scoring,
        n_jobs=1,
        error_score="raise",
    )

    result = {"Model": name}

    for metric in scoring:

        values = scores[f"test_{metric}"]

        if not np.isfinite(values).all():
            raise ValueError(
                f"Invalid scores for {name}: {metric}"
            )

        result[metric] = values.mean()
        result[f"{metric}_STD"] = values.std()

    result["Mean_Fit_Time"] = scores["fit_time"].mean()

    results.append(result)

    for fold in range(len(cv_splits)):

        fold_result = {
            "Model": name,
            "Fold": fold + 1,
        }

        for metric in scoring:

            fold_result[metric] = (
                scores[f"test_{metric}"][fold]
            )

        fold_results.append(fold_result)

    print(
        f"Mean ROC-AUC: {result['ROC_AUC']:.4f}"
    )

    print(
        f"Mean Average Precision: "
        f"{result['Average_Precision']:.4f}"
    )


# 9. Compare results

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Average_Precision",
    ascending=False
).reset_index(drop=True)

fold_results_df = pd.DataFrame(fold_results)

display_columns = [
    "Model",
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "ROC_AUC",
    "Average_Precision",
    "ROC_AUC_STD",
    "Average_Precision_STD",
]

print("\n===== MODEL COMPARISON =====")

print(
    results_df[display_columns]
    .round(4)
    .to_string(index=False)
)

print("\n--- Highest Mean Average Precision ---")
print(results_df.iloc[0]["Model"])


# 10. Save evaluation results

results_path = REPORT_DIR / "model_comparison.csv"

fold_results_path = (
    REPORT_DIR / "model_comparison_folds.csv"
)

results_df.to_csv(
    results_path,
    index=False
)

fold_results_df.to_csv(
    fold_results_path,
    index=False
)

print(f"\nResults saved: {results_path}")
print(f"Fold results saved: {fold_results_path}")


# 11. Model comparison visualization

plot_data = results_df.sort_values(
    "Average_Precision"
)

fig, ax = plt.subplots(figsize=(12, 7))

plot_data.set_index("Model")[
    ["ROC_AUC", "Average_Precision"]
].plot(
    kind="barh",
    ax=ax,
    color=["steelblue", "darkorange"]
)

ax.set_title("Cross-Validation Model Comparison")
ax.set_xlabel("Mean Cross-Validation Score")
ax.set_ylabel("Model")
ax.set_xlim(0, 1)

for container in ax.containers:

    ax.bar_label(
        container,
        fmt="%.3f",
        padding=3
    )

ax.legend(loc="lower right")
ax.grid(axis="x", alpha=0.3)

plt.tight_layout()

figure_path = FIGURE_DIR / "model_comparison.png"

plt.savefig(
    figure_path,
    dpi=200,
    bbox_inches="tight"
)

if SHOW_PLOTS:
    plt.show()

plt.close()

print(f"Figure saved: {figure_path}")


# 12. Scientific limitations

print("\n--- Scientific Limitations ---")

print(
    "- Model comparison uses training-set cross-validation only."
)

print(
    "- Reserved test records are not used for model comparison."
)

print(
    "- Classification metrics use each model's default decision rule."
)

print(
    "- Average Precision is used for model ranking due to class imbalance."
)

print(
    "- Fold standard deviations are descriptive, not confidence intervals."
)

print(
    "- Model scores are not calibrated clinical probabilities."
)

print(
    "- Cross-validation does not establish clinical validity."
)

print("\nModel comparison completed successfully.")
