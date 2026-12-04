from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    brier_score_loss
)


# 1. Configuration

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models/diabetes_model.joblib"

DATA_PATH = (
    BASE_DIR / "data/diabetes_binary_health_indicators_BRFSS2015.csv"
)

EXTERNAL_PATH = (
    BASE_DIR / "data/diabetes_external_2017.csv"
)

REPORT_DIR = BASE_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures" / "fairness"

RANDOM_STATE = 42
MIN_GROUP_SIZE = 100
MIN_CLASS_SIZE = 30
SHOW_PLOTS = True

REPORT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# 2. Demographic group definitions

DEMOGRAPHIC_GROUPS = {
    "Sex": {
        0: "Female",
        1: "Male"
    },

    "Age": {
        1: "18-24",
        2: "25-29",
        3: "30-34",
        4: "35-39",
        5: "40-44",
        6: "45-49",
        7: "50-54",
        8: "55-59",
        9: "60-64",
        10: "65-69",
        11: "70-74",
        12: "75-79",
        13: "80+"
    },

    "Education": {
        1: "Never attended / Kindergarten",
        2: "Grades 1-8",
        3: "Grades 9-11",
        4: "High School Graduate",
        5: "Some College",
        6: "College Graduate"
    },

    "Income": {
        1: "< $10,000",
        2: "$10,000-$14,999",
        3: "$15,000-$19,999",
        4: "$20,000-$24,999",
        5: "$25,000-$34,999",
        6: "$35,000-$49,999",
        7: "$50,000-$74,999",
        8: "$75,000+"
    }
}


# 3. Validate required files

for path in [MODEL_PATH, DATA_PATH, EXTERNAL_PATH]:

    if not path.is_file():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )


# 4. Load model

artifact = joblib.load(MODEL_PATH)

required_keys = {
    "model",
    "model_name",
    "feature_names",
    "target_column",
    "threshold",
    "random_state"
}

missing_keys = required_keys - set(artifact)

if missing_keys:
    raise ValueError(
        f"Missing model metadata: {missing_keys}"
    )

model = artifact["model"]
feature_names = list(artifact["feature_names"])
target_col = artifact["target_column"]
threshold = float(artifact["threshold"])

if not 0 < threshold < 1:
    raise ValueError("Invalid threshold.")

if list(model.classes_) != [0, 1]:
    raise ValueError("Unexpected model classes.")

if list(model.feature_names_in_) != feature_names:
    raise ValueError("Model feature mismatch.")

if artifact["random_state"] != RANDOM_STATE:
    raise ValueError("Random state mismatch.")

print("\n--- Model Information ---")
print("Model:", artifact["model_name"])
print("Threshold:", threshold)
print("Features:", len(feature_names))


# 5. Dataset validation

def load_dataset(path, name):

    df = pd.read_csv(path)

    required_columns = feature_names + [target_col]

    missing_columns = (
        set(required_columns) - set(df.columns)
    )

    if missing_columns:
        raise ValueError(
            f"{name}: Missing columns: {missing_columns}"
        )

    df = df[required_columns].copy()

    if df.empty:
        raise ValueError(f"{name}: Empty dataset.")

    if df.isna().any().any():
        raise ValueError(
            f"{name}: Missing values detected."
        )

    if not np.isfinite(
        df.to_numpy(dtype=float)
    ).all():
        raise ValueError(
            f"{name}: Invalid numeric values."
        )

    if set(df[target_col].unique()) != {0, 1}:
        raise ValueError(
            f"{name}: Invalid target values."
        )

    for feature, labels in DEMOGRAPHIC_GROUPS.items():

        if not df[feature].isin(labels.keys()).all():
            raise ValueError(
                f"{name}: Invalid values in {feature}"
            )

    print(f"\n--- {name} ---")
    print("Records:", len(df))
    print("Dataset validation passed.")

    return df


df = load_dataset(DATA_PATH, "2015 BRFSS")

external = load_dataset(
    EXTERNAL_PATH,
    "2017 BRFSS"
)


# 6. Reproduce original test split

X = df[feature_names]
y = df[target_col].astype(int)

groups = pd.util.hash_pandas_object(
    X,
    index=False
)

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

if not set(groups.iloc[train_idx]).isdisjoint(
    set(groups.iloc[test_idx])
):
    raise ValueError("Feature-group overlap detected.")

internal_test = df.iloc[test_idx].copy()

print("\n--- Dataset Separation ---")
print("Training records:", len(train_idx))
print("Internal test records:", len(internal_test))
print("External records:", len(external))
print("Feature-group separation check passed.")


# 7. Generate predictions

def prepare_predictions(dataset):

    results = dataset.copy()

    scores = model.predict_proba(
        results[feature_names]
    )[:, 1]

    if not np.isfinite(scores).all():
        raise ValueError("Invalid model scores.")

    if not ((scores >= 0) & (scores <= 1)).all():
        raise ValueError("Scores outside valid range.")

    results["model_score"] = scores

    results["prediction"] = (
        scores >= threshold
    ).astype(int)

    results["actual"] = (
        results[target_col].astype(int)
    )

    return results


internal_results = prepare_predictions(
    internal_test
)

external_results = prepare_predictions(
    external
)


# 8. Safe division

def safe_divide(numerator, denominator):

    if denominator == 0:
        return np.nan

    return numerator / denominator


# 9. Calculate subgroup metrics

def calculate_metrics(data):

    actual = data["actual"]
    predicted = data["prediction"]
    scores = data["model_score"]

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    ).ravel()

    positive_count = int(tp + fn)
    negative_count = int(tn + fp)

    sufficient_support = (
        len(data) >= MIN_GROUP_SIZE
        and positive_count >= MIN_CLASS_SIZE
        and negative_count >= MIN_CLASS_SIZE
    )

    if actual.nunique() == 2:

        roc_auc = roc_auc_score(
            actual,
            scores
        )

        average_precision = average_precision_score(
            actual,
            scores
        )

        balanced_accuracy = balanced_accuracy_score(
            actual,
            predicted
        )

    else:

        roc_auc = np.nan
        average_precision = np.nan
        balanced_accuracy = np.nan

    return {
        "Records": len(data),

        "Positive_Records": positive_count,

        "Negative_Records": negative_count,

        "Positive_Prevalence": actual.mean(),

        "Predicted_Positive_Rate": predicted.mean(),

        "Accuracy": accuracy_score(
            actual,
            predicted
        ),

        "Balanced_Accuracy": balanced_accuracy,

        "Precision": safe_divide(
            tp,
            tp + fp
        ),

        "Recall": safe_divide(
            tp,
            tp + fn
        ),

        "Specificity": safe_divide(
            tn,
            tn + fp
        ),

        "F1": safe_divide(
            2 * tp,
            2 * tp + fp + fn
        ),

        "ROC_AUC": roc_auc,

        "Average_Precision": average_precision,

        "Brier_Score": brier_score_loss(
            actual,
            scores
        ),

        "Mean_Model_Score": scores.mean(),

        "False_Positive_Rate": safe_divide(
            fp,
            fp + tn
        ),

        "False_Negative_Rate": safe_divide(
            fn,
            fn + tp
        ),

        "True_Negatives": int(tn),

        "False_Positives": int(fp),

        "False_Negatives": int(fn),

        "True_Positives": int(tp),

        "Sufficient_Support": sufficient_support
    }


# 10. Evaluate demographic groups

def analyze_groups(dataset, dataset_name):

    results = []

    for feature, labels in DEMOGRAPHIC_GROUPS.items():

        print(
            f"\nAnalyzing {dataset_name}: {feature}"
        )

        for code, label in labels.items():

            group = dataset[
                dataset[feature] == code
            ]

            if group.empty:
                print(f"No records: {label}")
                continue

            metrics = calculate_metrics(group)

            result = {
                "Dataset": dataset_name,
                "Demographic": feature,
                "Group_Code": code,
                "Group": label
            }

            result.update(metrics)

            results.append(result)

    return pd.DataFrame(results)


internal_metrics = analyze_groups(
    internal_results,
    "2015 Internal"
)

external_metrics = analyze_groups(
    external_results,
    "2017 External"
)

all_metrics = pd.concat(
    [internal_metrics, external_metrics],
    ignore_index=True
)


# 11. Save subgroup reports

internal_metrics.to_csv(
    REPORT_DIR / "fairness_internal_2015.csv",
    index=False
)

external_metrics.to_csv(
    REPORT_DIR / "fairness_external_2017.csv",
    index=False
)

all_metrics.to_csv(
    REPORT_DIR / "fairness_all_groups.csv",
    index=False
)

display_columns = [
    "Demographic",
    "Group",
    "Records",
    "Positive_Prevalence",
    "Precision",
    "Recall",
    "Specificity",
    "F1",
    "ROC_AUC",
    "False_Positive_Rate",
    "False_Negative_Rate",
    "Sufficient_Support"
]

print("\n===== INTERNAL DEMOGRAPHIC RESULTS =====")

print(
    internal_metrics[display_columns]
    .round(4)
    .to_string(index=False)
)

print("\n===== EXTERNAL DEMOGRAPHIC RESULTS =====")

print(
    external_metrics[display_columns]
    .round(4)
    .to_string(index=False)
)


# 12. Calculate performance disparities

DISPARITY_METRICS = [
    "Accuracy",
    "Balanced_Accuracy",
    "Precision",
    "Recall",
    "Specificity",
    "F1",
    "ROC_AUC",
    "Average_Precision",
    "False_Positive_Rate",
    "False_Negative_Rate",
    "Predicted_Positive_Rate"
]

disparity_results = []

for (dataset_name, demographic), group in (
    all_metrics.groupby(["Dataset", "Demographic"])
):

    eligible = group[
        group["Sufficient_Support"]
    ]

    for metric in DISPARITY_METRICS:

        valid = eligible.dropna(
            subset=[metric]
        )

        if len(valid) < 2:
            continue

        minimum = valid.loc[
            valid[metric].idxmin()
        ]

        maximum = valid.loc[
            valid[metric].idxmax()
        ]

        disparity_results.append({
            "Dataset": dataset_name,

            "Demographic": demographic,

            "Metric": metric,

            "Eligible_Groups": len(valid),

            "Minimum_Group": minimum["Group"],

            "Minimum_Value": minimum[metric],

            "Maximum_Group": maximum["Group"],

            "Maximum_Value": maximum[metric],

            "Absolute_Gap": (
                maximum[metric] - minimum[metric]
            )
        })


disparities = pd.DataFrame(
    disparity_results
)

disparities.to_csv(
    REPORT_DIR / "fairness_disparities.csv",
    index=False
)

print("\n===== PERFORMANCE DISPARITIES =====")

print(
    disparities.round(4).to_string(index=False)
)


# 13. Compare demographic performance across years

comparison = internal_metrics.merge(
    external_metrics,

    on=[
        "Demographic",
        "Group_Code",
        "Group"
    ],

    suffixes=("_2015", "_2017")
)

for metric in DISPARITY_METRICS:

    comparison[f"{metric}_Difference"] = (
        comparison[f"{metric}_2017"]
        - comparison[f"{metric}_2015"]
    )

comparison.to_csv(
    REPORT_DIR / "fairness_temporal_comparison.csv",
    index=False
)


# 14. Figure saving helper

def save_figure(filename):

    path = FIGURE_DIR / filename

    plt.tight_layout()

    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    print("Figure saved:", path)

    if SHOW_PLOTS:
        plt.show()

    plt.close()


# 15. Demographic performance visualizations

PLOT_METRICS = [
    "ROC_AUC",
    "Recall",
    "Precision",
    "False_Positive_Rate",
    "False_Negative_Rate"
]

for demographic in DEMOGRAPHIC_GROUPS:

    subset = comparison[
        comparison["Demographic"] == demographic
    ].copy()

    subset = subset.sort_values("Group_Code")

    subset = subset[
        subset["Sufficient_Support_2015"]
        & subset["Sufficient_Support_2017"]
    ]

    if subset.empty:
        continue

    for metric in PLOT_METRICS:

        plot_data = subset.set_index("Group")[
            [
                f"{metric}_2015",
                f"{metric}_2017"
            ]
        ].rename(columns={
            f"{metric}_2015": "2015 Internal",
            f"{metric}_2017": "2017 External"
        })

        plot_data.plot(
            kind="barh",
            figsize=(
                12,
                max(5, len(plot_data) * 0.65)
            ),
            width=0.8,
            color=["steelblue", "darkorange"]
        )

        plt.title(
            f"{metric.replace('_', ' ')} by {demographic}"
        )

        plt.xlabel(
            metric.replace("_", " ")
        )

        plt.ylabel(demographic)
        plt.xlim(0, 1)
        plt.grid(axis="x", alpha=0.3)

        save_figure(
            f"{demographic.lower()}_{metric.lower()}.png"
        )


# 16. Performance disparity heatmaps

for dataset_name in all_metrics["Dataset"].unique():

    subset = disparities[
        disparities["Dataset"] == dataset_name
    ]

    heatmap_data = subset.pivot(
        index="Demographic",
        columns="Metric",
        values="Absolute_Gap"
    )

    if heatmap_data.empty:
        continue

    fig, ax = plt.subplots(figsize=(16, 5))

    matrix = heatmap_data.to_numpy(
        dtype=float
    )

    image = ax.imshow(
        matrix,
        cmap="YlOrRd",
        vmin=0,
        vmax=1,
        aspect="auto"
    )

    ax.set_xticks(
        range(len(heatmap_data.columns))
    )

    ax.set_xticklabels(
        heatmap_data.columns,
        rotation=45,
        ha="right"
    )

    ax.set_yticks(
        range(len(heatmap_data.index))
    )

    ax.set_yticklabels(
        heatmap_data.index
    )

    for i in range(matrix.shape[0]):

        for j in range(matrix.shape[1]):

            value = matrix[i, j]

            label = (
                f"{value:.3f}"
                if np.isfinite(value)
                else "N/A"
            )

            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center"
            )

    fig.colorbar(
        image,
        ax=ax,
        label="Maximum - Minimum"
    )

    ax.set_title(
        f"Demographic Performance Gaps - {dataset_name}"
    )

    filename = (
        dataset_name.lower()
        .replace(" ", "_")
    )

    save_figure(
        f"disparity_heatmap_{filename}.png"
    )


# 17. Low-support group analysis

low_support = all_metrics[
    ~all_metrics["Sufficient_Support"]
]

print("\n--- Low-Support Groups ---")

if low_support.empty:

    print("All evaluated groups meet support criteria.")

else:

    print(
        low_support[
            [
                "Dataset",
                "Demographic",
                "Group",
                "Records",
                "Positive_Records",
                "Negative_Records"
            ]
        ].to_string(index=False)
    )

low_support.to_csv(
    REPORT_DIR / "fairness_low_support_groups.csv",
    index=False
)


# 18. Overall evaluation metrics

overall_results = []

for dataset_name, dataset in [
    ("2015 Internal", internal_results),
    ("2017 External", external_results)
]:

    result = {
        "Dataset": dataset_name
    }

    result.update(
        calculate_metrics(dataset)
    )

    overall_results.append(result)

pd.DataFrame(overall_results).to_csv(
    REPORT_DIR / "fairness_overall_metrics.csv",
    index=False
)


# 19. Scientific limitations

limitations = [
    "The analysis evaluates descriptive subgroup performance.",

    "Performance disparities do not independently establish discrimination.",

    "Similar subgroup metrics do not establish fairness.",

    "Subgroup prevalence differences may affect precision and other metrics.",

    "Small subgroup sizes may produce unstable estimates.",

    "Minimum support criteria are heuristic rather than statistical guarantees.",

    "Reported metrics are point estimates without confidence intervals.",

    "Intersectional demographic groups were not evaluated.",

    "Survey weights were not used.",

    "The datasets contain self-reported survey information.",

    "The datasets represent adult US survey respondents.",

    "The Sex variable uses the original survey's binary coding.",

    "External data uses complete-case analysis.",

    "Model scores are not calibrated clinical probabilities.",

    "The same decision threshold is applied to all groups.",

    "No subgroup-specific threshold optimization was performed.",

    "Internal and external results were previously inspected.",

    "The analysis does not establish clinical validity.",

    "Results are intended for research and educational use only."
]


# 20. Save analysis metadata

metadata = {
    "model_name": artifact["model_name"],

    "decision_threshold": threshold,

    "random_state": RANDOM_STATE,

    "internal_records": len(internal_results),

    "external_records": len(external_results),

    "demographic_features": list(
        DEMOGRAPHIC_GROUPS.keys()
    ),

    "minimum_group_size": MIN_GROUP_SIZE,

    "minimum_class_size": MIN_CLASS_SIZE,

    "evaluated_group_rows": len(all_metrics),

    "low_support_group_rows": len(low_support),

    "disparity_method": (
        "Maximum minus minimum among eligible groups"
    ),

    "survey_weights_used": False,

    "confidence_intervals_calculated": False,

    "intersectional_analysis": False,

    "subgroup_threshold_optimization": False,

    "clinical_validation": False,

    "scientific_limitations": limitations
}

metadata_path = (
    REPORT_DIR / "fairness_analysis_metadata.json"
)

with open(
    metadata_path,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        metadata,
        file,
        indent=4,
        allow_nan=False
    )

print("\nMetadata saved:", metadata_path)

print("\n--- Scientific Limitations ---")

for limitation in limitations:
    print("-", limitation)

print("\nFairness analysis completed successfully.")