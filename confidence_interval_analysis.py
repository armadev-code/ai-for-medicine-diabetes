from pathlib import Path
import hashlib
import json
import time

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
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
FIGURE_DIR = REPORT_DIR / "figures" / "confidence_intervals"

RANDOM_STATE = 42
N_BOOTSTRAP = 1000
CONFIDENCE_LEVEL = 0.95

MIN_GROUP_SIZE = 100
MIN_CLASS_SIZE = 30

SHOW_PLOTS = False

REPORT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

start_time = time.perf_counter()


# 2. Demographic definitions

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


# 3. File and fingerprint validation

def calculate_sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


for path in [MODEL_PATH, DATA_PATH, EXTERNAL_PATH]:

    if not path.is_file():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )


# 4. Load and validate model

artifact = joblib.load(MODEL_PATH)

required_keys = {
    "model",
    "model_name",
    "feature_names",
    "target_column",
    "threshold",
    "random_state",
    "dataset_fingerprints",
    "split_fingerprints"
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


# 5. Verify dataset fingerprints

dataset_fingerprints = {
    "training_dataset_sha256": calculate_sha256(DATA_PATH),

    "external_dataset_sha256": calculate_sha256(EXTERNAL_PATH)
}

for key, actual_hash in dataset_fingerprints.items():

    expected_hash = artifact["dataset_fingerprints"][key]

    if actual_hash != expected_hash:
        raise ValueError(
            f"Dataset fingerprint mismatch: {key}"
        )

print("\n--- Model Information ---")
print("Model:", artifact["model_name"])
print("Threshold:", threshold)
print("Features:", len(feature_names))
print("Dataset fingerprint verification passed.")


# 6. Dataset validation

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
        raise ValueError(f"{name}: Missing values.")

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

    df[feature_names] = (
        df[feature_names].astype("float64")
    )

    df[target_col] = df[target_col].astype(int)

    for feature, labels in DEMOGRAPHIC_GROUPS.items():

        if not df[feature].isin(labels.keys()).all():
            raise ValueError(
                f"{name}: Invalid demographic values."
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


# 7. Reproduce original test split

X = df[feature_names]
y = df[target_col]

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


def index_fingerprint(indices):

    return hashlib.sha256(
        np.asarray(
            indices,
            dtype="<i8"
        ).tobytes()
    ).hexdigest()


split_fingerprints = {
    "training_indices_sha256": index_fingerprint(train_idx),

    "test_indices_sha256": index_fingerprint(test_idx)
}

for key, actual_hash in split_fingerprints.items():

    expected_hash = artifact["split_fingerprints"][key]

    if actual_hash != expected_hash:
        raise ValueError(
            f"Split fingerprint mismatch: {key}"
        )


internal_test = df.iloc[test_idx].copy()

print("\n--- Dataset Separation ---")
print("Training records:", len(train_idx))
print("Internal test records:", len(internal_test))
print("External records:", len(external))
print("Split fingerprint verification passed.")


# 8. Generate predictions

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


# 9. Metric calculation

def safe_divide(numerator, denominator):

    if denominator == 0:
        return np.nan

    return numerator / denominator


def metrics_from_counts(tn, fp, fn, tp):

    recall = safe_divide(tp, tp + fn)

    specificity = safe_divide(tn, tn + fp)

    return {
        "Accuracy": safe_divide(
            tn + tp,
            tn + fp + fn + tp
        ),

        "Balanced_Accuracy": (
            recall + specificity
        ) / 2,

        "Precision": safe_divide(
            tp,
            tp + fp
        ),

        "Recall": recall,

        "Specificity": specificity,

        "F1": safe_divide(
            2 * tp,
            2 * tp + fp + fn
        ),

        "False_Positive_Rate": safe_divide(
            fp,
            fp + tn
        ),

        "False_Negative_Rate": safe_divide(
            fn,
            fn + tp
        )
    }


def calculate_counts(actual, predicted):

    encoded = 2 * actual + predicted

    return np.bincount(
        encoded,
        minlength=4
    )


# 10. Bootstrap confidence intervals

def bootstrap_analysis(
    data,
    dataset_name,
    demographic,
    group_name,
    rng,
    include_ranking_metrics=False
):

    actual = data["actual"].to_numpy(dtype=int)

    predicted = data["prediction"].to_numpy(dtype=int)

    scores = data["model_score"].to_numpy(dtype=float)

    n = len(actual)

    positive_count = int(actual.sum())
    negative_count = n - positive_count

    if (
        n < MIN_GROUP_SIZE
        or positive_count < MIN_CLASS_SIZE
        or negative_count < MIN_CLASS_SIZE
    ):

        print(
            f"Skipped low-support group: "
            f"{dataset_name} / {group_name}"
        )

        return [], {
            "Dataset": dataset_name,
            "Demographic": demographic,
            "Group": group_name,
            "Records": n,
            "Positive_Records": positive_count,
            "Negative_Records": negative_count
        }

    counts = calculate_counts(
        actual,
        predicted
    )

    point_metrics = metrics_from_counts(*counts)

    distributions = {
        metric: []
        for metric in point_metrics
    }

    # Efficient bootstrap for confusion-matrix metrics.
    # Equivalent to resampling the observed outcome categories.

    bootstrap_counts = rng.multinomial(
        n,
        counts / n,
        size=N_BOOTSTRAP
    )

    for sample_counts in bootstrap_counts:

        sample_metrics = metrics_from_counts(
            *sample_counts
        )

        for metric, value in sample_metrics.items():

            distributions[metric].append(value)


    # Ranking metrics require resampling individual records.

    if include_ranking_metrics:

        point_metrics["ROC_AUC"] = roc_auc_score(
            actual,
            scores
        )

        point_metrics["Average_Precision"] = (
            average_precision_score(actual, scores)
        )

        point_metrics["Brier_Score"] = np.mean(
            (scores - actual) ** 2
        )

        distributions["ROC_AUC"] = []
        distributions["Average_Precision"] = []
        distributions["Brier_Score"] = []

        for iteration in range(N_BOOTSTRAP):

            indices = rng.integers(
                0,
                n,
                size=n
            )

            sample_actual = actual[indices]
            sample_scores = scores[indices]

            if np.unique(sample_actual).size == 2:

                distributions["ROC_AUC"].append(
                    roc_auc_score(
                        sample_actual,
                        sample_scores
                    )
                )

                distributions["Average_Precision"].append(
                    average_precision_score(
                        sample_actual,
                        sample_scores
                    )
                )

            distributions["Brier_Score"].append(
                np.mean(
                    (sample_scores - sample_actual) ** 2
                )
            )

            if (iteration + 1) % 100 == 0:

                print(
                    f"{dataset_name}: "
                    f"{iteration + 1}/{N_BOOTSTRAP} "
                    "ranking bootstrap iterations"
                )


    # Percentile confidence intervals

    alpha = 1 - CONFIDENCE_LEVEL

    results = []

    for metric, values in distributions.items():

        values = np.asarray(
            values,
            dtype=float
        )

        values = values[np.isfinite(values)]

        valid_count = len(values)

        if (
            valid_count < 0.95 * N_BOOTSTRAP
            or not np.isfinite(point_metrics[metric])
        ):

            lower = np.nan
            upper = np.nan
            standard_error = np.nan

        else:

            lower, upper = np.quantile(
                values,
                [
                    alpha / 2,
                    1 - alpha / 2
                ]
            )

            standard_error = np.std(
                values,
                ddof=1
            )

        results.append({
            "Dataset": dataset_name,
            "Demographic": demographic,
            "Group": group_name,
            "Records": n,
            "Positive_Records": positive_count,
            "Negative_Records": negative_count,
            "Metric": metric,
            "Point_Estimate": point_metrics[metric],
            "CI_Lower": lower,
            "CI_Upper": upper,
            "CI_Width": upper - lower,
            "Bootstrap_SE": standard_error,
            "Confidence_Level": CONFIDENCE_LEVEL,
            "Requested_Iterations": N_BOOTSTRAP,
            "Valid_Iterations": valid_count,
            "Bootstrap_Method": (
                "Record-level percentile bootstrap"
                if metric in [
                    "ROC_AUC",
                    "Average_Precision",
                    "Brier_Score"
                ]
                else "Multinomial percentile bootstrap"
            )
        })

    return results, None


# 11. Overall confidence intervals

rng = np.random.default_rng(RANDOM_STATE)

datasets = [
    ("2015 Internal", internal_results),
    ("2017 External", external_results)
]

overall_results = []

print("\n===== OVERALL BOOTSTRAP ANALYSIS =====")

for dataset_name, dataset in datasets:

    results, skipped = bootstrap_analysis(
        dataset,
        dataset_name,
        "Overall",
        "All Records",
        rng,
        include_ranking_metrics=True
    )

    if skipped is not None:
        raise ValueError(
            f"Insufficient overall support: {dataset_name}"
        )

    overall_results.extend(results)

overall_ci = pd.DataFrame(overall_results)


# 12. Demographic confidence intervals

subgroup_results = []
skipped_groups = []

print("\n===== DEMOGRAPHIC BOOTSTRAP ANALYSIS =====")

for dataset_name, dataset in datasets:

    for demographic, labels in DEMOGRAPHIC_GROUPS.items():

        for code, label in labels.items():

            subset = dataset[
                dataset[demographic] == code
            ]

            results, skipped = bootstrap_analysis(
                subset,
                dataset_name,
                demographic,
                label,
                rng,
                include_ranking_metrics=False
            )

            subgroup_results.extend(results)

            if skipped is not None:

                skipped_groups.append(skipped)

            else:

                print(
                    f"Completed: {dataset_name} / "
                    f"{demographic} / {label}"
                )


subgroup_ci = pd.DataFrame(subgroup_results)

skipped_df = pd.DataFrame(
    skipped_groups,
    columns=[
        "Dataset",
        "Demographic",
        "Group",
        "Records",
        "Positive_Records",
        "Negative_Records"
    ]
)

all_ci = pd.concat(
    [overall_ci, subgroup_ci],
    ignore_index=True
)


# 13. Validate confidence intervals

valid_intervals = all_ci.dropna(
    subset=["CI_Lower", "CI_Upper"]
)

if (
    valid_intervals["CI_Lower"]
    > valid_intervals["CI_Upper"]
).any():

    raise ValueError(
        "Invalid confidence interval ordering."
    )

if (
    (valid_intervals["CI_Lower"] < 0)
    | (valid_intervals["CI_Upper"] > 1)
).any():

    raise ValueError(
        "Confidence interval outside valid range."
    )

print("\nConfidence interval validation passed.")


# 14. Save CSV reports

overall_ci.to_csv(
    REPORT_DIR / "confidence_intervals_overall.csv",
    index=False
)

subgroup_ci.to_csv(
    REPORT_DIR / "confidence_intervals_subgroups.csv",
    index=False
)

all_ci.to_csv(
    REPORT_DIR / "confidence_intervals_all.csv",
    index=False
)

skipped_df.to_csv(
    REPORT_DIR / "confidence_intervals_skipped_groups.csv",
    index=False
)


# 15. Print numerical results

display_columns = [
    "Dataset",
    "Metric",
    "Point_Estimate",
    "CI_Lower",
    "CI_Upper",
    "CI_Width",
    "Valid_Iterations"
]

print("\n===== OVERALL CONFIDENCE INTERVALS =====")

print(
    overall_ci[display_columns]
    .round(4)
    .to_string(index=False)
)

print("\n===== SUBGROUP RECALL CONFIDENCE INTERVALS =====")

recall_results = subgroup_ci[
    subgroup_ci["Metric"] == "Recall"
]

print(
    recall_results[
        [
            "Dataset",
            "Demographic",
            "Group",
            "Records",
            "Point_Estimate",
            "CI_Lower",
            "CI_Upper"
        ]
    ]
    .round(4)
    .to_string(index=False)
)

print("\n===== SKIPPED GROUPS =====")

print(skipped_df.to_string(index=False))


# 16. Figure saving helper

def save_figure(fig, filename):

    path = FIGURE_DIR / filename

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    print("Figure saved:", path)

    if SHOW_PLOTS:
        plt.show()

    plt.close(fig)


# 17. Overall confidence interval visualization

def plot_intervals(
    data,
    labels,
    title,
    filename
):

    fig, ax = plt.subplots(
        figsize=(12, max(5, len(labels) * 0.65))
    )

    positions = np.arange(len(labels))

    styles = [
        ("2015 Internal", "steelblue", -0.13),
        ("2017 External", "darkorange", 0.13)
    ]

    for dataset_name, color, offset in styles:

        subset = data[
            data["Dataset"] == dataset_name
        ]

        lookup = subset.set_index("Plot_Label")

        legend_added = False

        for i, label in enumerate(labels):

            if label not in lookup.index:
                continue

            row = lookup.loc[label]

            estimate = row["Point_Estimate"]
            lower = row["CI_Lower"]
            upper = row["CI_Upper"]

            if not np.isfinite(
                [estimate, lower, upper]
            ).all():
                continue

            position = positions[i] + offset

            ax.hlines(
                position,
                lower,
                upper,
                color=color,
                linewidth=2
            )

            ax.scatter(
                estimate,
                position,
                color=color,
                s=35,
                label=(
                    dataset_name
                    if not legend_added
                    else None
                )
            )

            legend_added = True

    ax.set_yticks(positions)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()

    ax.set_xlim(0, 1)
    ax.set_xlabel("Estimate and 95% Confidence Interval")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3)

    handles, legend_labels = ax.get_legend_handles_labels()

    if handles:
        ax.legend(handles, legend_labels)

    save_figure(fig, filename)


overall_plot = overall_ci.copy()

overall_plot["Plot_Label"] = overall_plot["Metric"]

plot_intervals(
    overall_plot,
    overall_plot["Metric"].unique().tolist(),
    "Overall Model Performance - 95% Confidence Intervals",
    "overall_confidence_intervals.png"
)


# 18. Demographic confidence interval visualizations

PLOT_METRICS = [
    "Recall",
    "Precision",
    "False_Positive_Rate",
    "False_Negative_Rate"
]

for demographic, labels in DEMOGRAPHIC_GROUPS.items():

    for metric in PLOT_METRICS:

        subset = subgroup_ci[
            (subgroup_ci["Demographic"] == demographic)
            & (subgroup_ci["Metric"] == metric)
        ].copy()

        if subset.empty:
            continue

        subset["Plot_Label"] = subset["Group"]

        plot_intervals(
            subset,
            list(labels.values()),
            f"{metric.replace('_', ' ')} by "
            f"{demographic} - 95% Confidence Intervals",
            f"{demographic.lower()}_{metric.lower()}_ci.png"
        )


# 19. Scientific limitations

limitations = [
    "Confidence intervals describe conditional evaluation-sample uncertainty.",

    "The trained model and classification threshold remain fixed.",

    "Training and hyperparameter selection uncertainty are not included.",

    "Bootstrap resampling assumes independent evaluation records.",

    "Complex BRFSS survey design and survey weights are not incorporated.",

    "Feature-identical records may represent distinct or dependent observations.",

    "Percentile bootstrap intervals may have imperfect coverage.",

    "Small subgroup estimates may remain unstable.",

    "Low-support subgroups are excluded from interval estimation.",

    "Subgroup ROC-AUC and Average Precision intervals are not calculated.",

    "No multiple-comparison adjustment was applied.",

    "Individual intervals do not constitute formal tests of subgroup differences.",

    "Internal and external evaluation datasets were previously inspected.",

    "External data preparation uses complete-case analysis.",

    "Model scores are not calibrated clinical probabilities.",

    "The analysis does not establish clinical validity.",

    "Results are intended for research and educational purposes only."
]


# 20. Save metadata

elapsed_time = time.perf_counter() - start_time

metadata = {
    "model_name": artifact["model_name"],
    "model_sha256": calculate_sha256(MODEL_PATH),
    "decision_threshold": threshold,
    "random_state": RANDOM_STATE,
    "bootstrap_iterations": N_BOOTSTRAP,
    "confidence_level": CONFIDENCE_LEVEL,
    "confidence_interval_method": "Percentile bootstrap",
    "internal_records": len(internal_results),
    "external_records": len(external_results),
    "minimum_group_size": MIN_GROUP_SIZE,
    "minimum_class_size": MIN_CLASS_SIZE,
    "overall_metric_rows": len(overall_ci),
    "subgroup_metric_rows": len(subgroup_ci),
    "skipped_groups": len(skipped_df),
    "valid_interval_rows": len(valid_intervals),
    "dataset_fingerprints": dataset_fingerprints,
    "split_fingerprints": split_fingerprints,
    "dataset_verification_passed": True,
    "split_verification_passed": True,
    "model_retrained": False,
    "survey_weights_used": False,
    "survey_design_accounted_for": False,
    "multiple_comparison_adjustment": False,
    "clinical_validation": False,
    "execution_time_seconds": round(elapsed_time, 2),
    "scientific_limitations": limitations
}

metadata_path = (
    REPORT_DIR / "confidence_interval_metadata.json"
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


# 21. Final summary

print("\n===== ANALYSIS SUMMARY =====")

print("Bootstrap iterations:", N_BOOTSTRAP)
print("Confidence level:", CONFIDENCE_LEVEL)
print("Overall metric rows:", len(overall_ci))
print("Subgroup metric rows:", len(subgroup_ci))
print("Skipped groups:", len(skipped_df))
print("Valid intervals:", len(valid_intervals))
print("Execution time:", round(elapsed_time, 2), "seconds")
print("Metadata saved:", metadata_path)

print("\n--- Scientific Limitations ---")

for limitation in limitations:

    print("-", limitation)

print("\nConfidence interval analysis completed successfully.")