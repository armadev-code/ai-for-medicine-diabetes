from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedGroupKFold

# Configuration
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models/diabetes_model.joblib"
DATA_PATH = BASE_DIR / "data/diabetes_binary_health_indicators_BRFSS2015.csv"
EXTERNAL_PATH = BASE_DIR / "data/diabetes_external_2017.csv"

REPORT_DIR = BASE_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

RANDOM_STATE = 42
SAMPLE_SIZE = 1000
SHOW_PLOTS = True

REPORT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# Validate required files
for path in [MODEL_PATH, DATA_PATH, EXTERNAL_PATH]:
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")


# Load model artifact
artifact = joblib.load(MODEL_PATH)

required_keys = {
    "model",
    "model_name",
    "feature_names",
    "threshold",
    "target_column",
    "random_state"
}

missing_keys = required_keys - set(artifact)

if missing_keys:
    raise ValueError(f"Missing model metadata: {missing_keys}")

model = artifact["model"]
feature_names = artifact["feature_names"]
threshold = float(artifact["threshold"])
target_col = artifact["target_column"]

if not 0 < threshold < 1:
    raise ValueError("Invalid decision threshold.")

if list(model.feature_names_in_) != list(feature_names):
    raise ValueError("Model feature names do not match metadata.")

if list(model.classes_) != [0, 1]:
    raise ValueError("Unexpected model classes.")

if artifact["random_state"] != RANDOM_STATE:
    raise ValueError("Random state mismatch.")

print("\n--- Model Information ---")
print("Model:", artifact["model_name"])
print("Threshold:", threshold)
print("Features:", len(feature_names))
print("SHAP version:", shap.__version__)


# Dataset validation
def load_dataset(path, name):

    df = pd.read_csv(path)

    required_columns = feature_names + [target_col]

    missing_columns = set(required_columns) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"{name}: Missing columns: {missing_columns}"
        )

    df = df[required_columns].copy()

    if df.empty:
        raise ValueError(f"{name}: Empty dataset.")

    if df.isna().any().any():
        raise ValueError(f"{name}: Missing values detected.")

    if not np.isfinite(df.to_numpy(dtype=float)).all():
        raise ValueError(f"{name}: Invalid numeric values.")

    if set(df[target_col].unique()) != {0, 1}:
        raise ValueError(f"{name}: Invalid target values.")

    print(f"\n--- {name} ---")
    print("Records:", len(df))
    print("Dataset validation passed.")

    return df


# Load datasets
df = load_dataset(DATA_PATH, "2015 BRFSS")
external = load_dataset(EXTERNAL_PATH, "2017 BRFSS")

X = df[feature_names]
y = df[target_col].astype(int)

X_external = external[feature_names]
y_external = external[target_col].astype(int)


# Reproduce original internal test split
groups = pd.util.hash_pandas_object(X, index=False)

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

X_test = X.iloc[test_idx]
y_test = y.iloc[test_idx]

print("\n--- Dataset Separation ---")
print("Training records:", len(train_idx))
print("Internal test records:", len(test_idx))
print("External records:", len(external))
print("Feature-group separation check passed.")


# Select reproducible random samples
X_internal_sample = X_test.sample(
    n=min(SAMPLE_SIZE, len(X_test)),
    random_state=RANDOM_STATE
)

X_external_sample = X_external.sample(
    n=min(SAMPLE_SIZE, len(X_external)),
    random_state=RANDOM_STATE
)

y_internal_sample = y_test.loc[X_internal_sample.index]
y_external_sample = y_external.loc[X_external_sample.index]


# Initialize SHAP explainer
print("\nInitializing SHAP explainer...")

explainer = shap.TreeExplainer(
    model,
    model_output="raw"
)


# Calculate and validate SHAP explanations
def calculate_shap(name, X_sample):

    print(f"\nCalculating SHAP values: {name}")

    explanation = explainer(X_sample)

    expected_shape = (
        len(X_sample),
        len(feature_names)
    )

    if explanation.values.shape != expected_shape:
        raise ValueError(
            f"Unexpected SHAP shape: {explanation.values.shape}"
        )

    if not np.isfinite(explanation.values).all():
        raise ValueError("Non-finite SHAP values detected.")

    # Reconstruct raw model output
    reconstructed_output = (
        np.asarray(explanation.base_values).reshape(-1)
        + explanation.values.sum(axis=1)
    )

    raw_output = model.decision_function(X_sample)

    max_error = float(
        np.max(
            np.abs(reconstructed_output - raw_output)
        )
    )

    if not np.allclose(
        reconstructed_output,
        raw_output,
        atol=1e-6,
        rtol=1e-6
    ):
        raise ValueError("SHAP additivity check failed.")

    print("Sample count:", len(X_sample))
    print("SHAP shape:", explanation.values.shape)
    print("Maximum additivity error:", max_error)
    print("SHAP additivity check passed.")

    return explanation, max_error


internal_shap, internal_error = calculate_shap(
    "2015 Internal Test",
    X_internal_sample
)

external_shap, external_error = calculate_shap(
    "2017 External Validation",
    X_external_sample
)


# Global feature importance
def calculate_importance(explanation):

    importance = pd.DataFrame({
        "Feature": feature_names,
        "Mean_Absolute_SHAP": np.abs(
            explanation.values
        ).mean(axis=0),
        "Mean_Signed_SHAP": explanation.values.mean(axis=0)
    })

    importance = importance.sort_values(
        "Mean_Absolute_SHAP",
        ascending=False
    ).reset_index(drop=True)

    importance["Rank"] = np.arange(
        1, len(importance) + 1
    )

    return importance


internal_importance = calculate_importance(internal_shap)
external_importance = calculate_importance(external_shap)

print("\n===== INTERNAL SHAP IMPORTANCE =====")
print(internal_importance.round(6).to_string(index=False))

print("\n===== EXTERNAL SHAP IMPORTANCE =====")
print(external_importance.round(6).to_string(index=False))

internal_importance.to_csv(
    REPORT_DIR / "shap_internal_importance.csv",
    index=False
)

external_importance.to_csv(
    REPORT_DIR / "shap_external_importance.csv",
    index=False
)


# Compare feature importance across years
comparison = internal_importance.merge(
    external_importance,
    on="Feature",
    suffixes=("_2015", "_2017")
)

comparison["Importance_Difference"] = (
    comparison["Mean_Absolute_SHAP_2017"]
    - comparison["Mean_Absolute_SHAP_2015"]
)

comparison["Rank_Change"] = (
    comparison["Rank_2017"]
    - comparison["Rank_2015"]
)

rank_correlation = float(
    comparison["Rank_2015"].corr(
        comparison["Rank_2017"]
    )
)

internal_top5 = set(
    internal_importance.head(5)["Feature"]
)

external_top5 = set(
    external_importance.head(5)["Feature"]
)

top5_overlap = len(
    internal_top5 & external_top5
)

print("\n===== SHAP IMPORTANCE COMPARISON =====")
print(comparison.round(6).to_string(index=False))

print("\nRank correlation:", round(rank_correlation, 4))
print("Shared top 5 features:", top5_overlap)

comparison.to_csv(
    REPORT_DIR / "shap_importance_comparison.csv",
    index=False
)


# Figure saving helper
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


# Internal SHAP bar plot
shap.plots.bar(
    internal_shap,
    max_display=len(feature_names),
    show=False
)

plt.title("2015 Internal Test - Global SHAP Importance")

save_figure("shap_bar.png")


# Internal SHAP beeswarm plot
shap.plots.beeswarm(
    internal_shap,
    max_display=len(feature_names),
    show=False
)

plt.title("2015 Internal Test - SHAP Beeswarm")

save_figure("shap_beeswarm.png")


# External SHAP bar plot
shap.plots.bar(
    external_shap,
    max_display=len(feature_names),
    show=False
)

plt.title("2017 External Validation - Global SHAP Importance")

save_figure("shap_external_bar.png")


# External SHAP beeswarm plot
shap.plots.beeswarm(
    external_shap,
    max_display=len(feature_names),
    show=False
)

plt.title("2017 External Validation - SHAP Beeswarm")

save_figure("shap_external_beeswarm.png")


# Feature importance comparison plot
plot_data = comparison.sort_values(
    "Mean_Absolute_SHAP_2015",
    ascending=True
)

plot_data.set_index("Feature")[
    [
        "Mean_Absolute_SHAP_2015",
        "Mean_Absolute_SHAP_2017"
    ]
].rename(columns={
    "Mean_Absolute_SHAP_2015": "2015 Internal",
    "Mean_Absolute_SHAP_2017": "2017 External"
}).plot(
    kind="barh",
    figsize=(12, 10),
    width=0.8
)

plt.title("SHAP Feature Importance Across Survey Years")
plt.xlabel("Mean Absolute SHAP Value")
plt.ylabel("Feature")
plt.grid(axis="x", alpha=0.3)

save_figure("shap_importance_comparison.png")


# Calculate predictions for sampled test records
internal_scores = model.predict_proba(
    X_internal_sample
)[:, 1]

internal_predictions = (
    internal_scores >= threshold
).astype(int)

actual_classes = y_internal_sample.to_numpy()


# Identify classification outcomes
outcome_masks = {
    "true_negative": (
        (actual_classes == 0)
        & (internal_predictions == 0)
    ),
    "true_positive": (
        (actual_classes == 1)
        & (internal_predictions == 1)
    ),
    "false_positive": (
        (actual_classes == 0)
        & (internal_predictions == 1)
    ),
    "false_negative": (
        (actual_classes == 1)
        & (internal_predictions == 0)
    )
}


# Explain individual predictions
def explain_individual(position, name, filename):

    sample = X_internal_sample.iloc[[position]]

    score = float(internal_scores[position])
    prediction = int(internal_predictions[position])
    actual = int(actual_classes[position])

    explanation = internal_shap[position]

    raw_output = float(
        model.decision_function(sample)[0]
    )

    base_value = float(
        np.asarray(explanation.base_values).item()
    )

    contributions = pd.DataFrame({
        "Feature": feature_names,
        "Feature_Value": sample.iloc[0].to_numpy(),
        "SHAP_Value": explanation.values
    })

    contributions["Absolute_SHAP"] = (
        contributions["SHAP_Value"].abs()
    )

    contributions = contributions.sort_values(
        "Absolute_SHAP",
        ascending=False
    )

    print(f"\n===== {name.upper()} =====")
    print("Dataset row:", sample.index[0])
    print("Model score:", round(score, 6))
    print("Decision threshold:", threshold)
    print("Recorded class:", actual)
    print("Predicted class:", prediction)
    print("Base value:", round(base_value, 6))
    print("Raw model output:", round(raw_output, 6))

    print("\nTop 5 contributions:")
    print(
        contributions.head(5)
        .round(6)
        .to_string(index=False)
    )

    contributions.to_csv(
        REPORT_DIR / f"shap_{name}_contributions.csv",
        index=False
    )

    shap.plots.waterfall(
        explanation,
        max_display=15,
        show=False
    )

    plt.title(
        f"{name.replace('_', ' ').title()} - SHAP Explanation"
    )

    save_figure(filename)

    return {
        "example": name,
        "dataset_row": int(sample.index[0]),
        "model_score": score,
        "threshold": threshold,
        "recorded_class": actual,
        "predicted_class": prediction,
        "base_value": base_value,
        "raw_model_output": raw_output
    }


# Preserve original waterfall filename
individual_results = []

individual_results.append(
    explain_individual(
        0,
        "individual_example",
        "shap_waterfall.png"
    )
)


# Explain each classification outcome
outcome_counts = {}

for name, mask in outcome_masks.items():

    positions = np.flatnonzero(mask)

    outcome_counts[name] = int(len(positions))

    print(f"\n{name}: {len(positions)} sampled records")

    if len(positions) == 0:
        print("No matching example found.")
        continue

    # Select the first matching record reproducibly
    position = int(positions[0])

    result = explain_individual(
        position,
        name,
        f"shap_{name}_waterfall.png"
    )

    individual_results.append(result)


# Save individual explanation summaries
pd.DataFrame(individual_results).to_csv(
    REPORT_DIR / "shap_individual_examples.csv",
    index=False
)


# Save analysis metadata
metadata = {
    "model_name": artifact["model_name"],
    "model_path": str(MODEL_PATH.relative_to(BASE_DIR)),
    "shap_version": shap.__version__,
    "random_state": RANDOM_STATE,
    "decision_threshold": threshold,
    "feature_count": len(feature_names),
    "feature_names": feature_names,
    "sampling_method": "Simple random sampling without replacement",
    "internal_source": "2015 reserved test set",
    "external_source": "2017 external validation dataset",
    "internal_sample_size": len(X_internal_sample),
    "external_sample_size": len(X_external_sample),
    "internal_sample_positive_fraction": float(
        y_internal_sample.mean()
    ),
    "external_sample_positive_fraction": float(
        y_external_sample.mean()
    ),
    "shap_output_space": "Raw model output (log-odds)",
    "internal_additivity_max_error": internal_error,
    "external_additivity_max_error": external_error,
    "rank_correlation": rank_correlation,
    "shared_top5_features": sorted(
        internal_top5 & external_top5
    ),
    "top5_overlap_count": top5_overlap,
    "internal_sample_outcomes": outcome_counts,
    "individual_examples": individual_results,
    "survey_weights_used": False,
    "clinical_validation": False
}

metadata_path = REPORT_DIR / "shap_analysis_metadata.json"

with open(metadata_path, "w", encoding="utf-8") as file:

    json.dump(
        metadata,
        file,
        indent=4,
        allow_nan=False
    )

print("\nMetadata saved:", metadata_path)


# Scientific limitations
limitations = [
    "SHAP explains model behavior, not medical causality.",
    "SHAP values are expressed in raw log-odds units.",
    "Model scores are not calibrated clinical probabilities.",
    "Global importance is estimated using sampled records.",
    "Random samples may not represent all population subgroups.",
    "Survey weights were not used.",
    "Correlated features may affect attribution patterns.",
    "Importance differences may reflect dataset distribution shifts.",
    "Rank correlation does not establish statistical equivalence.",
    "Individual examples are illustrative, not representative.",
    "Error examples do not establish the causes of classification errors.",
    "External data uses complete-case analysis.",
    "Internal and external datasets were previously inspected.",
    "SHAP additivity does not establish clinical validity.",
    "The target represents recorded diabetes status, not future onset.",
    "Results are intended for research and educational use only."
]

print("\n--- Scientific Limitations ---")

for limitation in limitations:
    print("-", limitation)

print("\nSHAP analysis completed successfully.")