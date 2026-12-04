from collections.abc import Mapping
from numbers import Real

import numpy as np


def validate_number(value, name):

    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be numeric.")

    if not isinstance(value, Real):
        raise ValueError(f"{name} must be numeric.")

    value = float(value)

    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite.")

    return value


def generate_local_explanation(
    score,
    threshold,
    shap_values,
    feature_names,
    feature_labels=None,
    actual=None
):

    # 1. Input validation

    score = validate_number(score, "Score")
    threshold = validate_number(threshold, "Threshold")

    if not 0 <= score <= 1:
        raise ValueError("Score must be between 0 and 1.")

    if not 0 < threshold < 1:
        raise ValueError("Threshold must be between 0 and 1.")

    if isinstance(feature_names, str):
        raise ValueError("Feature names must be a sequence.")

    feature_names = list(feature_names)

    if not feature_names:
        raise ValueError("Feature names cannot be empty.")

    if not all(
        isinstance(name, str) and name.strip()
        for name in feature_names
    ):
        raise ValueError("Invalid feature names.")

    if len(set(feature_names)) != len(feature_names):
        raise ValueError("Duplicate feature names.")

    shap_values = np.asarray(shap_values)

    if shap_values.ndim != 1:
        raise ValueError("SHAP values must be one-dimensional.")

    if len(shap_values) != len(feature_names):
        raise ValueError("SHAP values and feature names must match.")

    shap_values = np.array([
        validate_number(value, "SHAP value")
        for value in shap_values
    ])

    if feature_labels is None:
        feature_labels = {}

    if not isinstance(feature_labels, Mapping):
        raise ValueError("Feature labels must be a mapping.")

    if not all(
        isinstance(key, str)
        and isinstance(value, str)
        and value.strip()
        for key, value in feature_labels.items()
    ):
        raise ValueError("Invalid feature labels.")

    if actual is not None:

        actual = validate_number(actual, "Actual outcome")

        if actual not in (0, 1):
            raise ValueError("Actual outcome must be 0 or 1.")

        actual = int(actual)

    # 2. Classification

    prediction = int(score >= threshold)

    contributions = sorted(
        zip(feature_names, shap_values),
        key=lambda item: abs(item[1]),
        reverse=True
    )

    positive = [
        (feature, value)
        for feature, value in contributions
        if value > 0
    ][:5]

    negative = [
        (feature, value)
        for feature, value in contributions
        if value < 0
    ][:5]

    predicted_label = (
        "Diabetes-positive class"
        if prediction == 1
        else "Diabetes-negative class"
    )

    # 3. Classification summary

    explanation = [
        "### Classification Summary",
        "",
        f"- **Model Score:** {score:.4f}",
        f"- **Decision Threshold:** {threshold:.4f}",
        f"- **Prediction:** {predicted_label}",
        "",
        "### Prediction Interpretation",
        ""
    ]

    if prediction == 1:

        explanation.append(
            "The model score meets or exceeds the decision "
            "threshold. Therefore, this survey record is "
            "classified into the diabetes-positive class."
        )

    else:

        explanation.append(
            "The model score is below the decision threshold. "
            "Therefore, this survey record is classified "
            "into the diabetes-negative class."
        )

    # 4. Positive contributions

    explanation.extend([
        "",
        "### Factors Supporting the Positive Class",
        ""
    ])

    for feature, value in positive:

        label = feature_labels.get(feature, feature)

        explanation.append(
            f"- **{label}:** pushes the raw model output "
            f"toward the positive class ({value:+.4f})."
        )

    if not positive:
        explanation.append("No positive SHAP contributions.")

    # 5. Negative contributions

    explanation.extend([
        "",
        "### Factors Supporting the Negative Class",
        ""
    ])

    for feature, value in negative:

        label = feature_labels.get(feature, feature)

        explanation.append(
            f"- **{label}:** pushes the raw model output "
            f"toward the negative class ({value:+.4f})."
        )

    if not negative:
        explanation.append("No negative SHAP contributions.")

    # 6. SHAP interpretation

    explanation.extend([
        "",
        "### SHAP Interpretation",
        "",
        "SHAP contributions describe changes in the raw "
        "model output (log-odds), not percentage changes "
        "in clinical probability.",
        "",
        "Up to five contributions in each direction "
        "are displayed."
    ])

    # 7. Recorded outcome comparison

    if actual is not None:

        explanation.extend([
            "",
            "### Comparison with Recorded Outcome",
            ""
        ])

        outcome_type = {
            (0, 0): "True Negative",
            (1, 1): "True Positive",
            (0, 1): "False Positive",
            (1, 0): "False Negative"
        }[(actual, prediction)]

        explanation.append(
            f"- **Classification Outcome:** {outcome_type}"
        )

        if prediction == actual:

            explanation.append(
                "The model prediction matches the "
                "recorded survey outcome."
            )

        else:

            explanation.append(
                "The model prediction differs from the "
                "recorded survey outcome. This represents "
                "a classification error."
            )

    # 8. Scientific limitations

    explanation.extend([
        "",
        "### Scientific Limitations",
        "",
        "- The model classifies self-reported diabetes status.",
        "- Model scores are not calibrated clinical probabilities.",
        "- SHAP contributions do not establish medical causality.",
        "- The model does not predict future diabetes onset.",
        "- This result is not a medical diagnosis.",
        "- Intended for research and educational purposes only."
    ])

    return "\n".join(explanation)