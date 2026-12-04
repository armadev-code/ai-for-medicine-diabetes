def generate_local_explanation(
    score, threshold, shap_values, feature_names,
    feature_labels=None, actual=None
):
    feature_labels = feature_labels or {}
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

    explanation = [
        "### Classification Summary",
        "",
        f"- **Model Score:** {score:.4f}",
        f"- **Decision Threshold:** {threshold:.2f}",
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

    explanation.extend([
        "",
        "### Factors Supporting the Positive Class",
        ""
    ])

    for feature, value in positive:
        label = feature_labels.get(feature, feature)

        explanation.append(
            f"- **{label}:** pushes the model output "
            f"toward the positive class ({value:+.4f})."
        )

    if not positive:
        explanation.append("No positive SHAP contributions.")

    explanation.extend([
        "",
        "### Factors Supporting the Negative Class",
        ""
    ])

    for feature, value in negative:
        label = feature_labels.get(feature, feature)

        explanation.append(
            f"- **{label}:** pushes the model output "
            f"toward the negative class ({value:+.4f})."
        )

    if not negative:
        explanation.append("No negative SHAP contributions.")

    if actual is not None:

        explanation.extend([
            "",
            "### Comparison with Recorded Outcome",
            ""
        ])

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

    explanation.extend([
        "",
        "### Scientific Limitations",
        "",
        "- The model classifies self-reported diabetes status.",
        "- Model scores are not calibrated clinical probabilities.",
        "- SHAP contributions do not establish medical causality.",
        "- The model does not predict future diabetes onset.",
        "- This result is not a medical diagnosis."
    ])

    return "\n".join(explanation)