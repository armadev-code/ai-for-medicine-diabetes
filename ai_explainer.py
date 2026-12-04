def generate_local_explanation(
    score, threshold, shap_values, feature_names,
    feature_labels=None
):
    feature_labels = feature_labels or {}
    prediction = int(score >= threshold)

    contributions = sorted(
        zip(feature_names, shap_values),
        key=lambda item: abs(item[1]),
        reverse=True
    )

    explanation = [
        f"- **Model Score:** {score:.4f}",
        f"- **Decision Threshold:** {threshold:.2f}",
        f"- **Predicted Class:** {prediction}",
        "",
        "**Top 5 Influential Features**",
        ""
    ]

    for feature, value in contributions[:5]:

        label = feature_labels.get(feature, feature)

        if value > 0:
            direction = "increases"
        elif value < 0:
            direction = "decreases"
        else:
            direction = "does not change"

        explanation.append(
            f"- **{label}:** {direction} the raw model "
            f"output (SHAP: {value:+.4f})."
        )

    explanation.append(
        "\n**Scientific Limitations**\n"
    )

    explanation.append(
        "- SHAP contributions explain model behavior, "
        "not medical causality."
    )

    explanation.append(
        "- Model scores are not calibrated clinical probabilities."
    )

    explanation.append(
        "- Predictions should not be used for medical diagnosis."
    )

    return "\n".join(explanation)