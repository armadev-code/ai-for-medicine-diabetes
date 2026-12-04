from pathlib import Path
import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt

MODEL_PATH = Path("models/diabetes_model.joblib")
DATA_PATH = Path("data/diabetes_binary_health_indicators_BRFSS2015.csv")

# Load saved model
artifact = joblib.load(MODEL_PATH)

model = artifact["model"]
feature_names = artifact["feature_names"]

# Load dataset
df = pd.read_csv(DATA_PATH)
X = df[feature_names]

# Select a representative sample for explainability
X_sample = X.sample(n=1000, random_state=42)

# Initialize SHAP explainer
explainer = shap.TreeExplainer(model)

# Calculate SHAP values
shap_values = explainer(X_sample)

print("SHAP integration successful.")
print("Sample count:", len(X_sample))
print("Feature count:", len(feature_names))
print("SHAP values shape:", shap_values.values.shape)



# Global feature importance
feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": abs(shap_values.values).mean(axis=0)
})

feature_importance = feature_importance.sort_values(
    by="Importance", ascending=False
)

print("\nGlobal SHAP Feature Importance:")
print(feature_importance.to_string(index=False))



# Create output directory
FIGURE_DIR = Path("reports/figures")
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# SHAP bar plot
shap.plots.bar(shap_values, max_display=21, show=False)
plt.tight_layout()
plt.savefig(FIGURE_DIR / "shap_bar.png", dpi=300)
plt.show()
plt.close()

# SHAP beeswarm plot
shap.plots.beeswarm(shap_values, max_display=21, show=False)
plt.tight_layout()
plt.savefig(FIGURE_DIR / "shap_beeswarm.png", dpi=300)
plt.show()
plt.close()



# Individual prediction explanation
sample_index = 0
sample = X_sample.iloc[[sample_index]]

score = model.predict_proba(sample)[0, 1]
threshold = artifact["threshold"]
prediction = int(score >= threshold)

print("\nIndividual Prediction:")
print("Model score:", round(score, 4))
print("Threshold:", threshold)
print("Predicted class:", prediction)

# SHAP waterfall plot
shap.plots.waterfall(
    shap_values[sample_index],
    max_display=15,
    show=False
)

plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "shap_waterfall.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()
plt.close()