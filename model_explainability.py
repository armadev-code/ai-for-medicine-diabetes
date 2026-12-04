from pathlib import Path
import joblib
import pandas as pd
import shap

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