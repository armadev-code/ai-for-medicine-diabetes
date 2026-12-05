from pathlib import Path
import hashlib

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data/diabetes_binary_health_indicators_BRFSS2015.csv"
MODEL_PATH = BASE_DIR / "models/diabetes_model.joblib"
OUTPUT_PATH = BASE_DIR / "models/research_split.npz"

artifact = joblib.load(MODEL_PATH)

dataset_hash = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()

if dataset_hash != artifact["dataset_fingerprints"]["training_dataset_sha256"]:
    raise ValueError("Dataset fingerprint mismatch.")

df = pd.read_csv(DATA_PATH)

X = df[artifact["feature_names"]].astype("float64")
y = df[artifact["target_column"]].astype(int)

groups = pd.util.hash_pandas_object(X, index=False)

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=artifact["random_state"]
)

train_idx, test_idx = next(splitter.split(X, y, groups))

for name, indices in [
    ("training_indices_sha256", train_idx),
    ("test_indices_sha256", test_idx)
]:
    digest = hashlib.sha256(
        np.asarray(indices, dtype="<i8").tobytes()
    ).hexdigest()

    if digest != artifact["split_fingerprints"][name]:
        raise ValueError(f"Fingerprint mismatch: {name}")

if not set(groups.iloc[train_idx]).isdisjoint(groups.iloc[test_idx]):
    raise ValueError("Feature-group overlap detected.")

np.savez_compressed(
    OUTPUT_PATH,
    train_idx=train_idx,
    test_idx=test_idx
)

print("Split fingerprints verified successfully.")
print(f"Training records: {len(train_idx):,}")
print(f"Test records: {len(test_idx):,}")
print(f"Saved: {OUTPUT_PATH.name}")