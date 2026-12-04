from pathlib import Path
import hashlib
import json
import unittest

import joblib
import numpy as np
import sklearn

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.validation import check_is_fitted


BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = BASE_DIR / "models" / "diabetes_model.joblib"

METADATA_PATH = (
    BASE_DIR / "reports" / "external_validation_metadata.json"
)


class TestModel(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        if not MODEL_PATH.is_file():
            raise FileNotFoundError(MODEL_PATH)

        if not METADATA_PATH.is_file():
            raise FileNotFoundError(METADATA_PATH)

        cls.artifact = joblib.load(MODEL_PATH)
        cls.model = cls.artifact["model"]

        with open(METADATA_PATH, encoding="utf-8") as file:
            cls.metadata = json.load(file)

    def test_model_file_exists(self):

        self.assertTrue(MODEL_PATH.is_file())
        self.assertGreater(MODEL_PATH.stat().st_size, 0)

    def test_artifact_structure(self):

        self.assertIsInstance(self.artifact, dict)

    def test_required_metadata(self):

        required_keys = {
            "model",
            "model_name",
            "threshold",
            "feature_names",
            "target_column",
            "random_state",
            "best_parameters",
            "training_records",
            "internal_test_records",
            "external_validation_records",
            "dataset_fingerprints",
            "split_fingerprints",
            "sklearn_version",
            "calibrated"
        }

        missing_keys = required_keys - set(self.artifact)

        self.assertFalse(
            missing_keys,
            f"Missing metadata: {missing_keys}"
        )

    def test_model_type(self):

        self.assertIsInstance(
            self.model,
            HistGradientBoostingClassifier
        )

    def test_model_name(self):

        self.assertEqual(
            self.artifact["model_name"],
            "Histogram Gradient Boosting"
        )

    def test_model_is_fitted(self):

        check_is_fitted(self.model)

    def test_model_classes(self):

        np.testing.assert_array_equal(
            self.model.classes_,
            np.array([0, 1])
        )

    def test_prediction_methods(self):

        self.assertTrue(callable(self.model.predict))
        self.assertTrue(callable(self.model.predict_proba))
        self.assertTrue(callable(self.model.decision_function))

    def test_decision_threshold(self):

        threshold = self.artifact["threshold"]

        self.assertTrue(np.isfinite(threshold))
        self.assertGreater(threshold, 0)
        self.assertLess(threshold, 1)
        self.assertAlmostEqual(threshold, 0.60)

    def test_feature_count(self):

        self.assertEqual(
            len(self.artifact["feature_names"]),
            21
        )

        self.assertEqual(
            self.model.n_features_in_,
            21
        )

    def test_feature_names(self):

        expected_features = [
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
            "Income"
        ]

        self.assertEqual(
            list(self.artifact["feature_names"]),
            expected_features
        )

        self.assertEqual(
            list(self.model.feature_names_in_),
            expected_features
        )

    def test_unique_feature_names(self):

        features = self.artifact["feature_names"]

        self.assertEqual(
            len(features),
            len(set(features))
        )

    def test_target_column(self):

        self.assertEqual(
            self.artifact["target_column"],
            "Diabetes_binary"
        )

        self.assertNotIn(
            self.artifact["target_column"],
            self.artifact["feature_names"]
        )

    def test_random_state(self):

        self.assertEqual(
            self.artifact["random_state"],
            42
        )

        self.assertEqual(
            self.model.random_state,
            42
        )

    def test_training_record_counts(self):

        self.assertEqual(
            self.artifact["training_records"],
            202944
        )

        self.assertEqual(
            self.artifact["internal_test_records"],
            50736
        )

        self.assertEqual(
            self.artifact["external_validation_records"],
            275854
        )

    def test_model_hyperparameters(self):

        expected_parameters = {
            "min_samples_leaf": 50,
            "max_leaf_nodes": 31,
            "max_iter": 200,
            "learning_rate": 0.1,
            "l2_regularization": 1.0
        }

        actual_parameters = self.model.get_params()

        for name, expected_value in expected_parameters.items():

            with self.subTest(parameter=name):

                self.assertEqual(
                    actual_parameters[name],
                    expected_value
                )

                self.assertEqual(
                    self.artifact["best_parameters"][name],
                    expected_value
                )

    def test_class_weight(self):

        self.assertEqual(
            self.model.class_weight,
            "balanced"
        )

    def test_calibration_status(self):

        self.assertIs(
            self.artifact["calibrated"],
            False
        )

    def test_sklearn_version(self):

        self.assertEqual(
            self.artifact["sklearn_version"],
            sklearn.__version__
        )

    def test_metadata_consistency(self):

        keys = [
            "model_name",
            "threshold",
            "feature_names",
            "target_column",
            "random_state",
            "training_records",
            "internal_test_records",
            "external_validation_records",
            "best_parameters",
            "dataset_fingerprints",
            "split_fingerprints",
            "calibrated"
        ]

        for key in keys:

            with self.subTest(metadata_key=key):

                self.assertEqual(
                    self.artifact[key],
                    self.metadata[key]
                )

    def test_model_fingerprint(self):

        digest = hashlib.sha256()

        with open(MODEL_PATH, "rb") as file:

            for chunk in iter(
                lambda: file.read(1024 * 1024),
                b""
            ):
                digest.update(chunk)

        self.assertEqual(
            digest.hexdigest(),
            self.metadata["model_sha256"]
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)