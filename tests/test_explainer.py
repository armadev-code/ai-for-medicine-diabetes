from pathlib import Path
import unittest

import joblib
import numpy as np
import pandas as pd
import shap

from prediction_explainer import generate_local_explanation


BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = BASE_DIR / "models/diabetes_model.joblib"

DATA_PATH = (
    BASE_DIR / "data/diabetes_binary_health_indicators_BRFSS2015.csv"
)


class TestExplainer(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.artifact = joblib.load(MODEL_PATH)
        cls.model = cls.artifact["model"]
        cls.features = cls.artifact["feature_names"]
        cls.threshold = cls.artifact["threshold"]

        df = pd.read_csv(DATA_PATH)

        cls.X = (
            df[cls.features]
            .sample(n=100, random_state=42)
            .astype("float64")
        )

        cls.explainer = shap.TreeExplainer(
            cls.model,
            model_output="raw"
        )

        cls.explanations = cls.explainer(cls.X)

        cls.values = np.asarray(
            cls.explanations.values
        )

        cls.base_values = np.asarray(
            cls.explanations.base_values
        )

        cls.scores = cls.model.predict_proba(
            cls.X
        )[:, 1]

        cls.raw_scores = cls.model.decision_function(
            cls.X
        )

    def make_explanation(self, **kwargs):

        arguments = {
            "score": 0.75,
            "threshold": 0.60,
            "shap_values": [0.8, -0.4, 0.2],
            "feature_names": ["A", "B", "C"]
        }

        arguments.update(kwargs)

        return generate_local_explanation(**arguments)

    # 1. SHAP tests

    def test_shap_shape(self):

        self.assertEqual(
            self.values.shape,
            (100, 21)
        )

    def test_shap_finite_values(self):

        self.assertTrue(
            np.isfinite(self.values).all()
        )

    def test_shap_base_values(self):

        self.assertTrue(
            np.isfinite(self.base_values).all()
        )

    def test_shap_additivity(self):

        reconstructed = (
            self.base_values
            + self.values.sum(axis=1)
        )

        np.testing.assert_allclose(
            reconstructed,
            self.raw_scores,
            atol=1e-6,
            rtol=0
        )

    def test_shap_reproducibility(self):

        repeated = self.explainer(self.X)

        np.testing.assert_allclose(
            repeated.values,
            self.values,
            atol=1e-10,
            rtol=0
        )

    def test_shap_feature_names(self):

        self.assertEqual(
            list(self.explanations.feature_names),
            list(self.features)
        )

    def test_shap_importance_validity(self):

        importance = np.abs(
            self.values
        ).mean(axis=0)

        self.assertEqual(len(importance), 21)
        self.assertTrue((importance >= 0).all())
        self.assertGreater(importance.sum(), 0)

    # 2. Explanation tests

    def test_explanation_type(self):

        result = self.make_explanation()

        self.assertIsInstance(result, str)
        self.assertGreater(len(result), 0)

    def test_positive_prediction(self):

        result = self.make_explanation(score=0.75)

        self.assertIn(
            "**Prediction:** Diabetes-positive class",
            result
        )

    def test_negative_prediction(self):

        result = self.make_explanation(score=0.25)

        self.assertIn(
            "**Prediction:** Diabetes-negative class",
            result
        )

    def test_threshold_boundary(self):

        result = self.make_explanation(score=0.60)

        self.assertIn(
            "**Prediction:** Diabetes-positive class",
            result
        )

    def test_positive_contribution(self):

        result = self.make_explanation()

        self.assertIn(
            "**A:** pushes the raw model output "
            "toward the positive class (+0.8000).",
            result
        )

    def test_negative_contribution(self):

        result = self.make_explanation()

        self.assertIn(
            "**B:** pushes the raw model output "
            "toward the negative class (-0.4000).",
            result
        )

    def test_contribution_order(self):

        result = self.make_explanation(
            feature_names=["A", "B", "C"],
            shap_values=[0.2, 0.9, 0.5]
        )

        self.assertLess(
            result.index("**B:**"),
            result.index("**C:**")
        )

        self.assertLess(
            result.index("**C:**"),
            result.index("**A:**")
        )

    def test_top_five_limit(self):

        result = self.make_explanation(
            feature_names=[
                f"Feature_{i}" for i in range(6)
            ],
            shap_values=[6, 5, 4, 3, 2, 1]
        )

        self.assertIn("**Feature_4:**", result)
        self.assertNotIn("**Feature_5:**", result)

    def test_zero_contributions(self):

        result = self.make_explanation(
            shap_values=[0, 0, 0]
        )

        self.assertIn(
            "No positive SHAP contributions.",
            result
        )

        self.assertIn(
            "No negative SHAP contributions.",
            result
        )

    def test_custom_feature_labels(self):

        result = self.make_explanation(
            feature_labels={"A": "Custom Label"}
        )

        self.assertIn("**Custom Label:**", result)
        self.assertNotIn("**A:**", result)

    def test_recorded_outcome_types(self):

        cases = [
            (0.2, 0, "True Negative"),
            (0.8, 1, "True Positive"),
            (0.8, 0, "False Positive"),
            (0.2, 1, "False Negative")
        ]

        for score, actual, expected in cases:

            with self.subTest(
                score=score,
                actual=actual
            ):

                result = self.make_explanation(
                    score=score,
                    actual=actual
                )

                self.assertIn(
                    f"**Classification Outcome:** {expected}",
                    result
                )

    def test_optional_actual_outcome(self):

        result = self.make_explanation(actual=None)

        self.assertNotIn(
            "Comparison with Recorded Outcome",
            result
        )

    def test_scientific_limitations(self):

        result = self.make_explanation()

        warnings = [
            "not calibrated clinical probabilities",
            "do not establish medical causality",
            "does not predict future diabetes onset",
            "not a medical diagnosis",
            "research and educational purposes only",
            "log-odds"
        ]

        for warning in warnings:

            with self.subTest(warning=warning):

                self.assertIn(warning, result)

    def test_explanation_reproducibility(self):

        self.assertEqual(
            self.make_explanation(),
            self.make_explanation()
        )

    # 3. Invalid input tests

    def test_invalid_scores(self):

        for value in [
            -0.1, 1.1, np.nan,
            np.inf, -np.inf, "invalid", True
        ]:

            with self.subTest(value=value):

                with self.assertRaises(ValueError):

                    self.make_explanation(score=value)

    def test_invalid_thresholds(self):

        for value in [
            -0.1, 0, 1, 1.1,
            np.nan, np.inf, "invalid", True
        ]:

            with self.subTest(value=value):

                with self.assertRaises(ValueError):

                    self.make_explanation(threshold=value)

    def test_mismatched_feature_count(self):

        with self.assertRaises(ValueError):

            self.make_explanation(
                shap_values=[0.1, 0.2]
            )

    def test_invalid_shap_values(self):

        for values in [
            [0.1, np.nan, 0.2],
            [0.1, np.inf, 0.2],
            [0.1, "invalid", 0.2],
            [[0.1, 0.2, 0.3]]
        ]:

            with self.subTest(values=values):

                with self.assertRaises(ValueError):

                    self.make_explanation(
                        shap_values=values
                    )

    def test_empty_features(self):

        with self.assertRaises(ValueError):

            self.make_explanation(
                feature_names=[],
                shap_values=[]
            )

    def test_duplicate_features(self):

        with self.assertRaises(ValueError):

            self.make_explanation(
                feature_names=["A", "A", "C"]
            )

    def test_invalid_feature_names(self):

        for names in [
            ["A", "", "C"],
            ["A", 123, "C"],
            "ABC"
        ]:

            with self.subTest(names=names):

                with self.assertRaises(ValueError):

                    self.make_explanation(
                        feature_names=names
                    )

    def test_invalid_feature_labels(self):

        for labels in [
            ["A", "B"],
            {"A": 123},
            {"A": ""}
        ]:

            with self.subTest(labels=labels):

                with self.assertRaises(ValueError):

                    self.make_explanation(
                        feature_labels=labels
                    )

    def test_invalid_actual_outcome(self):

        for actual in [
            -1, 2, 0.5, np.nan,
            np.inf, "invalid", True
        ]:

            with self.subTest(actual=actual):

                with self.assertRaises(ValueError):

                    self.make_explanation(actual=actual)

    # 4. Integration test

    def test_real_model_explanations(self):

        for i in range(100):

            with self.subTest(record=i):

                result = generate_local_explanation(
                    score=self.scores[i],
                    threshold=self.threshold,
                    shap_values=self.values[i],
                    feature_names=self.features
                )

                expected = (
                    "Diabetes-positive class"
                    if self.scores[i] >= self.threshold
                    else "Diabetes-negative class"
                )

                self.assertIn(
                    f"**Prediction:** {expected}",
                    result
                )

                self.assertIn(
                    "Scientific Limitations",
                    result
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)