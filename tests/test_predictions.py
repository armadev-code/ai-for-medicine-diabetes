from pathlib import Path
import unittest

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    brier_score_loss
)


BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = BASE_DIR / "models/diabetes_model.joblib"

DATA_PATH = (
    BASE_DIR / "data/diabetes_binary_health_indicators_BRFSS2015.csv"
)

EXTERNAL_PATH = (
    BASE_DIR / "data/diabetes_external_2017.csv"
)


class TestPredictions(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.artifact = joblib.load(MODEL_PATH)
        cls.model = cls.artifact["model"]
        cls.features = cls.artifact["feature_names"]
        cls.threshold = cls.artifact["threshold"]
        cls.target = cls.artifact["target_column"]

        df = pd.read_csv(DATA_PATH)

        cls.X = (
            df[cls.features]
            .sample(n=1000, random_state=42)
            .astype("float64")
        )

        cls.probabilities = cls.model.predict_proba(cls.X)
        cls.scores = cls.probabilities[:, 1]

        cls.predictions = (
            cls.scores >= cls.threshold
        ).astype(int)

        external = pd.read_csv(EXTERNAL_PATH)

        cls.external_X = external[cls.features].astype("float64")
        cls.external_y = external[cls.target].astype(int)

        cls.external_scores = cls.model.predict_proba(
            cls.external_X
        )[:, 1]

        cls.external_predictions = (
            cls.external_scores >= cls.threshold
        ).astype(int)

    def test_probability_shape(self):

        self.assertEqual(
            self.probabilities.shape,
            (1000, 2)
        )

    def test_prediction_shape(self):

        self.assertEqual(
            self.predictions.shape,
            (1000,)
        )

    def test_probability_range(self):

        self.assertTrue(
            ((self.probabilities >= 0) &
             (self.probabilities <= 1)).all()
        )

    def test_probability_sum(self):

        np.testing.assert_allclose(
            self.probabilities.sum(axis=1),
            np.ones(len(self.X)),
            atol=1e-10
        )

    def test_finite_probabilities(self):

        self.assertTrue(
            np.isfinite(self.probabilities).all()
        )

    def test_binary_predictions(self):

        self.assertTrue(
            set(self.predictions).issubset({0, 1})
        )

    def test_both_prediction_classes_present(self):

        self.assertEqual(
            set(self.predictions),
            {0, 1}
        )

    def test_threshold_application(self):

        expected = np.where(
            self.scores >= self.threshold,
            1,
            0
        )

        np.testing.assert_array_equal(
            self.predictions,
            expected
        )

    def test_threshold_boundary(self):

        scores = np.array([
            np.nextafter(self.threshold, -np.inf),
            self.threshold,
            np.nextafter(self.threshold, np.inf)
        ])

        predictions = (
            scores >= self.threshold
        ).astype(int)

        np.testing.assert_array_equal(
            predictions,
            [0, 1, 1]
        )

    def test_prediction_reproducibility(self):

        repeated = self.model.predict_proba(self.X)

        np.testing.assert_array_equal(
            self.probabilities,
            repeated
        )

    def test_single_record_prediction(self):

        result = self.model.predict_proba(
            self.X.iloc[[0]]
        )

        self.assertEqual(result.shape, (1, 2))

        np.testing.assert_allclose(
            result[0],
            self.probabilities[0],
            atol=1e-10
        )

    def test_batch_prediction_consistency(self):

        first = self.model.predict_proba(
            self.X.iloc[:500]
        )

        second = self.model.predict_proba(
            self.X.iloc[500:]
        )

        combined = np.concatenate(
            [first, second],
            axis=0
        )

        np.testing.assert_allclose(
            combined,
            self.probabilities,
            atol=1e-10
        )

    def test_raw_output_consistency(self):

        raw_scores = self.model.decision_function(
            self.X
        )

        converted = 1 / (1 + np.exp(-raw_scores))

        np.testing.assert_allclose(
            converted,
            self.scores,
            atol=1e-10
        )

    def test_missing_feature_rejected(self):

        invalid = self.X.drop(
            columns=[self.features[0]]
        )

        with self.assertRaises(ValueError):

            self.model.predict_proba(invalid)

    def test_extra_feature_rejected(self):

        invalid = self.X.copy()
        invalid["UnexpectedFeature"] = 0

        with self.assertRaises(ValueError):

            self.model.predict_proba(invalid)

    def test_wrong_feature_order_rejected(self):

        invalid = self.X[
            list(reversed(self.features))
        ]

        with self.assertRaises(ValueError):

            self.model.predict_proba(invalid)

    def test_empty_input_rejected(self):

        with self.assertRaises(ValueError):

            self.model.predict_proba(
                self.X.iloc[:0]
            )

    def test_non_numeric_input_rejected(self):

        invalid = self.X.iloc[[0]].astype(object).copy()

        invalid.iloc[0, 0] = "invalid"

        with self.assertRaises(ValueError):

            self.model.predict_proba(invalid)

    def test_external_prediction_count(self):

        self.assertEqual(
            len(self.external_predictions),
            275854
        )

    def test_external_score_validity(self):

        self.assertTrue(
            np.isfinite(self.external_scores).all()
        )

        self.assertTrue(
            ((self.external_scores >= 0) &
             (self.external_scores <= 1)).all()
        )

    def test_external_confusion_matrix(self):

        matrix = confusion_matrix(
            self.external_y,
            self.external_predictions,
            labels=[0, 1]
        )

        np.testing.assert_array_equal(
            matrix,
            [
                [188217, 48775],
                [11936, 26926]
            ]
        )

    def test_external_metrics_reproducibility(self):

        y = self.external_y
        pred = self.external_predictions
        scores = self.external_scores

        calculated = {
            "Accuracy": accuracy_score(y, pred),

            "Precision": precision_score(y, pred),

            "Recall": recall_score(y, pred),

            "F1": f1_score(y, pred),

            "ROC_AUC": roc_auc_score(y, scores),

            "Average_Precision": average_precision_score(
                y, scores
            ),

            "Brier_Score": brier_score_loss(
                y, scores
            )
        }

        expected = self.artifact["external_metrics"]

        for metric, value in calculated.items():

            with self.subTest(metric=metric):

                self.assertAlmostEqual(
                    value,
                    expected[metric],
                    delta=0.0001
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)