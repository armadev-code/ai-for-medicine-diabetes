from pathlib import Path
import hashlib
import unittest

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold


BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = BASE_DIR / "models/diabetes_model.joblib"

DATA_PATH = (
    BASE_DIR / "data/diabetes_binary_health_indicators_BRFSS2015.csv"
)

EXTERNAL_PATH = (
    BASE_DIR / "data/diabetes_external_2017.csv"
)


class TestData(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.artifact = joblib.load(MODEL_PATH)

        cls.features = cls.artifact["feature_names"]
        cls.target = cls.artifact["target_column"]

        cls.internal = pd.read_csv(DATA_PATH)
        cls.external = pd.read_csv(EXTERNAL_PATH)

        cls.datasets = {
            "2015": cls.internal,
            "2017": cls.external
        }

        cls.binary_features = [
            feature for feature in cls.features
            if feature not in [
                "BMI", "GenHlth", "MentHlth",
                "PhysHlth", "Age", "Education", "Income"
            ]
        ]

        cls.X = cls.internal[cls.features].astype("float64")
        cls.y = cls.internal[cls.target].astype(int)

        cls.groups = pd.util.hash_pandas_object(
            cls.X,
            index=False
        )

        splitter = StratifiedGroupKFold(
            n_splits=5,
            shuffle=True,
            random_state=42
        )

        cls.train_idx, cls.test_idx = next(
            splitter.split(cls.X, cls.y, cls.groups)
        )

    def test_dataset_files_exist(self):

        for path in [DATA_PATH, EXTERNAL_PATH]:

            with self.subTest(path=path.name):
                self.assertTrue(path.is_file())
                self.assertGreater(path.stat().st_size, 0)

    def test_dataset_record_counts(self):

        self.assertEqual(len(self.internal), 253680)
        self.assertEqual(len(self.external), 275854)

    def test_dataset_columns(self):

        expected = set(self.features + [self.target])

        for name, df in self.datasets.items():

            with self.subTest(dataset=name):
                self.assertEqual(set(df.columns), expected)
                self.assertEqual(len(df.columns), 22)

    def test_no_missing_values(self):

        for name, df in self.datasets.items():

            with self.subTest(dataset=name):
                self.assertFalse(df.isna().any().any())

    def test_numeric_columns(self):

        for name, df in self.datasets.items():

            for column in df.columns:

                with self.subTest(dataset=name, column=column):

                    self.assertTrue(
                        pd.api.types.is_numeric_dtype(df[column])
                    )

    def test_finite_values(self):

        for name, df in self.datasets.items():

            with self.subTest(dataset=name):

                self.assertTrue(
                    np.isfinite(
                        df.to_numpy(dtype=float)
                    ).all()
                )

    def test_target_values(self):

        for name, df in self.datasets.items():

            with self.subTest(dataset=name):

                self.assertEqual(
                    set(df[self.target].unique()),
                    {0, 1}
                )

    def test_target_distribution(self):

        self.assertEqual(
            int(self.internal[self.target].sum()),
            35346
        )

        self.assertEqual(
            int(self.external[self.target].sum()),
            38862
        )

    def test_binary_features(self):

        for name, df in self.datasets.items():

            for feature in self.binary_features:

                with self.subTest(dataset=name, feature=feature):

                    self.assertTrue(
                        df[feature].isin([0, 1]).all()
                    )

    def test_integer_values(self):

        for name, df in self.datasets.items():

            with self.subTest(dataset=name):

                values = df.to_numpy(dtype=float)

                self.assertTrue(
                    np.equal(values, np.floor(values)).all()
                )

    def test_feature_ranges(self):

        ranges = {
            "BMI": (12, 98),
            "GenHlth": (1, 5),
            "MentHlth": (0, 30),
            "PhysHlth": (0, 30),
            "Age": (1, 13),
            "Education": (1, 6),
            "Income": (1, 8)
        }

        for name, df in self.datasets.items():

            for feature, (minimum, maximum) in ranges.items():

                with self.subTest(dataset=name, feature=feature):

                    self.assertTrue(
                        df[feature].between(
                            minimum,
                            maximum
                        ).all()
                    )

    def test_target_not_in_features(self):

        self.assertNotIn(
            self.target,
            self.features
        )

    def test_dataset_fingerprints(self):

        paths = {
            "training_dataset_sha256": DATA_PATH,
            "external_dataset_sha256": EXTERNAL_PATH
        }

        for key, path in paths.items():

            with self.subTest(dataset=key):

                digest = hashlib.sha256()

                with open(path, "rb") as file:

                    for chunk in iter(
                        lambda: file.read(1024 * 1024),
                        b""
                    ):
                        digest.update(chunk)

                self.assertEqual(
                    digest.hexdigest(),
                    self.artifact["dataset_fingerprints"][key]
                )

    def test_split_record_counts(self):

        self.assertEqual(len(self.train_idx), 202944)
        self.assertEqual(len(self.test_idx), 50736)

    def test_split_index_separation(self):

        self.assertTrue(
            set(self.train_idx).isdisjoint(
                set(self.test_idx)
            )
        )

    def test_split_full_coverage(self):

        combined = np.concatenate([
            self.train_idx,
            self.test_idx
        ])

        np.testing.assert_array_equal(
            np.sort(combined),
            np.arange(len(self.internal))
        )

    def test_feature_group_separation(self):

        training_groups = set(
            self.groups.iloc[self.train_idx]
        )

        testing_groups = set(
            self.groups.iloc[self.test_idx]
        )

        self.assertTrue(
            training_groups.isdisjoint(testing_groups)
        )

    def test_split_class_presence(self):

        self.assertEqual(
            set(self.y.iloc[self.train_idx].unique()),
            {0, 1}
        )

        self.assertEqual(
            set(self.y.iloc[self.test_idx].unique()),
            {0, 1}
        )

    def test_split_class_balance(self):

        training_prevalence = self.y.iloc[
            self.train_idx
        ].mean()

        testing_prevalence = self.y.iloc[
            self.test_idx
        ].mean()

        self.assertLess(
            abs(training_prevalence - testing_prevalence),
            0.01
        )

    def test_split_fingerprints(self):

        splits = {
            "training_indices_sha256": self.train_idx,
            "test_indices_sha256": self.test_idx
        }

        for key, indices in splits.items():

            with self.subTest(split=key):

                digest = hashlib.sha256(
                    np.asarray(
                        indices,
                        dtype="<i8"
                    ).tobytes()
                ).hexdigest()

                self.assertEqual(
                    digest,
                    self.artifact["split_fingerprints"][key]
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)