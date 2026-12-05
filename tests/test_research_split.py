from pathlib import Path
import hashlib
import unittest

import joblib
import numpy as np


BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = BASE_DIR / "models/diabetes_model.joblib"
SPLIT_PATH = BASE_DIR / "models/research_split.npz"


class TestResearchSplit(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.artifact = joblib.load(MODEL_PATH)

        with np.load(SPLIT_PATH, allow_pickle=False) as data:
            cls.train_idx = data["train_idx"]
            cls.test_idx = data["test_idx"]

        cls.total_records = (
            cls.artifact["training_records"]
            + cls.artifact["internal_test_records"]
        )

    def test_split_file_exists(self):
        self.assertTrue(SPLIT_PATH.is_file())

    def test_training_record_count(self):
        self.assertEqual(
            len(self.train_idx),
            self.artifact["training_records"]
        )

    def test_test_record_count(self):
        self.assertEqual(
            len(self.test_idx),
            self.artifact["internal_test_records"]
        )

    def test_index_dimensions(self):
        self.assertEqual(self.train_idx.ndim, 1)
        self.assertEqual(self.test_idx.ndim, 1)

    def test_index_types(self):
        self.assertIn(self.train_idx.dtype.kind, "iu")
        self.assertIn(self.test_idx.dtype.kind, "iu")

    def test_training_fingerprint(self):
        digest = hashlib.sha256(
            np.asarray(self.train_idx, dtype="<i8").tobytes()
        ).hexdigest()

        self.assertEqual(
            digest,
            self.artifact["split_fingerprints"][
                "training_indices_sha256"
            ]
        )

    def test_test_fingerprint(self):
        digest = hashlib.sha256(
            np.asarray(self.test_idx, dtype="<i8").tobytes()
        ).hexdigest()

        self.assertEqual(
            digest,
            self.artifact["split_fingerprints"][
                "test_indices_sha256"
            ]
        )

    def test_training_indices_unique(self):
        self.assertEqual(
            len(np.unique(self.train_idx)),
            len(self.train_idx)
        )

    def test_test_indices_unique(self):
        self.assertEqual(
            len(np.unique(self.test_idx)),
            len(self.test_idx)
        )

    def test_no_split_overlap(self):
        self.assertEqual(
            len(np.intersect1d(self.train_idx, self.test_idx)),
            0
        )

    def test_index_bounds(self):
        for indices in [self.train_idx, self.test_idx]:
            self.assertTrue(np.all(indices >= 0))
            self.assertTrue(np.all(indices < self.total_records))

    def test_complete_dataset_coverage(self):
        combined = np.concatenate([
            self.train_idx,
            self.test_idx
        ])

        np.testing.assert_array_equal(
            np.sort(combined),
            np.arange(self.total_records)
        )


if __name__ == "__main__":
    unittest.main()