from pathlib import Path
import hashlib
import json
import unittest

import joblib
import numpy as np
import pandas as pd
import matplotlib.image as mpimg


BASE_DIR = Path(__file__).resolve().parents[1]

REPORT_DIR = BASE_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
MODEL_PATH = BASE_DIR / "models/diabetes_model.joblib"


class TestReports(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.artifact = joblib.load(MODEL_PATH)

        cls.validation = cls.load_json(
            "external_validation_metadata.json"
        )

        cls.optimization = cls.load_json(
            "optimization_metadata.json"
        )

        cls.shap_metadata = cls.load_json(
            "shap_analysis_metadata.json"
        )

        cls.fairness = cls.load_json(
            "fairness_analysis_metadata.json"
        )

        cls.confidence = cls.load_json(
            "confidence_interval_metadata.json"
        )

        cls.overall_ci = pd.read_csv(
            REPORT_DIR / "confidence_intervals_overall.csv"
        )

        cls.subgroup_ci = pd.read_csv(
            REPORT_DIR / "confidence_intervals_subgroups.csv"
        )

        cls.all_ci = pd.read_csv(
            REPORT_DIR / "confidence_intervals_all.csv"
        )

    @staticmethod
    def load_json(filename):

        with open(
            REPORT_DIR / filename,
            encoding="utf-8"
        ) as file:

            return json.load(file)

    # 1. Report file validation

    def test_required_json_reports(self):

        filenames = [
            "optimization_metadata.json",
            "external_preparation_metadata.json",
            "external_validation_metadata.json",
            "shap_analysis_metadata.json",
            "fairness_analysis_metadata.json",
            "confidence_interval_metadata.json"
        ]

        for filename in filenames:

            with self.subTest(file=filename):

                path = REPORT_DIR / filename

                self.assertTrue(path.is_file())
                self.assertGreater(path.stat().st_size, 0)

                self.assertIsInstance(
                    self.load_json(filename),
                    dict
                )

    def test_required_csv_reports(self):

        filenames = [
            "optimized_models.csv",
            "hyperparameter_search_results.csv",
            "threshold_comparison.csv",
            "external_validation_results.csv",
            "external_performance_comparison.csv",
            "external_calibration_results.csv",
            "shap_internal_importance.csv",
            "shap_external_importance.csv",
            "shap_importance_comparison.csv",
            "shap_individual_examples.csv",
            "fairness_internal_2015.csv",
            "fairness_external_2017.csv",
            "fairness_all_groups.csv",
            "fairness_disparities.csv",
            "fairness_temporal_comparison.csv",
            "fairness_low_support_groups.csv",
            "fairness_overall_metrics.csv",
            "confidence_intervals_overall.csv",
            "confidence_intervals_subgroups.csv",
            "confidence_intervals_all.csv",
            "confidence_intervals_skipped_groups.csv"
        ]

        for filename in filenames:

            with self.subTest(file=filename):

                path = REPORT_DIR / filename

                self.assertTrue(path.is_file())

                df = pd.read_csv(path)

                self.assertFalse(df.empty)

    def test_documentation_files(self):

        filenames = [
            "SHAP_ANALYSIS.md",
            "FAIRNESS_ANALYSIS.md",
            "CONFIDENCE_INTERVAL_ANALYSIS.md"
        ]

        for filename in filenames:

            with self.subTest(file=filename):

                path = REPORT_DIR / filename

                self.assertTrue(path.is_file())
                self.assertGreater(path.stat().st_size, 0)

    # 2. Model and metadata consistency

    def test_model_name_consistency(self):

        expected = self.artifact["model_name"]

        reports = [
            self.validation,
            self.shap_metadata,
            self.fairness,
            self.confidence
        ]

        for report in reports:

            self.assertEqual(
                report["model_name"],
                expected
            )

        self.assertEqual(
            self.optimization["selected_model"],
            expected
        )

    def test_threshold_consistency(self):

        expected = self.artifact["threshold"]

        thresholds = [
            self.validation["threshold"],
            self.optimization["selected_threshold"],
            self.shap_metadata["decision_threshold"],
            self.fairness["decision_threshold"],
            self.confidence["decision_threshold"]
        ]

        for threshold in thresholds:

            self.assertAlmostEqual(
                threshold,
                expected
            )

    def test_random_state_consistency(self):

        reports = [
            self.validation,
            self.optimization,
            self.shap_metadata,
            self.fairness,
            self.confidence
        ]

        for report in reports:

            self.assertEqual(
                report["random_state"],
                self.artifact["random_state"]
            )

    def test_model_hash_consistency(self):

        digest = hashlib.sha256()

        with open(MODEL_PATH, "rb") as file:

            for chunk in iter(
                lambda: file.read(1024 * 1024),
                b""
            ):
                digest.update(chunk)

        model_hash = digest.hexdigest()

        self.assertEqual(
            self.validation["model_sha256"],
            model_hash
        )

        self.assertEqual(
            self.confidence["model_sha256"],
            model_hash
        )

    def test_record_count_consistency(self):

        internal = self.artifact["internal_test_records"]
        external = self.artifact["external_validation_records"]

        for report in [self.fairness, self.confidence]:

            self.assertEqual(
                report["internal_records"],
                internal
            )

            self.assertEqual(
                report["external_records"],
                external
            )

    def test_optimization_parameters(self):

        self.assertEqual(
            self.optimization["best_parameters"],
            self.artifact["best_parameters"]
        )

        self.assertEqual(
            self.optimization["selection_metric"],
            "average_precision"
        )

    # 3. Performance validation

    def test_performance_metric_consistency(self):

        for key in ["internal_metrics", "external_metrics"]:

            expected = self.artifact[key]
            reported = self.validation[key]

            for metric, value in expected.items():

                with self.subTest(
                    dataset=key,
                    metric=metric
                ):

                    if isinstance(value, (int, float)):

                        self.assertAlmostEqual(
                            reported[metric],
                            value,
                            delta=1e-8
                        )

                    else:

                        self.assertEqual(
                            reported[metric],
                            value
                        )

    def test_performance_metric_ranges(self):

        metrics = [
            "Accuracy",
            "Balanced_Accuracy",
            "Precision",
            "Recall",
            "Specificity",
            "F1",
            "ROC_AUC",
            "Average_Precision",
            "Brier_Score"
        ]

        for key in ["internal_metrics", "external_metrics"]:

            for metric in metrics:

                with self.subTest(
                    dataset=key,
                    metric=metric
                ):

                    value = self.artifact[key][metric]

                    self.assertTrue(np.isfinite(value))
                    self.assertGreaterEqual(value, 0)
                    self.assertLessEqual(value, 1)

    def test_confusion_matrix_totals(self):

        datasets = [
            (
                "internal_metrics",
                self.artifact["internal_test_records"]
            ),
            (
                "external_metrics",
                self.artifact["external_validation_records"]
            )
        ]

        for key, expected_count in datasets:

            metrics = self.artifact[key]

            total = sum([
                metrics["True_Negatives"],
                metrics["False_Positives"],
                metrics["False_Negatives"],
                metrics["True_Positives"]
            ])

            self.assertEqual(total, expected_count)

    # 4. SHAP report validation

    def test_shap_feature_count(self):

        self.assertEqual(
            self.shap_metadata["feature_count"],
            len(self.artifact["feature_names"])
        )

        self.assertEqual(
            self.shap_metadata["feature_names"],
            self.artifact["feature_names"]
        )

    def test_shap_sample_sizes(self):

        self.assertEqual(
            self.shap_metadata["internal_sample_size"],
            1000
        )

        self.assertEqual(
            self.shap_metadata["external_sample_size"],
            1000
        )

    def test_shap_additivity_errors(self):

        for key in [
            "internal_additivity_max_error",
            "external_additivity_max_error"
        ]:

            error = self.shap_metadata[key]

            self.assertTrue(np.isfinite(error))
            self.assertGreaterEqual(error, 0)
            self.assertLessEqual(error, 1e-6)

    def test_shap_rank_correlation(self):

        value = self.shap_metadata["rank_correlation"]

        self.assertTrue(np.isfinite(value))
        self.assertGreaterEqual(value, -1)
        self.assertLessEqual(value, 1)

    def test_shap_top_five_overlap(self):

        shared = self.shap_metadata["shared_top5_features"]
        count = self.shap_metadata["top5_overlap_count"]

        self.assertEqual(len(shared), count)
        self.assertEqual(len(set(shared)), count)
        self.assertGreaterEqual(count, 0)
        self.assertLessEqual(count, 5)

        self.assertTrue(
            set(shared).issubset(
                self.artifact["feature_names"]
            )
        )

    # 5. Fairness report validation

    def test_fairness_group_counts(self):

        groups = pd.read_csv(
            REPORT_DIR / "fairness_all_groups.csv"
        )

        low_support = pd.read_csv(
            REPORT_DIR / "fairness_low_support_groups.csv"
        )

        self.assertEqual(len(groups), 58)
        self.assertEqual(len(low_support), 2)

        self.assertEqual(
            len(groups),
            self.fairness["evaluated_group_rows"]
        )

        self.assertEqual(
            len(low_support),
            self.fairness["low_support_group_rows"]
        )

    def test_fairness_group_record_totals(self):

        datasets = [
            (
                "fairness_internal_2015.csv",
                self.artifact["internal_test_records"]
            ),
            (
                "fairness_external_2017.csv",
                self.artifact["external_validation_records"]
            )
        ]

        for filename, expected_count in datasets:

            df = pd.read_csv(REPORT_DIR / filename)

            totals = df.groupby("Demographic")["Records"].sum()

            self.assertEqual(len(totals), 4)

            for demographic, count in totals.items():

                with self.subTest(
                    file=filename,
                    demographic=demographic
                ):

                    self.assertEqual(count, expected_count)

    def test_fairness_class_counts(self):

        df = pd.read_csv(
            REPORT_DIR / "fairness_all_groups.csv"
        )

        np.testing.assert_array_equal(
            df["Positive_Records"] + df["Negative_Records"],
            df["Records"]
        )

    def test_fairness_support_thresholds(self):

        self.assertEqual(
            self.fairness["minimum_group_size"],
            self.confidence["minimum_group_size"]
        )

        self.assertEqual(
            self.fairness["minimum_class_size"],
            self.confidence["minimum_class_size"]
        )

    # 6. Confidence interval validation

    def test_confidence_interval_row_counts(self):

        self.assertEqual(len(self.overall_ci), 22)
        self.assertEqual(len(self.subgroup_ci), 448)
        self.assertEqual(len(self.all_ci), 470)

        self.assertEqual(
            len(self.all_ci),
            self.confidence["valid_interval_rows"]
        )

    def test_confidence_interval_combination(self):

        combined = pd.concat(
            [self.overall_ci, self.subgroup_ci],
            ignore_index=True
        )

        keys = [
            "Dataset",
            "Demographic",
            "Group",
            "Metric"
        ]

        expected = combined.sort_values(
            keys
        ).reset_index(drop=True)

        actual = self.all_ci.sort_values(
            keys
        ).reset_index(drop=True)

        pd.testing.assert_frame_equal(
            expected,
            actual,
            check_dtype=False
        )

    def test_confidence_interval_bounds(self):

        lower = self.all_ci["CI_Lower"]
        upper = self.all_ci["CI_Upper"]
        point = self.all_ci["Point_Estimate"]

        for values in [lower, upper, point]:

            self.assertTrue(np.isfinite(values).all())
            self.assertTrue(values.between(0, 1).all())

        self.assertTrue((lower <= upper).all())

    def test_confidence_interval_width(self):

        calculated = (
            self.all_ci["CI_Upper"]
            - self.all_ci["CI_Lower"]
        )

        np.testing.assert_allclose(
            calculated,
            self.all_ci["CI_Width"],
            atol=1e-6,
            rtol=0
        )

    def test_confidence_interval_standard_error(self):

        values = self.all_ci["Bootstrap_SE"]

        self.assertTrue(np.isfinite(values).all())
        self.assertTrue((values >= 0).all())

    def test_confidence_level(self):

        self.assertAlmostEqual(
            self.confidence["confidence_level"],
            0.95
        )

        np.testing.assert_allclose(
            self.all_ci["Confidence_Level"],
            0.95
        )

    def test_bootstrap_iterations(self):

        self.assertEqual(
            self.confidence["bootstrap_iterations"],
            1000
        )

        self.assertTrue(
            (self.all_ci["Requested_Iterations"] == 1000).all()
        )

        self.assertTrue(
            self.all_ci["Valid_Iterations"].between(
                950, 1000
            ).all()
        )

    def test_confidence_point_estimates(self):

        datasets = {
            "2015 Internal": "internal_metrics",
            "2017 External": "external_metrics"
        }

        for _, row in self.overall_ci.iterrows():

            key = datasets[row["Dataset"]]
            metric = row["Metric"]

            expected = self.artifact[key][metric]

            with self.subTest(
                dataset=key,
                metric=metric
            ):

                self.assertAlmostEqual(
                    row["Point_Estimate"],
                    expected,
                    delta=0.0001
                )

    def test_confidence_group_support(self):

        df = self.subgroup_ci

        self.assertTrue(
            (
                df["Records"]
                >= self.confidence["minimum_group_size"]
            ).all()
        )

        for column in [
            "Positive_Records",
            "Negative_Records"
        ]:

            self.assertTrue(
                (
                    df[column]
                    >= self.confidence["minimum_class_size"]
                ).all()
            )

    def test_confidence_verification_flags(self):

        self.assertIs(
            self.confidence["dataset_verification_passed"],
            True
        )

        self.assertIs(
            self.confidence["split_verification_passed"],
            True
        )

        self.assertIs(
            self.confidence["model_retrained"],
            False
        )

    # 7. Figure validation

    def test_required_main_figures(self):

        filenames = [
            "threshold_comparison.png",
            "external_roc_curve.png",
            "external_precision_recall_curve.png",
            "external_confusion_matrices.png",
            "external_normalized_confusion_matrices.png",
            "external_calibration_curve.png",
            "external_score_distributions.png",
            "external_performance_comparison.png",
            "shap_bar.png",
            "shap_beeswarm.png",
            "shap_waterfall.png",
            "shap_external_bar.png",
            "shap_external_beeswarm.png",
            "shap_importance_comparison.png",
            "shap_true_negative_waterfall.png",
            "shap_true_positive_waterfall.png",
            "shap_false_positive_waterfall.png",
            "shap_false_negative_waterfall.png"
        ]

        for filename in filenames:

            with self.subTest(file=filename):

                path = FIGURE_DIR / filename

                self.assertTrue(path.is_file())
                self.assertGreater(path.stat().st_size, 0)

    def test_fairness_figures(self):

        folder = FIGURE_DIR / "fairness"

        demographics = [
            "sex", "age", "education", "income"
        ]

        metrics = [
            "roc_auc",
            "recall",
            "precision",
            "false_positive_rate",
            "false_negative_rate"
        ]

        for demographic in demographics:

            for metric in metrics:

                path = folder / f"{demographic}_{metric}.png"

                with self.subTest(file=path.name):

                    self.assertTrue(path.is_file())
                    self.assertGreater(path.stat().st_size, 0)

        for filename in [
            "disparity_heatmap_2015_internal.png",
            "disparity_heatmap_2017_external.png"
        ]:

            self.assertTrue(
                (folder / filename).is_file()
            )

    def test_confidence_interval_figures(self):

        folder = FIGURE_DIR / "confidence_intervals"

        self.assertTrue(
            (folder / "overall_confidence_intervals.png").is_file()
        )

        demographics = [
            "sex", "age", "education", "income"
        ]

        metrics = [
            "recall",
            "precision",
            "false_positive_rate",
            "false_negative_rate"
        ]

        for demographic in demographics:

            for metric in metrics:

                path = folder / f"{demographic}_{metric}_ci.png"

                with self.subTest(file=path.name):

                    self.assertTrue(path.is_file())
                    self.assertGreater(path.stat().st_size, 0)

    def test_png_files_readable(self):

        figures = list(FIGURE_DIR.rglob("*.png"))

        self.assertGreater(len(figures), 0)

        for path in figures:

            with self.subTest(file=path.name):

                image = mpimg.imread(path)

                self.assertGreaterEqual(image.ndim, 2)
                self.assertGreater(image.shape[0], 0)
                self.assertGreater(image.shape[1], 0)
                self.assertTrue(np.isfinite(image).all())

    # 8. Scientific limitations

    def test_no_clinical_validation_claim(self):

        reports = [
            self.shap_metadata,
            self.fairness,
            self.confidence
        ]

        for report in reports:

            self.assertIs(
                report["clinical_validation"],
                False
            )

    def test_survey_weight_disclosure(self):

        reports = [
            self.shap_metadata,
            self.fairness,
            self.confidence
        ]

        for report in reports:

            self.assertIs(
                report["survey_weights_used"],
                False
            )

    def test_statistical_limitations(self):

        self.assertIs(
            self.confidence["survey_design_accounted_for"],
            False
        )

        self.assertIs(
            self.confidence["multiple_comparison_adjustment"],
            False
        )

        self.assertIs(
            self.fairness["intersectional_analysis"],
            False
        )

        self.assertIs(
            self.fairness["subgroup_threshold_optimization"],
            False
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)