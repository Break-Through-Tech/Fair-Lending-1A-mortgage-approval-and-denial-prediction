"""Regression tests for leakage, nominal encoding, fairness math, and inference."""

import json
from pathlib import Path
import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd

from fair_lending.data import BASE_NUMERIC_FEATURES, CATEGORICAL_FEATURES, EXCLUDED_OUTCOME_FEATURES
from fair_lending.data import FEATURES, PROTECTED_COLUMNS, load_study, prepare_features
from fair_lending.fairness import audit_groups
from fair_lending.modeling import make_candidates, make_preprocessor
from fair_lending.predict import predict_csv
from fair_lending.train import choose_threshold, split_indices, validate_temporal_dataset


def example_rows(count=120):
    raw = pd.DataFrame({column: np.arange(count, dtype=float) + 1 for column in BASE_NUMERIC_FEATURES})
    raw["applicant_income_000s"] = np.tile([50.0, 100.0, 150.0], count // 3 + 1)[:count]
    raw["hud_median_family_income"] = 100000.0
    raw["loan_amount_000s"] = np.tile([100.0, 300.0], count // 2 + 1)[:count]
    for column in CATEGORICAL_FEATURES:
        raw[column] = "CFPB" if column == "agency_abbr" else "Albany" if column == "county_name" else 1
    raw["action_taken"] = np.tile([1, 2, 3], count // 3 + 1)[:count]
    raw["respondent_id"] = [f"{index % 10:010d}" for index in range(count)]
    raw["applicant_race_1"] = 5
    raw["applicant_sex"] = np.tile([1, 2], count // 2 + 1)[:count]
    raw["applicant_ethnicity"] = 2
    raw["purchaser_type"] = np.where(raw["action_taken"] == 3, 0, 1)
    raw["denial_reason_1"] = np.where(raw["action_taken"] == 3, 1, np.nan)
    return raw


class DataTests(unittest.TestCase):
    def test_lender_encoding_cross_fits_and_uses_prior_for_unknown_lenders(self):
        raw = example_rows(120)
        raw["respondent_id"] = [f"{index:010d}" for index in range(len(raw))]
        features = prepare_features(raw)
        self.assertEqual(features.loc[1, "lender_key"], "CFPB:0000000001")
        processor = make_preprocessor(native_categories=True)
        y = (raw["action_taken"] != 3).astype(int)
        transformed = processor.fit_transform(features, y)
        self.assertTrue(((transformed[:, -1] > 0) & (transformed[:, -1] < 1)).all())
        self.assertFalse(np.allclose(transformed[:, -1], y))
        unseen = features.iloc[:1].copy()
        unseen["lender_key"] = "CFPB:never_seen"
        encoder = processor.named_transformers_["lender"]
        self.assertAlmostEqual(processor.transform(unseen)[0, -1], encoder.target_mean_)

    def test_labels_and_outcome_features_never_enter_predictors(self):
        raw = example_rows(12)
        raw.loc[:6, "action_taken"] = [1, 2, 3, 4, 5, 6, 7]
        with tempfile.TemporaryDirectory() as folder:
            csv = Path(folder) / "input.csv"
            raw.to_csv(csv, index=False)
            features, target, groups, metadata = load_study(csv)
        self.assertEqual(target.loc[:2].tolist(), [1, 1, 0])
        self.assertTrue(set([3, 4, 5, 6]).isdisjoint(target.index))
        self.assertTrue(set(PROTECTED_COLUMNS + EXCLUDED_OUTCOME_FEATURES).isdisjoint(features.columns))
        self.assertEqual(features.columns.tolist(), FEATURES)
        self.assertEqual(features.index.tolist(), groups.index.tolist())
        self.assertEqual(metadata["excluded_rows"], 4)

    def test_ratios_have_consistent_units_and_no_infinities(self):
        raw = example_rows(6)
        raw.loc[0, "loan_amount_000s"] = 300
        raw.loc[0, "applicant_income_000s"] = 100
        raw.loc[1, "applicant_income_000s"] = 0
        features = prepare_features(raw)
        self.assertEqual(features.loc[0, "loan_to_income"], 3)
        self.assertEqual(features.loc[0, "loan_to_area_income"], 3)
        self.assertTrue(pd.isna(features.loc[1, "loan_to_income"]))

    def test_preprocessor_does_not_learn_test_medians_or_categories(self):
        raw = example_rows(30)
        raw.loc[:9, "applicant_income_000s"] = np.nan
        training = prepare_features(raw)
        preprocessor = make_preprocessor()
        preprocessor.fit(training, (raw["action_taken"] != 3).astype(int))
        imputer = preprocessor.named_transformers_["numeric"].named_steps["imputer"]
        original = imputer.statistics_.copy()
        held_out = raw.iloc[:2].copy()
        held_out["applicant_income_000s"] = 10**12
        held_out["county_name"] = "A previously unseen county"
        transformed = preprocessor.transform(prepare_features(held_out))
        np.testing.assert_equal(imputer.statistics_, original)
        self.assertTrue(np.isfinite(transformed).all())
        self.assertEqual(original[0], 100)

    def test_nominal_codes_use_categorical_transformer(self):
        preprocessor = make_preprocessor()
        mapping = {name: columns for name, _, columns in preprocessor.transformers}
        self.assertIn("loan_type", mapping["categorical"])
        self.assertNotIn("loan_type", mapping["numeric"])

    def test_missing_inference_columns_fail_clearly(self):
        with self.assertRaisesRegex(ValueError, "loan_amount_000s"):
            prepare_features(example_rows().drop(columns="loan_amount_000s"))

    def test_stratified_splits_are_disjoint_and_repeatable(self):
        target = pd.Series([0, 1] * 100)
        splits = split_indices(target, 42)
        self.assertEqual([len(part) for part in splits], [120, 40, 40])
        self.assertEqual(len(set(np.concatenate(splits))), len(target))
        for original, repeated in zip(splits, split_indices(target, 42)):
            np.testing.assert_array_equal(original, repeated)


class AuditTests(unittest.TestCase):
    def test_temporal_validation_rejects_reused_or_wrong_year_or_state(self):
        training = {"csv_sha256": "training", "years": [2015], "states": ["NY"]}
        external = {"csv_sha256": "external", "years": [2016], "states": ["NY"]}
        validate_temporal_dataset(training, external)
        for change in [{"csv_sha256": "training"}, {"years": [2015]}, {"years": []}, {"states": ["NJ"]}]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_temporal_dataset(training, {**external, **change})

    def test_known_group_gap_math(self):
        target = [1, 1, 0, 0, 1, 1, 0, 0]
        probabilities = [.9, .8, .7, .1, .9, .2, .1, .1]
        groups = pd.DataFrame({"sex": ["A"] * 4 + ["B"] * 4})
        table, summary = audit_groups(target, probabilities, groups, .5, min_group_size=1, min_outcome_size=1)
        self.assertAlmostEqual(summary["sex"]["demographic_parity_difference"], .5)
        self.assertAlmostEqual(summary["sex"]["demographic_parity_ratio"], 1 / 3)
        self.assertAlmostEqual(summary["sex"]["equalized_odds_difference"], .5)
        self.assertEqual(table["count"].sum(), len(target))

    def test_unknown_and_undefined_groups_do_not_produce_false_zero_gaps(self):
        groups = pd.DataFrame({"race": ["White", "White", "Not reported", "Not reported"]})
        table, summary = audit_groups([1, 1, 0, 0], [.9, .8, .1, .2], groups, .5, 1, 1)
        white = table[table["group"] == "White"].iloc[0]
        self.assertTrue(pd.isna(white["approval_fpr"]))
        self.assertIsNone(summary["race"]["demographic_parity_difference"])
        self.assertIsNone(summary["race"]["equalized_odds_difference"])
        self.assertIn("Not reported", summary["race"]["excluded_dp_groups"])
        json.dumps(summary, allow_nan=False)

    def test_threshold_can_improve_denial_detection(self):
        threshold = choose_threshold(pd.Series([0, 0, 1, 1]), np.array([.6, .65, .8, .9]))
        self.assertGreater(threshold, .65)
        self.assertLessEqual(threshold, .8)


class InferenceTests(unittest.TestCase):
    def test_native_boosting_handles_unseen_category_and_missing_income(self):
        raw = example_rows(300)
        pipeline, _ = make_candidates()["hist_gradient_boosting"]
        pipeline.set_params(classifier__max_iter=5, classifier__early_stopping=False)
        pipeline.fit(prepare_features(raw), (raw["action_taken"] != 3).astype(int))
        unseen = raw.iloc[:3].copy()
        unseen["county_name"] = "Unseen county"
        unseen["applicant_income_000s"] = np.nan
        probabilities = pipeline.predict_proba(prepare_features(unseen))
        self.assertTrue(np.isfinite(probabilities).all())
        np.testing.assert_allclose(probabilities.sum(axis=1), 1)

    def test_saved_pipeline_round_trip_without_labels_or_demographics(self):
        raw = example_rows()
        features = prepare_features(raw)
        target = (raw["action_taken"] != 3).astype(int)
        pipeline, _ = make_candidates()["logistic_regression"]
        pipeline.fit(features, target)
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            joblib.dump({"pipeline": pipeline, "threshold": .7}, folder / "model.joblib")
            inference = raw.drop(columns=PROTECTED_COLUMNS + ["action_taken", "purchaser_type", "denial_reason_1"])
            inference.to_csv(folder / "input.csv", index=False)
            output = predict_csv(folder / "model.joblib", folder / "input.csv", folder / "nested" / "output.csv")
            expected = pipeline.predict_proba(features)[:, 1]
            np.testing.assert_allclose(output["historical_approval_score"], expected)
            np.testing.assert_array_equal(output["predicted_historical_approval"], expected >= .7)
            self.assertTrue((folder / "nested" / "output.csv").exists())


if __name__ == "__main__":
    unittest.main()
