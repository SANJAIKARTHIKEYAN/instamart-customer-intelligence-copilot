"""Regression checks against artifacts from python run_all.py."""
import json
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.part_b import lapse_prediction as lapse
from src.part_c import token_budget as budget


class LapseChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = lapse.build_dataset(*lapse.load_data())
        cls.train, cls.test = train_test_split(
            cls.data, test_size=0.2, stratify=cls.data.lapsed, random_state=42
        )
        cls.report = json.loads(lapse.METRICS_FILE.read_text())

    def test_no_label_month_orders_in_feature_aggregation(self):
        customers, orders, products = lapse.load_data()
        self.assertFalse(customers.age.isna().any())
        self.assertFalse(orders.loc[orders.status == "completed", "delivery_minutes"].isna().any())
        future = orders.order_ts >= lapse.CUTOFF
        orders.loc[future, ["delivery_minutes", "order_amount"]] = 999999
        changed = lapse.build_dataset(customers, orders, products)
        pd.testing.assert_frame_equal(self.data[lapse.FEATURES], changed[lapse.FEATURES])

    def test_balancing_preserves_fold_boundaries(self):
        y = self.train.lapsed
        for train, valid in StratifiedKFold(5).split(self.train, y):
            sampled = lapse.balanced_indices(train, y)
            self.assertEqual(set(train), set(sampled))
            self.assertFalse(set(valid).intersection(sampled))
            self.assertEqual(y.iloc[sampled].value_counts().nunique(), 1)

    def test_predictors_complete(self):
        self.assertEqual(len(lapse.FEATURES), 11)
        self.assertFalse(self.data[lapse.FEATURES].isna().any().any())
        saved = pd.read_csv(lapse.RETENTION_FILE)
        self.assertEqual(list(saved), ["customer_id", "lapse_probability", "actually_lapsed"])
        self.assertEqual(saved.actually_lapsed.sum(), 1)

    def test_selection_and_refit(self):
        scores = self.report["training_cv"]
        self.assertEqual(set(scores), {"Logistic Regression", "Random Forest"})
        for candidate in scores.values():
            self.assertEqual(len(candidate["fold_f1"]), 5)
            self.assertAlmostEqual(np.mean(candidate["fold_f1"]), candidate["best_cv_f1"])
        measured = self.report["candidate_test_metrics"]
        self.assertEqual(set(measured), set(scores))
        self.assertEqual(self.report["oversampled_logistic_regression"]["class_counts"], {"0": 570, "1": 570})
        winner = max(measured, key=lambda name: measured[name]["f1"])
        self.assertEqual(winner, self.report["selected_model"])
        model = joblib.load(lapse.MODEL_FILE)
        rows = np.arange(len(self.train))
        numeric = model["preprocessor"].named_transformers_["numeric"]
        expected = self.train.iloc[rows][lapse.NUMERIC].median()
        np.testing.assert_allclose(numeric["imputer"].statistics_, expected)
        self.assertEqual(numeric["scaler"].n_samples_seen_, len(rows))
        metrics = lapse.evaluate(model, self.test[lapse.FEATURES], self.test.lapsed)
        self.assertEqual(metrics, self.report["selected_test_metrics"])

    def test_holdout_unchanged_and_ranking_correct(self):
        original = self.test.rename(columns={"lapsed": "actual_lapsed"}).reset_index(drop=True)
        history = lapse.ROOT / "reports/before/lapse_test_predictions.csv"
        if history.exists():
            prior = pd.read_csv(history)
            for key in ("customer_id", "actual_lapsed"):
                pd.testing.assert_series_equal(prior[key], original[key])
        current = pd.read_csv(lapse.PREDICTIONS_FILE)
        keys = ["customer_id", "actual_lapsed"]
        pd.testing.assert_frame_equal(original[keys], current[keys])
        segments = pd.read_csv(lapse.SEGMENTS_FILE)
        premium = current.merge(segments, validate="one_to_one").query("is_premium == True")
        top = premium.nlargest(10, "lapse_probability")
        saved = pd.read_csv(lapse.RETENTION_FILE)
        self.assertEqual(top.customer_id.tolist(), saved.customer_id.tolist())
        self.assertEqual(top.actual_lapsed.tolist(), saved.actually_lapsed.tolist())


class BudgetChecks(unittest.TestCase):
    def test_soft_limit(self):
        expected = pd.read_csv(budget.OUTPUT_DIR / "triage_budget_demo.csv")
        first = int(expected.loc[expected.tokens_used > 0, "tokens_used"].iloc[0])
        with patch.object(pd.DataFrame, "to_csv"):
            for limit, calls in [(0, 0), (1, 1), (first, 1), (first + 1, 2)]:
                with self.subTest(limit=limit), patch.object(
                    budget, "call_with_retry", wraps=budget.call_with_retry
                ) as call:
                    rows, total, _, _ = budget.run_budget_demo(limit)
                    self.assertEqual(call.call_count, calls)
                    self.assertEqual(total, rows.tokens_used.sum())
                    self.assertEqual(total, expected.tokens_used[expected.tokens_used > 0].head(calls).sum())
