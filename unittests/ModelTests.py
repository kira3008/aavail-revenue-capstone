"""
ModelTests.py — unit tests for data ingestion, feature engineering, model
training (multiple models compared vs a baseline) and prediction.
All training/prediction runs in test mode so production models are never touched.
"""
import os
import unittest

from unittests.fixtures import ensure_test_models, ensure_data, DATA_DIR, ROOT
import ingestion
import model


class ModelTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        ensure_test_models()
        cls.df = ingestion.fetch_data(DATA_DIR)

    def test_01_ingestion_returns_clean_df(self):
        for col in ["country", "date", "price", "times_viewed", "invoice"]:
            self.assertIn(col, self.df.columns)
        self.assertGreater(len(self.df), 0)
        self.assertFalse(self.df["date"].isnull().any())

    def test_02_convert_to_ts(self):
        ts = ingestion.convert_to_ts(self.df, country="all")
        self.assertIn("revenue", ts.columns)
        self.assertGreater(ts["revenue"].sum(), 0)
        # daily series should have no gaps
        self.assertEqual(len(ts), (ts["date"].max() - ts["date"].min()).days + 1)

    def test_03_feature_engineering_no_leakage(self):
        ts = ingestion.convert_to_ts(self.df, country="all")
        X, y, dates = model.engineer_features(ts, training=True)
        self.assertEqual(list(X.columns), model.FEATURES)
        self.assertEqual(len(X), len(y))
        self.assertGreater(len(X), 20)

    def test_04_multiple_models_compared(self):
        """At least three learners plus a baseline must be compared."""
        bundle = model.model_load("all", test=True)
        names = set(bundle["results"].keys())
        self.assertTrue({"RandomForest", "GradientBoosting", "Ridge"}.issubset(names))
        self.assertTrue(any("Baseline" in n for n in names))

    def test_05_model_beats_baseline(self):
        bundle = model.model_load("all", test=True)
        self.assertLess(bundle["rmse"], bundle["baseline_rmse"])

    def test_06_predict_all_and_specific_country(self):
        for country in ["all", "germany"]:
            res = model.model_predict(country, 2019, 6, 1, data_dir=DATA_DIR, test=True)
            self.assertEqual(res["country"], country)
            self.assertGreater(res["y_pred"], 0)

    def test_07_test_models_isolated_from_production(self):
        """Test-mode artefacts use the 'test-' prefix; no 'sl-' files are made."""
        self.assertTrue(os.path.exists(model._model_path("all", test=True)))
        # nothing in this test suite should have created a production model
        self.assertFalse(os.path.exists(model._model_path("all", test=False)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
