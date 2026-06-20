"""
ApiTests.py — unit tests for the Flask API using the test client (no server
needed). Exercises health, predict for a specific country AND 'all', the logs
endpoint, and the monitor endpoint. Runs entirely in test mode.
"""
import json
import unittest

from unittests.fixtures import ensure_test_models
import app as app_module


class ApiTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        ensure_test_models()
        app_module.app.testing = True
        cls.client = app_module.app.test_client()

    def test_01_health(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["status"], "ok")

    def test_02_predict_all(self):
        r = self.client.post("/predict", data=json.dumps(
            {"country": "all", "year": 2019, "month": 6, "day": 1, "test": True}),
            content_type="application/json")
        self.assertEqual(r.status_code, 200)
        body = r.get_json()
        self.assertEqual(body["country"], "all")
        self.assertGreater(body["y_pred"], 0)

    def test_03_predict_specific_country(self):
        r = self.client.post("/predict", data=json.dumps(
            {"country": "germany", "year": 2019, "month": 6, "day": 1, "test": True}),
            content_type="application/json")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["country"], "germany")

    def test_04_predict_get_querystring(self):
        r = self.client.get("/predict?country=all&year=2019&month=6&day=1&test=true")
        self.assertEqual(r.status_code, 200)
        self.assertIn("y_pred", r.get_json())

    def test_05_predict_unknown_model_404(self):
        r = self.client.post("/predict", data=json.dumps(
            {"country": "atlantis", "year": 2019, "month": 6, "day": 1, "test": True}),
            content_type="application/json")
        self.assertEqual(r.status_code, 404)

    def test_06_logs_endpoint(self):
        r = self.client.get("/logs/predict")
        self.assertEqual(r.status_code, 200)
        self.assertIn("lines", r.get_json())

    def test_07_monitor_endpoint(self):
        r = self.client.get("/monitor?country=all&test=true")
        self.assertEqual(r.status_code, 200)
        self.assertIn("drift", r.get_json())


if __name__ == "__main__":
    unittest.main(verbosity=2)
