"""
LoggerTests.py — unit tests for the logging module, including the requirement
that read/write tests are isolated from the production logs.
"""
import os
import csv
import unittest

from unittests.fixtures import ROOT  # noqa
import logger


class LoggerTests(unittest.TestCase):

    def setUp(self):
        # start each test from a clean *test* log; never touch prod logs
        for kind in ["train", "predict"]:
            p = logger._logfile(kind, test=True)
            if os.path.exists(p):
                os.remove(p)

    def test_01_train_log_written(self):
        path = logger.update_train_log(
            "all", ("2017-11", "2019-05"), 1234.5, "00:00:02", "0.1", "RF", test=True)
        self.assertTrue(os.path.exists(path))
        with open(path) as fh:
            rows = list(csv.reader(fh))
        self.assertEqual(rows[0][0], "unique_id")       # header
        self.assertEqual(len(rows), 2)                  # header + 1 row

    def test_02_predict_log_written(self):
        path = logger.update_predict_log(
            "all", 98765.0, "2019-06-01", "0.01s", "0.1", test=True)
        self.assertTrue(os.path.exists(path))
        with open(path) as fh:
            rows = list(csv.reader(fh))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1][2], "all")             # country column

    def test_03_appends_rather_than_overwrites(self):
        for _ in range(3):
            logger.update_predict_log("germany", 1.0, "2019-06-01", "0.0s", "0.1", test=True)
        with open(logger._logfile("predict", test=True)) as fh:
            rows = list(csv.reader(fh))
        self.assertEqual(len(rows), 4)                  # header + 3

    def test_04_test_logs_isolated_from_production(self):
        """Writing test logs must not create or modify the production logs."""
        prod = logger._logfile("predict", test=False)
        before = os.path.getmtime(prod) if os.path.exists(prod) else None
        logger.update_predict_log("all", 5.0, "2019-06-01", "0.0s", "0.1", test=True)
        after = os.path.getmtime(prod) if os.path.exists(prod) else None
        self.assertEqual(before, after)                 # prod untouched
        # the two paths must genuinely differ
        self.assertNotEqual(logger._logfile("predict", True),
                            logger._logfile("predict", False))


if __name__ == "__main__":
    unittest.main(verbosity=2)
