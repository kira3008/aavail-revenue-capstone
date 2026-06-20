"""
logger.py
----------
Append-only CSV logging for training runs and predictions.

Test/production **isolation** (peer-review item "isolate read/write unit tests
from production models and logs"): every function takes ``test=True/False`` and
writes to a *separate* file:
    logs/train-test.log     vs  logs/train-prod.log
    logs/predict-test.log   vs  logs/predict-prod.log
Unit tests only ever touch the ``*-test.log`` files, so they can never corrupt
production logs.
"""
import os
import time
import csv
from datetime import date

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
os.makedirs(LOG_DIR, exist_ok=True)


def _logfile(kind, test):
    tag = "test" if test else "prod"
    return os.path.join(LOG_DIR, f"{kind}-{tag}.log")


def _write(path, header, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(header)
        w.writerow(row)


def update_train_log(tag, period, rmse, runtime, model_version,
                     model_note, test=False):
    """Record one model-training run."""
    path = _logfile("train", test)
    header = ["unique_id", "timestamp", "tag", "train_period", "rmse",
              "model_version", "model_note", "runtime"]
    row = [int(time.time()), str(date.today()), tag, str(period),
           round(float(rmse), 4), model_version, model_note, runtime]
    _write(path, header, row)
    return path


def update_predict_log(country, y_pred, target_date, runtime,
                       model_version, test=False):
    """Record one prediction request."""
    path = _logfile("predict", test)
    header = ["unique_id", "timestamp", "country", "y_pred", "target_date",
              "model_version", "runtime"]
    row = [int(time.time()), str(date.today()), country, round(float(y_pred), 2),
           target_date, model_version, runtime]
    _write(path, header, row)
    return path


if __name__ == "__main__":
    print("train log  ->", update_train_log("all", ("2017-11", "2019-05"),
                                             1234.5, "00:00:02", "0.1", "demo", test=True))
    print("predict log->", update_predict_log("all", 98765.0, "2019-06-01",
                                               "00:00:00", "0.1", test=True))
