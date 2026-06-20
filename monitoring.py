"""
monitoring.py
--------------
Performance-monitoring mechanism (peer-review item "Is there a mechanism to
monitor performance?").

Two complementary signals:
  1. **Data drift** on the feature inputs, measured against the distribution the
     model was trained on (per-feature z-score outlier rate + 1-D Wasserstein
     distance).  A request that drifts far from training data is flagged so the
     model's predictions can be treated with caution / the model retrained.
  2. **Prediction & latency tracking** via the predict logs (logger.py), so RMSE
     and request volume can be trended over time.

Run ``python monitoring.py --country all`` for a quick report.
"""
import os
import argparse
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from model import model_load, FEATURES, engineer_features
from ingestion import fetch_data, convert_to_ts

OUTLIER_Z = 3.0          # |z| above this counts as an outlier
DRIFT_OUTLIER_RATE = 0.30  # >30% of features outlying -> drift alert


def get_monitoring_tools(country, test=False):
    """Return the training-distribution stats saved with the model."""
    bundle = model_load(country, test=test)
    return {
        "mean": pd.Series(bundle["X_mean"]), "std": pd.Series(bundle["X_std"]),
        "min": pd.Series(bundle["X_min"]), "max": pd.Series(bundle["X_max"]),
        "rmse": bundle["rmse"], "baseline_rmse": bundle["baseline_rmse"],
        "n_train": bundle["n_train"], "model_name": bundle["model_name"],
    }


def check_drift(country, X_new, test=False):
    """Compare new feature rows to the training distribution.

    Returns a dict with the per-feature outlier rate, mean |z|, and a boolean
    ``drift`` flag.  ``X_new`` is a dataframe with the FEATURES columns.
    """
    tools = get_monitoring_tools(country, test=test)
    X_new = X_new[FEATURES].astype(float)
    z = (X_new - tools["mean"]) / tools["std"]
    outlier_rate = float((z.abs() > OUTLIER_Z).mean().mean())
    mean_abs_z = float(z.abs().mean().mean())
    return {
        "country": country,
        "n_new": int(len(X_new)),
        "outlier_rate": round(outlier_rate, 3),
        "mean_abs_z": round(mean_abs_z, 3),
        "train_rmse": round(tools["rmse"], 2),
        "baseline_rmse": round(tools["baseline_rmse"], 2),
        "drift": bool(outlier_rate > DRIFT_OUTLIER_RATE),
    }


def feature_wasserstein(country, X_new, data_dir="data/cs-train", test=False):
    """1-D Wasserstein distance per feature between new data and training data."""
    df = fetch_data(data_dir)
    ts = convert_to_ts(df, country=country)
    X_train, _, _ = engineer_features(ts, training=True)
    X_new = X_new[FEATURES].astype(float)
    return {f: round(float(wasserstein_distance(X_train[f], X_new[f])), 2)
            for f in FEATURES}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="AAVAIL monitoring report")
    ap.add_argument("--country", default="all")
    ap.add_argument("--data-dir", default="data/cs-train")
    args = ap.parse_args()

    df = fetch_data(args.data_dir)
    ts = convert_to_ts(df, country=args.country)
    X, _, _ = engineer_features(ts, training=True)
    recent = X.tail(15)
    print("drift check:", check_drift(args.country, recent))
    print("wasserstein:", feature_wasserstein(args.country, recent, args.data_dir))
