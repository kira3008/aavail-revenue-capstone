"""
model.py
---------
Train and serve the AAVAIL 30-day revenue forecast.

Covers several peer-review items:
  * "Were multiple models compared?"  -> RandomForest vs GradientBoosting vs
    Ridge are grid-searched per country and the best is kept; metrics for all
    candidates plus a naive baseline are saved to ``models/model-comparison.csv``.
  * "Did they use a visualization to compare their model to the baseline?" ->
    ``plot_baseline_comparison`` writes ``figures/model_vs_baseline.png`` (also
    reproduced in the EDA notebook).
  * "Get predictions for a specific country as well as for all combined" ->
    a model is trained for ``all`` and for each top country.
  * test/production **isolation** -> ``test=True`` saves models with a ``test-``
    prefix so unit tests never overwrite production models.
  * monitoring -> per-model training distribution + RMSE are pickled for
    ``monitoring.py`` to use for drift detection.
"""
import os
import re
import time
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.metrics import mean_squared_error

from ingestion import fetch_data, convert_to_ts, get_top_countries, slugify
from logger import update_train_log, update_predict_log

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)
MODEL_VERSION = 0.1
MODEL_VERSION_NOTE = "30-day revenue forecast (RF/GBR/Ridge compared)"

FEATURES = ["previous_7", "previous_14", "previous_28", "previous_70",
            "previous_year", "recent_invoices", "recent_views"]


# --------------------------------------------------------------------------
# feature engineering
# --------------------------------------------------------------------------
def engineer_features(ts, training=True):
    """Turn a daily time series into a supervised problem.

    Target y(d) = total revenue over the NEXT 30 days.
    Features at date d use only PAST information (no leakage).
    """
    ts = ts.sort_values("date").reset_index(drop=True)
    dates = ts["date"].values
    rev = ts["revenue"].values
    inv = ts["unique_invoices"].values
    views = ts["total_views"].values
    n = len(ts)

    rows, y, eng_dates = [], [], []
    for i in range(n):
        d = ts["date"].iloc[i]

        def past_sum(days):
            lo = d - pd.Timedelta(days=days)
            mask = (ts["date"] > lo) & (ts["date"] <= d)
            return float(rev[mask.values].sum())

        # same 30-day window one year earlier
        py_lo = d - pd.Timedelta(days=365 + 30)
        py_hi = d - pd.Timedelta(days=365)
        py_mask = (ts["date"] > py_lo) & (ts["date"] <= py_hi)
        prev_year = float(rev[py_mask.values].sum())

        recent_mask = (ts["date"] > d - pd.Timedelta(days=30)) & (ts["date"] <= d)
        feat = [past_sum(7), past_sum(14), past_sum(28), past_sum(70), prev_year,
                float(inv[recent_mask.values].mean() if recent_mask.any() else 0),
                float(views[recent_mask.values].mean() if recent_mask.any() else 0)]

        # target: revenue in the next 30 days
        fut_mask = (ts["date"] > d) & (ts["date"] <= d + pd.Timedelta(days=30))
        target = float(rev[fut_mask.values].sum())

        if training and not (fut_mask.sum() >= 28):  # need a (near-)full future window
            continue
        rows.append(feat)
        y.append(target)
        eng_dates.append(d)

    X = pd.DataFrame(rows, columns=FEATURES)
    return X, np.array(y), pd.to_datetime(eng_dates)


# --------------------------------------------------------------------------
# training (multiple models compared per series)
# --------------------------------------------------------------------------
def _candidate_models():
    return {
        "RandomForest": (Pipeline([("sc", StandardScaler()),
                                   ("m", RandomForestRegressor(random_state=0))]),
                         {"m__n_estimators": [50, 100], "m__max_depth": [6, 12, None]}),
        "GradientBoosting": (Pipeline([("sc", StandardScaler()),
                                       ("m", GradientBoostingRegressor(random_state=0))]),
                             {"m__n_estimators": [50, 100], "m__max_depth": [2, 3]}),
        "Ridge": (Pipeline([("sc", StandardScaler()), ("m", Ridge())]),
                  {"m__alpha": [0.1, 1.0, 10.0]}),
    }


def _baseline_predict(X):
    """Naive forecast: next 30 days ~= previous 28 days revenue."""
    return X["previous_28"].values


def _model_path(country, test):
    prefix = "test" if test else "sl"
    return os.path.join(MODEL_DIR, f"{prefix}-{slugify(country)}-{MODEL_VERSION}.joblib")


def _train_one(ts, country, test):
    X, y, dates = engineer_features(ts, training=True)
    if len(X) < 20:
        return None

    split = int(len(X) * 0.8)
    Xtr, Xte, ytr, yte = X.iloc[:split], X.iloc[split:], y[:split], y[split:]
    tscv = TimeSeriesSplit(n_splits=3)

    results, best = {}, None
    for name, (pipe, grid) in _candidate_models().items():
        gs = GridSearchCV(pipe, grid, cv=tscv,
                          scoring="neg_root_mean_squared_error", n_jobs=1)
        gs.fit(Xtr, ytr)
        rmse = float(np.sqrt(mean_squared_error(yte, gs.predict(Xte))))
        results[name] = rmse
        if best is None or rmse < best[1]:
            best = (name, rmse, gs.best_estimator_)

    base_rmse = float(np.sqrt(mean_squared_error(yte, _baseline_predict(Xte))))
    results["Baseline(prev-28d)"] = base_rmse

    # refit winner on all data, attach monitoring info, persist
    best[2].fit(X, y)
    bundle = {
        "model": best[2], "model_name": best[0], "rmse": best[1],
        "baseline_rmse": base_rmse, "results": results, "features": FEATURES,
        "X_mean": X.mean().to_dict(), "X_std": X.std().replace(0, 1e-9).to_dict(),
        "X_min": X.min().to_dict(), "X_max": X.max().to_dict(),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "n_train": int(len(X)), "country": country,
    }
    joblib.dump(bundle, _model_path(country, test))
    update_train_log(country, (str(dates.min().date()), str(dates.max().date())),
                     best[1], "n/a", MODEL_VERSION, best[0], test=test)
    return results


def model_train(data_dir="data/cs-train", test=False, n_countries=10):
    """Train an 'all' model plus one per top country. Returns comparison table."""
    df = fetch_data(data_dir)
    top = get_top_countries(df, n_countries) if not test else get_top_countries(df, 2)
    targets = ["all"] + [slugify(c) for c in top]
    rows = []
    for country in targets:
        ts = convert_to_ts(df, country=country)
        res = _train_one(ts, country, test)
        if res:
            for model_name, rmse in res.items():
                rows.append({"country": country, "model": model_name, "rmse": rmse})
    comp = pd.DataFrame(rows)
    if not test and not comp.empty:
        comp.to_csv(os.path.join(MODEL_DIR, "model-comparison.csv"), index=False)
    return comp


# --------------------------------------------------------------------------
# prediction
# --------------------------------------------------------------------------
def model_load(country, test=False):
    path = _model_path(country, test)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"no model for '{country}' (looked for {os.path.basename(path)}); "
            f"run model_train first")
    return joblib.load(path)


def model_predict(country, year, month, day, data_dir="data/cs-train", test=False):
    """Predict next-30-day revenue for ``country`` ('all' allowed) at a date."""
    t0 = time.time()
    bundle = model_load(country, test=test)
    df = fetch_data(data_dir)
    ts = convert_to_ts(df, country=country)

    target_date = pd.Timestamp(int(year), int(month), int(day))
    if target_date < ts["date"].min() or target_date > ts["date"].max() + pd.Timedelta(days=1):
        raise ValueError(f"{target_date.date()} is outside the available data range "
                         f"{ts['date'].min().date()}..{ts['date'].max().date()}")

    # build features as-of the target date (history only)
    hist = ts[ts["date"] <= target_date].copy()
    if hist.empty:
        raise ValueError("no history available before the requested date")
    hist = pd.concat([hist, pd.DataFrame({"date": [target_date]})], ignore_index=True) \
        .drop_duplicates("date").sort_values("date")
    X, _, dates = engineer_features(hist.fillna(0.0), training=False)
    x_row = X.iloc[[-1]]

    y_pred = float(bundle["model"].predict(x_row)[0])
    runtime = f"{time.time() - t0:.3f}s"
    update_predict_log(country, y_pred, str(target_date.date()), runtime,
                       MODEL_VERSION, test=test)
    return {"country": country, "target_date": str(target_date.date()),
            "y_pred": round(y_pred, 2), "model": bundle["model_name"],
            "runtime": runtime}


# --------------------------------------------------------------------------
# baseline-comparison visualization
# --------------------------------------------------------------------------
def plot_baseline_comparison(out=os.path.join(FIG_DIR, "model_vs_baseline.png")):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    comp_path = os.path.join(MODEL_DIR, "model-comparison.csv")
    if not os.path.exists(comp_path):
        raise FileNotFoundError("run model_train() first to create model-comparison.csv")
    comp = pd.read_csv(comp_path)
    piv = comp.pivot_table(index="country", columns="model", values="rmse")
    # order columns: baseline last
    cols = [c for c in piv.columns if "Baseline" not in c] + \
           [c for c in piv.columns if "Baseline" in c]
    piv = piv[cols]

    ax = piv.plot(kind="bar", figsize=(11, 5), width=0.8,
                  color=["#2A9D8F", "#E9A23B", "#577590", "#C84B4B"][:len(cols)])
    ax.set_ylabel("RMSE (lower is better)")
    ax.set_title("Model vs. baseline RMSE by market", fontweight="bold")
    ax.tick_params(axis="x", rotation=35)
    ax.legend(title="model", fontsize=9)
    ax.figure.tight_layout()
    ax.figure.savefig(out, dpi=140)
    return out


if __name__ == "__main__":
    print("training (this trains 'all' + top countries) ...")
    comp = model_train(test=False)
    print(comp.pivot_table(index="country", columns="model", values="rmse").round(0))
    print("baseline-comparison figure:", plot_baseline_comparison())
