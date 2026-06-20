"""
app.py
-------
Flask API for the AAVAIL revenue model.

Endpoints (peer-review item "Does the API work as expected? ... predictions for
a specific country as well as for all countries combined"):
  GET  /                       health check
  POST /train                  (re)train all models   {"test": false}
  POST /predict                {"country": "all"|"germany"|..., "year","month","day"}
  GET  /predict?country=all&year=2019&month=6&day=1
  GET  /logs/<which>           tail of train-prod / predict-prod log
  GET  /monitor?country=all    drift / performance snapshot

Run:  python app.py        (serves on 0.0.0.0:8080)
"""
import os
import argparse
from flask import Flask, request, jsonify

from model import model_train, model_predict, MODEL_VERSION
from logger import LOG_DIR
from ingestion import fetch_data, convert_to_ts
from monitoring import check_drift
from model import engineer_features

app = Flask(__name__)
DATA_DIR = os.environ.get("AAVAIL_DATA_DIR", "data/cs-train")


@app.route("/", methods=["GET"])
def health():
    return jsonify({"status": "ok", "service": "aavail-revenue-api",
                    "model_version": MODEL_VERSION})


@app.route("/train", methods=["POST"])
def train():
    payload = request.get_json(silent=True) or {}
    test = bool(payload.get("test", False))
    comp = model_train(data_dir=DATA_DIR, test=test)
    return jsonify({"trained": True, "test_mode": test,
                    "n_rows": int(len(comp)),
                    "countries": sorted(comp["country"].unique().tolist())
                    if not comp.empty else []})


def _do_predict(params):
    country = str(params.get("country", "all")).lower()
    year, month, day = params.get("year"), params.get("month"), params.get("day")
    if None in (year, month, day):
        # default to the day after the last available date
        df = fetch_data(DATA_DIR)
        last = convert_to_ts(df, country=country)["date"].max()
        year, month, day = last.year, last.month, last.day
    test = bool(params.get("test", False))
    return model_predict(country, int(year), int(month), int(day),
                         data_dir=DATA_DIR, test=test)


@app.route("/predict", methods=["GET", "POST"])
def predict():
    params = request.get_json(silent=True) or request.args.to_dict()
    try:
        return jsonify(_do_predict(params))
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 404
    except (ValueError, KeyError) as e:
        return jsonify({"error": str(e)}), 400


@app.route("/logs/<which>", methods=["GET"])
def logs(which):
    fname = {"train": "train-prod.log", "predict": "predict-prod.log"}.get(which)
    if not fname:
        return jsonify({"error": "use /logs/train or /logs/predict"}), 400
    path = os.path.join(LOG_DIR, fname)
    if not os.path.exists(path):
        return jsonify({"lines": []})
    with open(path) as fh:
        lines = fh.read().splitlines()
    return jsonify({"file": fname, "lines": lines[-50:]})


@app.route("/monitor", methods=["GET"])
def monitor():
    country = request.args.get("country", "all").lower()
    test = str(request.args.get("test", "false")).lower() in ("1", "true", "yes")
    try:
        df = fetch_data(DATA_DIR)
        ts = convert_to_ts(df, country=country)
        X, _, _ = engineer_features(ts, training=True)
        return jsonify(check_drift(country, X.tail(15), test=test))
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 404


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    app.run(host="0.0.0.0", port=args.port, debug=args.debug)
