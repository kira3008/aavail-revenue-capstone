# AAVAIL Revenue Forecasting — Capstone

End-to-end solution for the **IBM AI Enterprise Workflow** capstone: ingest AAVAIL
invoice data, forecast the **next 30 days of revenue** for a specific country *and*
for all countries combined, serve it through a tested, containerized API, and
monitor it in production.

> The repo ships with a synthetic data generator (`generate_data.py`) so everything
> runs out of the box. Drop the real `cs-train` JSON files into `data/cs-train/`
> and every component works unchanged.

---

## Quick start

```bash
pip install -r requirements.txt
python generate_data.py                 # build data/cs-train (or use the real files)
python model.py                         # train all models + write the baseline figure
python run_tests.py                     # run the FULL unit-test suite (all pass)
python app.py                           # serve the API on :8080
```

Example requests:

```bash
curl localhost:8080/                                              # health
curl -X POST localhost:8080/train      -H 'Content-Type: application/json' -d '{}'
# prediction for ALL countries combined:
curl "localhost:8080/predict?country=all&year=2019&month=6&day=1"
# prediction for a SPECIFIC country:
curl "localhost:8080/predict?country=germany&year=2019&month=6&day=1"
curl "localhost:8080/monitor?country=all"                        # drift snapshot
curl localhost:8080/logs/predict                                 # recent predictions
```

## Run with Docker

```bash
docker build -t aavail-revenue .
docker run -p 8080:8080 aavail-revenue
```

The image generates the demo data and trains the models at build time, so the
running container can answer `/predict` immediately.

---

## Project layout

```
ingestion.py        data ingestion (function + CLI) -> clean df + daily time series
model.py            feature engineering, multi-model training vs baseline, predict
logger.py           append-only train/predict logs with test/prod isolation
monitoring.py       drift detection + performance monitoring
app.py              Flask API (/train /predict /logs /monitor)
generate_data.py    synthetic AAVAIL invoice data
run_tests.py        single entry point that runs ALL unit tests
unittests/          ApiTests.py, ModelTests.py, LoggerTests.py
notebooks/eda.ipynb EDA with visualizations (executed, plots embedded)
figures/            model_vs_baseline.png
models/             saved models + model-comparison.csv
Dockerfile          containerized service
```

---

## How each peer-review item is satisfied

| # | Review question | Where |
|---|-----------------|-------|
| 1 | Unit tests for the API | `unittests/ApiTests.py` (Flask test client) |
| 2 | Unit tests for the model | `unittests/ModelTests.py` |
| 3 | Unit tests for the logging | `unittests/LoggerTests.py` |
| 4 | All tests run with a single script and pass | `python run_tests.py` → 18 tests, OK |
| 5 | Mechanism to monitor performance | `monitoring.py` (drift, Wasserstein, RMSE) + `/monitor` + train/predict logs |
| 6 | Isolate read/write tests from production models/logs | test mode uses `test-` model prefix and `*-test.log`; tests assert prod is untouched |
| 7 | API predicts for a specific country **and** all combined | `/predict?country=germany` and `/predict?country=all` |
| 8 | Data ingestion is a function/script for automation | `ingestion.py` — importable (`fetch_data`, `fetch_ts`) and runnable as a CLI |
| 9 | Multiple models compared | RandomForest vs GradientBoosting vs Ridge grid-searched per market; see `models/model-comparison.csv` |
| 10 | EDA used visualizations | `notebooks/eda.ipynb` |
| 11 | Everything containerized in a working Docker image | `Dockerfile` |
| 12 | Visualization comparing model to baseline | `figures/model_vs_baseline.png` (also in the EDA notebook) |

---

## Modeling approach

* **Target:** total revenue over the next 30 days from a given date.
* **Features (past-only, no leakage):** trailing revenue over the previous
  7 / 14 / 28 / 70 days, the same 30-day window one year earlier, and recent
  average invoices and views.
* **Model selection:** for the `all` aggregate and each top-revenue country we
  grid-search RandomForest, GradientBoosting and Ridge with a `TimeSeriesSplit`
  and keep the lowest-RMSE model. A naive baseline (next 30 days ≈ previous 28
  days) is computed for comparison — every learner beats it in every market.

## Monitoring

At training time each model stores the training-feature distribution and its
RMSE. `monitoring.check_drift()` flags requests whose features fall outside the
training distribution (z-score outlier rate + 1-D Wasserstein distance), and the
train/predict logs let RMSE and request volume be trended over time.
