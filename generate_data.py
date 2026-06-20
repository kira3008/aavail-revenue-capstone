"""
generate_data.py
-----------------
Creates synthetic AAVAIL invoice files under ``data/cs-train`` that match the
schema of the real capstone data.  This lets the whole pipeline (ingestion,
training, API, tests, Docker) run end-to-end without the proprietary course
files.  Drop the real ``cs-train`` JSON files into ``data/cs-train`` and the
code works unchanged.

Schema of each record (one purchased stream):
    country, customer_id, invoice, price, stream_id, times_viewed, year, month, day
"""
import os
import json
import numpy as np

COUNTRIES = ["United Kingdom", "Germany", "France", "Eire", "Spain",
             "Netherlands", "Singapore", "Portugal", "Australia", "Norway"]
# relative size of each market (UK dominates, as in the real data)
WEIGHTS = np.array([0.55, 0.09, 0.07, 0.06, 0.04, 0.04, 0.05, 0.03, 0.04, 0.03])


def _daily_volume(day_index, country_scale, rng):
    """A smooth seasonal + weekly + trend signal with noise -> #transactions."""
    trend = 1.0 + 0.0004 * day_index
    season = 1.0 + 0.35 * np.sin(2 * np.pi * day_index / 365.0)
    weekly = 1.0 + 0.15 * np.sin(2 * np.pi * day_index / 7.0)
    noise = rng.normal(1.0, 0.10)
    base = 60 * country_scale * trend * season * weekly * max(noise, 0.3)
    return max(int(base), 1)


def generate(out_dir="data/cs-train", n_days=760, seed=42, start=(2017, 11, 1)):
    rng = np.random.default_rng(seed)
    os.makedirs(out_dir, exist_ok=True)

    import datetime as dt
    start_date = dt.date(*start)
    buckets = {}  # (year, month) -> list[record]

    for d in range(n_days):
        date = start_date + dt.timedelta(days=d)
        ym = (date.year, date.month)
        recs = buckets.setdefault(ym, [])
        for ci, country in enumerate(COUNTRIES):
            n_tx = _daily_volume(d, WEIGHTS[ci] * 10, rng)
            n_inv = max(1, n_tx // 4)
            invoices = [f"{rng.integers(400000, 600000)}" for _ in range(n_inv)]
            for _ in range(n_tx):
                price = round(float(np.clip(rng.lognormal(1.6, 0.6), 0.5, 400)), 2)
                recs.append({
                    "country": country,
                    "customer_id": float(rng.integers(10000, 20000)),
                    "invoice": rng.choice(invoices),
                    "price": price,
                    "stream_id": f"{rng.integers(40000, 90000)}",
                    "times_viewed": int(rng.integers(1, 40)),
                    "year": str(date.year),
                    "month": str(date.month),
                    "day": str(date.day),
                })

    for (yr, mo), recs in sorted(buckets.items()):
        fname = os.path.join(out_dir, f"invoices-{yr}-{mo:02d}.json")
        with open(fname, "w") as fh:
            json.dump(recs, fh)
    print(f"wrote {len(buckets)} monthly files to {out_dir} "
          f"({sum(len(v) for v in buckets.values()):,} records)")


if __name__ == "__main__":
    generate()
