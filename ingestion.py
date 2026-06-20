"""
ingestion.py
-------------
Automatable data ingestion for the AAVAIL revenue-prediction capstone.

Satisfies the peer-review item "Does the data ingestion exist as a function or
script to facilitate automation?":  it can be imported (``fetch_data``,
``convert_to_ts``, ``fetch_ts``) **and** run from the command line
(``python ingestion.py --data-dir data/cs-train``).

Robust to common key-name variants in the raw JSON
(StreamID/stream_id, TimesViewed/times_viewed, total_price/price).
"""
import os
import re
import argparse
import json
import numpy as np
import pandas as pd

def slugify(s):
    """Canonical country key: lowercase, spaces -> underscores."""
    return re.sub(r"\s+", "_", str(s).strip().lower())


COLUMN_ALIASES = {
    "StreamID": "stream_id", "stream_id": "stream_id",
    "TimesViewed": "times_viewed", "times_viewed": "times_viewed",
    "total_price": "price", "price": "price",
    "customer_id": "customer_id", "invoice": "invoice", "country": "country",
    "year": "year", "month": "month", "day": "day",
}


def fetch_data(data_dir):
    """Load every JSON file in ``data_dir`` into one clean, sorted dataframe."""
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"data directory not found: {data_dir}")

    files = sorted(f for f in os.listdir(data_dir) if f.endswith(".json"))
    if not files:
        raise FileNotFoundError(f"no .json files in {data_dir}")

    frames = []
    for f in files:
        with open(os.path.join(data_dir, f), "r") as fh:
            frames.append(pd.DataFrame(json.load(fh)))
    df = pd.concat(frames, ignore_index=True)

    # normalise column names
    df = df.rename(columns={c: COLUMN_ALIASES.get(c, c) for c in df.columns})
    required = {"country", "price", "times_viewed", "year", "month", "day", "invoice"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"raw data missing required columns: {missing}")

    for col in ["year", "month", "day", "price", "times_viewed"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["year", "month", "day", "price"])
    df["date"] = pd.to_datetime(
        dict(year=df["year"].astype(int), month=df["month"].astype(int),
             day=df["day"].astype(int)), errors="coerce")
    df = df.dropna(subset=["date"])
    df["country"] = df["country"].fillna("unknown").astype(str).str.strip()
    return df.sort_values("date").reset_index(drop=True)


def convert_to_ts(df, country=None):
    """Aggregate the cleaned invoice dataframe to a daily time series.

    If ``country`` is None the series is the global ('all') aggregate.
    Returns one row per calendar day with revenue and engagement features.
    """
    if country and slugify(country) != "all":
        df = df[df["country"].map(slugify) == slugify(country)]
    if df.empty:
        return pd.DataFrame(columns=["date", "purchases", "unique_invoices",
                                     "unique_streams", "total_views", "revenue"])

    start, end = df["date"].min(), df["date"].max()
    all_days = pd.date_range(start, end, freq="D")
    g = df.groupby("date")
    ts = pd.DataFrame({"date": all_days})
    agg = pd.DataFrame({
        "purchases": g.size(),
        "unique_invoices": g["invoice"].nunique(),
        "unique_streams": g["stream_id"].nunique() if "stream_id" in df else g.size(),
        "total_views": g["times_viewed"].sum(),
        "revenue": g["price"].sum(),
    })
    ts = ts.merge(agg, left_on="date", right_index=True, how="left").fillna(0.0)
    return ts.reset_index(drop=True)


def get_top_countries(df, n=10):
    """Return the ``n`` countries with the most revenue (for per-country models)."""
    rev = df.groupby("country")["price"].sum().sort_values(ascending=False)
    return list(rev.head(n).index)


def fetch_ts(data_dir, n_countries=10):
    """Convenience: dict mapping {'all', <country>, ...} -> daily time-series df."""
    df = fetch_data(data_dir)
    out = {"all": convert_to_ts(df, country="all")}
    for c in get_top_countries(df, n_countries):
        key = re.sub(r"\s+", "_", c.lower())
        out[key] = convert_to_ts(df, country=c)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="AAVAIL data ingestion")
    ap.add_argument("--data-dir", default="data/cs-train")
    ap.add_argument("--n-countries", type=int, default=10)
    args = ap.parse_args()
    ts = fetch_ts(args.data_dir, args.n_countries)
    print(f"ingested {len(ts)} time series:")
    for k, v in ts.items():
        print(f"  {k:18s} {len(v):4d} days  revenue={v['revenue'].sum():,.0f}")
