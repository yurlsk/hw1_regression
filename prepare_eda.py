"""Rebuild the small chart dataset from the original training CSV."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from inference import RawFeatureCleaner


ROOT = Path(__file__).resolve().parent


def summarize_training(raw):
    train = raw.drop_duplicates(subset=raw.columns.drop("selling_price"), keep="first")
    prices = train["selling_price"]

    # Keep the entire upper tail in the last bin, including the most expensive car.
    starts = list(range(0, 1_500_001, 100_000))
    counts, _ = np.histogram(prices, bins=[*starts, np.inf])
    price_bins = [
        {
            "range": f"{start // 1000}–{start // 1000 + 100}" if start < starts[-1] else "≥ 1500",
            "cars": int(count),
        }
        for start, count in zip(starts, counts)
    ]

    power = RawFeatureCleaner().fit_transform(train)["max_power"]
    bands = pd.cut(
        power, bins=[0, 60, 80, 100, 120, 150, np.inf], right=False,
        labels=["< 60", "60–80", "80–100", "100–120", "120–150", "≥ 150"],
    )
    by_power = prices.groupby(bands, observed=True)
    power_prices = pd.DataFrame({
        "cars": by_power.size(), "median": by_power.median(),
        "q25": by_power.quantile(0.25), "q75": by_power.quantile(0.75),
    }).rename_axis("range").reset_index()
    transmissions = train.groupby("transmission")["selling_price"].agg(cars="size", median="median")
    return {
        "cars": len(train),
        "median_price": float(prices.median()),
        "price_bins": price_bins,
        "power_prices": power_prices.to_dict("records"),
        "transmission_prices": transmissions.reset_index().to_dict("records"),
    }


if __name__ == "__main__":
    summary = summarize_training(pd.read_csv(ROOT / "data" / "cars_train.csv"))
    (ROOT / "eda_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
