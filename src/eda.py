from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("eda_outputs/.mplcache").resolve()))

import numpy as np
import pandas as pd


def main() -> None:
    train = pd.read_csv("train-test.csv")
    val = pd.read_csv("validation.csv")
    dec = pd.read_csv("december-chart-inputs.csv")

    train["date"] = pd.to_datetime(train["date"])
    val["date"] = pd.to_datetime(val["date"])
    dec["date"] = pd.to_datetime(dec["date"])

    train["rpm"] = train["posted_rate"] / train["distance"]
    train["month"] = train["date"].dt.month
    val["month"] = val["date"].dt.month

    print("=== 1. RPM EXTREMES (< 1.2 or > 4.0) ===")
    low_rpm = train[train["rpm"] < 1.2]
    high_rpm = train[train["rpm"] > 4.0]
    print(
        f"low rpm (<1.2): {len(low_rpm)} ({len(low_rpm)/len(train)*100:.2f}%), "
        f"min={low_rpm['rpm'].min():.3f}, max={low_rpm['rpm'].max():.3f}"
    )
    print(
        f"high rpm (>4.0): {len(high_rpm)} ({len(high_rpm)/len(train)*100:.2f}%), "
        f"min={high_rpm['rpm'].min():.3f}, max={high_rpm['rpm'].max():.3f}"
    )
    print("low_rpm by month:", low_rpm["month"].value_counts().sort_index().to_dict())
    print("high_rpm by month:", high_rpm["month"].value_counts().sort_index().to_dict())
    print("high_rpm by equipment:", high_rpm["equipment"].value_counts().to_dict())

    print("\n=== 2. CLEAN RPM (1.2 <= rpm <= 4.0) BY MONTH ===")
    clean = train[(train["rpm"] >= 1.2) & (train["rpm"] <= 4.0)].copy()
    print(
        clean.groupby("month")[["rpm", "market_index", "quote_signal", "posted_rate"]]
        .mean()
        .round(4)
    )

    print("\n=== 3. QUOTE_SIGNAL VS RPM REGIMES ===")
    for m in range(1, 11):
        sub = clean[clean["month"] == m]
        c = sub["quote_signal"].corr(sub["rpm"])
        eq_qs = sub.groupby("equipment")["quote_signal"].mean().round(3).to_dict()
        eq_rpm = sub.groupby("equipment")["rpm"].mean().round(3).to_dict()
        print(f"Month {m:2d}: corr={c:+.4f} | qs={eq_qs} | rpm={eq_rpm}")

    print("\n=== 4. VALIDATION QUOTE_SIGNAL BY MONTH & EQUIPMENT ===")
    for m in [11, 12]:
        sub = val[val["month"] == m]
        eq_qs = sub.groupby("equipment")["quote_signal"].mean().round(3).to_dict()
        print(
            f"Val Month {m}: n={len(sub)}, qs_mean={sub['quote_signal'].mean():.4f}, "
            f"mkt_mean={sub['market_index'].mean():.4f} | qs_by_eq={eq_qs}"
        )

    print("\n=== 5. MONTH 8 DAILY QUOTE_SIGNAL CORR (CHECK REGIME TRANSITION) ===")
    m8 = clean[clean["month"] == 8].copy()
    m8["day"] = m8["date"].dt.day
    daily_m8 = m8.groupby("day").apply(
        lambda g: pd.Series({
            "n": len(g),
            "median_diff": (g["quote_signal"] - g["rpm"]).abs().median(),
            "mean_qs": g["quote_signal"].mean(),
            "mean_rpm": g["rpm"].mean(),
        }),
        include_groups=False,
    )
    print(daily_m8.round(3).to_string())

    print("\n=== 6. CHECK HOLIDAY / SEASONAL / DAY-OF-MONTH EFFECTS IN CLEAN RPM ===")
    clean["dom"] = clean["date"].dt.day
    clean["dow"] = clean["date"].dt.dayofweek
    print("Clean RPM by day-of-week (0=Mon..6=Sun):")
    print(clean.groupby("dow")["rpm"].agg(["count", "mean", "median"]).round(4))
    print("\nClean RPM by day-of-month (first/mid/end):")
    print(clean.groupby("dom")["rpm"].mean().round(4).to_dict())

    print("\n=== 7. CHECK NEGATIVE WEIGHTS BY MONTH & EQUIPMENT ===")
    neg_w = train[train["weight"] < 0]
    print("neg weight by month:", neg_w["month"].value_counts().sort_index().to_dict())
    print("neg weight rpm mean vs pos weight rpm mean:",
          neg_w["rpm"].mean().round(4),
          train[train["weight"] > 0]["rpm"].mean().round(4))


if __name__ == "__main__":
    main()

