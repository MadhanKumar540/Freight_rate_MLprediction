from __future__ import annotations

import numpy as np
import pandas as pd


def main() -> None:
    train = pd.read_csv("train-test.csv")
    val = pd.read_csv("validation.csv")
    train["date"] = pd.to_datetime(train["date"])
    val["date"] = pd.to_datetime(val["date"])
    train["rpm"] = train["posted_rate"] / train["distance"]
    train["month"] = train["date"].dt.month

    clean = train[(train["rpm"] >= 1.2) & (train["rpm"] <= 4.0)].copy()

    print("=== 1. MARKET_INDEX CORRELATION WITH CLEAN RPM BY MONTH ===")
    for m in range(1, 11):
        sub = clean[clean["month"] == m]
        c_rpm = sub["market_index"].corr(sub["rpm"])
        c_rate = sub["market_index"].corr(sub["posted_rate"])
        print(f"Month {m:2d}: corr(mkt, rpm)={c_rpm:+.4f}, corr(mkt, rate)={c_rate:+.4f}, mkt_mean={sub['market_index'].mean():.4f}")

    print("\n=== 2. MARKET_INDEX BY REGION/CITY/DATE ===")
    print("Std of market_index within same date (train):", train.groupby("date")["market_index"].std().mean().round(4))
    print("Std of market_index within same date (val):  ", val.groupby("date")["market_index"].std().mean().round(4))
    print("Corr(market_index, pickup_lat/lon) in train:",
          train[["market_index", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]].corr()["market_index"].round(4).to_dict())

    print("\n=== 3. WEIGHT vs CLEAN RPM (POSITIVE vs NEGATIVE WEIGHT ROWS) ===")
    pos_w = clean[clean["weight"] > 0]
    neg_w = clean[clean["weight"] < 0]
    print("Positive weight corr(weight, rpm):", round(pos_w["weight"].corr(pos_w["rpm"]), 4))
    print("Negative weight corr(weight, rpm):", round(neg_w["weight"].corr(neg_w["rpm"]), 4))
    print("Negative weight corr(abs(weight), rpm):", round(neg_w["weight"].abs().corr(neg_w["rpm"]), 4))
    print("Positive weight min/max:", pos_w["weight"].min(), pos_w["weight"].max())
    print("Negative weight min/max:", neg_w["weight"].min(), neg_w["weight"].max())

    print("\n=== 4. COORDINATES & DISTANCE RELATIONSHIP ===")
    # Check haversine vs distance
    lat1, lon1 = np.radians(train["pickup_lat"]), np.radians(train["pickup_lon"])
    lat2, lon2 = np.radians(train["delivery_lat"]), np.radians(train["delivery_lon"])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    hav_miles = 3958.8 * 2 * np.arcsin(np.sqrt(a))
    ratio = train["distance"] / hav_miles
    print("distance / haversine_miles summary:", ratio.describe().round(4).to_dict())

    print("\n=== 5. SEASONAL / MONTHLY / DAILY TIME SERIES OF CLEAN RPM ===")
    daily = clean.groupby("date").agg(
        rpm=("rpm", "mean"),
        mkt=("market_index", "mean"),
        n=("rpm", "size"),
    )
    print("Top 10 highest clean RPM days:")
    print(daily.sort_values("rpm", ascending=False).head(10).round(4))
    print("Bottom 10 lowest clean RPM days:")
    print(daily.sort_values("rpm", ascending=True).head(10).round(4))

    print("\n=== 6. CHECK DISTANCE NONLINEARITY IN CLEAN RPM ===")
    clean["dist_bin"] = pd.cut(clean["distance"], bins=[0, 200, 400, 700, 1200, 2000, 4000])
    print(clean.groupby("dist_bin", observed=False)["rpm"].agg(["count", "mean", "std"]).round(4))

    print("\n=== 7. CHECK CITY / REGION EFFECTS ON CLEAN RPM ===")
    city_pickup_rpm = clean.groupby("pickup")["rpm"].agg(["count", "mean"]).sort_values("mean", ascending=False)
    print("Top 5 highest pickup RPM cities:\n", city_pickup_rpm.head(5).round(4))
    print("Bottom 5 lowest pickup RPM cities:\n", city_pickup_rpm.tail(5).round(4))


if __name__ == "__main__":
    main()

