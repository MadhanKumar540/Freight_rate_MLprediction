from __future__ import annotations

import os
from pathlib import Path

OUT_DIR = Path("eda_outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str((OUT_DIR / ".mplcache").resolve()))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def generate_eda_plots() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    train = pd.read_csv("train-test.csv")
    val = pd.read_csv("validation.csv")
    train["date"] = pd.to_datetime(train["date"])
    val["date"] = pd.to_datetime(val["date"])
    train["month"] = train["date"].dt.month
    train["rpm"] = train["posted_rate"] / train["distance"]
    clean = train[(train["rpm"] >= 1.2) & (train["rpm"] <= 4.0)].copy()

    # 1. Target & Rate-Per-Mile Distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=160)
    sns.histplot(train["posted_rate"], bins=60, kde=True, ax=axes[0], color="#064A56")
    axes[0].set_title("Posted Rate Distribution (48,000 rows)")
    axes[0].set_xlabel("Posted Rate ($)")

    sns.histplot(train["rpm"].clip(upper=5.0), bins=60, kde=True, ax=axes[1], color="#1F7A8C")
    axes[1].set_title("Rate per Mile Distribution (clipped at $5/mi)")
    axes[1].set_xlabel("Rate per Mile ($/mile)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "01_target_and_rpm_distribution.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Distance vs Posted Rate & Equipment Boxplot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=160)
    sample = clean.sample(min(6000, len(clean)), random_state=42)
    sns.scatterplot(
        data=sample,
        x="distance",
        y="posted_rate",
        hue="equipment",
        alpha=0.35,
        s=14,
        ax=axes[0],
    )
    axes[0].set_title("Distance vs Posted Rate by Equipment")
    axes[0].set_xlabel("Distance (miles)")
    axes[0].set_ylabel("Posted Rate ($)")

    sns.boxplot(
        data=clean,
        x="equipment",
        y="rpm",
        hue="equipment",
        legend=False,
        palette="crest",
        ax=axes[1],
    )
    axes[1].set_title("Rate per Mile by Equipment Type (Clean Loads)")
    axes[1].set_xlabel("Equipment")
    axes[1].set_ylabel("Rate per Mile ($/mile)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "02_distance_vs_rate_and_equipment.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Quote Signal Regime Flip Proof (Why quote_signal MUST be excluded)
    corrs = [
        clean[clean["month"] == m]["quote_signal"].corr(clean[clean["month"] == m]["rpm"])
        for m in range(1, 11)
    ]
    colors = ["#1B998B" if c > 0.3 else ("#E63946" if c < -0.3 else "#8D99AE") for c in corrs]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), dpi=160)
    bars = axes[0].bar(range(1, 11), corrs, color=colors)
    axes[0].axhline(0, color="#333333", linewidth=0.9)
    axes[0].set_xticks(range(1, 11))
    axes[0].set_ylim(-1.15, 1.15)
    axes[0].set_title("quote_signal vs Rate-per-Mile Correlation by Month")
    axes[0].set_xlabel("Month (2025)")
    axes[0].set_ylabel("Pearson Correlation")
    for b, c in zip(bars, corrs):
        axes[0].text(
            b.get_x() + b.get_width() / 2,
            c + (0.05 if c >= 0 else -0.10),
            f"{c:+.2f}",
            ha="center",
            fontsize=8.5,
        )

    # Equipment mean of quote_signal across train + validation months
    val_m = val.copy()
    val_m["month"] = val_m["date"].dt.month
    comb = pd.concat(
        [
            train[["month", "equipment", "quote_signal"]],
            val_m[["month", "equipment", "quote_signal"]],
        ],
        ignore_index=True,
    )
    piv = comb.groupby(["month", "equipment"])["quote_signal"].mean().unstack()
    piv.plot(ax=axes[1], marker="o", linewidth=2)
    axes[1].axvspan(10.5, 12.5, color="#F4A261", alpha=0.15, label="Validation (Nov-Dec)")
    axes[1].set_title("quote_signal Mean by Equipment (Train vs Validation)")
    axes[1].set_xlabel("Month (2025)")
    axes[1].set_ylabel("Mean quote_signal")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "03_quote_signal_honeypot_proof.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Monthly Clean RPM vs Market Index & Day-of-Week Seasonality
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), dpi=160)
    monthly = clean.groupby("month")[["rpm", "market_index"]].mean()
    ax1 = axes[0]
    ax2 = ax1.twinx()
    ax1.plot(monthly.index, monthly["rpm"], marker="o", color="#064A56", linewidth=2.3, label="Mean RPM ($/mi)")
    ax2.plot(monthly.index, monthly["market_index"], marker="s", linestyle="--", color="#E76F51", linewidth=2, label="Market Index")
    ax1.set_xticks(range(1, 11))
    ax1.set_title("Monthly Clean Rate-per-Mile vs Market Index")
    ax1.set_xlabel("Month (2025)")
    ax1.set_ylabel("Mean RPM ($/mi)", color="#064A56")
    ax2.set_ylabel("Market Index", color="#E76F51")

    clean["dow"] = clean["date"].dt.dayofweek
    dow_stats = clean.groupby("dow")["rpm"].mean()
    dow_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    axes[1].bar(dow_labels, dow_stats.values, color="#2A9D8F")
    axes[1].set_ylim(dow_stats.min() - 0.03, dow_stats.max() + 0.03)
    axes[1].set_title("Day-of-Week Effect on Rate-per-Mile")
    axes[1].set_ylabel("Mean RPM ($/mi)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "04_monthly_and_dow_seasonality.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved 4 EDA plots to {OUT_DIR.resolve()}")


if __name__ == "__main__":
    generate_eda_plots()

