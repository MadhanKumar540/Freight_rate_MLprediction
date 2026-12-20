from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent


def resolve_data_path(filename: str) -> Path:
    """Resolve dataset paths across both root directory and data/ subdirectory."""
    candidates = [
        ROOT_DIR / filename,
        ROOT_DIR / "data" / filename,
        ROOT_DIR / "data" / filename.replace("-", "_"),
        ROOT_DIR / filename.replace("-", "_"),
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"Could not find {filename} in {ROOT_DIR} or {ROOT_DIR / 'data'}"
    )


def load_raw_datasets() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train-test, validation, validation template, and December inputs."""
    train = pd.read_csv(resolve_data_path("train-test.csv"))
    validation = pd.read_csv(resolve_data_path("validation.csv"))
    template = pd.read_csv(resolve_data_path("validation-predictions-template.csv"))
    december = pd.read_csv(resolve_data_path("december-chart-inputs.csv"))
    return train, validation, template, december


def clean_base_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize types and fix sign-flipped negative shipment weights."""
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out["distance"] = pd.to_numeric(out["distance"], errors="coerce").astype(float)
    out["weight"] = pd.to_numeric(out["weight"], errors="coerce").astype(float)

    # Track data-quality indicators before cleaning
    out["weight_is_missing"] = out["weight"].isna().astype(np.int8)
    out["weight_was_negative"] = (out["weight"] < 0).fillna(False).astype(np.int8)

    # Negative weights in raw data (e.g. -36,559) are sign-flipped valid weights
    out["weight"] = out["weight"].abs()

    if "market_index" in out.columns:
        out["market_index"] = pd.to_numeric(
            out["market_index"], errors="coerce"
        ).astype(float)
        out["market_index_is_missing"] = (
            out["market_index"].isna().astype(np.int8)
        )

    return out


class FoldPreprocessor:
    """Fit-transform preprocessor ensuring zero leakage across validation folds."""

    def __init__(self) -> None:
        self.weight_median_by_equip: Dict[str, float] = {}
        self.global_weight_median: float = 31000.0
        self.market_index_median: float = 1.0
        self.city_coords: Dict[str, Tuple[float, float]] = {}
        self.global_lat: float = 38.0
        self.global_lon: float = -90.0

    def fit(self, train_df: pd.DataFrame) -> "FoldPreprocessor":
        df = clean_base_dataframe(train_df)

        self.global_weight_median = float(df["weight"].median())
        self.weight_median_by_equip = (
            df.groupby("equipment")["weight"].median().to_dict()
        )

        if "market_index" in df.columns:
            self.market_index_median = float(df["market_index"].median())

        # Build deterministic city -> (lat, lon) mapping from training fold
        coord_frames = []
        if {"pickup", "pickup_lat", "pickup_lon"}.issubset(df.columns):
            p = df[["pickup", "pickup_lat", "pickup_lon"]].rename(
                columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
            )
            coord_frames.append(p)
        if {"delivery", "delivery_lat", "delivery_lon"}.issubset(df.columns):
            d = df[["delivery", "delivery_lat", "delivery_lon"]].rename(
                columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}
            )
            coord_frames.append(d)

        if coord_frames:
            all_coords = pd.concat(coord_frames, ignore_index=True).dropna()
            grouped = all_coords.groupby("city")[["lat", "lon"]].median()
            self.city_coords = {
                str(city): (float(row["lat"]), float(row["lon"]))
                for city, row in grouped.iterrows()
            }
            self.global_lat = float(all_coords["lat"].median())
            self.global_lon = float(all_coords["lon"].median())

        return self

    def transform(
        self,
        df: pd.DataFrame,
        use_row_coords: bool = True,
    ) -> pd.DataFrame:
        out = clean_base_dataframe(df)

        # Impute missing weight using equipment-specific median from training fold
        equip_medians = out["equipment"].map(self.weight_median_by_equip).fillna(
            self.global_weight_median
        )
        out["weight"] = out["weight"].fillna(equip_medians)

        # Impute missing market_index if column is present
        if "market_index" in out.columns:
            out["market_index"] = out["market_index"].fillna(self.market_index_median)

        # Populate coordinates (from input row if available & allowed, else city lookup)
        has_row_coords = {
            "pickup_lat",
            "pickup_lon",
            "delivery_lat",
            "delivery_lon",
        }.issubset(out.columns)

        if not (use_row_coords and has_row_coords):
            p_lat = out["pickup"].map(
                lambda c: self.city_coords.get(str(c), (self.global_lat, self.global_lon))[0]
            )
            p_lon = out["pickup"].map(
                lambda c: self.city_coords.get(str(c), (self.global_lat, self.global_lon))[1]
            )
            d_lat = out["delivery"].map(
                lambda c: self.city_coords.get(str(c), (self.global_lat, self.global_lon))[0]
            )
            d_lon = out["delivery"].map(
                lambda c: self.city_coords.get(str(c), (self.global_lat, self.global_lon))[1]
            )
            out["pickup_lat"] = p_lat.astype(float)
            out["pickup_lon"] = p_lon.astype(float)
            out["delivery_lat"] = d_lat.astype(float)
            out["delivery_lon"] = d_lon.astype(float)

        return out

