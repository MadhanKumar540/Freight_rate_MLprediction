from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold


CATEGORICAL_COLS = [
    "pickup",
    "delivery",
    "equipment",
    "route",
    "pickup_equip",
    "delivery_equip",
]


def _haversine_miles(
    lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series
) -> np.ndarray:
    r_miles = 3958.8
    lat1_r = np.radians(lat1.to_numpy(dtype=float))
    lon1_r = np.radians(lon1.to_numpy(dtype=float))
    lat2_r = np.radians(lat2.to_numpy(dtype=float))
    lon2_r = np.radians(lon2.to_numpy(dtype=float))

    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return r_miles * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _bearing_sin_cos(
    lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series
) -> Tuple[np.ndarray, np.ndarray]:
    lat1_r = np.radians(lat1.to_numpy(dtype=float))
    lon1_r = np.radians(lon1.to_numpy(dtype=float))
    lat2_r = np.radians(lat2.to_numpy(dtype=float))
    lon2_r = np.radians(lon2.to_numpy(dtype=float))
    dlon = lon2_r - lon1_r

    y = np.sin(dlon) * np.cos(lat2_r)
    x = np.cos(lat1_r) * np.sin(lat2_r) - np.sin(lat1_r) * np.cos(lat2_r) * np.cos(dlon)
    bearing = np.arctan2(y, x)
    return np.sin(bearing), np.cos(bearing)


def add_common_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain, cyclical temporal, distance, weight, and spatial features."""
    out = df.copy()
    dt = pd.to_datetime(out["date"])

    # Calendar & cyclical temporal features (avoid raw month clipping on Nov/Dec)
    dow = dt.dt.dayofweek.astype(np.int16)
    dom = dt.dt.day.astype(np.int16)
    doy = dt.dt.dayofyear.astype(np.float64)
    woy = dt.dt.isocalendar().week.astype(np.int16)

    out["day_of_week"] = dow
    out["day_of_month"] = dom
    out["week_of_year"] = woy
    out["is_weekend"] = dow.isin([5, 6]).astype(np.int8)
    out["is_midweek_peak"] = dow.isin([2, 3, 4]).astype(np.int8)
    out["is_month_start"] = (dom <= 3).astype(np.int8)
    out["is_month_end"] = (dom >= 27).astype(np.int8)

    # Harmonics of annual & weekly cycles
    out["doy_sin1"] = np.sin(2.0 * np.pi * doy / 365.25)
    out["doy_cos1"] = np.cos(2.0 * np.pi * doy / 365.25)
    out["doy_sin2"] = np.sin(4.0 * np.pi * doy / 365.25)
    out["doy_cos2"] = np.cos(4.0 * np.pi * doy / 365.25)
    out["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)

    # Distance nonlinearities (rate per mile decays nonlinearly with haul length)
    dist = out["distance"].clip(lower=1.0).astype(float)
    out["log_distance"] = np.log1p(dist)
    out["sqrt_distance"] = np.sqrt(dist)
    out["inv_distance"] = 1.0 / dist
    out["inv_sqrt_distance"] = 1.0 / np.sqrt(dist)

    # Weight & load density
    wt = out["weight"].clip(lower=0.0).astype(float)
    out["log_weight"] = np.log1p(wt)
    out["weight_per_distance"] = wt / dist
    out["weight_x_distance_m"] = (wt * dist) / 1e6
    out["is_heavy_load"] = (wt >= 40_000.0).astype(np.int8)

    # Categorical lane & equipment interactions
    out["pickup"] = out["pickup"].astype(str)
    out["delivery"] = out["delivery"].astype(str)
    out["equipment"] = out["equipment"].astype(str)
    out["route"] = out["pickup"] + "_" + out["delivery"]
    out["pickup_equip"] = out["pickup"] + "_" + out["equipment"]
    out["delivery_equip"] = out["delivery"] + "_" + out["equipment"]

    # Spatial features from city centroids
    if {"pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"}.issubset(out.columns):
        out["lat_diff"] = out["delivery_lat"] - out["pickup_lat"]
        out["lon_diff"] = out["delivery_lon"] - out["pickup_lon"]
        out["abs_lat_diff"] = out["lat_diff"].abs()
        out["abs_lon_diff"] = out["lon_diff"].abs()
        out["mid_lat"] = 0.5 * (out["pickup_lat"] + out["delivery_lat"])
        out["mid_lon"] = 0.5 * (out["pickup_lon"] + out["delivery_lon"])

        hav = _haversine_miles(
            out["pickup_lat"], out["pickup_lon"], out["delivery_lat"], out["delivery_lon"]
        )
        out["haversine_miles"] = hav
        out["circuity_ratio"] = dist / np.clip(hav, 10.0, None)
        bsin, bcos = _bearing_sin_cos(
            out["pickup_lat"], out["pickup_lon"], out["delivery_lat"], out["delivery_lon"]
        )
        out["bearing_sin"] = bsin
        out["bearing_cos"] = bcos

    return out


@dataclass
class FoldFeatureEncoder:
    """Out-of-fold smoothed target & frequency encoder on winsorized rate-per-mile."""

    smoothing: float = 20.0
    n_oof_splits: int = 5
    random_state: int = 42
    global_rpm_: float = 2.18
    equip_rpm_: Dict[str, float] = field(default_factory=dict)
    group_maps_: Dict[str, Dict[str, float]] = field(default_factory=dict)
    freq_maps_: Dict[str, Dict[str, float]] = field(default_factory=dict)

    _group_cols: Tuple[str, ...] = (
        "equipment",
        "pickup",
        "delivery",
        "route",
        "pickup_equip",
        "delivery_equip",
    )

    def _compute_maps(
        self, df: pd.DataFrame, clean_rpm: pd.Series
    ) -> Tuple[float, Dict[str, float], Dict[str, Dict[str, float]]]:
        prior = float(clean_rpm.mean())
        equip_map = clean_rpm.groupby(df["equipment"]).mean().to_dict()
        maps: Dict[str, Dict[str, float]] = {}

        for col in self._group_cols:
            stats = (
                pd.DataFrame({"key": df[col], "rpm": clean_rpm})
                .groupby("key")["rpm"]
                .agg(["count", "mean"])
            )
            smoothed = (
                stats["count"] * stats["mean"] + self.smoothing * prior
            ) / (stats["count"] + self.smoothing)
            maps[col] = smoothed.to_dict()
        return prior, equip_map, maps

    def _apply_maps(
        self,
        df: pd.DataFrame,
        prior: float,
        equip_map: Dict[str, float],
        maps: Dict[str, Dict[str, float]],
        freq_maps: Dict[str, Dict[str, float]],
    ) -> pd.DataFrame:
        out = df.copy()
        equip_fallback = out["equipment"].map(equip_map).fillna(prior)

        for col in self._group_cols:
            col_map = maps[col]
            fallback = prior if col == "equipment" else equip_fallback
            te_vals = out[col].map(col_map).fillna(fallback).astype(float)
            out[f"{col}_rpm_te"] = te_vals

        for col in ("pickup", "delivery", "route"):
            out[f"{col}_freq"] = out[col].map(freq_maps[col]).fillna(0.0).astype(float)

        dist = out["distance"].clip(lower=1.0).astype(float)
        out["equip_implied_rate"] = out["equipment_rpm_te"] * dist
        out["route_implied_rate"] = out["route_rpm_te"] * dist
        out["city_pair_rpm_avg"] = 0.5 * (
            out["pickup_rpm_te"] + out["delivery_rpm_te"]
        )
        out["city_pair_implied_rate"] = out["city_pair_rpm_avg"] * dist
        return out

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        """Fit full encoder on train_df and generate leak-free OOF encodings for train_df."""
        raw_rpm = (train_df["posted_rate"] / train_df["distance"].clip(lower=1.0)).astype(
            float
        )
        # Winsorize extreme ~1.4% rate anomalies so target-encoded means reflect market rates
        clean_rpm = raw_rpm.clip(lower=1.2, upper=4.0)

        self.global_rpm_, self.equip_rpm_, self.group_maps_ = self._compute_maps(
            train_df, clean_rpm
        )
        self.freq_maps_ = {
            col: train_df[col].value_counts(normalize=True).to_dict()
            for col in ("pickup", "delivery", "route")
        }

        # OOF transform for training rows so models do not overfit target encodings
        kf = KFold(
            n_splits=self.n_oof_splits, shuffle=True, random_state=self.random_state
        )
        oof_parts: List[pd.DataFrame] = []
        for tr_idx, va_idx in kf.split(train_df):
            tr_sub = train_df.iloc[tr_idx]
            va_sub = train_df.iloc[va_idx]
            rpm_sub = clean_rpm.iloc[tr_idx]

            p_f, e_f, m_f = self._compute_maps(tr_sub, rpm_sub)
            f_f = {
                col: tr_sub[col].value_counts(normalize=True).to_dict()
                for col in ("pickup", "delivery", "route")
            }
            oof_parts.append(self._apply_maps(va_sub, p_f, e_f, m_f, f_f))

        return pd.concat(oof_parts).loc[train_df.index]

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self._apply_maps(
            df,
            self.global_rpm_,
            self.equip_rpm_,
            self.group_maps_,
            self.freq_maps_,
        )


def get_feature_columns(
    df: pd.DataFrame,
    mode: str = "full_clean",
    include_quote_signal: bool = False,
) -> Tuple[List[str], List[str]]:
    """
    Return (all_feature_cols, categorical_cols) for a given feature mode:
    - 'common': 6-input-compatible features + city-centroid spatial & OOF TE features.
    - 'full_clean': adds market_index features (excludes deceptive quote_signal).
    """
    exclude = {"load_id", "date", "posted_rate", "quote_signal"}
    if include_quote_signal:
        exclude.discard("quote_signal")

    if mode == "common":
        exclude.update({"market_index", "market_index_is_missing"})
    elif mode != "full_clean":
        raise ValueError(f"Unknown feature mode: {mode}")

    feature_cols = [c for c in df.columns if c not in exclude]
    cat_cols = [c for c in CATEGORICAL_COLS if c in feature_cols]
    return feature_cols, cat_cols

