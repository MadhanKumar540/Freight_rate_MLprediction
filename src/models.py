from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)
from sklearn.preprocessing import OrdinalEncoder

from src.feature_engineering import (
    FoldFeatureEncoder,
    add_common_features,
    get_feature_columns,
)
from src.preprocessing import FoldPreprocessor


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute standard regression diagnostics."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    return {
        "mae": float(mean_absolute_error(y_true_arr, y_pred_arr)),
        "rmse": float(np.sqrt(mean_squared_error(y_true_arr, y_pred_arr))),
        "r2": float(r2_score(y_true_arr, y_pred_arr)),
        "median_ae": float(median_absolute_error(y_true_arr, y_pred_arr)),
        "mape": float(mean_absolute_percentage_error(y_true_arr, y_pred_arr)),
    }


def prepare_fold_datasets(
    train_raw: pd.DataFrame,
    val_raw: Optional[pd.DataFrame] = None,
    mode: str = "full_clean",
    use_row_coords: bool = True,
    include_quote_signal: bool = False,
) -> Dict[str, Any]:
    """Fit preprocessing & OOF feature encoding strictly on train_raw and transform both."""
    prep = FoldPreprocessor().fit(train_raw)
    tr_clean = prep.transform(train_raw, use_row_coords=use_row_coords)
    tr_fe = add_common_features(tr_clean)

    encoder = FoldFeatureEncoder()
    tr_enc = encoder.fit_transform(tr_fe)

    feature_cols, cat_cols = get_feature_columns(
        tr_enc, mode=mode, include_quote_signal=include_quote_signal
    )

    result: Dict[str, Any] = {
        "X_train": tr_enc[feature_cols].copy(),
        "y_train": tr_enc["posted_rate"].to_numpy(dtype=float),
        "train_meta": tr_enc[["load_id", "date", "distance", "equipment", "pickup", "delivery", "route"]].copy(),
        "feature_cols": feature_cols,
        "cat_cols": cat_cols,
        "preprocessor": prep,
        "encoder": encoder,
    }

    if val_raw is not None:
        va_clean = prep.transform(val_raw, use_row_coords=use_row_coords)
        va_fe = add_common_features(va_clean)
        va_enc = encoder.transform(va_fe)
        result["X_val"] = va_enc[feature_cols].copy()
        result["val_meta"] = va_enc[
            [c for c in ["load_id", "date", "distance", "equipment", "pickup", "delivery", "route"] if c in va_enc.columns]
        ].copy()
        if "posted_rate" in va_enc.columns:
            result["y_val"] = va_enc["posted_rate"].to_numpy(dtype=float)

    return result


def is_catboost_available() -> bool:
    """Return True if CatBoost imports cleanly without OS/DLL restrictions."""
    try:
        import catboost  # noqa: F401
        return True
    except (ImportError, OSError):
        return False


def is_cuda_available() -> bool:
    """Return True if XGBoost can initialize CUDA on an NVIDIA GPU."""
    try:
        import xgboost as xgb
        m = xgb.XGBRegressor(n_estimators=1, tree_method="hist", device="cuda")
        m.fit(np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([1.0, 2.0]))
        return True
    except Exception:
        return False


def _prepare_model_inputs(
    model_name: str,
    X_train: pd.DataFrame,
    X_val: Optional[pd.DataFrame],
    cat_cols: Sequence[str],
    ord_encoder: Optional[OrdinalEncoder] = None,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], Optional[OrdinalEncoder]]:
    X_tr = X_train.copy()
    X_va = X_val.copy() if X_val is not None else None

    if model_name in ("random_forest", "hist_gbdt"):
        if ord_encoder is None:
            ord_encoder = OrdinalEncoder(
                handle_unknown="use_encoded_value", unknown_value=-1
            )
            X_tr[list(cat_cols)] = ord_encoder.fit_transform(X_tr[list(cat_cols)].astype(str))
        else:
            X_tr[list(cat_cols)] = ord_encoder.transform(X_tr[list(cat_cols)].astype(str))
        if X_va is not None:
            X_va[list(cat_cols)] = ord_encoder.transform(X_va[list(cat_cols)].astype(str))
        return X_tr, X_va, ord_encoder

    if model_name == "catboost":
        for c in cat_cols:
            X_tr[c] = X_tr[c].astype(str)
            if X_va is not None:
                X_va[c] = X_va[c].astype(str)
        return X_tr, X_va, None

    if model_name in ("lightgbm", "xgboost"):
        for c in cat_cols:
            cats = pd.Categorical(X_tr[c].astype(str)).categories
            X_tr[c] = pd.Categorical(X_tr[c].astype(str), categories=cats)
            if X_va is not None:
                X_va[c] = pd.Categorical(X_va[c].astype(str), categories=cats)
        return X_tr, X_va, None

    raise ValueError(f"Unsupported model_name: {model_name}")


def fit_and_predict_model(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cat_cols: Sequence[str],
    X_val: Optional[pd.DataFrame] = None,
    y_val: Optional[np.ndarray] = None,
    target_mode: str = "rpm",
    params: Optional[Dict[str, Any]] = None,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Train a candidate model (random_forest, catboost, lightgbm, xgboost).
    target_mode:
      - 'rate': directly predict posted_rate
      - 'rpm': predict posted_rate / distance (weighted by distance for MAE alignment),
               then reconstruct predicted_rate = predicted_rpm * distance
    """
    params = dict(params or {})
    dist_tr = X_train["distance"].clip(lower=1.0).to_numpy(dtype=float)
    dist_va = X_val["distance"].clip(lower=1.0).to_numpy(dtype=float) if X_val is not None else None

    if target_mode == "rpm":
        target_tr = y_train / dist_tr
        target_va = (y_val / dist_va) if (y_val is not None and dist_va is not None) else None
        sample_weight_tr = dist_tr
    elif target_mode == "rate":
        target_tr = y_train
        target_va = y_val
        sample_weight_tr = None
    else:
        raise ValueError(f"Unsupported target_mode: {target_mode}")

    X_tr_m, X_va_m, ord_enc = _prepare_model_inputs(model_name, X_train, X_val, cat_cols)
    cat_categories = {
        c: pd.Categorical(X_train[c].astype(str)).categories for c in cat_cols
    }

    if model_name == "random_forest":
        rf_params = {
            "n_estimators": 100,
            "max_depth": 14,
            "min_samples_leaf": 5,
            "random_state": random_state,
            "n_jobs": -1,
        }
        rf_params.update(params)
        model = RandomForestRegressor(**rf_params)
        model.fit(X_tr_m, target_tr, sample_weight=sample_weight_tr)

    elif model_name == "hist_gbdt":
        hgb_params = {
            "loss": "absolute_error",
            "learning_rate": 0.06,
            "max_iter": 150,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 30,
            "l2_regularization": 1.0,
            "random_state": random_state,
        }
        hgb_params.update(params)
        model = HistGradientBoostingRegressor(**hgb_params)
        model.fit(X_tr_m, target_tr, sample_weight=sample_weight_tr)

    elif model_name == "catboost":
        from catboost import CatBoostRegressor

        cb_params = {
            "iterations": 1500,
            "depth": 8,
            "learning_rate": 0.05,
            "l2_leaf_reg": 5.0,
            "loss_function": "MAE",
            "eval_metric": "MAE",
            "random_seed": random_state,
            "verbose": 0,
        }
        cb_params.update(params)
        model = CatBoostRegressor(**cb_params)
        fit_kwargs: Dict[str, Any] = {
            "cat_features": list(cat_cols),
            "sample_weight": sample_weight_tr,
        }
        if X_va_m is not None and target_va is not None:
            fit_kwargs["eval_set"] = (X_va_m, target_va)
            fit_kwargs["early_stopping_rounds"] = 100
        model.fit(X_tr_m, target_tr, **fit_kwargs)

    elif model_name == "lightgbm":
        from lightgbm import LGBMRegressor, early_stopping

        lgb_params = {
            "n_estimators": 1500,
            "learning_rate": 0.04,
            "num_leaves": 63,
            "min_child_samples": 30,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "objective": "regression_l1",
            "random_state": random_state,
            "n_jobs": -1,
            "verbose": -1,
        }
        lgb_params.update(params)
        model = LGBMRegressor(**lgb_params)
        fit_kwargs = {"sample_weight": sample_weight_tr}
        if X_va_m is not None and target_va is not None:
            fit_kwargs["eval_set"] = [(X_va_m, target_va)]
            fit_kwargs["callbacks"] = [early_stopping(100, verbose=False)]
        model.fit(X_tr_m, target_tr, **fit_kwargs)

    elif model_name == "xgboost":
        from xgboost import XGBRegressor

        xgb_params = {
            "n_estimators": 1500,
            "learning_rate": 0.04,
            "max_depth": 8,
            "min_child_weight": 10,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "objective": "reg:absoluteerror",
            "eval_metric": "mae",
            "enable_categorical": True,
            "tree_method": "hist",
            "device": "cuda" if is_cuda_available() else "cpu",
            "random_state": random_state,
            "n_jobs": -1,
        }
        if X_va_m is not None and target_va is not None:
            xgb_params["early_stopping_rounds"] = 100
        xgb_params.update(params)
        model = XGBRegressor(**xgb_params)
        fit_kwargs = {"sample_weight": sample_weight_tr, "verbose": False}
        if X_va_m is not None and target_va is not None:
            fit_kwargs["eval_set"] = [(X_va_m, target_va)]
        model.fit(X_tr_m, target_tr, **fit_kwargs)
    else:
        raise ValueError(f"Unsupported model_name: {model_name}")

    val_pred = None
    if X_va_m is not None:
        if model_name == "xgboost":
            model.set_params(device="cpu")
        raw_pred = model.predict(X_va_m)
        val_pred = raw_pred * dist_va if target_mode == "rpm" else raw_pred
        val_pred = np.clip(val_pred, 1.0, None)

    return {
        "model": model,
        "model_name": model_name,
        "target_mode": target_mode,
        "ord_encoder": ord_enc,
        "cat_categories": cat_categories,
        "cat_cols": list(cat_cols),
        "feature_cols": list(X_train.columns),
        "val_pred": val_pred,
    }


def predict_with_artifact(
    artifact: Dict[str, Any],
    X_new: pd.DataFrame,
) -> np.ndarray:
    """Predict posted_rate on unseen dataframe using a trained artifact dict."""
    model_name = artifact["model_name"]
    cat_cols = artifact["cat_cols"]
    feature_cols = artifact["feature_cols"]
    ord_enc = artifact.get("ord_encoder")
    cat_categories = artifact.get("cat_categories", {})
    target_mode = artifact["target_mode"]

    X_sub = X_new[feature_cols].copy()
    if model_name == "catboost":
        for c in cat_cols:
            X_sub[c] = X_sub[c].astype(str)
    elif model_name in ("random_forest", "hist_gbdt"):
        X_sub[cat_cols] = ord_enc.transform(X_sub[cat_cols].astype(str))
    elif model_name in ("lightgbm", "xgboost"):
        for c in cat_cols:
            cats = cat_categories.get(c)
            if cats is not None:
                X_sub[c] = pd.Categorical(X_sub[c].astype(str), categories=cats)
            else:
                X_sub[c] = X_sub[c].astype("category")
        if model_name == "xgboost":
            artifact["model"].set_params(device="cpu")

    raw_pred = artifact["model"].predict(X_sub)
    if target_mode == "rpm":
        dist = X_new["distance"].clip(lower=1.0).to_numpy(dtype=float)
        preds = raw_pred * dist
    else:
        preds = raw_pred
    return np.clip(preds, 1.0, None)
