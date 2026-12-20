from __future__ import annotations

import argparse
import json
import pickle
import warnings
from pathlib import Path
from typing import Any, Dict, List

warnings.filterwarnings("ignore", message="The argument 'eval_set' is deprecated")

import numpy as np
import pandas as pd

from src.models import (
    compute_metrics,
    fit_and_predict_model,
    is_catboost_available,
    prepare_fold_datasets,
)
from src.preprocessing import load_raw_datasets


MODELS_DIR = Path("models")
EDA_DIR = Path("eda_outputs")
MODELS_DIR.mkdir(parents=True, exist_ok=True)
EDA_DIR.mkdir(parents=True, exist_ok=True)


def get_candidate_models() -> List[str]:
    models = ["random_forest", "hist_gbdt", "lightgbm", "xgboost"]
    if is_catboost_available():
        models.insert(1, "catboost")
    else:
        print(
            "[Note] CatBoost native DLL blocked by OS Application Control; "
            "evaluating RandomForest, HistGradientBoosting, LightGBM, and XGBoost."
        )
    return models


def run_ablation_experiments(train_df: pd.DataFrame) -> pd.DataFrame:
    """Compare target modes, feature sets, and quote_signal poisoning on Sep-Oct holdout."""
    dt = pd.to_datetime(train_df["date"])
    tr = train_df[dt < "2025-09-01"].copy()
    va = train_df[dt >= "2025-09-01"].copy()
    va_month = pd.to_datetime(va["date"]).dt.month.to_numpy()

    configs = [
        ("common_6feat | rpm", "common", "rpm", False),
        ("full_clean | rpm", "full_clean", "rpm", False),
        ("full_clean | rate", "full_clean", "rate", False),
        ("poisoned_with_quote_signal | rpm", "full_clean", "rpm", True),
    ]

    rows: List[Dict[str, Any]] = []
    for label, mode, tmode, inc_qs in configs:
        data = prepare_fold_datasets(
            tr, va, mode=mode, use_row_coords=True, include_quote_signal=inc_qs
        )
        res = fit_and_predict_model(
            "lightgbm",
            data["X_train"],
            data["y_train"],
            data["cat_cols"],
            X_val=data["X_val"],
            y_val=data["y_val"],
            target_mode=tmode,
        )
        m_all = compute_metrics(data["y_val"], res["val_pred"])
        m_sep = compute_metrics(
            data["y_val"][va_month == 9], res["val_pred"][va_month == 9]
        )
        m_oct = compute_metrics(
            data["y_val"][va_month == 10], res["val_pred"][va_month == 10]
        )
        rows.append(
            {
                "experiment": label,
                "mae_sep_oct": m_all["mae"],
                "rmse_sep_oct": m_all["rmse"],
                "r2_sep_oct": m_all["r2"],
                "mae_sep": m_sep["mae"],
                "mae_oct": m_oct["mae"],
            }
        )
    df_ab = pd.DataFrame(rows)
    df_ab.to_csv(EDA_DIR / "ablation_results.csv", index=False)
    return df_ab


def run_model_comparison(
    train_df: pd.DataFrame, candidate_models: List[str]
) -> pd.DataFrame:
    """Compare all candidate models on Jan-Aug -> Sep-Oct holdout across feature modes."""
    dt = pd.to_datetime(train_df["date"])
    tr = train_df[dt < "2025-09-01"].copy()
    va = train_df[dt >= "2025-09-01"].copy()

    rows: List[Dict[str, Any]] = []
    for mode in ("common", "full_clean"):
        data = prepare_fold_datasets(
            tr, va, mode=mode, use_row_coords=True, include_quote_signal=False
        )
        for model_name in candidate_models:
            print(f"  Training {model_name} [{mode}] on Jan-Aug -> Sep-Oct...", flush=True)
            res = fit_and_predict_model(
                model_name,
                data["X_train"],
                data["y_train"],
                data["cat_cols"],
                X_val=data["X_val"],
                y_val=data["y_val"],
                target_mode="rpm",
            )
            metrics = compute_metrics(data["y_val"], res["val_pred"])
            metrics["model"] = model_name
            metrics["feature_mode"] = mode
            rows.append(metrics)

    df_cmp = pd.DataFrame(rows)[
        ["feature_mode", "model", "mae", "rmse", "r2", "median_ae", "mape"]
    ]
    df_cmp.to_csv(EDA_DIR / "model_comparison.csv", index=False)
    return df_cmp


def run_walk_forward(
    train_df: pd.DataFrame, candidate_models: List[str]
) -> pd.DataFrame:
    """4-fold expanding window walk-forward validation (Jul, Aug, Sep, Oct)."""
    dt = pd.to_datetime(train_df["date"])
    folds = [
        ("Jul", "2025-07-01", "2025-08-01"),
        ("Aug", "2025-08-01", "2025-09-01"),
        ("Sep", "2025-09-01", "2025-10-01"),
        ("Oct", "2025-10-01", "2025-11-01"),
    ]
    wf_models = [m for m in candidate_models if m not in ("random_forest", "hist_gbdt")]

    rows: List[Dict[str, Any]] = []
    for mode in ("common", "full_clean"):
        for fold_name, val_start, val_end in folds:
            tr = train_df[dt < val_start].copy()
            va = train_df[(dt >= val_start) & (dt < val_end)].copy()
            data = prepare_fold_datasets(
                tr, va, mode=mode, use_row_coords=True, include_quote_signal=False
            )
            for model_name in wf_models:
                print(f"  Walk-forward [{mode}] fold={fold_name} model={model_name}...", flush=True)
                res = fit_and_predict_model(
                    model_name,
                    data["X_train"],
                    data["y_train"],
                    data["cat_cols"],
                    X_val=data["X_val"],
                    y_val=data["y_val"],
                    target_mode="rpm",
                )
                metrics = compute_metrics(data["y_val"], res["val_pred"])
                metrics["feature_mode"] = mode
                metrics["fold"] = fold_name
                metrics["model"] = model_name
                metrics["n_train"] = len(tr)
                metrics["n_val"] = len(va)
                rows.append(metrics)

    df_wf = pd.DataFrame(rows)[
        ["feature_mode", "fold", "model", "n_train", "n_val", "mae", "rmse", "r2", "median_ae"]
    ]
    df_wf.to_csv(EDA_DIR / "walk_forward_results.csv", index=False)
    return df_wf


def tune_best_model(
    train_df: pd.DataFrame,
    best_model_name: str,
    best_mode: str,
) -> Dict[str, Any]:
    """Compact hyperparameter grid around the winning GBDT on Sep-Oct holdout."""
    dt = pd.to_datetime(train_df["date"])
    tr = train_df[dt < "2025-09-01"].copy()
    va = train_df[dt >= "2025-09-01"].copy()
    data = prepare_fold_datasets(
        tr, va, mode=best_mode, use_row_coords=True, include_quote_signal=False
    )

    if best_model_name == "catboost":
        candidates = [
            {"depth": 6, "learning_rate": 0.05, "l2_leaf_reg": 3.0, "iterations": 1800},
            {"depth": 8, "learning_rate": 0.05, "l2_leaf_reg": 5.0, "iterations": 1800},
            {"depth": 8, "learning_rate": 0.03, "l2_leaf_reg": 5.0, "iterations": 2200},
            {"depth": 8, "learning_rate": 0.05, "l2_leaf_reg": 7.0, "iterations": 1800},
        ]
    elif best_model_name == "lightgbm":
        candidates = [
            {"num_leaves": 31, "learning_rate": 0.04, "min_child_samples": 30, "n_estimators": 1800, "colsample_bytree": 0.85},
            {"num_leaves": 63, "learning_rate": 0.04, "min_child_samples": 30, "n_estimators": 1800, "colsample_bytree": 0.85},
            {"num_leaves": 63, "learning_rate": 0.03, "min_child_samples": 50, "n_estimators": 2200, "colsample_bytree": 0.80},
            {"num_leaves": 45, "learning_rate": 0.03, "min_child_samples": 40, "n_estimators": 2200, "colsample_bytree": 0.80, "reg_lambda": 2.0},
            {"num_leaves": 95, "learning_rate": 0.03, "min_child_samples": 40, "n_estimators": 2200, "colsample_bytree": 0.80, "reg_lambda": 5.0},
        ]
    elif best_model_name == "xgboost":
        candidates = [
            {"max_depth": 6, "learning_rate": 0.04, "min_child_weight": 10, "n_estimators": 1800, "colsample_bytree": 0.85},
            {"max_depth": 7, "learning_rate": 0.03, "min_child_weight": 15, "n_estimators": 2200, "colsample_bytree": 0.80, "reg_lambda": 3.0},
            {"max_depth": 8, "learning_rate": 0.04, "min_child_weight": 10, "n_estimators": 1800, "colsample_bytree": 0.85},
            {"max_depth": 8, "learning_rate": 0.03, "min_child_weight": 20, "n_estimators": 2200, "colsample_bytree": 0.80, "reg_lambda": 5.0},
        ]
    else:
        candidates = [
            {"max_leaf_nodes": 31, "learning_rate": 0.04, "min_samples_leaf": 30, "max_iter": 800},
            {"max_leaf_nodes": 63, "learning_rate": 0.04, "min_samples_leaf": 30, "max_iter": 800},
            {"max_leaf_nodes": 63, "learning_rate": 0.03, "min_samples_leaf": 50, "max_iter": 1000},
        ]

    best_score = float("inf")
    best_cfg: Dict[str, Any] = {}
    best_iter = 1000
    best_pred = None
    tuning_logs: List[Dict[str, Any]] = []

    for cfg in candidates:
        res = fit_and_predict_model(
            best_model_name,
            data["X_train"],
            data["y_train"],
            data["cat_cols"],
            X_val=data["X_val"],
            y_val=data["y_val"],
            target_mode="rpm",
            params=cfg,
        )
        m = compute_metrics(data["y_val"], res["val_pred"])
        row = {**cfg, **m}
        tuning_logs.append(row)
        if m["mae"] < best_score:
            best_score = m["mae"]
            best_cfg = dict(cfg)
            best_pred = res["val_pred"]
            model_obj = res["model"]
            if hasattr(model_obj, "get_best_iteration"):
                best_iter = int(model_obj.get_best_iteration() or cfg.get("iterations", 1200))
            elif hasattr(model_obj, "best_iteration_") and model_obj.best_iteration_:
                best_iter = int(model_obj.best_iteration_)
            elif hasattr(model_obj, "best_iteration") and model_obj.best_iteration:
                best_iter = int(model_obj.best_iteration)
            else:
                best_iter = int(cfg.get("max_iter", 800))

    pd.DataFrame(tuning_logs).to_csv(EDA_DIR / "tuning_results.csv", index=False)

    # Slice-level error analysis on Sep-Oct holdout
    err_df = data["val_meta"].copy()
    err_df["actual"] = data["y_val"]
    err_df["predicted"] = best_pred
    err_df["error"] = err_df["actual"] - err_df["predicted"]
    err_df["abs_error"] = err_df["error"].abs()
    err_df["month"] = pd.to_datetime(err_df["date"]).dt.month
    err_df["dist_bin"] = pd.cut(
        err_df["distance"], bins=[0, 250, 500, 1000, 2000, 4000]
    )
    err_df.to_csv(EDA_DIR / "sep_oct_error_analysis.csv", index=False)

    return {
        "best_model_name": best_model_name,
        "best_mode": best_mode,
        "best_params": best_cfg,
        "best_iteration": best_iter,
        "best_mae": best_score,
        "error_df": err_df,
    }


def evaluate_and_calibrate_ensemble(
    train_df: pd.DataFrame,
    best_mode: str = "common",
    lgb_weight: float = 0.65,
    xgb_weight: float = 0.35,
    lgb_params: Dict[str, Any] | None = None,
    xgb_params: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Evaluate 65/35 LightGBM + XGBoost ensemble on Sep-Oct holdout and calibrate iterations."""
    dt = pd.to_datetime(train_df["date"])
    tr = train_df[dt < "2025-09-01"].copy()
    va = train_df[dt >= "2025-09-01"].copy()
    data = prepare_fold_datasets(
        tr, va, mode=best_mode, use_row_coords=True, include_quote_signal=False
    )

    lgb_cfg = dict(
        lgb_params
        or {
            "num_leaves": 63,
            "learning_rate": 0.03,
            "min_child_samples": 50,
            "n_estimators": 2200,
            "colsample_bytree": 0.8,
        }
    )
    xgb_cfg = dict(
        xgb_params
        or {
            "max_depth": 7,
            "learning_rate": 0.03,
            "min_child_weight": 20,
            "n_estimators": 2200,
            "colsample_bytree": 0.8,
        }
    )

    res_lgb = fit_and_predict_model(
        "lightgbm",
        data["X_train"],
        data["y_train"],
        data["cat_cols"],
        X_val=data["X_val"],
        y_val=data["y_val"],
        target_mode="rpm",
        params=lgb_cfg,
    )
    res_xgb = fit_and_predict_model(
        "xgboost",
        data["X_train"],
        data["y_train"],
        data["cat_cols"],
        X_val=data["X_val"],
        y_val=data["y_val"],
        target_mode="rpm",
        params=xgb_cfg,
    )

    p_lgb = res_lgb["val_pred"]
    p_xgb = res_xgb["val_pred"]
    p_ens = lgb_weight * p_lgb + xgb_weight * p_xgb

    rows = []
    for name, preds in [
        ("lightgbm_tuned", p_lgb),
        ("xgboost_tuned", p_xgb),
        (f"ensemble_{int(lgb_weight*100)}_{int(xgb_weight*100)}", p_ens),
    ]:
        m = compute_metrics(data["y_val"], preds)
        m["model"] = name
        rows.append(m)
    df_ens = pd.DataFrame(rows)[["model", "mae", "rmse", "r2", "median_ae", "mape"]]
    df_ens.to_csv(EDA_DIR / "ensemble_holdout_results.csv", index=False)

    err_df = data["val_meta"].copy()
    err_df["actual"] = data["y_val"]
    err_df["predicted"] = p_ens
    err_df["error"] = err_df["actual"] - err_df["predicted"]
    err_df["abs_error"] = err_df["error"].abs()
    err_df["month"] = pd.to_datetime(err_df["date"]).dt.month
    err_df["dist_bin"] = pd.cut(
        err_df["distance"], bins=[0, 250, 500, 1000, 2000, 4000]
    )
    err_df.to_csv(EDA_DIR / "sep_oct_error_analysis.csv", index=False)

    lgb_iter = int(getattr(res_lgb["model"], "best_iteration_", 0) or lgb_cfg["n_estimators"])
    xgb_iter = int(getattr(res_xgb["model"], "best_iteration", 0) or xgb_cfg["n_estimators"])

    return {
        "df_ens": df_ens,
        "error_df": err_df,
        "lgb_cfg": lgb_cfg,
        "xgb_cfg": xgb_cfg,
        "lgb_iter": lgb_iter,
        "xgb_iter": xgb_iter,
        "lgb_weight": lgb_weight,
        "xgb_weight": xgb_weight,
    }


def train_final_models(
    train_df: pd.DataFrame,
    best_val_mode: str,
    lgb_cfg: Dict[str, Any],
    xgb_cfg: Dict[str, Any],
    lgb_iter: int,
    xgb_iter: int,
    lgb_weight: float = 0.65,
    xgb_weight: float = 0.35,
) -> None:
    """Train final 65/35 LightGBM + XGBoost ensemble on all 48,000 rows."""
    final_lgb = dict(lgb_cfg)
    final_xgb = dict(xgb_cfg)
    final_lgb["n_estimators"] = max(300, int(round(lgb_iter * 1.05)))
    final_xgb["n_estimators"] = max(300, int(round(xgb_iter * 1.05)))

    artifacts: Dict[str, Any] = {
        "best_model_name": f"ensemble_lgb{int(lgb_weight*100)}_xgb{int(xgb_weight*100)}",
        "best_val_mode": best_val_mode,
        "ensemble_weights": {"lightgbm": lgb_weight, "xgboost": xgb_weight},
    }
    for mode in ("common", "full_clean"):
        data = prepare_fold_datasets(
            train_df, val_raw=None, mode=mode, use_row_coords=True, include_quote_signal=False
        )
        res_lgb = fit_and_predict_model(
            "lightgbm",
            data["X_train"],
            data["y_train"],
            data["cat_cols"],
            X_val=None,
            y_val=None,
            target_mode="rpm",
            params=final_lgb,
        )
        res_xgb = fit_and_predict_model(
            "xgboost",
            data["X_train"],
            data["y_train"],
            data["cat_cols"],
            X_val=None,
            y_val=None,
            target_mode="rpm",
            params=final_xgb,
        )

        artifacts[mode] = {
            "artifact": res_lgb,
            "ensemble_artifacts": [
                {"weight": lgb_weight, "artifact": res_lgb},
                {"weight": xgb_weight, "artifact": res_xgb},
            ],
            "preprocessor": data["preprocessor"],
            "encoder": data["encoder"],
            "feature_cols": data["feature_cols"],
            "cat_cols": data["cat_cols"],
        }

    with open(MODELS_DIR / "pipeline_artifacts.pkl", "wb") as f:
        pickle.dump(artifacts, f)

    summary = {
        "best_model_name": artifacts["best_model_name"],
        "best_val_mode": best_val_mode,
        "ensemble_weights": artifacts["ensemble_weights"],
        "lightgbm_params": final_lgb,
        "xgboost_params": final_xgb,
        "common_features": artifacts["common"]["feature_cols"],
        "full_clean_features": artifacts["full_clean"]["feature_cols"],
    }
    with open(MODELS_DIR / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved final ensemble models & artifacts to {MODELS_DIR.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate freight rate models.")
    parser.add_argument(
        "--ensemble-only",
        action="store_true",
        help="Skip full benchmark/walk-forward sweeps and calibrate/train the 65/35 ensemble directly.",
    )
    args = parser.parse_args()

    train_df, _, _, _ = load_raw_datasets()
    best_mode = "common"
    best_lgb_cfg = None

    if not args.ensemble_only:
        candidate_models = get_candidate_models()

        print("=== 1. ABLATION EXPERIMENTS (Sep-Oct Holdout) ===", flush=True)
        df_ab = run_ablation_experiments(train_df)
        print(df_ab.round(4).to_string(index=False))

        print("\n=== 2. CANDIDATE MODEL COMPARISON (Sep-Oct Holdout) ===", flush=True)
        df_cmp = run_model_comparison(train_df, candidate_models)
        print(df_cmp.round(4).to_string(index=False))

        print("\n=== 3. WALK-FORWARD VALIDATION (Jul, Aug, Sep, Oct) ===", flush=True)
        df_wf = run_walk_forward(train_df, candidate_models)
        print(df_wf.round(4).to_string(index=False))
        print("\nWalk-Forward Average across 4 Folds:")
        wf_summary = (
            df_wf.groupby(["feature_mode", "model"])[["mae", "rmse", "r2", "median_ae"]]
            .mean()
            .sort_values("mae")
        )
        print(wf_summary.round(4))

        best_mode, best_model = wf_summary.index[0]
        print(
            f"\n>>> Selected Winning Pipeline (by Walk-Forward MAE): "
            f"mode={best_mode}, model={best_model} <<<",
            flush=True,
        )

        print("\n=== 4. HYPERPARAMETER TUNING ===", flush=True)
        tuned = tune_best_model(train_df, best_model, best_mode)
        print(
            f"Best params: {tuned['best_params']} | Best iter: {tuned['best_iteration']} "
            f"| Holdout MAE: {tuned['best_mae']:.3f}"
        )
        if best_model == "lightgbm":
            best_lgb_cfg = tuned["best_params"]

    print("\n=== 5. 65/35 LIGHTGBM + XGBOOST ENSEMBLE CALIBRATION & ERROR ANALYSIS ===", flush=True)
    ens = evaluate_and_calibrate_ensemble(
        train_df, best_mode=best_mode, lgb_weight=0.65, xgb_weight=0.35, lgb_params=best_lgb_cfg
    )
    print(ens["df_ens"].round(4).to_string(index=False))
    print(f"Calibrated early-stop iterations -> LightGBM: {ens['lgb_iter']}, XGBoost: {ens['xgb_iter']}")

    err = ens["error_df"]
    print("\nEnsemble Error by Equipment:")
    print(err.groupby("equipment")["abs_error"].agg(["count", "mean", "median"]).round(3))
    print("\nEnsemble Error by Distance Bucket:")
    print(err.groupby("dist_bin", observed=False)["abs_error"].agg(["count", "mean", "median"]).round(3))
    print("\nEnsemble Error by Month:")
    print(err.groupby("month")["abs_error"].agg(["count", "mean", "median"]).round(3))

    print("\n=== 6. TRAINING FINAL ENSEMBLE MODELS ON ALL 48,000 ROWS ===", flush=True)
    train_final_models(
        train_df,
        best_val_mode=best_mode,
        lgb_cfg=ens["lgb_cfg"],
        xgb_cfg=ens["xgb_cfg"],
        lgb_iter=ens["lgb_iter"],
        xgb_iter=ens["xgb_iter"],
        lgb_weight=ens["lgb_weight"],
        xgb_weight=ens["xgb_weight"],
    )


if __name__ == "__main__":
    main()
