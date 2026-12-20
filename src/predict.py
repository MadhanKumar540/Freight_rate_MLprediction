from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from src.feature_engineering import add_common_features
from src.models import predict_with_artifact
from src.preprocessing import load_raw_datasets


MODELS_DIR = Path("models")
ROOT_DIR = Path(__file__).resolve().parent.parent


def _predict_pipeline(
    bundle: dict,
    raw_df: pd.DataFrame,
    use_row_coords: bool,
) -> np.ndarray:
    prep = bundle["preprocessor"]
    enc = bundle["encoder"]

    cleaned = prep.transform(raw_df, use_row_coords=use_row_coords)
    fe = add_common_features(cleaned)
    encoded = enc.transform(fe)

    if "ensemble_artifacts" in bundle:
        preds = np.zeros(len(encoded), dtype=float)
        for item in bundle["ensemble_artifacts"]:
            preds += item["weight"] * predict_with_artifact(item["artifact"], encoded)
        return preds
    return predict_with_artifact(bundle["artifact"], encoded)


def main() -> None:
    artifact_path = MODELS_DIR / "pipeline_artifacts.pkl"
    if not artifact_path.is_file():
        raise FileNotFoundError(
            f"Missing trained artifacts at {artifact_path}. Run `python -m src.train` first."
        )

    with open(artifact_path, "rb") as f:
        artifacts = pickle.load(f)

    _, val_df, template_df, dec_df = load_raw_datasets()

    # 1. Predict 12,000 validation loads using the CV-selected winning pipeline
    best_val_mode = artifacts.get("best_val_mode", "common")
    print(f"Using winning validation pipeline: mode={best_val_mode}, model={artifacts.get('best_model_name')}")
    val_preds = _predict_pipeline(
        artifacts[best_val_mode], val_df, use_row_coords=True
    )
    val_pred_map = pd.DataFrame(
        {"load_id": val_df["load_id"].astype(str), "predicted_rate": val_preds}
    )

    # Align strictly to template load_id order
    submission = template_df[["load_id"]].copy()
    submission["load_id"] = submission["load_id"].astype(str)
    submission = submission.merge(val_pred_map, on="load_id", how="left")

    assert len(submission) == 12_000, f"Expected 12000 rows, got {len(submission)}"
    assert submission["predicted_rate"].notna().all(), "Missing validation predictions!"
    assert (submission["predicted_rate"] > 0).all(), "Non-positive validation predictions!"

    val_out_path = ROOT_DIR / "validation_predictions.csv"
    submission["predicted_rate"] = submission["predicted_rate"].round(2)
    submission.to_csv(val_out_path, index=False)

    # 2. Predict 31 December chart inputs using strict common 6-input pipeline
    dec_preds = _predict_pipeline(
        artifacts["common"], dec_df, use_row_coords=False
    )
    dec_out = dec_df[
        ["pickup", "delivery", "distance", "equipment", "weight", "date"]
    ].copy()
    dec_out["predicted_rate"] = np.round(dec_preds, 2)

    assert len(dec_out) == 31, f"Expected 31 December rows, got {len(dec_out)}"
    assert dec_out["predicted_rate"].notna().all(), "Missing December predictions!"
    assert (dec_out["predicted_rate"] > 0).all(), "Non-positive December predictions!"

    dec_out_path = ROOT_DIR / "december_predictions.csv"
    dec_out.to_csv(dec_out_path, index=False)

    print(f"Saved {val_out_path} ({len(submission):,} rows)")
    print(
        f"  Validation predicted_rate summary: min={submission['predicted_rate'].min():.2f}, "
        f"median={submission['predicted_rate'].median():.2f}, max={submission['predicted_rate'].max():.2f}"
    )
    print(f"Saved {dec_out_path} ({len(dec_out)} rows)")
    print(
        f"  December predicted_rate summary: min={dec_out['predicted_rate'].min():.2f}, "
        f"mean={dec_out['predicted_rate'].mean():.2f}, max={dec_out['predicted_rate'].max():.2f}"
    )


if __name__ == "__main__":
    main()

