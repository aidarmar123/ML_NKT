"""CLI for batch inference on regression CSV files in data/regression format."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.regression.data import DO, FIELD, WELL, load_regression_inference_csv
from src.regression.evaluate import validate_predictions


def build_reg_prediction_frame(
    X: pd.DataFrame,
    wells: pd.Series,
    interval_estimator: Any,
    y_true: pd.Series | None = None,
) -> pd.DataFrame:
    """Build prediction DataFrame conforming to TZ_regression Section 7 output contract."""
    y_pred, p10, p90, regimes, explanations = interval_estimator.predict_with_details(X)
    y_pred = validate_predictions(y_pred)
    p10 = validate_predictions(p10)
    p90 = validate_predictions(p90)

    out = pd.DataFrame(
        {
            "row_index": np.arange(len(X), dtype=int),
            WELL: wells.astype(str).to_numpy(),
            DO: X[DO].astype(str).to_numpy(),
            FIELD: X[FIELD].astype(str).to_numpy(),
            "pred_rate_mm_yr": y_pred,
            "pred_p10_mm_yr": p10,
            "pred_p90_mm_yr": p90,
            "prediction_regime": regimes,
            "explanation": explanations,
        }
    )
    if y_true is not None:
        yt = np.asarray(y_true, dtype=float)
        out["y_true"] = yt
        out["abs_error"] = np.abs(y_pred - yt)
        out["signed_error"] = y_pred - yt
    return out


def predict_reg_csv(model_path: Path | str, input_path: Path | str, output_path: Path | str) -> pd.DataFrame:
    artifact = joblib.load(Path(model_path))
    X, wells = load_regression_inference_csv(input_path)
    df_out = build_reg_prediction_frame(
        X=X,
        wells=wells,
        interval_estimator=artifact["estimator"],
    )
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_file, index=False, encoding="utf-8-sig")
    return df_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch inference for NKT corrosion rate regressor")
    parser.add_argument("--model", required=True, help="Path to frozen regression model.joblib")
    parser.add_argument("--input", required=True, help="Path to input CSV in data/regression format")
    parser.add_argument("--output", required=True, help="Path to output predictions CSV")
    args = parser.parse_args()

    df = predict_reg_csv(args.model, args.input, args.output)
    print(
        f"Saved {len(df)} regression predictions to {args.output} "
        f"(median pred={df['pred_rate_mm_yr'].median():.2f} mm/yr, "
        f"regimes={df['prediction_regime'].value_counts().to_dict()})"
    )


if __name__ == "__main__":
    main()
