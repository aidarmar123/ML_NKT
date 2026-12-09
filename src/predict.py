"""CLI for batch inference on CSV files in data/classification format."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.data import WELL, load_inference_csv
from src.evaluate import assign_risk_zone, positive_proba
from src.models import explain_rows


def build_prediction_frame(
    X: pd.DataFrame,
    wells: pd.Series,
    estimator: Any,
    threshold: float,
    red_threshold: float | None = None,
    y_true: pd.Series | None = None,
    meta_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build prediction DataFrame conforming to TZ 8.3 output contract + risk_zone."""
    probs = positive_proba(estimator, X)
    pred_label = (probs >= threshold).astype(int)
    # Deterministic 1-based descending risk rank (1 = highest predicted risk).
    order = np.argsort(-probs, kind="mergesort")
    ranks = np.empty(len(probs), dtype=int)
    ranks[order] = np.arange(1, len(probs) + 1)
    hi_thr = float(red_threshold) if red_threshold is not None else float(threshold)
    zones = assign_risk_zone(probs, yellow_threshold=float(threshold), red_threshold=hi_thr)
    explanations = explain_rows(estimator, X, top_k=3)

    out = pd.DataFrame(
        {
            "row_index": np.arange(len(X), dtype=int),
            WELL: wells.astype(str).to_numpy(),
            "prob_corrosion": probs,
            "pred_label": pred_label,
            "threshold": float(threshold),
            "risk_rank": ranks,
            "risk_zone": zones,
            "top_features_explanation": explanations,
        }
    )
    if y_true is not None:
        out["y_true"] = np.asarray(y_true, dtype=int)
    if meta_df is not None:
        out["ДО"] = meta_df["ДО"].astype(str).to_numpy()
        out["Месторождение"] = meta_df["Месторождение"].astype(str).to_numpy()
    return out


def predict_csv(model_path: Path | str, input_path: Path | str, output_path: Path | str) -> pd.DataFrame:
    """Load frozen model artifact, score input CSV, and save predictions."""
    artifact = joblib.load(Path(model_path))
    X, wells = load_inference_csv(input_path)
    df_out = build_prediction_frame(
        X=X,
        wells=wells,
        estimator=artifact["estimator"],
        threshold=float(artifact["threshold"]),
        red_threshold=artifact.get("red_threshold"),
    )
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_file, index=False, encoding="utf-8-sig")
    return df_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch inference for NKT corrosion classifier")
    parser.add_argument("--model", required=True, help="Path to frozen model.joblib artifact")
    parser.add_argument("--input", required=True, help="Path to input CSV in classification format")
    parser.add_argument("--output", required=True, help="Path to output predictions CSV")
    args = parser.parse_args()

    df = predict_csv(args.model, args.input, args.output)
    print(
        f"Saved {len(df)} predictions to {args.output} "
        f"(predicted positive: {int(df['pred_label'].sum())}/{len(df)})"
    )


if __name__ == "__main__":
    main()
