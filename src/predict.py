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
from src.physics import evaluate_physics_frame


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


def predict_csv(
    model_path: Path | str,
    input_path: Path | str,
    output_path: Path | str,
    with_physics: bool = False,
) -> pd.DataFrame:
    """Load frozen model artifact, score input CSV, and save predictions."""
    artifact = joblib.load(Path(model_path))
    X, wells = load_inference_csv(input_path)
    threshold = float(artifact["threshold"])
    red_threshold = artifact.get("red_threshold")
    df_out = build_prediction_frame(
        X=X,
        wells=wells,
        estimator=artifact["estimator"],
        threshold=threshold,
        red_threshold=red_threshold,
    )
    if with_physics:
        raw_df = pd.read_csv(Path(input_path), encoding="utf-8-sig", dtype=str, keep_default_na=True)
        phys_df = evaluate_physics_frame(
            df_raw=raw_df,
            pred_df=df_out,
            yellow_threshold=threshold,
            red_threshold=float(red_threshold) if red_threshold is not None else threshold,
        )
        df_out = pd.concat([df_out, phys_df], axis=1)
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_file, index=False, encoding="utf-8-sig")
    return df_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch inference for NKT corrosion classifier")
    parser.add_argument("--model", required=True, help="Path to frozen model.joblib artifact")
    parser.add_argument("--input", required=True, help="Path to input CSV in classification format")
    parser.add_argument("--output", required=True, help="Path to output predictions CSV")
    parser.add_argument(
        "--with-physics",
        action="store_true",
        help="Append deterministic physical RBI failure-risk columns (PoF modifiers, CoF, P0 overrides)",
    )
    args = parser.parse_args()

    df = predict_csv(args.model, args.input, args.output, with_physics=args.with_physics)
    print(
        f"Saved {len(df)} predictions to {args.output} "
        f"(predicted positive: {int(df['pred_label'].sum())}/{len(df)})"
    )


if __name__ == "__main__":
    main()
