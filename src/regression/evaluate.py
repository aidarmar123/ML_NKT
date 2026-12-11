"""Metrics (R2, R2_log, MAE, MedAE, RMSE, Bias, Spearman), 5x5 GroupCV, LOFO, bootstrap, and audits."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import (
    mean_absolute_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
)

from src.regression.data import CA, CL, DO, FIELD, FLOW, PH, PLAST, TEMP, WC, WELL
from src.regression.features import apply_regression_rounding_audit


def validate_predictions(y_pred: np.ndarray) -> np.ndarray:
    """Ensure all predicted corrosion rates are finite and strictly positive (> 0)."""
    p = np.asarray(y_pred, dtype=float)
    if not np.all(np.isfinite(p)):
        raise ValueError("Regression model returned non-finite predictions (NaN or Inf)")
    if np.any(p <= 0.0):
        raise ValueError(f"Regression model returned non-positive predictions: min={p.min()}")
    return p


def predict_positive(estimator: Any, X: pd.DataFrame) -> np.ndarray:
    return validate_predictions(estimator.predict(X))


def compute_reg_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
    p10: np.ndarray | None = None,
    p90: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute key regression metrics: R2, R2_log, MAE, MedAE, RMSE, Bias, Spearman, coverage."""
    y = np.asarray(y_true, dtype=float)
    p = validate_predictions(y_pred)
    n = int(len(y))
    abs_err = np.abs(p - y)
    has_var = n >= 2 and float(np.var(y)) > 1e-12
    log_y = np.log(y)
    log_p = np.log(p)
    has_log_var = n >= 2 and float(np.var(log_y)) > 1e-12

    sp_rho: float | None = None
    if n >= 3 and float(np.std(y)) > 1e-12 and float(np.std(p)) > 1e-12:
        val = float(spearmanr(y, p).statistic)
        sp_rho = val if np.isfinite(val) else None

    coverage: float | None = None
    if p10 is not None and p90 is not None and n > 0:
        coverage = float(np.mean((y >= np.asarray(p10, dtype=float)) & (y <= np.asarray(p90, dtype=float))))

    return {
        "n_rows": n,
        "y_true_median": float(np.median(y)) if n else None,
        "y_pred_median": float(np.median(p)) if n else None,
        "r2": float(r2_score(y, p)) if has_var else None,
        "r2_log": float(r2_score(log_y, log_p)) if has_log_var else None,
        "mae": float(mean_absolute_error(y, p)) if n else None,
        "medae": float(median_absolute_error(y, p)) if n else None,
        "rmse": float(root_mean_squared_error(y, p)) if n else None,
        "bias": float(np.mean(p - y)) if n else None,
        "p90_abs_err": float(np.percentile(abs_err, 90)) if n else None,
        "spearman": sp_rho,
        "coverage_80": coverage,
    }


def run_repeated_group_cv_reg(
    model_factory: Callable[[], Any],
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    cv_seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
    n_splits: int = 5,
    outlier_cap: float = 25.0,
) -> dict[str, Any]:
    """5x5 repeated grouped CV by unique WELL using default_rng + array_split (TZ_regression 6.1)."""
    g_arr = groups.astype(str).to_numpy()
    y_arr = np.asarray(y, dtype=float)
    trim_mask = y_arr <= outlier_cap
    uniq_wells = np.sort(np.unique(g_arr))
    repeat_metrics: list[dict[str, Any]] = []
    oof_stack = np.zeros((len(cv_seeds), len(X)), dtype=float)
    scale_stack = np.ones((len(cv_seeds), len(X)), dtype=float)
    has_scales = False

    for r_idx, seed in enumerate(cv_seeds):
        perm = np.random.default_rng(seed).permutation(uniq_wells)
        folds = np.array_split(perm, n_splits)
        oof = np.full(len(X), np.nan, dtype=float)
        sc_oof = np.ones(len(X), dtype=float)
        for va_wells in folds:
            va_mask = np.isin(g_arr, va_wells)
            tr_mask = ~va_mask
            assert not (set(g_arr[tr_mask]) & set(g_arr[va_mask])), "CV well overlap leakage!"
            est = model_factory()
            est.fit(X.iloc[tr_mask], y.iloc[tr_mask])
            oof[va_mask] = predict_positive(est, X.iloc[va_mask])
            if hasattr(est, "uncertainty_scale"):
                sc_oof[va_mask] = np.asarray(est.uncertainty_scale(X.iloc[va_mask]), dtype=float)
                has_scales = True
        assert np.all(np.isfinite(oof)), "Missing OOF predictions in regression CV!"
        oof_stack[r_idx] = oof
        scale_stack[r_idx] = sc_oof
        m = compute_reg_metrics(y_arr, oof)
        m["r2_trimmed"] = float(r2_score(y_arr[trim_mask], oof[trim_mask])) if np.sum(trim_mask) >= 2 else None
        repeat_metrics.append(m)

    summary: dict[str, Any] = {
        "oof_pred_geom_mean": np.exp(np.mean(np.log(oof_stack), axis=0)),
        "oof_scales": np.mean(scale_stack, axis=0) if has_scales else None,
        "repeat_metrics": repeat_metrics,
    }
    for key in ("r2", "r2_log", "r2_trimmed", "mae", "medae", "rmse", "bias"):
        vals = [m[key] for m in repeat_metrics if m[key] is not None]
        summary[f"{key}_mean"] = float(np.mean(vals)) if vals else None
        summary[f"{key}_std"] = float(np.std(vals, ddof=0)) if vals else None
    return summary


def run_lofo_audit_reg(
    model_factory: Callable[[], Any],
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
) -> dict[str, Any]:
    """Full Leave-One-Field-Out audit across all fields in train with well disjointness assert."""
    g_arr = groups.astype(str).to_numpy()
    f_arr = X[FIELD].astype(str).to_numpy()
    oof = np.full(len(X), np.nan, dtype=float)
    f_counts = pd.Series(f_arr).value_counts()

    for field in np.sort(np.unique(f_arr)):
        va_mask = f_arr == field
        va_wells = set(g_arr[va_mask])
        tr_mask = (~va_mask) & (~np.isin(g_arr, list(va_wells)))
        assert not (set(g_arr[tr_mask]) & va_wells), f"LOFO well leakage on {field}"
        est = model_factory()
        est.fit(X.iloc[tr_mask], y.iloc[tr_mask])
        oof[va_mask] = predict_positive(est, X.iloc[va_mask])

    assert np.all(np.isfinite(oof)), "Missing LOFO predictions!"
    large_mask = np.isin(f_arr, f_counts[f_counts >= 5].index.to_numpy())
    small_mask = ~large_mask
    return {
        "overall": compute_reg_metrics(y, oof),
        "large_fields_ge5": compute_reg_metrics(y.iloc[large_mask], oof[large_mask]),
        "small_fields_lt5": compute_reg_metrics(y.iloc[small_mask], oof[small_mask]),
    }


def run_loplasto_audit_reg(
    model_factory: Callable[[], Any],
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
) -> dict[str, Any]:
    """Leave-One-Formation-Out audit within multi-formation fields (tests unseen-formation transfer)."""
    g_arr = groups.astype(str).to_numpy()
    f_arr = X[FIELD].astype(str).to_numpy()
    pl_arr = X[PLAST].astype(str).to_numpy()
    oof = np.full(len(X), np.nan, dtype=float)
    eval_mask = np.zeros(len(X), dtype=bool)
    n_folds = 0

    for field in np.sort(np.unique(f_arr)):
        plasts = np.sort(np.unique(pl_arr[f_arr == field]))
        if len(plasts) < 2:
            continue
        for pl in plasts:
            va_mask = (f_arr == field) & (pl_arr == pl)
            va_wells = set(g_arr[va_mask])
            tr_mask = (~va_mask) & (~np.isin(g_arr, list(va_wells)))
            if int(tr_mask.sum()) < 10:
                continue
            assert not (set(g_arr[tr_mask]) & va_wells), f"LOPlastO well leakage on {field}/{pl}"
            est = model_factory()
            est.fit(X.iloc[tr_mask], y.iloc[tr_mask])
            oof[va_mask] = predict_positive(est, X.iloc[va_mask])
            eval_mask |= va_mask
            n_folds += 1

    m = compute_reg_metrics(y.iloc[eval_mask], oof[eval_mask])
    m["n_folds"] = n_folds
    return m


def cluster_bootstrap_ci_reg(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
    groups: pd.Series | np.ndarray,
    n_iters: int = 4000,
    seed: int = 42,
    dummy_mean_pred: np.ndarray | None = None,
    dummy_med_pred: np.ndarray | None = None,
    field_med_pred: np.ndarray | None = None,
) -> dict[str, list[float] | None]:
    """95% cluster bootstrap CIs by unique well for R2, R2_log, MAE, MedAE, RMSE and deltas."""
    y = np.asarray(y_true, dtype=float)
    p = validate_predictions(y_pred)
    log_y = np.log(y)
    log_p = np.log(p)
    dm = np.asarray(dummy_mean_pred, dtype=float) if dummy_mean_pred is not None else None
    dmed = np.asarray(dummy_med_pred, dtype=float) if dummy_med_pred is not None else None
    fmed = np.asarray(field_med_pred, dtype=float) if field_med_pred is not None else None

    g = pd.Series(groups).astype(str).reset_index(drop=True)
    well_indices = [idx.to_numpy() for _, idx in g.groupby(g, sort=True).groups.items()]
    n_wells = len(well_indices)
    rng = np.random.default_rng(seed)

    buckets: dict[str, list[float]] = {
        "r2": [], "r2_log": [], "mae": [], "medae": [], "rmse": [],
        "delta_r2_vs_dummy_mean": [], "delta_r2_log_vs_dummy_med": [],
        "delta_mae_vs_dummy_med": [], "delta_mae_vs_field_med": [],
    }

    for _ in range(n_iters):
        draw = rng.integers(0, n_wells, size=n_wells)
        idx = np.concatenate([well_indices[i] for i in draw])
        ys, ps = y[idx], p[idx]
        mae_s = float(mean_absolute_error(ys, ps))
        buckets["mae"].append(mae_s)
        buckets["medae"].append(float(median_absolute_error(ys, ps)))
        buckets["rmse"].append(float(root_mean_squared_error(ys, ps)))
        if float(np.var(ys)) > 1e-12:
            r2_s = float(r2_score(ys, ps))
            r2l_s = float(r2_score(log_y[idx], log_p[idx]))
            buckets["r2"].append(r2_s)
            buckets["r2_log"].append(r2l_s)
            if dm is not None:
                buckets["delta_r2_vs_dummy_mean"].append(r2_s - float(r2_score(ys, dm[idx])))
            if dmed is not None:
                buckets["delta_r2_log_vs_dummy_med"].append(
                    r2l_s - float(r2_score(log_y[idx], np.log(np.maximum(dmed[idx], 1e-6))))
                )
        if dmed is not None:
            buckets["delta_mae_vs_dummy_med"].append(mae_s - float(mean_absolute_error(ys, dmed[idx])))
        if fmed is not None:
            buckets["delta_mae_vs_field_med"].append(mae_s - float(mean_absolute_error(ys, fmed[idx])))

    def _ci(vals: list[float]) -> list[float] | None:
        if not vals:
            return None
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return [float(lo), float(hi)]

    return {f"{k}_ci95": _ci(v) for k, v in buckets.items() if v}


def compute_outlier_audit(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
    cap: float = 25.0,
) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=float)
    p = validate_predictions(y_pred)
    mask = y <= cap
    return {
        "cap_mm_yr": float(cap),
        "n_excluded": int((~mask).sum()),
        "all_rows": compute_reg_metrics(y, p),
        "trimmed_rows": compute_reg_metrics(y[mask], p[mask]) if np.any(mask) else None,
    }


def compute_field_segment_report(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
    X: pd.DataFrame,
    regimes: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Per-field metrics summary (including R2 when n>=3 and single-row exact errors)."""
    y = np.asarray(y_true, dtype=float)
    p = validate_predictions(y_pred)
    fields = X[FIELD].astype(str).to_numpy()
    dos = X[DO].astype(str).to_numpy()
    reg_arr = np.asarray(regimes) if regimes is not None else np.array(["—"] * len(y))

    rows: list[dict[str, Any]] = []
    # Sort fields by descending row count
    order = pd.Series(fields).value_counts().index.tolist()
    for f in order:
        mask = fields == f
        m = compute_reg_metrics(y[mask], p[mask])
        rows.append(
            {
                "ДО": str(dos[mask][0]),
                "Месторождение": str(f),
                "regime": str(reg_arr[mask][0]),
                "n_rows": m["n_rows"],
                "y_true_median": m["y_true_median"],
                "y_pred_median": m["y_pred_median"],
                "r2": m["r2"] if m["n_rows"] >= 3 else None,
                "r2_log": m["r2_log"] if m["n_rows"] >= 3 else None,
                "mae": m["mae"],
                "medae": m["medae"],
                "bias": m["bias"],
            }
        )
    return rows


def run_rounding_audit_reg(
    estimator: Any,
    X: pd.DataFrame,
    y_true: np.ndarray | pd.Series,
) -> dict[str, Any]:
    p_orig = predict_positive(estimator, X)
    p_round = predict_positive(estimator, apply_regression_rounding_audit(X))
    m_orig = compute_reg_metrics(y_true, p_orig)
    m_round = compute_reg_metrics(y_true, p_round)
    return {
        "original": m_orig,
        "rounded": m_round,
        "delta_r2": float(m_round["r2"] - m_orig["r2"]) if m_orig["r2"] is not None and m_round["r2"] is not None else None,
        "delta_mae": float(m_round["mae"] - m_orig["mae"]),
        "max_pred_abs_diff": float(np.max(np.abs(p_round - p_orig))),
    }


def extract_top_reg_errors(
    X: pd.DataFrame,
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    p10: np.ndarray,
    p90: np.ndarray,
    wells: pd.Series,
    regimes: list[str],
    explanations: list[str],
    n: int = 5,
) -> list[dict[str, Any]]:
    y = np.asarray(y_true, dtype=float)
    p = validate_predictions(y_pred)
    abs_err = np.abs(p - y)
    top_idx = np.argsort(-abs_err, kind="mergesort")[: min(n, len(y))]
    out = []
    for idx in top_idx:
        row = X.iloc[idx]
        out.append(
            {
                "row_index": int(idx),
                WELL: str(wells.iloc[idx]),
                DO: str(row[DO]),
                FIELD: str(row[FIELD]),
                "regime": str(regimes[idx]),
                "y_true": float(y[idx]),
                "pred_rate_mm_yr": float(p[idx]),
                "pred_p10_mm_yr": float(p10[idx]),
                "pred_p90_mm_yr": float(p90[idx]),
                "abs_error": float(abs_err[idx]),
                "signed_error": float(p[idx] - y[idx]),
                "Cl_mg_l": float(row[CL]),
                "WC_%": float(row[WC]),
                "Q_liq": float(row[FLOW]),
                "pH": float(row[PH]),
                "Temp_C": float(row[TEMP]),
                "Ca_mg_l": float(row[CA]),
                "explanation": str(explanations[idx]),
            }
        )
    return out
