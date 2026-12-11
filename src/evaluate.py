"""Metrics, cluster bootstrap CIs, grouped CV, LOGO transfer, segment and rounding audits."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

from src.data import CL, ESP_MODE, FLOW, PH, TEMP, TUBING_DIAM, WATER_CUT, WATER_FLOW, WELL
from src.features import apply_rounding_audit_transform

SINGLE_CLASS_ALARM_DOS: tuple[str, ...] = ("C01_391", "C01_075")
PROTECTED_FIELD = "C02_317"
# The 8 two-class fields verified in train+validation and documented in docs/corrosion_patterns.md.
TWO_CLASS_FIELDS: frozenset[str] = frozenset(
    {"C02_276", "C02_384", "C02_557", "C02_992", "C02_271", "C02_006", "C02_497", "C02_765"}
)


def positive_proba(estimator: Any, X: pd.DataFrame) -> np.ndarray:
    """Return validated class-1 probabilities strictly within [0, 1]."""
    probs = np.asarray(estimator.predict_proba(X)[:, 1], dtype=float)
    if not np.all(np.isfinite(probs)):
        raise ValueError("Model returned non-finite probabilities (NaN or Inf)")
    if np.any(probs < 0.0) or np.any(probs > 1.0):
        raise ValueError(
            f"Probabilities out of [0, 1] bounds: min={probs.min()}, max={probs.max()}"
        )
    return probs


def compute_prob_metrics(y_true: np.ndarray | pd.Series, probs: np.ndarray) -> dict[str, Any]:
    """Compute ranking and probability calibration metrics (handles single-class segments)."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=float)
    n = int(len(y))
    n_pos = int(y.sum())
    has_two = len(np.unique(y)) == 2
    p_clip = np.clip(p, 1e-7, 1.0 - 1e-7)
    return {
        "n_rows": n,
        "n_pos": n_pos,
        "base_rate": float(n_pos / n) if n else None,
        "mean_prob": float(p.mean()) if n else None,
        "ap": float(average_precision_score(y, p)) if has_two else None,
        "roc_auc": float(roc_auc_score(y, p)) if has_two else None,
        "brier": float(brier_score_loss(y, p)) if n else None,
        "log_loss": float(log_loss(y, p_clip, labels=[0, 1])) if n else None,
    }


def compute_threshold_metrics(
    y_true: np.ndarray | pd.Series,
    probs: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute binary confusion matrix and operational metrics at a fixed threshold."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=float)
    y_pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, y_pred, labels=[0, 1]).ravel()
    prec = float(precision_score(y, y_pred, zero_division=0))
    rec = float(recall_score(y, y_pred, zero_division=0))
    f2 = float((5.0 * prec * rec) / (4.0 * prec + rec)) if (prec + rec) > 0 else 0.0
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    npv = float(tn / (tn + fn)) if (tn + fn) > 0 else 0.0
    return {
        "threshold": float(threshold),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "predicted_pos": int(tp + fp),
        "predicted_rate": float((tp + fp) / len(y)) if len(y) else 0.0,
        "precision": prec,
        "recall": rec,
        "specificity": spec,
        "npv": npv,
        "f1": float(f1_score(y, y_pred, zero_division=0)),
        "f2": f2,
    }


def compute_topk_metrics(
    y_true: np.ndarray | pd.Series,
    probs: np.ndarray,
    frac: float,
) -> dict[str, Any]:
    """Compute inspection-budget metrics for the top-K% highest-risk rows."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=float)
    n = len(y)
    k = max(1, min(n, int(round(n * frac))))
    order = np.argsort(-p, kind="mergesort")
    top_idx = order[:k]
    tp = int(y[top_idx].sum())
    fp = int(k - tp)
    total_pos = int(y.sum())
    precision = float(tp / k)
    recall = float(tp / total_pos) if total_pos > 0 else 0.0
    base_rate = float(total_pos / n) if n > 0 else 0.0
    lift = float(precision / base_rate) if base_rate > 0 else None
    return {
        "frac": float(frac),
        "k": int(k),
        "cutoff_prob": float(p[top_idx[-1]]),
        "tp": tp,
        "fp": fp,
        "precision": precision,
        "recall": recall,
        "lift": lift,
    }


def select_oof_best_f1_threshold(
    y_true: np.ndarray | pd.Series,
    oof_probs: np.ndarray,
) -> float:
    """Select F1-maximizing threshold strictly on train OOF predictions (zero val/test leakage)."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(oof_probs, dtype=float)
    candidates = np.unique(np.concatenate([p, np.linspace(0.10, 0.70, 121)]))
    best_t = 0.5
    best_key = (-1.0, -1.0, 0.0)
    for t in candidates:
        m = compute_threshold_metrics(y, p, float(t))
        key = (round(m["f1"], 12), round(m["precision"], 12), -float(t))
        if key > best_key:
            best_key = key
            best_t = float(t)
    return best_t


def select_mean_fold_f1_threshold(
    y_true: np.ndarray | pd.Series,
    groups: pd.Series,
    oof_stack: np.ndarray,
    cv_seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
    n_splits: int = 5,
    recall_floor: float = 0.78,
) -> float:
    """Select threshold maximizing mean F1 across all repeated StratifiedGroupKFold folds (anti-spike)."""
    y = np.asarray(y_true, dtype=int)
    stack = np.asarray(oof_stack, dtype=float)
    if stack.ndim == 1:
        stack = stack[None, :]
    seeds = cv_seeds[: stack.shape[0]]

    fold_indices: list[tuple[int, np.ndarray]] = []
    for r_idx, seed in enumerate(seeds):
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
        for _, va_idx in sgkf.split(np.zeros((len(y), 1)), y, groups):
            fold_indices.append((r_idx, va_idx))

    grid = np.linspace(0.14, 0.50, 73)
    best_t = 0.26
    best_key = (-1.0, -1.0, 0.0)
    fallback_t = 0.26
    fallback_key = (-1.0, -1.0, 0.0)
    for t in grid:
        f1s, recs, precs = [], [], []
        for r_idx, va_idx in fold_indices:
            m = compute_threshold_metrics(y[va_idx], stack[r_idx, va_idx], float(t))
            f1s.append(m["f1"])
            recs.append(m["recall"])
            precs.append(m["precision"])
        mf1 = float(np.mean(f1s))
        mrec = float(np.mean(recs))
        mprec = float(np.mean(precs))
        key = (round(mf1, 12), round(mprec, 12), -float(t))
        if key > fallback_key:
            fallback_key = key
            fallback_t = float(t)
        if mrec + 1e-12 >= recall_floor and key > best_key:
            best_key = key
            best_t = float(t)
    return best_t if best_key[0] >= 0.0 else fallback_t


def compute_fold_summary(
    y_true: np.ndarray | pd.Series,
    groups: pd.Series,
    oof_probs: np.ndarray,
    threshold: float,
    seed: int = 42,
    n_splits: int = 5,
) -> list[dict[str, Any]]:
    """Compute per-fold StratifiedGroupKFold metrics (F1, Recall, Precision, Specificity, NPV, F2, AP)."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(oof_probs, dtype=float)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
    rows: list[dict[str, Any]] = []
    for f_idx, (_, va_idx) in enumerate(sgkf.split(np.zeros((len(y), 1)), y, groups), start=1):
        pm = compute_prob_metrics(y[va_idx], p[va_idx])
        tm = compute_threshold_metrics(y[va_idx], p[va_idx], float(threshold))
        rows.append(
            {
                "fold": f"Fold {f_idx}",
                "n_wells": int(groups.iloc[va_idx].nunique()),
                "n_rows": pm["n_rows"],
                "n_pos": pm["n_pos"],
                **tm,
                "ap": pm["ap"],
                "roc_auc": pm["roc_auc"],
                "brier": pm["brier"],
            }
        )
    pm_all = compute_prob_metrics(y, p)
    tm_all = compute_threshold_metrics(y, p, float(threshold))
    rows.append(
        {
            "fold": "OOF Итого",
            "n_wells": int(groups.nunique()),
            "n_rows": pm_all["n_rows"],
            "n_pos": pm_all["n_pos"],
            **tm_all,
            "ap": pm_all["ap"],
            "roc_auc": pm_all["roc_auc"],
            "brier": pm_all["brier"],
        }
    )
    return rows


def select_operating_points(
    y_true: np.ndarray | pd.Series,
    probs: np.ndarray,
    budget_fractions: tuple[float, ...] = (0.15, 0.25, 0.35),
    recall_targets: tuple[float, ...] = (0.75, 0.85, 0.90, 0.95),
    oof_f1_threshold: float | None = None,
    oof_mean_fold_f1_threshold: float | None = None,
) -> dict[str, dict[str, Any]]:
    """Select operating thresholds on validation + evaluate train-OOF F1 threshold without leakage."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=float)
    candidates = np.unique(np.concatenate([p, np.array([0.0])]))

    points: dict[str, dict[str, Any]] = {}
    for frac in budget_fractions:
        key = f"top_{int(round(frac * 100))}"
        tk = compute_topk_metrics(y, p, frac)
        points[key] = {**tk, "threshold": tk["cutoff_prob"]}

    # Guaranteed recall modes: minimum threshold t maximizing Precision subject to Recall >= target.
    for target in recall_targets:
        key = f"recall_{int(round(target * 100))}"
        best_metrics: dict[str, Any] | None = None
        for t in candidates:
            m = compute_threshold_metrics(y, p, float(t))
            if m["recall"] + 1e-12 < target:
                continue
            if best_metrics is None or (
                m["precision"] > best_metrics["precision"] + 1e-12
                or (
                    abs(m["precision"] - best_metrics["precision"]) <= 1e-12
                    and m["threshold"] < best_metrics["threshold"]
                )
            ):
                best_metrics = m
        points[key] = best_metrics if best_metrics is not None else compute_threshold_metrics(y, p, 0.0)

    # Asymmetric-cost F2-maximizing, 5x FN cost-minimizing, Val best-F1, and leak-free OOF best-F1.
    all_m = [compute_threshold_metrics(y, p, float(t)) for t in candidates]
    points["best_f2"] = max(all_m, key=lambda m: (round(m["f2"], 12), round(m["recall"], 12), -m["threshold"]))
    points["min_cost_5x"] = min(all_m, key=lambda m: (5 * m["fn"] + m["fp"], -m["recall"], m["threshold"]))
    points["best_f1"] = max(all_m, key=lambda m: (round(m["f1"], 12), -m["threshold"]))
    if oof_f1_threshold is not None:
        points["oof_best_f1"] = compute_threshold_metrics(y, p, float(oof_f1_threshold))
    if oof_mean_fold_f1_threshold is not None:
        points["oof_mean_fold_f1"] = compute_threshold_metrics(y, p, float(oof_mean_fold_f1_threshold))
    return points


def assign_risk_zone(
    probs: np.ndarray,
    yellow_threshold: float,
    red_threshold: float,
) -> np.ndarray:
    """Assign 3-zone traffic-light risk label ('red', 'yellow', 'green')."""
    p = np.asarray(probs, dtype=float)
    hi = max(float(yellow_threshold), float(red_threshold))
    lo = min(float(yellow_threshold), float(red_threshold))
    return np.where(p >= hi, "red", np.where(p >= lo, "yellow", "green"))


def compute_risk_zone_summary(
    y_true: np.ndarray | pd.Series,
    probs: np.ndarray,
    yellow_threshold: float,
    red_threshold: float,
) -> list[dict[str, Any]]:
    """Summarize observed corrosion rates inside red/yellow/green risk zones."""
    y = np.asarray(y_true, dtype=int)
    zones = assign_risk_zone(probs, yellow_threshold, red_threshold)
    n_total = len(y)
    total_pos = int(y.sum())
    rows = []
    for zone, desc in (
        ("red", f"Красная (p ≥ {red_threshold:.4f}) — срочный осмотр / ингибирование"),
        ("yellow", f"Жёлтая ({yellow_threshold:.4f} ≤ p < {red_threshold:.4f}) — доп. обследование"),
        ("green", f"Зелёная (p < {yellow_threshold:.4f}) — штатный режим"),
    ):
        mask = zones == zone
        n = int(mask.sum())
        pos = int(y[mask].sum())
        rows.append(
            {
                "zone": zone,
                "description": desc,
                "n_rows": n,
                "share_of_fund": float(n / n_total) if n_total else 0.0,
                "n_pos": pos,
                "corrosion_rate": float(pos / n) if n else None,
                "share_of_all_corrosion": float(pos / total_pos) if total_pos else 0.0,
            }
        )
    return rows


def cluster_bootstrap_ci(
    y_true: np.ndarray | pd.Series,
    probs: np.ndarray,
    groups: pd.Series | np.ndarray,
    n_iters: int = 4000,
    seed: int = 42,
    baseline_probs: np.ndarray | None = None,
) -> dict[str, list[float] | None]:
    """Compute 95% cluster bootstrap CIs by resampling unique wells whole (TZ 7.1)."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=float)
    b = np.asarray(baseline_probs, dtype=float) if baseline_probs is not None else None
    g = pd.Series(groups).astype(str).reset_index(drop=True)

    well_indices = [idx.to_numpy() for _, idx in g.groupby(g, sort=True).groups.items()]
    n_wells = len(well_indices)
    rng = np.random.default_rng(seed)

    aps: list[float] = []
    aucs: list[float] = []
    briers: list[float] = []
    delta_aps: list[float] = []
    delta_briers: list[float] = []

    for _ in range(n_iters):
        draw = rng.integers(0, n_wells, size=n_wells)
        idx = np.concatenate([well_indices[i] for i in draw])
        y_s = y[idx]
        p_s = p[idx]
        brier_s = float(brier_score_loss(y_s, p_s))
        briers.append(brier_s)
        if b is not None:
            b_s = b[idx]
            delta_briers.append(brier_s - float(brier_score_loss(y_s, b_s)))
        if y_s.min() != y_s.max():
            ap_s = float(average_precision_score(y_s, p_s))
            aps.append(ap_s)
            aucs.append(float(roc_auc_score(y_s, p_s)))
            if b is not None:
                delta_aps.append(ap_s - float(average_precision_score(y_s, b_s)))

    def _ci(vals: list[float]) -> list[float] | None:
        if not vals:
            return None
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return [float(lo), float(hi)]

    out: dict[str, list[float] | None] = {
        "ap_ci95": _ci(aps),
        "roc_auc_ci95": _ci(aucs),
        "brier_ci95": _ci(briers),
    }
    if b is not None:
        out["delta_ap_vs_dummy_ci95"] = _ci(delta_aps)
        out["delta_brier_vs_dummy_ci95"] = _ci(delta_briers)
    return out


def run_repeated_group_cv(
    model_factory: Callable[[], Any],
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    cv_seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
    n_splits: int = 5,
) -> dict[str, Any]:
    """Run repeated StratifiedGroupKFold on train.csv with strict well disjointness asserts."""
    repeat_metrics: list[dict[str, Any]] = []
    oof_stack = np.zeros((len(cv_seeds), len(X)), dtype=float)

    for r_idx, seed in enumerate(cv_seeds):
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        oof = np.full(len(X), np.nan, dtype=float)
        for tr_idx, va_idx in splitter.split(X, y, groups):
            tr_wells = set(groups.iloc[tr_idx])
            va_wells = set(groups.iloc[va_idx])
            assert not (tr_wells & va_wells), "Leakage: overlapping wells between train and val fold!"
            est = model_factory()
            est.fit(X.iloc[tr_idx], y.iloc[tr_idx])
            oof[va_idx] = positive_proba(est, X.iloc[va_idx])
        assert np.all(np.isfinite(oof)), "Missing OOF predictions after CV!"
        oof_stack[r_idx] = oof
        repeat_metrics.append(compute_prob_metrics(y, oof))

    summary: dict[str, Any] = {
        "oof_probs_mean": oof_stack.mean(axis=0),
        "oof_stack": oof_stack,
        "repeat_metrics": repeat_metrics,
    }
    for key in ("ap", "roc_auc", "brier", "log_loss"):
        vals = [m[key] for m in repeat_metrics if m[key] is not None]
        summary[f"{key}_mean"] = float(np.mean(vals))
        summary[f"{key}_std"] = float(np.std(vals, ddof=0))
    return summary


def run_logo_audit(
    model_factory: Callable[[], Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups_train: pd.Series,
    meta_train: pd.DataFrame,
    fields: tuple[str, ...] = ("C02_276", "C02_557"),
) -> dict[str, dict[str, Any]]:
    """Leave-One-Field-Out transfer check strictly inside train.csv (TZ 6 Level 1.2)."""
    results: dict[str, dict[str, Any]] = {}
    for field in fields:
        va_mask = (meta_train["Месторождение"] == field).to_numpy()
        va_wells = set(groups_train.iloc[va_mask])
        tr_mask = (~va_mask) & (~groups_train.isin(va_wells).to_numpy())
        assert not (set(groups_train.iloc[tr_mask]) & va_wells), (
            f"LOGO leakage: well overlap when holding out {field}"
        )
        est = model_factory()
        est.fit(X_train.iloc[tr_mask], y_train.iloc[tr_mask])
        p_va = positive_proba(est, X_train.iloc[va_mask])
        results[field] = compute_prob_metrics(y_train.iloc[va_mask], p_va)
    return results


def compute_segment_report(
    y_true: np.ndarray | pd.Series,
    probs: np.ndarray,
    meta_df: pd.DataFrame,
    threshold: float,
    two_class_fields: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Compute segment metrics by DO and Field per TZ 7.2 Test 1."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=float)
    fields = meta_df["Месторождение"].astype(str)
    dos = meta_df["ДО"].astype(str)

    if two_class_fields is None:
        two_class_mask = fields.isin(TWO_CLASS_FIELDS)
    else:
        two_class_mask = fields.isin(two_class_fields)

    segments: list[tuple[str, np.ndarray]] = [
        ("Вся выборка", np.ones(len(y), dtype=bool)),
        ("C02_276", (fields == "C02_276").to_numpy()),
        ("C02_557", (fields == "C02_557").to_numpy()),
        ("Все двухклассовые площадки", two_class_mask.to_numpy()),
        ("Одноклассовые аварийные ДО (C01_391 + C01_075)", dos.isin(SINGLE_CLASS_ALARM_DOS).to_numpy()),
        ("Защищённое C02_317", (fields == PROTECTED_FIELD).to_numpy()),
    ]

    rows: list[dict[str, Any]] = []
    for name, mask in segments:
        if not np.any(mask):
            rows.append(
                {
                    "segment": name,
                    "n_rows": 0,
                    "n_pos": 0,
                    "base_rate": None,
                    "mean_prob": None,
                    "ap": None,
                    "roc_auc": None,
                    "brier": None,
                    "share_above_threshold": None,
                    "fp": 0,
                    "fn": 0,
                }
            )
            continue
        pm = compute_prob_metrics(y[mask], p[mask])
        tm = compute_threshold_metrics(y[mask], p[mask], threshold)
        rows.append(
            {
                "segment": name,
                "n_rows": pm["n_rows"],
                "n_pos": pm["n_pos"],
                "base_rate": pm["base_rate"],
                "mean_prob": pm["mean_prob"],
                "ap": pm["ap"],
                "roc_auc": pm["roc_auc"],
                "brier": pm["brier"],
                "share_above_threshold": tm["predicted_rate"],
                "tp": tm["tp"],
                "fp": tm["fp"],
                "fn": tm["fn"],
                "tn": tm["tn"],
            }
        )
    return rows


def run_rounding_audit(
    estimator: Any,
    X: pd.DataFrame,
    y_true: np.ndarray | pd.Series,
    threshold: float,
    max_drop: float = 0.05,
) -> dict[str, Any]:
    """Evaluate model stability when WC and liquid flow are rounded to integers (TZ 7.2 Test 2)."""
    p_orig = positive_proba(estimator, X)
    X_round = apply_rounding_audit_transform(X)
    p_round = positive_proba(estimator, X_round)

    m_orig = compute_prob_metrics(y_true, p_orig)
    m_round = compute_prob_metrics(y_true, p_round)
    t_orig = compute_threshold_metrics(y_true, p_orig, threshold)
    t_round = compute_threshold_metrics(y_true, p_round, threshold)

    delta_ap = (
        float(m_round["ap"] - m_orig["ap"])
        if m_orig["ap"] is not None and m_round["ap"] is not None
        else None
    )
    delta_auc = (
        float(m_round["roc_auc"] - m_orig["roc_auc"])
        if m_orig["roc_auc"] is not None and m_round["roc_auc"] is not None
        else None
    )
    delta_brier = float(m_round["brier"] - m_orig["brier"])
    max_prob_abs_diff = float(np.max(np.abs(p_round - p_orig)))

    return {
        "original": {**m_orig, **t_orig},
        "rounded": {**m_round, **t_round},
        "delta_ap": delta_ap,
        "delta_roc_auc": delta_auc,
        "delta_brier": delta_brier,
        "max_prob_abs_diff": max_prob_abs_diff,
        "passed": bool(delta_ap is None or (-delta_ap) <= max_drop),
    }


def extract_top_errors(
    X: pd.DataFrame,
    y_true: pd.Series,
    probs: np.ndarray,
    meta_df: pd.DataFrame,
    wells: pd.Series,
    explanations: list[str],
    n: int = 5,
) -> dict[str, list[dict[str, Any]]]:
    """Extract top-N largest FP and FN cases on validation for engineering review (TZ 7.2 Test 4)."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=float)

    def _build_rows(indices: np.ndarray) -> list[dict[str, Any]]:
        out = []
        for idx in indices:
            row = X.iloc[idx]
            out.append(
                {
                    "row_index": int(idx),
                    WELL: str(wells.iloc[idx]),
                    "ДО": str(meta_df["ДО"].iloc[idx]),
                    "Месторождение": str(meta_df["Месторождение"].iloc[idx]),
                    "y_true": int(y[idx]),
                    "prob_corrosion": float(p[idx]),
                    "WC_%": float(row[WATER_CUT]),
                    "Q_liq": float(row[FLOW]),
                    "Q_water": float(row[WATER_FLOW]),
                    "pH": float(row[PH]),
                    "Cl_mg_l": float(row[CL]),
                    "Temp_C": float(row[TEMP]),
                    "ESP_mode": str(row[ESP_MODE]),
                    "Tubing_mm": str(row[TUBING_DIAM]),
                    "top_features_explanation": explanations[idx],
                }
            )
        return out

    neg_idx = np.where(y == 0)[0]
    pos_idx = np.where(y == 1)[0]
    top_fp = neg_idx[np.argsort(-p[neg_idx], kind="mergesort")[:n]]
    top_fn = pos_idx[np.argsort(p[pos_idx], kind="mergesort")[:n]]
    return {"top_fp": _build_rows(top_fp), "top_fn": _build_rows(top_fn)}
