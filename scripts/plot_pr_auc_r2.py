"""Compute exact trapezoidal PR-AUC (vs AP) and R2 across train/val/test and plot summary chart."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc,
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import load_classification_split, load_splits_meta  # noqa: E402
from src.evaluate import TWO_CLASS_FIELDS, positive_proba  # noqa: E402
from src.models import build_model_from_spec  # noqa: E402
from src.regression.data import load_regression_split  # noqa: E402
from src.regression.evaluate import compute_reg_metrics, run_repeated_group_cv_reg  # noqa: E402
from src.regression.models import build_reg_model_from_spec  # noqa: E402


def pr_auc_trapz(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Exact trapezoidal area under the Precision-Recall curve: auc(recall, precision)."""
    prec, rec, thr = precision_recall_curve(y_true, y_prob)
    return float(auc(rec, prec)), prec, rec, thr


def compute_cls_oof_5fold(winner_spec: dict, X_tr: pd.DataFrame, y_tr: pd.Series, g_tr: pd.Series, seed: int = 42) -> np.ndarray:
    """Honest 5-fold StratifiedGroupKFold OOF probabilities on train.csv (zero well overlap)."""
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.full(len(X_tr), np.nan, dtype=float)
    f1 = tuple(winner_spec.get("f1_features") or ()) or None
    for fold_i, (tr_idx, va_idx) in enumerate(cv.split(X_tr, y_tr, g_tr)):
        assert set(g_tr.iloc[tr_idx]).isdisjoint(set(g_tr.iloc[va_idx]))
        est = build_model_from_spec(
            winner_spec["family"],
            winner_spec["params"],
            f1_features=f1,
            random_seed=seed,
        )
        est.fit(X_tr.iloc[tr_idx], y_tr.iloc[tr_idx])
        oof[va_idx] = positive_proba(est, X_tr.iloc[va_idx])
        print(f"  [CLS OOF] fold {fold_i + 1}/5 done", flush=True)
    assert np.all(np.isfinite(oof))
    return oof


def cls_split_summary(y: np.ndarray, p: np.ndarray) -> dict[str, float | int]:
    pr_val, _, _, _ = pr_auc_trapz(y, p)
    return {
        "n_rows": int(len(y)),
        "n_pos": int(np.sum(y)),
        "prevalence": float(np.mean(y)),
        "pr_auc": pr_val,
        "ap": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
    }


def main() -> None:
    cls_art = joblib.load(ROOT / "artifacts/model.joblib")
    reg_art = joblib.load(ROOT / "artifacts/regression/model.joblib")
    t_yel = float(cls_art["threshold"])
    t_red = float(cls_art["red_threshold"])

    # --- 1. Classification: train (in-sample & OOF 5-fold), validation, test ---
    X_tr_c, y_tr_c, g_tr_c = load_classification_split("train")
    X_va_c, y_va_c, _ = load_classification_split("validation")
    X_te_c, y_te_c, _ = load_classification_split("test")

    p_tr_in = positive_proba(cls_art["estimator"], X_tr_c)
    p_va = positive_proba(cls_art["estimator"], X_va_c)
    p_te = positive_proba(cls_art["estimator"], X_te_c)
    p_tr_oof = compute_cls_oof_5fold(cls_art["winner_spec"], X_tr_c, y_tr_c, g_tr_c, seed=42)

    cls_results = {
        "train_oof_5fold": cls_split_summary(y_tr_c.to_numpy(dtype=int), p_tr_oof),
        "train_in_sample": cls_split_summary(y_tr_c.to_numpy(dtype=int), p_tr_in),
        "validation": cls_split_summary(y_va_c.to_numpy(dtype=int), p_va),
        "test": cls_split_summary(y_te_c.to_numpy(dtype=int), p_te),
    }

    # Two-class fields PR-AUC (consistent with src.evaluate.TWO_CLASS_FIELDS)
    for split, y_s, p_s in (("train_oof_5fold", y_tr_c, p_tr_oof), ("validation", y_va_c, p_va), ("test", y_te_c, p_te)):
        meta_part = "train" if split.startswith("train") else split
        meta = load_splits_meta(meta_part)
        mask = meta["Месторождение"].astype(str).isin(TWO_CLASS_FIELDS)
        y_m = y_s.to_numpy(dtype=int)[mask.to_numpy()]
        p_m = p_s[mask.to_numpy()]
        pr_2c, _, _, _ = pr_auc_trapz(y_m, p_m)
        cls_results[split]["two_class_pr_auc"] = pr_2c
        cls_results[split]["two_class_ap"] = float(average_precision_score(y_m, p_m))

    # --- 2. Regression: train (in-sample & OOF 5x5 CV), validation, test ---
    X_tr_r, y_tr_r, g_tr_r = load_regression_split("train")
    X_va_r, y_va_r, _ = load_regression_split("validation")
    X_te_r, y_te_r, _ = load_regression_split("test")

    reg_est = reg_art["estimator"]
    yhat_tr_in, p10_tr_in, p90_tr_in = reg_est.predict_interval(X_tr_r)
    yhat_va, p10_va, p90_va = reg_est.predict_interval(X_va_r)
    yhat_te, p10_te, p90_te = reg_est.predict_interval(X_te_r)

    reg_spec = reg_art["winner_spec"]
    cv_reg = run_repeated_group_cv_reg(
        lambda: build_reg_model_from_spec(
            reg_spec["family"], reg_spec["params"], feature_set=reg_spec["feature_set"], random_seed=42
        ),
        X_tr_r,
        y_tr_r,
        g_tr_r,
        cv_seeds=(42, 43, 44, 45, 46),
        n_splits=5,
    )
    yhat_tr_oof = np.asarray(cv_reg["oof_pred_geom_mean"], dtype=float)

    def _reg_sum(y_s: pd.Series, yp: np.ndarray, lo: np.ndarray | None = None, hi: np.ndarray | None = None) -> dict:
        m = compute_reg_metrics(y_s, yp)
        yv = y_s.to_numpy(dtype=float)
        ss_res = float(np.sum((yv - yp) ** 2))
        ss_tot = float(np.sum((yv - np.mean(yv)) ** 2))
        m["ss_res"] = ss_res
        m["ss_tot"] = ss_tot
        if lo is not None and hi is not None:
            m["cov80"] = float(np.mean((yv >= lo) & (yv <= hi)))
        return m

    reg_results = {
        "train_oof_5x5": _reg_sum(y_tr_r, yhat_tr_oof),
        "train_in_sample": _reg_sum(y_tr_r, yhat_tr_in, p10_tr_in, p90_tr_in),
        "validation": _reg_sum(y_va_r, yhat_va, p10_va, p90_va),
        "test": _reg_sum(y_te_r, yhat_te, p10_te, p90_te),
    }

    summary = {
        "classification_model": cls_art["winner_spec"]["label"],
        "regression_model": reg_art["winner_spec"]["label"],
        "threshold_yellow": t_yel,
        "threshold_red": t_red,
        "classification": cls_results,
        "regression": reg_results,
    }
    out_json = ROOT / "artifacts/pr_auc_r2_metrics.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # --- 3. Plot crisp 2x2 summary figure for PR-AUC and R2 ---
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 11, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.5), dpi=180)
    fig.patch.set_facecolor("white")

    # Panel A: Precision-Recall curves with trapezoidal PR-AUC shading
    ax = axes[0, 0]
    curves = [
        ("Train OOF 5-fold (N=741)", y_tr_c.to_numpy(int), p_tr_oof, "#64748b", "-", 1.8, 0.9),
        ("Train in-sample (N=741)", y_tr_c.to_numpy(int), p_tr_in, "#94a3b8", "--", 1.3, 0.75),
        ("Validation (N=159)", y_va_c.to_numpy(int), p_va, "#0284c7", "-", 2.2, 0.95),
        ("Test (N=159)", y_te_c.to_numpy(int), p_te, "#dc2626", "-", 2.5, 1.0),
    ]
    for lbl, yv, pv, col, ls, lw, alpha in curves:
        pr_v, prec, rec, thr = pr_auc_trapz(yv, pv)
        ax.plot(rec, prec, color=col, linestyle=ls, linewidth=lw, alpha=alpha, label=f"{lbl}: PR-AUC = {pr_v:.4f}")
        if lbl.startswith("Test"):
            ax.fill_between(rec, prec, 0.0, color=col, alpha=0.10, label="Площадь трапеций PR-AUC (Test)")
        if lbl.startswith(("Validation", "Test")) and len(thr) > 0:
            idx_t = int(np.argmin(np.abs(thr - t_yel)))
            ax.scatter([rec[idx_t]], [prec[idx_t]], color=col, edgecolor="white", s=55, zorder=5)

    prev = float(np.mean(y_te_c))
    ax.axhline(prev, color="#475569", linestyle=":", linewidth=1.2, label=f"Случайная база (доля y=1 ≈ {prev:.3f})")
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.04)
    ax.set_xlabel("Recall (Полнота) = TP / (TP + FN)")
    ax.set_ylabel("Precision (Точность) = TP / (TP + FP)")
    ax.set_title("A. Кривые Precision–Recall и расчёт PR-AUC (метод трапеций)")
    ax.grid(alpha=0.28)
    ax.legend(loc="lower left", fontsize=8.3, framealpha=0.92)
    ax.text(
        0.03,
        0.95,
        r"$\mathrm{PR\text{-}AUC} = \sum_n (R_n - R_{n-1})\,\frac{P_n + P_{n-1}}{2}$"
        f"\nТочки на Val/Test: рабочий порог t = {t_yel:.4f}",
        transform=ax.transAxes,
        va="top",
        fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )

    # Panel B: Bar comparison PR-AUC vs AP across datasets
    ax = axes[0, 1]
    split_keys = ["train_oof_5fold", "train_in_sample", "validation", "test"]
    split_labels = ["Train\n(OOF 5-fold)", "Train\n(in-sample)", "Validation\n(N=159)", "Test\n(N=159)"]
    pr_vals = [cls_results[k]["pr_auc"] for k in split_keys]
    ap_vals = [cls_results[k]["ap"] for k in split_keys]
    x = np.arange(len(split_keys))
    w = 0.36
    b1 = ax.bar(x - w / 2, pr_vals, width=w, color="#0f766e", label="PR-AUC (трапеции, auc(R, P))")
    b2 = ax.bar(x + w / 2, ap_vals, width=w, color="#94a3b8", label="AP (ступенчатая сумма)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.4f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(split_labels)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Значение метрики")
    ax.set_title("B. PR-AUC (трапеции) vs AP по датасетам (Классификация v4)")
    ax.grid(axis="y", alpha=0.28)
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.92)

    # Panel C: Regression Actual vs Predicted + R2 residual geometry
    ax = axes[1, 0]
    y_mean_tr = float(np.mean(y_tr_r))
    ax.scatter(y_tr_r, yhat_tr_oof, color="#64748b", alpha=0.45, s=26, label=f"Train OOF (N=114): R²={reg_results['train_oof_5x5']['r2']:+.3f}")
    ax.errorbar(
        y_va_r,
        yhat_va,
        yerr=[yhat_va - p10_va, p90_va - yhat_va],
        fmt="o",
        color="#0284c7",
        ecolor="#93c5fd",
        elinewidth=1.1,
        capsize=2.5,
        markersize=5.5,
        label=f"Validation (N=26): R²={reg_results['validation']['r2']:+.3f}",
        zorder=4,
    )
    ax.errorbar(
        y_te_r,
        yhat_te,
        yerr=[yhat_te - p10_te, p90_te - yhat_te],
        fmt="s",
        color="#dc2626",
        ecolor="#fca5a5",
        elinewidth=1.2,
        capsize=2.5,
        markersize=5.8,
        label=f"Test (N=21): R²={reg_results['test']['r2']:+.3f}",
        zorder=5,
    )
    lim_max = float(max(y_tr_r.max(), y_va_r.max(), y_te_r.max(), p90_va.max(), p90_te.max())) * 1.04
    lim_max = min(lim_max, 36.0)
    ax.plot([0, lim_max], [0, lim_max], color="#0f172a", linestyle="--", linewidth=1.3, label="Идеал: ŷ = y (R² = 1)")
    ax.axhline(y_mean_tr, color="#475569", linestyle=":", linewidth=1.2, label=f"База среднего ȳ = {y_mean_tr:.2f} (R² = 0)")
    ax.set_xlim(0, lim_max)
    ax.set_ylim(0, lim_max)
    ax.set_xlabel("Фактическая скорость коррозии y, мм/год")
    ax.set_ylabel("Прогноз модели ŷ [P10; P90], мм/год")
    ax.set_title("C. Факт vs Прогноз и геометрия расчёта R² (Регрессия v4)")
    ax.grid(alpha=0.28)
    ax.legend(loc="upper left", fontsize=8.1, framealpha=0.92)
    ax.text(
        0.97,
        0.04,
        r"$R^2 = 1 - \frac{\mathrm{SS}_{\mathrm{res}}}{\mathrm{SS}_{\mathrm{tot}}} = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$"
        f"\nTest: SS_res={reg_results['test']['ss_res']:.1f}, SS_tot={reg_results['test']['ss_tot']:.1f}\n"
        f"Val: SS_res={reg_results['validation']['ss_res']:.1f}, SS_tot={reg_results['validation']['ss_tot']:.1f}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )

    # Panel D: Bar comparison R2 and R2_log across datasets
    ax = axes[1, 1]
    r_keys = ["train_oof_5x5", "train_in_sample", "validation", "test"]
    r_labels = ["Train\n(OOF 5×5)", "Train\n(in-sample)", "Validation\n(N=26)", "Test\n(N=21)"]
    r2_vals = [reg_results[k]["r2"] for k in r_keys]
    r2l_vals = [reg_results[k]["r2_log"] for k in r_keys]
    maes = [reg_results[k]["mae"] for k in r_keys]
    xr = np.arange(len(r_keys))
    br1 = ax.bar(xr - w / 2, r2_vals, width=w, color="#1d4ed8", label="R² (мм/год)")
    br2 = ax.bar(xr + w / 2, r2l_vals, width=w, color="#0ea5e9", label="R²_log (лог-шкала)")
    ax.axhline(0.0, color="#334155", linewidth=1.0)
    for bars in (br1, br2):
        for bar in bars:
            h = bar.get_height()
            offset = 0.018 if h >= 0 else -0.045
            ax.text(bar.get_x() + bar.get_width() / 2, h + offset, f"{h:+.3f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    for xi, mae_v in zip(xr, maes):
        ax.text(xi, -0.09, f"MAE={mae_v:.2f}", ha="center", va="top", fontsize=8.0, color="#475569")
    ax.set_xticks(xr)
    ax.set_xticklabels(r_labels)
    ax.set_ylim(-0.16, max(max(r2_vals), max(r2l_vals)) + 0.16)
    ax.set_ylabel("Коэффициент детерминации R²")
    ax.set_title("D. Метрики R² и R²_log по датасетам (RegimeGatedHybrid v4)")
    ax.grid(axis="y", alpha=0.28)
    ax.legend(loc="upper right", fontsize=8.5, framealpha=0.92)

    fig.suptitle(
        "ML_NKT v4 — Актуальные метрики и графики расчёта PR-AUC (трапеции) и R²",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_png = ROOT / "artifacts/plots/pr_auc_r2_summary.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print("\n=== CLASSIFICATION (v4) — PR-AUC (trapz) vs AP ===")
    for k in split_keys:
        r = cls_results[k]
        extra = f" | 2-class PR-AUC={r['two_class_pr_auc']:.4f} (AP={r['two_class_ap']:.4f})" if "two_class_pr_auc" in r else ""
        print(
            f"  {k:16s} (N={r['n_rows']:3d}, pos={r['n_pos']:3d}): "
            f"PR-AUC={r['pr_auc']:.4f} | AP={r['ap']:.4f} | ROC-AUC={r['roc_auc']:.4f} | Brier={r['brier']:.4f}{extra}"
        )

    print("\n=== REGRESSION (v4) — R2 / R2_log / MAE ===")
    for k in r_keys:
        r = reg_results[k]
        cov = f" | Cov80={r['cov80']:.2f}" if "cov80" in r else ""
        print(
            f"  {k:16s} (N={r['n_rows']:3d}): R2={r['r2']:+.4f} | R2_log={r['r2_log']:+.4f} | "
            f"MAE={r['mae']:.2f} | MedAE={r['medae']:.2f} | RMSE={r['rmse']:.2f} | "
            f"SS_res={r['ss_res']:.1f} / SS_tot={r['ss_tot']:.1f}{cov}"
        )
    print(f"\nSaved plot: {out_png}")
    print(f"Saved JSON: {out_json}")


if __name__ == "__main__":
    main()
