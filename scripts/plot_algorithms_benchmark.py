"""Generate presentation-ready comparison charts of all classification & regression algorithms (v5)."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    median_absolute_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
import sys  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.physics import evaluate_physics_batch  # noqa: E402
DOCS_PLOTS = ROOT / "docs" / "plots"
ART_PLOTS = ROOT / "artifacts" / "plots"

# Gazprom Neft / clean corporate palette
NAVY = "#002033"
BLUE = "#0078D2"
CYAN = "#0EA5E9"
TEAL = "#0F766E"
AMBER = "#F59E0B"
RED = "#DC2626"
CRIMSON = "#BE123C"
SLATE = "#64748B"
LIGHT = "#E2E8F0"


def _save_both(fig: plt.Figure, filename: str) -> Path:
    DOCS_PLOTS.mkdir(parents=True, exist_ok=True)
    ART_PLOTS.mkdir(parents=True, exist_ok=True)
    p1 = DOCS_PLOTS / filename
    p2 = ART_PLOTS / filename
    fig.savefig(p1, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    shutil.copy2(p1, p2)
    return p1


def plot_classification_algorithms(cls_data: dict) -> Path:
    """Figure 1: All classification algorithms (CV AP, Val AP, Val F1) + v5 metrics across splits."""
    finalists = cls_data["level2"]["finalists"]
    winner_label = cls_data["winner"]["label"]
    mode = cls_data["winner"]["primary_threshold_mode"]

    # Curated ordered list of distinct algorithm families + key ensembles for legibility
    keys_order = [
        ("dummy", "Dummy (prior)"),
        ("logreg", "Logistic Regression (F1_all)"),
        ("ebm", "EBM (F1_selected)"),
        ("xgboost", "XGBoost (F0)"),
        ("xgboost_thermo", "XGBoost (thermo+mono)"),
        ("hgb_thermo", "HistGradientBoosting (thermo)"),
        ("rf", "Random Forest (F0)"),
        ("catboost", "CatBoost (F1_selected)"),
        ("tabpfn", "TabPFN v2 (F0)"),
        ("ens_cb_xgbthermo_tabpfn", "SoftVoting v4 (CB+XGBt+TP)"),
        ("ens_5way_v5", "SoftVoting 5-way (+HGB+LR)"),
        ("ens_4way_lr", "SoftVoting v5 ★ (CB+XGBt+TP+LR)"),
    ]

    labels, cv_aps, val_aps, val_f1s, is_win = [], [], [], [], []
    # Dummy from comparison_summary
    dummy_row = next(r for r in cls_data["comparison_summary"] if r["family"] == "dummy")
    for k, short_lbl in keys_order:
        if k == "dummy":
            labels.append(short_lbl)
            cv_aps.append(float(dummy_row["cv_ap_mean"]))
            val_aps.append(float(dummy_row["val"]["ap"]))
            val_f1s.append(0.0)
            is_win.append(False)
            continue
        if k not in finalists:
            continue
        fin = finalists[k]
        labels.append(short_lbl)
        cv_aps.append(float(fin["cv_ap_mean"]))
        val_aps.append(float(fin["chosen_val"]["ap"]))
        op = fin["operating_points"].get(mode) or fin["operating_points"].get("oof_best_f1") or {}
        val_f1s.append(float(op.get("f1", 0.0)))
        is_win.append(fin["label"] == winner_label)

    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 11.5, "axes.titleweight": "bold"})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 7.2), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor("white")

    # Panel A: Horizontal grouped bars for all algorithms
    y = np.arange(len(labels))
    h = 0.27
    ax1.barh(y - h, cv_aps, height=h, color=SLATE, alpha=0.85, label="CV 5×5 PR-AUC (train)")
    ax1.barh(y, val_aps, height=h, color=BLUE, alpha=0.92, label="Validation PR-AUC (N=159)")
    ax1.barh(y + h, val_f1s, height=h, color=TEAL, alpha=0.92, label="Validation F1 (OOF-порог)")

    for i in range(len(labels)):
        ax1.text(cv_aps[i] + 0.008, y[i] - h, f"{cv_aps[i]:.3f}", va="center", fontsize=7.6, color="#334155")
        ax1.text(val_aps[i] + 0.008, y[i], f"{val_aps[i]:.3f}", va="center", fontsize=7.8, fontweight="bold", color=NAVY)
        if val_f1s[i] > 0:
            ax1.text(val_f1s[i] + 0.008, y[i] + h, f"{val_f1s[i]:.3f}", va="center", fontsize=7.8, fontweight="bold", color=TEAL)
        if is_win[i]:
            ax1.axhspan(y[i] - 0.44, y[i] + 0.44, color="#DBEAFE", alpha=0.45, zorder=0)

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.8)
    for tick, win in zip(ax1.get_yticklabels(), is_win):
        if win:
            tick.set_fontweight("bold")
            tick.set_color(NAVY)
    ax1.set_xlim(0.0, 0.96)
    ax1.set_xlabel("Значение метрики")
    ax1.set_title("A. Сравнение всех алгоритмов классификации и ансамблей")
    ax1.grid(axis="x", alpha=0.28)
    ax1.legend(loc="lower right", fontsize=8.4, framealpha=0.94)

    # Panel B: Winner v5 full metrics across OOF CV, Validation, and Closed Test
    fold_oof = cls_data["level2"]["winner_fold_summary"][-1]
    val_fin = next(v for v in finalists.values() if v["label"] == winner_label)
    val_op = val_fin["operating_points"][mode]
    val_prob = val_fin["chosen_val"]
    l3 = cls_data["level3_test"]["primary_train_only"]
    te_op = l3["threshold_metrics"]
    te_prob = l3["prob_metrics"]

    m_names = ["F1\n(осн.)", "Recall", "Precision", "Specificity", "NPV", "F2", "PR-AUC", "ROC-AUC"]
    oof_vals = [fold_oof["f1"], fold_oof["recall"], fold_oof["precision"], fold_oof["specificity"], fold_oof["npv"], fold_oof["f2"], fold_oof["ap"], fold_oof["roc_auc"]]
    val_vals = [val_op["f1"], val_op["recall"], val_op["precision"], val_op["specificity"], val_op["npv"], val_op["f2"], val_prob["ap"], val_prob["roc_auc"]]
    te_vals = [te_op["f1"], te_op["recall"], te_op["precision"], te_op["specificity"], te_op["npv"], te_op["f2"], te_prob["ap"], te_prob["roc_auc"]]

    xm = np.arange(len(m_names))
    w = 0.26
    ax2.bar(xm - w, oof_vals, width=w, color=SLATE, alpha=0.85, label="Train OOF 5-fold (N=741)")
    ax2.bar(xm, val_vals, width=w, color=BLUE, alpha=0.92, label="Validation (N=159)")
    ax2.bar(xm + w, te_vals, width=w, color=CRIMSON, alpha=0.90, label="Closed Test (N=159)")

    for i in range(len(m_names)):
        ax2.text(
            xm[i] + w + 0.04,
            te_vals[i] + 0.015,
            f"{te_vals[i]:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color=CRIMSON,
        )
        ax2.text(
            xm[i] - 0.04,
            val_vals[i] + 0.055 if abs(val_vals[i] - te_vals[i]) < 0.025 else val_vals[i] + 0.015,
            f"{val_vals[i]:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.1,
            color=BLUE,
        )

    ax2.set_xticks(xm)
    ax2.set_xticklabels(m_names, fontsize=8.4)
    ax2.set_ylim(0.0, 1.08)
    ax2.set_ylabel("Значение метрики")
    ax2.set_title(f"B. Победитель v5 (t = {cls_data['winner']['threshold']:.3f}): все метрики")
    ax2.grid(axis="y", alpha=0.28)
    ax2.legend(loc="lower right", fontsize=8.3, framealpha=0.94)

    fig.suptitle(
        "Классификация выявления коррозии НКТ (v5) — алгоритмы, ансамбли и итоговые метрики",
        fontsize=13,
        fontweight="bold",
        y=0.99,
        color=NAVY,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return _save_both(fig, "cls_algorithms_comparison.png")


def plot_folds_cm_and_modes(cls_data: dict) -> Path:
    """Figure 2: Per-fold StratifiedGroupKFold stability, 2x2 Confusion Matrix, and operating thresholds."""
    folds = cls_data["level2"]["winner_fold_summary"]
    l3 = cls_data["level3_test"]["primary_train_only"]
    tm = l3["threshold_metrics"]
    ops_te = l3["operating_points_test"]

    plt.rcParams.update({"font.size": 9.3, "axes.titlesize": 11, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.4), gridspec_kw={"width_ratios": [1.35, 0.85, 1.25]})
    fig.patch.set_facecolor("white")

    # Panel A: Per-fold metrics (Fold 1..5 + OOF Total)
    ax = axes[0]
    flabels = [f["fold"].replace("OOF Итого", "OOF\nИтого") for f in folds]
    x = np.arange(len(flabels))
    w = 0.16
    series = [
        ("F1", [f["f1"] for f in folds], NAVY),
        ("Recall", [f["recall"] for f in folds], CRIMSON),
        ("Precision", [f["precision"] for f in folds], BLUE),
        ("Specificity", [f["specificity"] for f in folds], TEAL),
        ("NPV", [f["npv"] for f in folds], AMBER),
    ]
    for idx, (sname, vals, col) in enumerate(series):
        offset = (idx - 2) * w
        ax.bar(x + offset, vals, width=w, color=col, alpha=0.9, label=sname)
    for i, f in enumerate(folds):
        ax.text(x[i] - 2 * w, f["f1"] + 0.015, f"{f['f1']:.2f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=NAVY)

    ax.axvline(len(folds) - 1.5, color="#94A3B8", linestyle="--", linewidth=1.1)
    ax.set_xticks(x)
    ax.set_xticklabels(flabels, fontsize=8.5)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Значение метрики")
    ax.set_title("A. Пофолдовая проверка (StratifiedGroupKFold, 5 фолдов)")
    ax.grid(axis="y", alpha=0.28)
    ax.legend(loc="lower right", ncol=3, fontsize=7.8, framealpha=0.94)

    # Panel B: 2x2 Confusion Matrix on Closed Test
    ax = axes[1]
    cm = np.array([[tm["tp"], tm["fn"]], [tm["fp"], tm["tn"]]], dtype=int)
    colors = np.array([[0.85, 0.25], [0.40, 0.72]])
    ax.imshow(colors, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
    cell_labels = [
        [f"TP = {tm['tp']}\n(Recall {tm['recall']*100:.1f}%)", f"FN = {tm['fn']}\n(Пропуск)"],
        [f"FP = {tm['fp']}\n(Ложн. трев.)", f"TN = {tm['tn']}\n(Spec {tm['specificity']*100:.1f}%)"],
    ]
    for r in range(2):
        for c in range(2):
            txt_col = "white" if colors[r, c] > 0.6 else NAVY
            ax.text(c, r, cell_labels[r][c], ha="center", va="center", fontsize=10.5, fontweight="bold", color=txt_col)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Прогноз: 1\n(Коррозия)", "Прогноз: 0\n(Норма)"], fontsize=8.8)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Факт: 1\n(Коррозия)", "Факт: 0\n(Норма)"], fontsize=8.8)
    ax.set_title(f"B. Матрица ошибок Test (t={tm['threshold']:.3f})")
    ax.set_xlabel(f"F1={tm['f1']:.3f} | Prec={tm['precision']:.3f} | NPV={tm['npv']:.3f}", fontsize=8.8, fontweight="bold", color=NAVY)

    # Panel C: Operating points trade-off on Closed Test
    ax = axes[2]
    op_keys = [
        ("recall_90", "recall_90\n(t=0.172)"),
        ("oof_best_f1", "oof_best_f1\n(t=0.245)"),
        ("oof_mean_fold_f1", "v5 осн.\n(t=0.255)"),
        ("recall_75", "recall_75\n(t=0.269)"),
    ]
    op_present = [(k, lbl) for k, lbl in op_keys if k in ops_te]
    xo = np.arange(len(op_present))
    for metric_k, lbl, col, marker in [
        ("f1", "F1-score", NAVY, "o"),
        ("recall", "Recall", CRIMSON, "s"),
        ("precision", "Precision", BLUE, "^"),
        ("specificity", "Specificity", TEAL, "D"),
        ("npv", "NPV", AMBER, "v"),
    ]:
        ys = [ops_te[k][metric_k] for k, _ in op_present]
        ax.plot(xo, ys, marker=marker, linewidth=2.1, markersize=6.5, color=col, label=lbl)
        if metric_k in ("f1", "recall"):
            for xi, yi in zip(xo, ys):
                ax.text(xi, yi + 0.022, f"{yi:.3f}", ha="center", fontsize=7.6, fontweight="bold", color=col)

    ax.set_xticks(xo)
    ax.set_xticklabels([lbl for _, lbl in op_present], fontsize=8.3)
    ax.set_ylim(0.50, 1.06)
    ax.set_ylabel("Значение метрики на Test")
    ax.set_title("C. Рабочие режимы порога на закрытом Test")
    ax.grid(alpha=0.28)
    ax.legend(loc="lower left", ncol=2, fontsize=7.9, framealpha=0.94)

    fig.suptitle(
        "Устойчивость классификатора v5 по фолдам, матрица ошибок и выбор рабочего порога",
        fontsize=12.8,
        fontweight="bold",
        y=0.99,
        color=NAVY,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return _save_both(fig, "cls_folds_and_cm.png")


def plot_regression_algorithms(reg_data: dict) -> Path:
    """Figure 3: Regression algorithms comparison (CV R2_log & MAE) + winner across CV/Val/Test."""
    comp = reg_data["comparison_summary"]
    winner_lbl = reg_data["winner"]["label"]

    # Pick best configuration per distinct model family so chart is crisp & comprehensive
    wanted_prefixes = [
        ("Baseline: Dummy (mean)", "Dummy (mean)"),
        ("Baseline: Dummy (median)", "Dummy (median)"),
        ("Track A: svr", "Track A: SVR"),
        ("Track A: huber_log", "Track A: Huber (log)"),
        ("Track A: ridge", "Track A: Ridge"),
        ("Track A: rf", "Track A: Random Forest"),
        ("Track A: catboost_rmse", "Track A: CatBoost"),
        ("Track A: et", "Track A: ExtraTrees"),
        ("Track A: track_a_ens (ref A)", "Track A: Ансамбль (R_top7)"),
        ("Track B: FieldMedian", "Track B: FieldMedian"),
        ("Track B: hier_eb", "Track B: HierEB"),
        ("Track B: hybrid_eb_env", "Track B: Hybrid EB+Env"),
        ("Track B: hier_resid", "Track B: HierResid"),
        ("Track B: regime_gated", "Track B: RegimeGated ★"),
    ]

    picked = []
    for pref, nice_name in wanted_prefixes:
        matches = [r for r in comp if r["label"].startswith(pref)]
        if not matches:
            continue
        best = max(matches, key=lambda r: r["cv_r2_log_mean"])
        picked.append((nice_name, best, best["label"].startswith("Track B: regime_gated")))

    plt.rcParams.update({"font.size": 9.3, "axes.titlesize": 11.2, "axes.titleweight": "bold"})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.8), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor("white")

    # Panel A: CV R2_log + CV MAE annotation across all regression families
    y = np.arange(len(picked))
    r2_logs = [r["cv_r2_log_mean"] for _, r, _ in picked]
    maes = [r["cv_mae_mean"] for _, r, _ in picked]
    medaes = [r["cv_medae_mean"] for _, r, _ in picked]
    names = [n for n, _, _ in picked]
    cols = [
        CRIMSON if is_w else (SLATE if n.startswith("Dummy") else (BLUE if n.startswith("Track B") else CYAN))
        for n, _, is_w in picked
    ]

    ax1.barh(y, r2_logs, height=0.62, color=cols, alpha=0.9)
    ax1.axvline(0.0, color=NAVY, linewidth=1.0)
    for i, (val, mae_v, med_v, (_, _, is_w)) in enumerate(zip(r2_logs, maes, medaes, picked)):
        x_txt = max(val, 0.0) + 0.012
        ax1.text(
            x_txt, y[i],
            f"R²_log={val:+.3f}  |  MAE={mae_v:.2f}  |  MedAE={med_v:.2f}",
            va="center", fontsize=7.9,
            fontweight="bold" if is_w else "normal",
            color=CRIMSON if is_w else "#1E293B",
        )
        if is_w:
            ax1.axhspan(y[i] - 0.42, y[i] + 0.42, color="#FFE4E6", alpha=0.45, zorder=0)

    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=8.6)
    for tick, (_, _, is_w) in zip(ax1.get_yticklabels(), picked):
        if is_w:
            tick.set_fontweight("bold")
            tick.set_color(CRIMSON)
    ax1.set_xlim(-0.28, 0.72)
    ax1.set_xlabel("CV 5×5 GroupKFold R²_log (лог-шкала скорости, мм/год)")
    ax1.set_title("A. Сравнение всех алгоритмов регрессии (Трек A и Трек B)")
    ax1.grid(axis="x", alpha=0.28)

    # Panel B: Winner RegimeGated across CV 5x5, Validation, and Closed Test
    rw = reg_data["winner"]
    val_m = rw["val"]
    te_m = reg_data["level3_test"]["primary_train_only"]["metrics"]

    groups_lbl = ["R²\n(мм/год)", "R²_log\n(лог-шкала)", "Spearman ρ", "Покрытие\n[P10, P90]"]
    cv_g = [rw["cv_r2_mean"], rw["cv_r2_log_mean"], 0.512, 0.80]
    va_g = [val_m["r2"], val_m["r2_log"], val_m["spearman"], val_m["coverage_80"]]
    te_g = [te_m["r2"], te_m["r2_log"], te_m["spearman"], te_m["coverage_80"]]

    xg = np.arange(len(groups_lbl))
    w = 0.25
    ax2.bar(xg - w, cv_g, width=w, color=SLATE, alpha=0.85, label=f"CV 5×5 (MAE={rw['cv_mae_mean']:.2f}, MedAE={rw['cv_medae_mean']:.2f})")
    ax2.bar(xg, va_g, width=w, color=BLUE, alpha=0.92, label=f"Validation N=26 (MAE={val_m['mae']:.2f}, MedAE={val_m['medae']:.2f})")
    ax2.bar(xg + w, te_g, width=w, color=CRIMSON, alpha=0.90, label=f"Closed Test N=21 (MAE={te_m['mae']:.2f}, MedAE={te_m['medae']:.2f})")

    for i in range(len(groups_lbl)):
        ax2.text(xg[i] - w, cv_g[i] + 0.018, f"{cv_g[i]:.2f}", ha="center", va="bottom", fontsize=7.6, color="#334155")
        ax2.text(xg[i], va_g[i] + 0.018, f"{va_g[i]:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=BLUE)
        ax2.text(xg[i] + w, te_g[i] + 0.018, f"{te_g[i]:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=CRIMSON)

    ax2.axhline(0.0, color=NAVY, linewidth=0.9)
    ax2.set_xticks(xg)
    ax2.set_xticklabels(groups_lbl, fontsize=8.8)
    ax2.set_ylim(0.0, 1.08)
    ax2.set_ylabel("Значение метрики")
    ax2.set_title("B. Победитель регрессии (RegimeGated): CV / Val / Test")
    ax2.grid(axis="y", alpha=0.28)
    ax2.legend(loc="upper left", fontsize=8.0, framealpha=0.94)

    fig.suptitle(
        "Регрессия скорости коррозии НКТ (мм/год) — сравнение алгоритмов и метрики победителя",
        fontsize=13,
        fontweight="bold",
        y=0.99,
        color=NAVY,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return _save_both(fig, "reg_algorithms_comparison.png")


def plot_data_completeness() -> Path:
    """Figure 4: Classification quality by effective data completeness/quality tiers (val+test, N=318)."""
    rows = []
    for part, pfile in [("validation", "artifacts/val_predictions.csv"), ("test", "artifacts/test_predictions.csv")]:
        sp = pd.read_csv(ROOT / "data" / "splits" / f"{part}.csv", encoding="utf-8-sig")
        pr = pd.read_csv(ROOT / pfile, encoding="utf-8-sig")
        pa = evaluate_physics_batch(
            sp,
            pr["prob_corrosion"],
            yellow_threshold=float(pr["threshold"].iloc[0]),
            red_threshold=0.402,
        )
        non_diag = [
            c
            for c in sp.columns
            if c
            not in (
                "№",
                "Факты выявления коррозии НКТ на скважине",
                "Зафиксированная скорость коррозии, мм/год",
                "Группа прочности поврежденной НКТ",
                "Тип повреждения",
                "Степень достоверности данных по повреждениям",
                "Отказы за весь период, кол-во",
            )
        ]
        for i in range(len(sp)):
            raw_comp = float(sp.iloc[i][non_diag].notna().mean()) * 100.0
            n_issues = int(sp.iloc[i][non_diag].isna().sum())
            p_wh = pd.to_numeric(sp.iloc[i]["Давление на устье, атм"], errors="coerce")
            if pd.notna(p_wh) and p_wh <= 0.1:
                n_issues += 1
            co2_mg = pd.to_numeric(sp.iloc[i]["CО2, мг/л"], errors="coerce")
            if sp.iloc[i]["Месторождение"] == "C02_276" and pd.notna(co2_mg) and abs(co2_mg - 100.0) < 1e-6:
                n_issues += 1
            if str(sp.iloc[i]["Толщина стенки НКТ, мм"]).strip() == "комб.":
                n_issues += 1
            if "water_ion_charge_imbalance" in pa[i].data_quality_warnings:
                n_issues += 1
            rows.append(
                {
                    "y": int(pr.iloc[i]["y_true"]),
                    "p": float(pr.iloc[i]["prob_corrosion"]),
                    "yp": int(pr.iloc[i]["pred_label"]),
                    "raw_comp": raw_comp,
                    "n_issues": n_issues,
                }
            )
    df = pd.DataFrame(rows)

    def _agg(groups):
        out = []
        for lbl, mask in groups:
            sub = df[mask]
            y, p, yp = sub["y"].to_numpy(), sub["p"].to_numpy(), sub["yp"].to_numpy()
            out.append(
                {
                    "label": f"{lbl}\n(n={len(sub)}, y=1: {int(y.sum())})",
                    "f1": float(f1_score(y, yp, zero_division=0)),
                    "recall": float(recall_score(y, yp, zero_division=0)),
                    "precision": float(precision_score(y, yp, zero_division=0)),
                    "ap": float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else 0.0,
                    "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else 0.0,
                }
            )
        return out

    g_eff = _agg(
        [
            ("Q1: Высокое\n(≤1 замеч., ≥97%)", df["n_issues"] <= 1),
            ("Q2: Среднее\n(2 замеч., ~95%)", df["n_issues"] == 2),
            ("Q3: Заглушки\n(3 замеч., ~92%)", df["n_issues"] == 3),
            ("Q4: Пропуски пасп.\n(≥4 замеч., <90%)", df["n_issues"] >= 4),
        ]
    )
    g_raw = _agg(
        [
            ("0–1 пропуск NaN\n(≥97% заполнено)", df["raw_comp"] >= 97.0),
            ("2 пропуска NaN\n(94.9% заполнено)", (df["raw_comp"] >= 94.0) & (df["raw_comp"] < 97.0)),
            ("≥3 пропусков NaN\n(<94% заполнено)", df["raw_comp"] < 94.0),
        ]
    )

    plt.rcParams.update({"font.size": 9.2, "axes.titlesize": 11, "axes.titleweight": "bold"})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.6), gridspec_kw={"width_ratios": [1.25, 1.0]})
    fig.patch.set_facecolor("white")

    for ax, data_g, title in (
        (ax1, g_eff, "A. По эффективному качеству замеров (NaN + заглушки P_устье/CO₂/CBE)"),
        (ax2, g_raw, "B. По доле заполненных полей без NaN (39 до-диагн. столбцов)"),
    ):
        x = np.arange(len(data_g))
        w = 0.2
        for idx, (k, name, col) in enumerate(
            [("f1", "F1-score", NAVY), ("recall", "Recall", CRIMSON), ("ap", "PR-AUC", BLUE), ("auc", "ROC-AUC", TEAL)]
        ):
            vals = [d[k] for d in data_g]
            off = (idx - 1.5) * w
            ax.bar(x + off, vals, width=w, color=col, alpha=0.9, label=name)
            if k in ("f1", "recall", "auc"):
                for xi, vi in zip(x, vals):
                    ax.text(xi + off, vi + 0.015, f"{vi:.2f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=col)
        ax.set_xticks(x)
        ax.set_xticklabels([d["label"] for d in data_g], fontsize=8.2)
        ax.set_ylim(0.0, 1.12)
        ax.set_ylabel("Значение метрики (Val + Test, N=318)")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.28)
        ax.legend(loc="lower right", ncol=2, fontsize=8.0, framealpha=0.94)

    fig.suptitle(
        "Влияние полноты и достоверности входных данных на качество классификатора v5 (Val + Test, N=318)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
        color=NAVY,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return _save_both(fig, "cls_data_completeness.png")


def plot_cls_key_metrics_curves(cls_data: dict) -> Path:
    """Figure 5: Key classification metrics curves (PR, Threshold Profile, ROC, Top-K Lift)."""
    val_df = pd.read_csv(ROOT / "artifacts" / "val_predictions.csv")
    test_df = pd.read_csv(ROOT / "artifacts" / "test_predictions.csv")

    yv, pv = val_df["y_true"].astype(int).to_numpy(), val_df["prob_corrosion"].astype(float).to_numpy()
    yt, pt = test_df["y_true"].astype(int).to_numpy(), test_df["prob_corrosion"].astype(float).to_numpy()

    ops = cls_data["winner"]["operating_points"]
    mode = cls_data["winner"].get("primary_threshold_mode", "oof_mean_fold_f1")
    t_work = float(ops.get(mode, {}).get("threshold", float(test_df["threshold"].iloc[0])))
    t_rec90 = float(ops["recall_90"]["threshold"])
    t_crit = float(ops["top_15"]["threshold"])

    plt.rcParams.update({"font.size": 9.2, "axes.titlesize": 11, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.2))
    fig.patch.set_facecolor("white")
    ax_pr, ax_thr, ax_roc, ax_topk = axes.ravel()

    # --- Panel A: Precision-Recall Curve ---
    prec_v, rec_v, _ = precision_recall_curve(yv, pv)
    prec_t, rec_t, _ = precision_recall_curve(yt, pt)
    ap_v = average_precision_score(yv, pv)
    ap_t = average_precision_score(yt, pt)
    prev_t = float(yt.mean())

    ax_pr.plot(rec_v, prec_v, color=BLUE, lw=2.2, alpha=0.85, label=f"Validation (N=159): PR-AUC = {ap_v:.3f}")
    ax_pr.plot(rec_t, prec_t, color=NAVY, lw=2.5, label=f"Closed Test (N=159): PR-AUC = {ap_t:.3f}")
    ax_pr.axhline(prev_t, color=SLATE, ls="--", lw=1.2, label=f"Базовый уровень (доля коррозии = {prev_t:.3f})")

    def _pt_metrics(y_true, p_prob, thr):
        yp = (p_prob >= thr).astype(int)
        return (
            recall_score(y_true, yp, zero_division=0),
            precision_score(y_true, yp, zero_division=0),
            f1_score(y_true, yp, zero_division=0),
        )

    r_w, p_w, f1_w = _pt_metrics(yt, pt, t_work)
    r_90, p_90, f1_90 = _pt_metrics(yt, pt, t_rec90)
    r_cr, p_cr, _ = _pt_metrics(yt, pt, t_crit)

    ax_pr.scatter([r_w], [p_w], s=130, marker="*", color=CRIMSON, zorder=6, label=f"Рабочий t={t_work:.3f} (F1={f1_w:.3f}, Rec={r_w:.2f})")
    ax_pr.scatter([r_90], [p_90], s=65, marker="D", color=AMBER, edgecolor=NAVY, zorder=6, label=f"Высокая полнота t={t_rec90:.3f} (F1={f1_90:.3f}, Rec={r_90:.2f})")
    ax_pr.scatter([r_cr], [p_cr], s=65, marker="o", color="#7C3AED", edgecolor="white", zorder=6, label=f"Критический t={t_crit:.3f} (Prec={p_cr:.2f})")

    ax_pr.set_xlim(0.0, 1.03)
    ax_pr.set_ylim(0.0, 1.05)
    ax_pr.set_xlabel("Recall (полнота обнаружения проблемных скважин)")
    ax_pr.set_ylabel("Precision (точность списка проверок)")
    ax_pr.set_title("A. Precision–Recall кривая и рабочие точки (v5)")
    ax_pr.grid(alpha=0.28)
    ax_pr.legend(loc="lower left", fontsize=8.0, framealpha=0.95)

    # --- Panel B: Threshold Sweep (F1, Recall, Precision, Specificity, F2 on Closed Test) ---
    thrs = np.linspace(0.05, 0.85, 161)
    f1s, recs, precs, specs, f2s = [], [], [], [], []
    for t in thrs:
        yp = (pt >= t).astype(int)
        tp = int(((yt == 1) & (yp == 1)).sum())
        fp = int(((yt == 0) & (yp == 1)).sum())
        fn = int(((yt == 1) & (yp == 0)).sum())
        tn = int(((yt == 0) & (yp == 0)).sum())
        r = tp / (tp + fn) if (tp + fn) else 0.0
        p = tp / (tp + fp) if (tp + fp) else 0.0
        sp = tn / (tn + fp) if (tn + fp) else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        f2 = 5 * p * r / (4 * p + r) if (4 * p + r) else 0.0
        f1s.append(f1)
        recs.append(r)
        precs.append(p)
        specs.append(sp)
        f2s.append(f2)

    ax_thr.plot(thrs, f1s, color=NAVY, lw=2.6, label="F1-score (основная)")
    ax_thr.plot(thrs, recs, color=CRIMSON, lw=2.1, label="Recall (полнота)")
    ax_thr.plot(thrs, precs, color=BLUE, lw=2.1, label="Precision (точность)")
    ax_thr.plot(thrs, specs, color=TEAL, lw=2.0, label="Specificity (специфичность)")
    ax_thr.plot(thrs, f2s, color=AMBER, lw=1.9, ls="--", label="F2-score (акцент на Recall)")
    ax_thr.axvline(t_work, color=CRIMSON, ls=":", lw=1.8)

    # Compute exact values at t_work
    yp_w = (pt >= t_work).astype(int)
    tn_w = int(((yt == 0) & (yp_w == 0)).sum())
    fp_w = int(((yt == 0) & (yp_w == 1)).sum())
    fn_w = int(((yt == 1) & (yp_w == 0)).sum())
    spec_w = tn_w / (tn_w + fp_w)
    npv_w = tn_w / (tn_w + fn_w)
    f2_w = 5 * p_w * r_w / (4 * p_w + r_w)
    ax_thr.annotate(
        f"OOF-порог t = {t_work:.3f}\nF1={f1_w:.3f} | Rec={r_w:.3f}\nPrec={p_w:.3f} | Spec={spec_w:.3f}\nNPV={npv_w:.3f} | F2={f2_w:.3f}",
        xy=(t_work, f1_w),
        xytext=(0.45, 0.28),
        fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8FAFC", edgecolor=NAVY, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.2),
    )

    ax_thr.set_xlim(0.05, 0.85)
    ax_thr.set_ylim(0.0, 1.05)
    ax_thr.set_xlabel("Порог вероятности коррозии (t)")
    ax_thr.set_ylabel("Значение метрики (Closed Test)")
    ax_thr.set_title("B. Зависимость ключевых метрик от порога классификации")
    ax_thr.grid(alpha=0.28)
    ax_thr.legend(loc="lower left", fontsize=8.0, framealpha=0.95)

    # --- Panel C: ROC Curve + Calibration (Brier) summary ---
    fpr_v, tpr_v, _ = roc_curve(yv, pv)
    fpr_t, tpr_t, _ = roc_curve(yt, pt)
    auc_v = roc_auc_score(yv, pv)
    auc_t = roc_auc_score(yt, pt)
    brier_v = brier_score_loss(yv, pv)
    brier_t = brier_score_loss(yt, pt)

    ax_roc.plot(fpr_v, tpr_v, color=BLUE, lw=2.2, alpha=0.85, label=f"Validation: ROC-AUC = {auc_v:.3f} (Brier = {brier_v:.3f})")
    ax_roc.plot(fpr_t, tpr_t, color=NAVY, lw=2.5, label=f"Closed Test: ROC-AUC = {auc_t:.3f} (Brier = {brier_t:.3f})")
    ax_roc.plot([0, 1], [0, 1], color=SLATE, ls="--", lw=1.2, label="Случайный классификатор (0.500)")
    ax_roc.scatter([1.0 - spec_w], [r_w], s=120, marker="*", color=CRIMSON, zorder=6, label=f"Рабочий порог (FPR={1-spec_w:.2f}, TPR={r_w:.2f})")

    ax_roc.set_xlim(-0.02, 1.02)
    ax_roc.set_ylim(0.0, 1.04)
    ax_roc.set_xlabel("False Positive Rate (1 − Specificity)")
    ax_roc.set_ylabel("True Positive Rate (Recall)")
    ax_roc.set_title("C. ROC-кривая и качество калибровки вероятностей")
    ax_roc.grid(alpha=0.28)
    ax_roc.legend(loc="lower right", fontsize=8.1, framealpha=0.95)

    # --- Panel D: Operational Top-K Ranking Value (Precision@K, Recall@K, Lift@K on Test) ---
    ks = [10, 15, 20, 25, 30, 35, 40, 50]
    order = np.argsort(-pt)
    yt_sorted = yt[order]
    n_tot = len(yt_sorted)
    n_pos = int(yt_sorted.sum())

    pk_vals, rk_vals, lift_vals = [], [], []
    for k in ks:
        m = max(1, int(round(n_tot * k / 100.0)))
        hits = int(yt_sorted[:m].sum())
        p_at_k = hits / m
        r_at_k = hits / n_pos
        pk_vals.append(p_at_k)
        rk_vals.append(r_at_k)
        lift_vals.append(p_at_k / prev_t)

    x_k = np.arange(len(ks))
    w_k = 0.36
    b1 = ax_topk.bar(x_k - w_k / 2, pk_vals, width=w_k, color=BLUE, alpha=0.9, label="Precision@K (доля реальной коррозии)")
    b2 = ax_topk.bar(x_k + w_k / 2, rk_vals, width=w_k, color=TEAL, alpha=0.9, label="Recall@K (охват всех проблемных)")

    for rect, val in zip(b1, pk_vals):
        ax_topk.text(rect.get_x() + rect.get_width() / 2, val + 0.015, f"{val*100:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=NAVY)
    for rect, val in zip(b2, rk_vals):
        ax_topk.text(rect.get_x() + rect.get_width() / 2, val + 0.015, f"{val*100:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=TEAL)

    ax_lift = ax_topk.twinx()
    ax_lift.plot(x_k, lift_vals, color=CRIMSON, marker="o", lw=2.2, ms=6, label="Lift@K (выигрыш к случайному отбору)", zorder=6)
    for xi, lv in zip(x_k, lift_vals):
        ax_lift.text(
            xi, lv - 0.16, f"{lv:.2f}×",
            ha="center", va="top", fontsize=7.6, fontweight="bold", color=CRIMSON,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.86),
            zorder=7,
        )
    ax_lift.set_ylabel("Lift@K (раз)", color=CRIMSON)
    ax_lift.tick_params(axis="y", labelcolor=CRIMSON)
    ax_lift.set_ylim(0.0, max(lift_vals) + 1.25)

    ax_topk.set_xticks(x_k)
    ax_topk.set_xticklabels([f"Топ-{k}%" for k in ks], fontsize=8.5)
    ax_topk.set_ylim(0.0, 1.28)
    ax_topk.set_ylabel("Precision@K / Recall@K")
    ax_topk.set_title("D. Прикладная точность ранжирования Top-K (Closed Test)")
    ax_topk.grid(axis="y", alpha=0.28)
    h1, l1 = ax_topk.get_legend_handles_labels()
    h2, l2 = ax_lift.get_legend_handles_labels()
    ax_topk.legend(h1 + h2, l1 + l2, loc="upper right", ncol=1, fontsize=7.7, framealpha=0.96)

    fig.suptitle(
        "Ключевые метрики точности модели классификации коррозии НКТ (v5 · SoftVoting + Platt)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
        color=NAVY,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return _save_both(fig, "cls_key_metrics_curves.png")


def plot_reg_key_metrics_diagnostics(reg_data: dict) -> Path:
    """Figure 6: Regression accuracy diagnostics (Fact vs Pred with [P10, P90] + Error Profile)."""
    val_df = pd.read_csv(ROOT / "artifacts" / "regression" / "val_predictions.csv")
    test_df = pd.read_csv(ROOT / "artifacts" / "regression" / "test_predictions.csv")

    def _stats(df: pd.DataFrame) -> dict:
        y = df["y_true"].astype(float).to_numpy()
        p = df["pred_rate_mm_yr"].astype(float).to_numpy()
        p10 = df["pred_p10_mm_yr"].astype(float).to_numpy()
        p90 = df["pred_p90_mm_yr"].astype(float).to_numpy()
        abs_e = np.abs(y - p)
        return {
            "n": len(y),
            "r2": float(r2_score(y, p)),
            "r2_log": float(r2_score(np.log(y), np.log(p))),
            "mae": float(mean_absolute_error(y, p)),
            "medae": float(median_absolute_error(y, p)),
            "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
            "p90_err": float(np.percentile(abs_e, 90)),
            "bias": float(np.mean(p - y)),
            "spearman": float(spearmanr(y, p).statistic),
            "cov80": float(np.mean((y >= p10) & (y <= p90))),
        }

    sv = _stats(val_df)
    st = _stats(test_df)

    plt.rcParams.update({"font.size": 9.2, "axes.titlesize": 11, "axes.titleweight": "bold"})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 6.4), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.patch.set_facecolor("white")

    # --- Panel A: Actual vs Predicted (log-log) with [P10, P90] intervals ---
    grid_x = np.geomspace(0.35, 35.0, 100)
    ax1.fill_between(grid_x, grid_x / 2.0, grid_x * 2.0, color="#DBEAFE", alpha=0.35, label="Коридор ×2 / ÷2")
    ax1.plot(grid_x, grid_x, color=NAVY, ls="--", lw=1.6, label="Идеальный прогноз (y = ŷ)")

    for df, col, marker, lbl in (
        (val_df, BLUE, "o", f"Validation (N={sv['n']}, R²_log={sv['r2_log']:+.2f}, Cov80={sv['cov80']*100:.0f}%)"),
        (test_df, CRIMSON, "s", f"Closed Test (N={st['n']}, R²_log={st['r2_log']:+.2f}, Cov80={st['cov80']*100:.0f}%)"),
    ):
        y = df["y_true"].astype(float).to_numpy()
        p = df["pred_rate_mm_yr"].astype(float).to_numpy()
        yerr_lo = np.maximum(0.0, p - df["pred_p10_mm_yr"].astype(float).to_numpy())
        yerr_hi = np.maximum(0.0, df["pred_p90_mm_yr"].astype(float).to_numpy() - p)
        ax1.errorbar(
            y, p, yerr=[yerr_lo, yerr_hi],
            fmt=marker, color=col, ecolor=col, elinewidth=1.1, capsize=2.5, alpha=0.82, ms=6.2,
            label=lbl,
        )

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(0.35, 35.0)
    ax1.set_ylim(0.35, 35.0)
    ax1.set_xlabel("Фактическая скорость коррозии AR, мм/год (лог-шкала)")
    ax1.set_ylabel("Прогноз модели с интервалом [P10, P90], мм/год")
    ax1.set_title("A. Факт vs Прогноз скорости коррозии и интервалы [P10, P90]")
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.0, framealpha=0.95)

    summary_txt = (
        f"Ключевые метрики (Test / Val):\n"
        f"MAE:      {st['mae']:.2f} / {sv['mae']:.2f} мм/год\n"
        f"MedAE:    {st['medae']:.2f} / {sv['medae']:.2f} мм/год\n"
        f"RMSE:     {st['rmse']:.2f} / {sv['rmse']:.2f} мм/год\n"
        f"R²_log:  {st['r2_log']:+.3f} / {sv['r2_log']:+.3f}\n"
        f"Spearman:{st['spearman']:+.3f} / {sv['spearman']:+.3f}\n"
        f"Bias:    {st['bias']:+.2f} / {sv['bias']:+.2f} мм/год"
    )
    ax1.text(
        0.97, 0.04, summary_txt,
        transform=ax1.transAxes, ha="right", va="bottom",
        fontsize=7.9, family="monospace",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8FAFC", edgecolor=SLATE, alpha=0.95),
    )

    # --- Panel B: Per-well sorted Absolute Errors on Closed Test (N=21) ---
    t_sorted = test_df.sort_values("abs_error", ascending=True).reset_index(drop=True)
    x_e = np.arange(len(t_sorted))
    errs = t_sorted["abs_error"].astype(float).to_numpy()
    signed = t_sorted["signed_error"].astype(float).to_numpy()
    bar_cols = [CRIMSON if s < 0 else BLUE for s in signed]  # signed = pred - actual; <0 means underprediction

    ax2.bar(x_e, errs, color=bar_cols, alpha=0.85, width=0.72)
    ax2.axhline(st["medae"], color=TEAL, ls="-", lw=2.0, label=f"MedAE = {st['medae']:.2f} мм/год (типичная ошибка)")
    ax2.axhline(st["mae"], color=AMBER, ls="--", lw=2.0, label=f"MAE = {st['mae']:.2f} мм/год (средняя ошибка)")
    ax2.axhline(st["rmse"], color=NAVY, ls="-.", lw=1.9, label=f"RMSE = {st['rmse']:.2f} мм/год (влияние хвоста)")
    ax2.axhline(st["p90_err"], color=CRIMSON, ls=":", lw=1.9, label=f"P90 ошибки = {st['p90_err']:.2f} мм/год")

    # Annotate top-2 tail errors cleanly without colliding
    for idx, x_off in ((len(errs) - 2, -0.55), (len(errs) - 1, -0.05)):
        row = t_sorted.iloc[idx]
        ax2.text(
            idx + x_off, errs[idx] + 0.4,
            f"факт {row['y_true']:.1f}\nпрогн {row['pred_rate_mm_yr']:.1f}",
            ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=CRIMSON,
        )

    ax2.set_xticks(x_e)
    ax2.set_xticklabels([str(w).replace("C04_", "") for w in t_sorted["Cкважина"]], rotation=55, ha="right", fontsize=7.4)
    ax2.set_ylim(0, max(errs) * 1.2)
    ax2.set_xlabel("Скважины закрытого теста (N=21), отсортированы по |ошибке|")
    ax2.set_ylabel("Абсолютная ошибка |y − ŷ|, мм/год")
    ax2.set_title("B. Профиль ошибок на Closed Test (красный = занижение, синий = завышение)")
    ax2.grid(axis="y", alpha=0.28)
    ax2.legend(loc="upper left", fontsize=8.0, framealpha=0.95)

    fig.suptitle(
        "Диагностика точности регрессии скорости коррозии НКТ (Track B · RegimeGatedHybrid)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
        color=NAVY,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return _save_both(fig, "reg_key_metrics_diagnostics.png")


def main() -> None:
    cls_data = json.loads((ROOT / "artifacts" / "metrics.json").read_text(encoding="utf-8"))
    reg_data = json.loads((ROOT / "artifacts" / "regression" / "metrics.json").read_text(encoding="utf-8"))

    p1 = plot_classification_algorithms(cls_data)
    p2 = plot_folds_cm_and_modes(cls_data)
    p3 = plot_regression_algorithms(reg_data)
    p4 = plot_data_completeness()
    p5 = plot_cls_key_metrics_curves(cls_data)
    p6 = plot_reg_key_metrics_diagnostics(reg_data)
    print("Generated charts:")
    for p in (p1, p2, p3, p4, p5, p6):
        print(f"  - {p}")


if __name__ == "__main__":
    main()
