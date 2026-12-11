"""Training, Level 1 CV/LOGO, Level 2 Validation/Calibration, Level 3 Test Eval, and Report CLI."""

from __future__ import annotations

import argparse
from importlib import metadata as importlib_metadata
from itertools import product
import json
import math
from pathlib import Path
import platform
from typing import Any
import warnings

warnings.filterwarnings("ignore", message="Missing values detected.*", category=UserWarning)

import joblib
from joblib import Parallel, delayed
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import Pool
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve

from src.data import (
    CATEGORIES,
    CL,
    FEATURES,
    PH,
    ROOT,
    WATER_CUT,
    WATER_FLOW,
    compute_data_hashes,
    load_classification_split,
    load_splits_meta,
)
from src.evaluate import (
    cluster_bootstrap_ci,
    compute_fold_summary,
    compute_prob_metrics,
    compute_risk_zone_summary,
    compute_segment_report,
    compute_threshold_metrics,
    compute_topk_metrics,
    extract_top_errors,
    positive_proba,
    run_logo_audit,
    run_repeated_group_cv,
    run_rounding_audit,
    select_mean_fold_f1_threshold,
    select_oof_best_f1_threshold,
    select_operating_points,
)
from src.features import F1_FEATURE_NAMES
from src.models import (
    PlattCalibratedModel,
    SeedBaggedCatBoost,
    SoftVotingEnsemble,
    build_model_from_spec,
    explain_rows,
    unwrap_pipeline,
)
from src.predict import build_prediction_frame


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _installed_packages() -> dict[str, str]:
    pkgs = {}
    for dist in importlib_metadata.distributions():
        name = dist.metadata.get("Name")
        if name:
            pkgs[name] = dist.version
    return dict(sorted(pkgs.items(), key=lambda kv: kv[0].lower()))


def _fmt(v: float | None, digits: int = 3) -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "н/о"
    return f"{v:.{digits}f}"


def _fmt_ci(ci: list[float] | None, digits: int = 3) -> str:
    if not ci:
        return "н/о"
    return f"[{ci[0]:.{digits}f}; {ci[1]:.{digits}f}]"


def _evaluate_candidate(
    family: str,
    feature_set_name: str,
    f1_features: tuple[str, ...] | None,
    params: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups_train: pd.Series,
    meta_train: pd.DataFrame,
    cv_seeds: tuple[int, ...],
    n_splits: int,
    random_seed: int,
    compute_logo: bool = False,
) -> dict[str, Any]:
    """Run deterministic repeated grouped CV (and optional LOGO) for one model spec."""

    def factory():
        return build_model_from_spec(
            family=family,
            params=params,
            f1_features=f1_features,
            random_seed=random_seed,
        )

    cv = run_repeated_group_cv(
        model_factory=factory,
        X=X_train,
        y=y_train,
        groups=groups_train,
        cv_seeds=cv_seeds,
        n_splits=n_splits,
    )
    logo = (
        run_logo_audit(factory, X_train, y_train, groups_train, meta_train)
        if compute_logo
        else None
    )
    return {
        "family": family,
        "feature_set": feature_set_name,
        "f1_features": list(f1_features) if f1_features else [],
        "params": params,
        "cv_ap_mean": cv["ap_mean"],
        "cv_ap_std": cv["ap_std"],
        "cv_roc_auc_mean": cv["roc_auc_mean"],
        "cv_roc_auc_std": cv["roc_auc_std"],
        "cv_brier_mean": cv["brier_mean"],
        "cv_brier_std": cv["brier_std"],
        "cv_log_loss_mean": cv["log_loss_mean"],
        "oof_probs": cv["oof_probs_mean"],
        "oof_stack": cv["oof_stack"],
        "logo": logo,
    }


def _grid_dicts(grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    keys = list(grid.keys())
    return [dict(zip(keys, vals)) for vals in product(*(grid[k] for k in keys))]


def _logo_mean_ap(logo: dict[str, dict[str, Any]] | None) -> float:
    if not logo:
        return float("nan")
    vals = [m["ap"] for m in logo.values() if m.get("ap") is not None]
    return float(np.mean(vals)) if vals else float("nan")


def _cv_row_summary(rec: dict[str, Any], stage: str) -> dict[str, Any]:
    logo = rec.get("logo") or {}
    c276 = logo.get("C02_276", {})
    c557 = logo.get("C02_557", {})
    return {
        "stage": stage,
        "family": rec["family"],
        "feature_set": rec["feature_set"],
        "f1_features": ",".join(rec["f1_features"]),
        "params": json.dumps(rec["params"], ensure_ascii=False, sort_keys=True),
        "cv_ap_mean": rec["cv_ap_mean"],
        "cv_ap_std": rec["cv_ap_std"],
        "cv_roc_auc_mean": rec["cv_roc_auc_mean"],
        "cv_brier_mean": rec["cv_brier_mean"],
        "cv_log_loss_mean": rec["cv_log_loss_mean"],
        "logo_C02_276_ap": c276.get("ap"),
        "logo_C02_276_roc_auc": c276.get("roc_auc"),
        "logo_C02_276_brier": c276.get("brier"),
        "logo_C02_557_ap": c557.get("ap"),
        "logo_C02_557_roc_auc": c557.get("roc_auc"),
        "logo_C02_557_brier": c557.get("brier"),
    }


def _run_level1_selection(
    config: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups_train: pd.Series,
    meta_train: pd.DataFrame,
    n_jobs: int = -1,
) -> dict[str, Any]:
    """Level 1: 5x5 repeated grouped CV + LOGO strictly on train.csv."""
    cv_seeds = tuple(config["cv_seeds"])
    n_splits = int(config["cv_splits"])
    seed = int(config["random_seed"])
    cv_rows: list[dict[str, Any]] = []

    # 1. Dummy baseline
    print("[Level 1] Evaluating DummyClassifier baseline...", flush=True)
    dummy_rec = _evaluate_candidate(
        "dummy", "F0", None, {}, X_train, y_train, groups_train, meta_train,
        cv_seeds, n_splits, seed, compute_logo=True,
    )
    cv_rows.append(_cv_row_summary(dummy_rec, "baseline"))

    # 2. F0 grid search per family
    family_grids = {
        "logreg": _grid_dicts(config["logreg_grid"]),
        "ebm": _grid_dicts(config["ebm_grid"]),
        "catboost": _grid_dicts(config["catboost_grid"]),
    }

    best_f0: dict[str, dict[str, Any]] = {}
    variant_comparisons: dict[str, dict[str, Any]] = {}

    for family, grid in family_grids.items():
        flag_key = {"logreg": "use_wc_spline", "ebm": "use_interactions", "catboost": "use_monotone"}[family]
        top_k_key = {"ebm": "ebm_interaction_top_k", "catboost": "catboost_monotone_top_k"}.get(family)
        top_k_cap = int(config[top_k_key]) if (top_k_key and config.get(top_k_key)) else None

        if top_k_cap is not None:
            base_grid = [p for p in grid if not p.get(flag_key)]
            print(
                f"[Level 1] Running F0 5x5 CV grid for {family} "
                f"({len(base_grid)} base + top-{top_k_cap} {flag_key}=True)...",
                flush=True,
            )
            base_results = Parallel(n_jobs=n_jobs)(
                delayed(_evaluate_candidate)(
                    family, "F0", None, p, X_train, y_train, groups_train, meta_train,
                    cv_seeds, n_splits, seed, False,
                )
                for p in base_grid
            )
            base_results.sort(key=lambda r: (-r["cv_ap_mean"], r["cv_brier_mean"]))
            ext_grid = [{**r["params"], flag_key: True} for r in base_results[:top_k_cap]]
            ext_results = Parallel(n_jobs=n_jobs)(
                delayed(_evaluate_candidate)(
                    family, "F0", None, p, X_train, y_train, groups_train, meta_train,
                    cv_seeds, n_splits, seed, False,
                )
                for p in ext_grid
            )
            results = base_results + ext_results
        else:
            print(f"[Level 1] Running F0 5x5 CV grid for {family} ({len(grid)} configs)...", flush=True)
            results = Parallel(n_jobs=n_jobs)(
                delayed(_evaluate_candidate)(
                    family, "F0", None, p, X_train, y_train, groups_train, meta_train,
                    cv_seeds, n_splits, seed, False,
                )
                for p in grid
            )
        results.sort(key=lambda r: (-r["cv_ap_mean"], r["cv_brier_mean"]))

        # Record top candidate + mandatory structural ablations with LOGO
        top_rec = results[0]
        top_rec["logo"] = run_logo_audit(
            lambda f=family, p=top_rec["params"]: build_model_from_spec(f, p, None, seed),
            X_train, y_train, groups_train, meta_train,
        )
        best_f0[family] = top_rec
        for idx, rec in enumerate(results):
            cv_rows.append(_cv_row_summary(rec, "f0_best" if idx == 0 else "f0_grid"))

        # Track mandatory TZ 5.1 structural comparisons (spline, interactions, monotone)
        best_false = next((r for r in results if not r["params"].get(flag_key)), None)
        best_true = next((r for r in results if r["params"].get(flag_key)), None)
        for label, rec in (("off", best_false), ("on", best_true)):
            if rec is not None and rec["logo"] is None:
                rec["logo"] = run_logo_audit(
                    lambda f=family, p=rec["params"]: build_model_from_spec(f, p, None, seed),
                    X_train, y_train, groups_train, meta_train,
                )
        variant_comparisons[f"{family}_{flag_key}"] = {
            "off": _cv_row_summary(best_false, "ablation") if best_false else None,
            "on": _cv_row_summary(best_true, "ablation") if best_true else None,
        }

        # TZ 5.1: also check LogReg with class_weight="balanced" (evaluated with OOF Platt calibration)
        if family == "logreg":
            bal_params = {**top_rec["params"], "class_weight": "balanced"}
            bal_rec = _evaluate_candidate(
                "logreg", "F0", None, bal_params, X_train, y_train, groups_train, meta_train,
                cv_seeds, n_splits, seed, compute_logo=True,
            )
            cv_rows.append(_cv_row_summary(bal_rec, "logreg_balanced_ref"))
            variant_comparisons["logreg_class_weight"] = {
                "none": _cv_row_summary(top_rec, "ablation"),
                "balanced": _cv_row_summary(bal_rec, "ablation"),
            }

    # 3. F1 Physics-Guided Feature Engineering & single-feature ablation (TZ 4.2)
    f1_all_results: dict[str, dict[str, Any]] = {}
    f1_selected_results: dict[str, dict[str, Any]] = {}
    f1_ablation_table: list[dict[str, Any]] = []
    finalists_level1: dict[str, dict[str, Any]] = {}

    for family in ("logreg", "ebm", "catboost"):
        base_rec = best_f0[family]
        base_params = base_rec["params"]
        base_ap = base_rec["cv_ap_mean"]
        base_logo_ap = _logo_mean_ap(base_rec["logo"])
        print(f"[Level 1] Running F1 ablation for {family} (base CV AP={base_ap:.4f})...", flush=True)

        # Evaluate F1_all + each individual F1 feature in parallel (with LOGO!)
        tasks = [("F1_all", F1_FEATURE_NAMES)] + [(f"F1_{feat}", (feat,)) for feat in F1_FEATURE_NAMES]
        f1_evals = Parallel(n_jobs=n_jobs)(
            delayed(_evaluate_candidate)(
                family, name, feats, base_params, X_train, y_train, groups_train, meta_train,
                cv_seeds, n_splits, seed, True,
            )
            for name, feats in tasks
        )
        f1_all = f1_evals[0]
        f1_all_results[family] = f1_all
        cv_rows.append(_cv_row_summary(f1_all, "f1_all"))

        kept_features: list[str] = []
        for single_rec in f1_evals[1:]:
            feat = single_rec["f1_features"][0]
            delta_cv = single_rec["cv_ap_mean"] - base_ap
            delta_logo = _logo_mean_ap(single_rec["logo"]) - base_logo_ap
            keep = bool(delta_cv > 1e-4 and delta_logo >= -1e-4)
            if keep:
                kept_features.append(feat)
            f1_ablation_table.append(
                {
                    "family": family,
                    "feature": feat,
                    "cv_ap_mean": single_rec["cv_ap_mean"],
                    "delta_cv_ap": float(delta_cv),
                    "logo_mean_ap": _logo_mean_ap(single_rec["logo"]),
                    "delta_logo_ap": float(delta_logo),
                    "kept": keep,
                }
            )
            cv_rows.append(_cv_row_summary(single_rec, "f1_single_ablation"))

        # Evaluate F1_selected if non-empty and distinct from F1_all
        candidates = [base_rec]
        if (
            f1_all["cv_ap_mean"] > base_ap + 1e-4
            and _logo_mean_ap(f1_all["logo"]) >= base_logo_ap - 1e-4
        ):
            candidates.append(f1_all)

        if kept_features:
            if tuple(kept_features) == F1_FEATURE_NAMES:
                sel_rec = f1_all
            elif len(kept_features) == 1:
                sel_rec = next(r for r in f1_evals[1:] if r["f1_features"] == kept_features)
                sel_rec = {**sel_rec, "feature_set": "F1_selected"}
                cv_rows.append(_cv_row_summary(sel_rec, "f1_selected"))
            else:
                sel_rec = _evaluate_candidate(
                    family, "F1_selected", tuple(kept_features), base_params,
                    X_train, y_train, groups_train, meta_train,
                    cv_seeds, n_splits, seed, True,
                )
                cv_rows.append(_cv_row_summary(sel_rec, "f1_selected"))
            f1_selected_results[family] = sel_rec
            if (
                sel_rec["cv_ap_mean"] > base_ap + 1e-4
                and _logo_mean_ap(sel_rec["logo"]) >= base_logo_ap - 1e-4
            ):
                candidates.append(sel_rec)

        candidates.sort(key=lambda r: (-r["cv_ap_mean"], r["cv_brier_mean"]))
        finalists_level1[family] = candidates[0]

    # 4. Optional multi-seed bagging check for CatBoost finalist (reduces variance on N=741)
    bag_seeds = int(config.get("catboost_bag_seeds", 1))
    if bag_seeds > 1:
        cb_fin = finalists_level1["catboost"]
        f1_cb = tuple(cb_fin["f1_features"]) or None
        bag_params = {**cb_fin["params"], "n_seeds": bag_seeds}
        print(f"[Level 1] Evaluating {bag_seeds}-seed CatBoost bagging on {cb_fin['feature_set']}...", flush=True)
        bag_rec = _evaluate_candidate(
            "catboost", cb_fin["feature_set"], f1_cb, bag_params,
            X_train, y_train, groups_train, meta_train,
            cv_seeds, n_splits, seed, compute_logo=True,
        )
        cv_rows.append(_cv_row_summary(bag_rec, f"catboost_bag_{bag_seeds}"))
        variant_comparisons["catboost_seed_bagging"] = {
            "1_seed": _cv_row_summary(cb_fin, "ablation"),
            f"{bag_seeds}_seeds": _cv_row_summary(bag_rec, "ablation"),
        }
        if (
            bag_rec["cv_ap_mean"] >= cb_fin["cv_ap_mean"] - 1e-4
            and bag_rec["cv_brier_mean"] <= cb_fin["cv_brier_mean"] + 1e-4
        ):
            finalists_level1["catboost"] = bag_rec

    # 5. Additional v3 families: Random Forest, XGBoost, and TabPFN v2 (F0)
    extra_families: list[str] = []
    if config.get("rf_grid"):
        rf_grid = _grid_dicts(config["rf_grid"])
        print(f"[Level 1] Running F0 5x5 CV grid for rf ({len(rf_grid)} configs)...", flush=True)
        rf_res = Parallel(n_jobs=n_jobs)(
            delayed(_evaluate_candidate)(
                "rf", "F0", None, p, X_train, y_train, groups_train, meta_train,
                cv_seeds, n_splits, seed, False,
            )
            for p in rf_grid
        )
        rf_res.sort(key=lambda r: (-r["cv_ap_mean"], r["cv_brier_mean"]))
        rf_top = rf_res[0]
        rf_top["logo"] = run_logo_audit(
            lambda p=rf_top["params"]: build_model_from_spec("rf", p, None, seed),
            X_train, y_train, groups_train, meta_train,
        )
        best_f0["rf"] = rf_top
        finalists_level1["rf"] = rf_top
        extra_families.append("rf")
        for idx, rec in enumerate(rf_res):
            cv_rows.append(_cv_row_summary(rec, "f0_best" if idx == 0 else "f0_grid"))

    if config.get("xgboost_grid"):
        xgb_grid = _grid_dicts(config["xgboost_grid"])
        print(f"[Level 1] Running F0 5x5 CV grid for xgboost ({len(xgb_grid)} configs)...", flush=True)
        xgb_res = Parallel(n_jobs=n_jobs)(
            delayed(_evaluate_candidate)(
                "xgboost", "F0", None, p, X_train, y_train, groups_train, meta_train,
                cv_seeds, n_splits, seed, False,
            )
            for p in xgb_grid
        )
        xgb_res.sort(key=lambda r: (-r["cv_ap_mean"], r["cv_brier_mean"]))
        xgb_top = xgb_res[0]
        xgb_top["logo"] = run_logo_audit(
            lambda p=xgb_top["params"]: build_model_from_spec("xgboost", p, None, seed),
            X_train, y_train, groups_train, meta_train,
        )
        best_f0["xgboost"] = xgb_top
        finalists_level1["xgboost"] = xgb_top
        extra_families.append("xgboost")
        for idx, rec in enumerate(xgb_res):
            cv_rows.append(_cv_row_summary(rec, "f0_best" if idx == 0 else "f0_grid"))

    if config.get("xgboost_thermo"):
        xt_cfg = config["xgboost_thermo"]
        xt_feats = tuple(xt_cfg.get("f1_features", ["f_co2_res", "ph_in_situ_res", "delta_si_caco3", "cr_mech_log10"]))
        xt_grid = _grid_dicts(xt_cfg["grid"])
        print(
            f"[Level 1] Running F1_thermo_mono 5x5 CV grid for xgboost_thermo ({len(xt_grid)} configs)...",
            flush=True,
        )
        xt_res = Parallel(n_jobs=n_jobs)(
            delayed(_evaluate_candidate)(
                "xgboost", "F1_thermo_mono", xt_feats, {**p, "use_monotone": True, "monotone_mode": "thermo"},
                X_train, y_train, groups_train, meta_train, cv_seeds, n_splits, seed, False,
            )
            for p in xt_grid
        )
        xt_res.sort(key=lambda r: (-r["cv_ap_mean"], r["cv_brier_mean"]))
        xt_top = xt_res[0]
        xt_top["logo"] = run_logo_audit(
            lambda p=xt_top["params"], f=xt_feats: build_model_from_spec("xgboost", p, f, seed),
            X_train, y_train, groups_train, meta_train,
        )
        finalists_level1["xgboost_thermo"] = xt_top
        extra_families.append("xgboost_thermo")
        for idx, rec in enumerate(xt_res):
            cv_rows.append(_cv_row_summary(rec, "f1_thermo_best" if idx == 0 else "f1_thermo_grid"))

    if config.get("hgb_thermo"):
        hg_cfg = config["hgb_thermo"]
        hg_feats = tuple(hg_cfg.get("f1_features", ["f_co2_res", "ph_in_situ_res", "delta_si_caco3", "cr_mech_log10"]))
        hg_grid = _grid_dicts(hg_cfg["grid"])
        print(
            f"[Level 1] Running F1_thermo 5x5 CV grid for hgb_thermo ({len(hg_grid)} configs)...",
            flush=True,
        )
        hg_res = Parallel(n_jobs=n_jobs)(
            delayed(_evaluate_candidate)(
                "hgb", "F1_thermo", hg_feats, p,
                X_train, y_train, groups_train, meta_train, cv_seeds, n_splits, seed, False,
            )
            for p in hg_grid
        )
        hg_res.sort(key=lambda r: (-r["cv_ap_mean"], r["cv_brier_mean"]))
        hg_top = hg_res[0]
        hg_top["logo"] = run_logo_audit(
            lambda p=hg_top["params"], f=hg_feats: build_model_from_spec("hgb", p, f, seed),
            X_train, y_train, groups_train, meta_train,
        )
        finalists_level1["hgb_thermo"] = hg_top
        extra_families.append("hgb_thermo")
        for idx, rec in enumerate(hg_res):
            cv_rows.append(_cv_row_summary(rec, "f1_hgb_best" if idx == 0 else "f1_hgb_grid"))

    if config.get("tabpfn"):
        tp_cfg = config["tabpfn"]
        tp_cv_params = {
            "n_estimators": int(tp_cfg.get("cv_n_estimators", 4)),
            "device": str(tp_cfg.get("device", "cpu")),
        }
        print(f"[Level 1] Running F0 5x5 CV + LOGO for TabPFN v2 ({tp_cv_params})...", flush=True)
        tp_rec = _evaluate_candidate(
            "tabpfn", "F0", None, tp_cv_params, X_train, y_train, groups_train, meta_train,
            cv_seeds, n_splits, seed, compute_logo=True,
        )
        # Upgrade n_estimators for final full-train fit if configured (same model family, lower variance).
        tp_final_params = {**tp_cv_params, "n_estimators": int(tp_cfg.get("final_n_estimators", tp_cv_params["n_estimators"]))}
        tp_rec_final = {**tp_rec, "params": tp_final_params}
        best_f0["tabpfn"] = tp_rec_final
        finalists_level1["tabpfn"] = tp_rec_final
        extra_families.append("tabpfn")
        cv_rows.append(_cv_row_summary(tp_rec, "f0_best"))

    # 6. Soft Voting ensembles evaluated strictly on Level 1 per-repeat OOF stacks + LOGO
    ensemble_finalists: dict[str, dict[str, Any]] = {}
    for ens_spec in config.get("ensemble_candidates", []):
        weights: dict[str, float] = {k: float(v) for k, v in ens_spec["weights"].items()}
        if not all(m in finalists_level1 for m in weights):
            continue
        w_sum = sum(weights.values())
        norm_w = {k: v / w_sum for k, v in weights.items()}
        # Combine exact per-repeat OOF stacks (strictly aligned folds!)
        oof_stack = sum(norm_w[m] * finalists_level1[m]["oof_stack"] for m in norm_w)
        rep_metrics = [compute_prob_metrics(y_train, oof_stack[r]) for r in range(oof_stack.shape[0])]
        # Exact LOGO probabilities for ensemble members -> compute LOGO directly
        member_specs = [
            {
                "name": m,
                "family": finalists_level1[m]["family"],
                "params": finalists_level1[m]["params"],
                "f1_features": finalists_level1[m]["f1_features"],
                "weight": norm_w[m],
            }
            for m in norm_w
        ]
        # Use CV n_estimators for TabPFN inside LOGO audit for speed
        logo_member_specs = [
            {
                **ms,
                "params": (
                    {**ms["params"], "n_estimators": int(config["tabpfn"].get("cv_n_estimators", 4))}
                    if ms["family"] == "tabpfn" and config.get("tabpfn")
                    else ms["params"]
                ),
            }
            for ms in member_specs
        ]
        logo_ens = run_logo_audit(
            lambda ms=logo_member_specs: build_model_from_spec("soft_voting", {"members": ms}, None, seed),
            X_train, y_train, groups_train, meta_train,
        )
        ens_rec = {
            "key": ens_spec["key"],
            "label": ens_spec["label"],
            "family": "soft_voting",
            "feature_set": "+".join(norm_w.keys()),
            "f1_features": [],
            "params": {"members": member_specs},
            "weights": norm_w,
            "cv_ap_mean": float(np.mean([m["ap"] for m in rep_metrics])),
            "cv_ap_std": float(np.std([m["ap"] for m in rep_metrics], ddof=0)),
            "cv_roc_auc_mean": float(np.mean([m["roc_auc"] for m in rep_metrics])),
            "cv_roc_auc_std": float(np.std([m["roc_auc"] for m in rep_metrics], ddof=0)),
            "cv_brier_mean": float(np.mean([m["brier"] for m in rep_metrics])),
            "cv_brier_std": float(np.std([m["brier"] for m in rep_metrics], ddof=0)),
            "cv_log_loss_mean": float(np.mean([m["log_loss"] for m in rep_metrics])),
            "oof_probs": oof_stack.mean(axis=0),
            "oof_stack": oof_stack,
            "logo": logo_ens,
        }
        ensemble_finalists[ens_spec["key"]] = ens_rec
        cv_rows.append(_cv_row_summary(ens_rec, "ensemble"))
        print(
            f"[Level 1] Ensemble {ens_spec['label']}: CV AP={ens_rec['cv_ap_mean']:.4f}±{ens_rec['cv_ap_std']:.4f}, "
            f"CV Brier={ens_rec['cv_brier_mean']:.4f}",
            flush=True,
        )

    return {
        "dummy": dummy_rec,
        "best_f0": best_f0,
        "f1_all": f1_all_results,
        "f1_selected": f1_selected_results,
        "f1_ablation": f1_ablation_table,
        "variant_comparisons": variant_comparisons,
        "finalists": finalists_level1,
        "extra_families": extra_families,
        "ensembles": ensemble_finalists,
        "cv_table": pd.DataFrame(cv_rows),
    }


def _plot_calibration_and_pr(
    y_true: pd.Series,
    series_dict: dict[str, np.ndarray],
    out_path: Path,
    title_suffix: str,
) -> None:
    y = np.asarray(y_true, dtype=int)
    base_rate = float(y.mean())
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax_pr, ax_cal = axes
    ax_pr.axhline(base_rate, color="gray", linestyle="--", linewidth=1.0, label=f"Base rate ({base_rate:.3f})")
    ax_cal.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1.0, label="Идеальная калибровка")

    for label, probs in series_dict.items():
        m = compute_prob_metrics(y, probs)
        prec, rec, _ = precision_recall_curve(y, probs)
        ax_pr.plot(rec, prec, linewidth=2.0, label=f"{label} (AP={m['ap']:.3f})")
        prob_true, prob_pred = calibration_curve(y, probs, n_bins=5, strategy="uniform")
        ax_cal.plot(prob_pred, prob_true, marker="o", linewidth=2.0, label=f"{label} (Brier={m['brier']:.3f})")

    ax_pr.set_title(f"Precision-Recall ({title_suffix})")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_xlim(0, 1.02)
    ax_pr.set_ylim(0, 1.02)
    ax_pr.grid(alpha=0.3)
    ax_pr.legend(fontsize=8, loc="best")

    ax_cal.set_title(f"Калибровочная кривая, 5 бинов ({title_suffix})")
    ax_cal.set_xlabel("Средняя предсказанная вероятность")
    ax_cal.set_ylabel("Фактическая доля класса 1")
    ax_cal.set_xlim(0, 1.02)
    ax_cal.set_ylim(0, 1.02)
    ax_cal.grid(alpha=0.3)
    ax_cal.legend(fontsize=8, loc="best")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_ebm_global(ebm_estimator: Any, out_path: Path) -> None:
    pipe = unwrap_pipeline(ebm_estimator)
    ebm = pipe.named_steps["model"]
    glob = ebm.explain_global()
    summary = glob.data()
    # Plot univariate terms (exclude 2D interaction surfaces from 1D grid)
    uni_indices = [
        i for i, feat_idx in enumerate(ebm.term_features_) if len(feat_idx) == 1
    ]
    n_terms = len(uni_indices)
    ncols = 4
    nrows = math.ceil(n_terms / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3.2 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    for plot_i, term_i in enumerate(uni_indices):
        ax = axes_flat[plot_i]
        d = glob.data(term_i)
        name = summary["names"][term_i]
        scores = np.asarray(d["scores"], dtype=float)
        if len(scores) == 0:
            ax.set_title(name, fontsize=9)
            ax.text(0.5, 0.5, "нет данных", ha="center", va="center", transform=ax.transAxes)
            continue
        if d.get("type") == "univariate" and isinstance(d["names"][0], (int, float, np.number)):
            edges = np.asarray(d["names"], dtype=float)
            # edges has len(scores) + 1 bin boundaries
            if len(edges) == len(scores) + 1:
                x_vals = 0.5 * (edges[:-1] + edges[1:])
            else:
                x_vals = edges[: len(scores)]
            ax.step(x_vals, scores, where="mid", color="#1f77b4", linewidth=1.8)
            ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
        else:
            cats = [str(c) for c in d["names"][: len(scores)]]
            ax.bar(range(len(cats)), scores, color="#2ca02c", alpha=0.8)
            ax.set_xticks(range(len(cats)))
            ax.set_xticklabels(cats, rotation=30, ha="right", fontsize=7)
            ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
        ax.set_title(name, fontsize=9)
        ax.set_ylabel("Δ log-odds", fontsize=7)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25)

    for j in range(n_terms, len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle("EBM: глобальный вклад признаков в логарифм шансов коррозии НКТ", fontsize=12, y=1.01)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_catboost_shap(
    cb_estimator: Any,
    X_eval: pd.DataFrame,
    summary_path: Path,
    dependence_path: Path,
) -> None:
    pipe = unwrap_pipeline(cb_estimator)
    X_feat = pipe.named_steps["features"].transform(X_eval)
    model = pipe.named_steps["model"]
    if isinstance(model, SeedBaggedCatBoost):
        shap_vals = model.get_shap_values(X_feat)[:, :-1]
    else:
        pool = Pool(X_feat, cat_features=list(CATEGORIES))
        shap_vals = np.asarray(model.get_feature_importance(pool, type="ShapValues"), dtype=float)[:, :-1]
    feat_names = list(X_feat.columns)

    # 1. Summary plot: mean |SHAP| + signed dispersion colored by percentile rank
    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    order = np.argsort(mean_abs)
    top_order = order[-min(18, len(order)):]

    fig, (ax_bar, ax_bee) = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
    y_pos = np.arange(len(top_order))
    ax_bar.barh(y_pos, mean_abs[top_order], color="#1f77b4", alpha=0.85)
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels([feat_names[i] for i in top_order], fontsize=8)
    ax_bar.set_xlabel("Среднее |SHAP| (log-odds)")
    ax_bar.set_title("CatBoost: глобальная важность (SHAP)")
    ax_bar.grid(axis="x", alpha=0.3)

    rng = np.random.default_rng(42)
    for row_y, col_i in enumerate(top_order):
        sv = shap_vals[:, col_i]
        jitter = rng.uniform(-0.22, 0.22, size=len(sv))
        col_name = feat_names[col_i]
        if col_name in CATEGORIES:
            ax_bee.scatter(sv, row_y + jitter, s=12, alpha=0.6, color="#7f7f7f")
        else:
            vals = pd.to_numeric(X_feat[col_name], errors="coerce").rank(pct=True).fillna(0.5).to_numpy()
            sc = ax_bee.scatter(sv, row_y + jitter, c=vals, cmap="coolwarm", s=12, alpha=0.75, vmin=0, vmax=1)
    ax_bee.axvline(0.0, color="gray", linestyle="--", linewidth=0.9)
    ax_bee.set_xlabel("SHAP вклад в log-odds")
    ax_bee.set_title("Распределение SHAP (цвет = ранг признака)")
    ax_bee.grid(axis="x", alpha=0.3)
    cbar = fig.colorbar(sc, ax=ax_bee, pad=0.02)
    cbar.set_label("Квантиль признака", fontsize=8)

    fig.tight_layout()
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(summary_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Dependence plots for 4 core physical variables
    dep_features = [WATER_CUT, WATER_FLOW, PH, CL]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    wc_vals = X_feat[WATER_CUT].to_numpy(dtype=float)
    for ax, col in zip(axes.ravel(), dep_features):
        col_i = feat_names.index(col)
        x = X_feat[col].to_numpy(dtype=float)
        sv = shap_vals[:, col_i]
        sc_d = ax.scatter(x, sv, c=wc_vals, cmap="viridis", s=18, alpha=0.75)
        ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.9)
        ax.set_xlabel(col, fontsize=9)
        ax.set_ylabel("SHAP (log-odds)", fontsize=9)
        ax.set_title(f"SHAP dependence: {col}", fontsize=10)
        if col in (WATER_FLOW, CL):
            ax.set_xscale("symlog", linthresh=10.0)
            ax.set_xlim(left=0)
        ax.grid(alpha=0.3)
        cbar_d = fig.colorbar(sc_d, ax=ax, pad=0.02)
        cbar_d.set_label("WC, %", fontsize=8)
    fig.tight_layout()
    fig.savefig(dependence_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _render_report(metrics: dict[str, Any], out_path: Path) -> None:
    """Generate clean, honest Markdown experiment report (TZ 10 DoD #4)."""
    lines: list[str] = []
    w = lines.append

    ver = metrics["config"].get("version", "v1")
    w(f"# Отчёт по ML-модели классификации выявления коррозии НКТ ({ver})\n")
    w(f"- **Seed:** `{metrics['config']['random_seed']}` | **Python:** `{metrics['environment']['python_version']}`")
    w(f"- **Выбранная финальная модель:** `{metrics['winner']['label']}` (`feature_set={metrics['winner']['feature_set']}`, калибровка Platt: `{'да' if metrics['winner']['calibrated'] else 'нет'}`)")
    w(
        f"- **Рабочий порог доп. обследования ({metrics['winner']['primary_threshold_mode']}):** `t = {metrics['winner']['threshold']:.4f}` | "
        f"**Порог красной зоны ({metrics['winner'].get('red_threshold_mode', 'top_25')}):** `t_red = {metrics['winner'].get('red_threshold', metrics['winner']['threshold']):.4f}`\n"
    )

    # 1. Level 1 + Level 2 comparison table (F0 & F1 across all 4 families)
    w("## 1. Сравнительная таблица 4 семейств моделей (F0 и F1): внутренняя CV 5×5, LOGO и Validation\n")
    w("| Модель | Набор | CV AP (mean±std) | CV ROC-AUC | CV Brier | LOGO C02_276 AP (AUC) | LOGO C02_557 AP (AUC) | Val AP [95% ДИ] | Val ROC-AUC | Val Brier [95% ДИ] |")
    w("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")

    for row in metrics["comparison_summary"]:
        val = row.get("val") or {}
        val_ci = row.get("val_ci") or {}
        l276 = row.get("logo", {}).get("C02_276", {})
        l557 = row.get("logo", {}).get("C02_557", {})
        val_ap_str = f"{_fmt(val.get('ap'))} {_fmt_ci(val_ci.get('ap_ci95'))}" if val else "—"
        val_auc_str = _fmt(val.get("roc_auc")) if val else "—"
        val_brier_str = f"{_fmt(val.get('brier'))} {_fmt_ci(val_ci.get('brier_ci95'))}" if val else "—"
        w(
            f"| {row['label']} | {row['feature_set']} | "
            f"{_fmt(row['cv_ap_mean'])} ± {_fmt(row['cv_ap_std'])} | "
            f"{_fmt(row['cv_roc_auc_mean'])} | {_fmt(row['cv_brier_mean'])} | "
            f"{_fmt(l276.get('ap'))} ({_fmt(l276.get('roc_auc'))}) | "
            f"{_fmt(l557.get('ap'))} ({_fmt(l557.get('roc_auc'))}) | "
            f"{val_ap_str} | {val_auc_str} | {val_brier_str} |"
        )
    w("")

    # 1b. Structural ablations (TZ 5.1)
    w("### 1.1. Обязательные структурные проверки (сплайны, взаимодействия EBM, монотонность CatBoost)\n")
    w("| Эксперимент | Вариант | CV AP | CV ROC-AUC | CV Brier | LOGO C02_276 AP | LOGO C02_557 AP |")
    w("|---|---|---:|---:|---:|---:|---:|")
    for exp_name, pair in metrics["level1"]["variant_comparisons"].items():
        for v_label, rec in pair.items():
            if not rec:
                continue
            w(
                f"| {exp_name} | {v_label} | {_fmt(rec['cv_ap_mean'])} | {_fmt(rec['cv_roc_auc_mean'])} | "
                f"{_fmt(rec['cv_brier_mean'])} | {_fmt(rec.get('logo_C02_276_ap'))} | {_fmt(rec.get('logo_C02_557_ap'))} |"
            )
    w("")

    # 1c. F1 ablation summary
    w("### 1.2. Абляция Physics-Guided признаков (F1)\n")
    w("| Семейство | Признак F1 | CV AP | Δ CV AP vs F0 | LOGO mean AP | Δ LOGO AP | Включён |")
    w("|---|---|---:|---:|---:|---:|---|")
    for rec in metrics["level1"]["f1_ablation"]:
        w(
            f"| {rec['family']} | `{rec['feature']}` | {_fmt(rec['cv_ap_mean'], 4)} | "
            f"{rec['delta_cv_ap']:+.4f} | {_fmt(rec['logo_mean_ap'], 4)} | "
            f"{rec['delta_logo_ap']:+.4f} | {'да' if rec['kept'] else 'нет'} |"
        )
    w("")

    # 2. Validation calibration, winner selection & operating points
    w("## 2. Валидация, калибровка и таблица рабочих точек (`validation.csv`, N=159, pos=43)\n")
    w("| Финалист | Сырой Val Brier | OOF-Platt Val Brier | Применена калибровка | Val AP | Val ROC-AUC | ΔAP vs Dummy [95% ДИ] | ΔBrier vs Dummy [95% ДИ] | Rounding ΔAP |")
    w("|---|---:|---:|---|---:|---:|---:|---:|---:|")
    for fam, info in metrics["level2"]["finalists"].items():
        ci = info["ci95"]
        ra = info["rounding_audit"]
        w(
            f"| {info['label']} | {_fmt(info['raw_val']['brier'], 4)} | {_fmt(info['cal_val']['brier'], 4)} | "
            f"{'Platt' if info['calibrated'] else 'нет'} | {_fmt(info['chosen_val']['ap'], 4)} | "
            f"{_fmt(info['chosen_val']['roc_auc'], 4)} | {_fmt_ci(ci.get('delta_ap_vs_dummy_ci95'))} | "
            f"{_fmt_ci(ci.get('delta_brier_vs_dummy_ci95'))} | {ra['delta_ap']:+.4f} ({'OK' if ra['passed'] else 'FAIL'}) |"
        )
    w("")
    w("![PR и калибровка на validation](plots/calibration_pr_val.png)\n")

    w("### 2.1. Рабочие точки победителя на `validation.csv`\n")
    w("| Режим | Порог `t` | K / Предсказано `1` | TP | FP | Precision | Recall | Specificity | NPV | F1 / Lift |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for mode, pt in metrics["winner"]["operating_points"].items():
        if mode.startswith("top_"):
            w(
                f"| `{mode}` | {_fmt(pt['threshold'], 4)} | {pt['k']} ({pt['frac']*100:.0f}%) | "
                f"{pt['tp']} | {pt['fp']} | {_fmt(pt['precision'])} | {_fmt(pt['recall'])} | — | — | Lift={_fmt(pt.get('lift'), 2)} |"
            )
        else:
            w(
                f"| `{mode}` | {_fmt(pt['threshold'], 4)} | {pt['predicted_pos']} ({pt['predicted_rate']*100:.1f}%) | "
                f"{pt['tp']} | {pt['fp']} | {_fmt(pt['precision'])} | {_fmt(pt['recall'])} | "
                f"{_fmt(pt.get('specificity'))} | {_fmt(pt.get('npv'))} | F1={_fmt(pt['f1'])} / F2={_fmt(pt.get('f2'))} |"
            )
    w("")

    if metrics["level2"].get("winner_fold_summary"):
        w("### 2.1b. Пофолдовые метрики победителя (`StratifiedGroupKFold`, 5 фолдов, `train.csv`)\n")
        w("| Фолд | Скважин | Строк | `y=1` | TP | FP | FN | TN | F1 | Recall | Precision | Specificity | NPV | F2 | PR-AUC |")
        w("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for fr in metrics["level2"]["winner_fold_summary"]:
            w(
                f"| {fr['fold']} | {fr['n_wells']} | {fr['n_rows']} | {fr['n_pos']} | "
                f"{fr['tp']} | {fr['fp']} | {fr['fn']} | {fr['tn']} | "
                f"{_fmt(fr['f1'])} | {_fmt(fr['recall'])} | {_fmt(fr['precision'])} | "
                f"{_fmt(fr.get('specificity'))} | {_fmt(fr.get('npv'))} | {_fmt(fr.get('f2'))} | {_fmt(fr.get('ap'))} |"
            )
        w("")

    if metrics["level2"].get("winner_risk_zones"):
        w("### 2.2. Светофор зон риска на `validation.csv`\n")
        w("| Зона риска | Скважин (% фонда) | Факт. коррозия | Доля коррозии в зоне | Доля от всех аварий |")
        w("|---|---:|---:|---:|---:|")
        for z in metrics["level2"]["winner_risk_zones"]:
            w(
                f"| {z['description']} | {z['n_rows']} ({z['share_of_fund']*100:.1f}%) | "
                f"{z['n_pos']} | {_fmt(z['corrosion_rate'])} | {z['share_of_all_corrosion']*100:.1f}% |"
            )
        w("")

    # 3. Validation segment report & Rounding audit
    w("## 3. Сегментный разрез и аудит округления на `validation.csv`\n")
    w("| Сегмент | Строк | Положит. | Доля `y=1` | Средн. `p` | AP | ROC-AUC | Brier | Доля ≥ `t` | FP | FN |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for seg in metrics["level2"]["winner_segments"]:
        w(
            f"| {seg['segment']} | {seg['n_rows']} | {seg['n_pos']} | {_fmt(seg['base_rate'])} | "
            f"{_fmt(seg['mean_prob'])} | {_fmt(seg['ap'])} | {_fmt(seg['roc_auc'])} | {_fmt(seg['brier'])} | "
            f"{_fmt(seg['share_above_threshold'])} | {seg.get('fp', 0)} | {seg.get('fn', 0)} |"
        )
    w("")
    ra_val = metrics["level2"]["winner_rounding_audit"]
    w(
        f"**Rounding Audit (validation):** AP `{_fmt(ra_val['original']['ap'], 4)}` → `{_fmt(ra_val['rounded']['ap'], 4)}` "
        f"(ΔAP = `{ra_val['delta_ap']:+.4f}`, ΔROC-AUC = `{ra_val['delta_roc_auc']:+.4f}`, ΔBrier = `{ra_val['delta_brier']:+.4f}`, "
        f"max |Δp| = `{ra_val['max_prob_abs_diff']:.4f}`) — **{'ПРОЙДЕН' if ra_val['passed'] else 'НЕ ПРОЙДЕН'}**.\n"
    )

    # 4. Engineering interpretability & Error Analysis (TZ 7.2 Test 4)
    w("## 4. Инженерная интерпретируемость и разбор ошибок на `validation.csv`\n")
    w("![Глобальные кривые EBM](plots/ebm_global.png)\n")
    w("![CatBoost SHAP summary](plots/catboost_shap_summary.png)\n")
    w("![CatBoost SHAP dependence](plots/catboost_shap_dependence.png)\n")

    for err_key, err_title in (("top_fp", "Топ-5 крупнейших ложных срабатываний (FP)"), ("top_fn", "Топ-5 крупнейших пропусков коррозии (FN)")):
        w(f"### {err_title}\n")
        w("| Скважина | ДО | Месторождение | `p` | WC, % | Q_ж | Q_в | pH | Cl⁻ | T, °C | ЭЦН / D | Топ-3 вклада |")
        w("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|")
        for r in metrics["level2"]["error_analysis"][err_key]:
            w(
                f"| `{r['Cкважина']}` | {r['ДО']} | {r['Месторождение']} | {r['prob_corrosion']:.3f} | "
                f"{r['WC_%']:.1f} | {r['Q_liq']:.1f} | {r['Q_water']:.1f} | {r['pH']:.2f} | "
                f"{r['Cl_mg_l']:.0f} | {r['Temp_C']:.0f} | {r['ESP_mode']} / {r['Tubing_mm']} | {r['top_features_explanation']} |"
            )
        w("")

    # 5. Level 3 Closed Final Test (if evaluated)
    if "level3_test" in metrics:
        t3 = metrics["level3_test"]
        p_main = t3["primary_train_only"]
        w("## 5. Однократная закрытая финальная оценка на `test.csv` (N=159, pos=44)\n")
        w(
            f"- **Основной вариант (обучение только на `train.csv`, порог `t = {p_main['threshold']:.4f}` с `validation.csv`):**\n"
            f"  - **AP:** `{_fmt(p_main['prob_metrics']['ap'], 4)}` (95% кластерный бутстрэп-ДИ `{_fmt_ci(p_main['ci95']['ap_ci95'])}`, "
            f"Dummy AP = `{_fmt(t3['dummy_test']['ap'], 4)}`, ΔAP 95% ДИ `{_fmt_ci(p_main['ci95'].get('delta_ap_vs_dummy_ci95'))}`)\n"
            f"  - **ROC-AUC:** `{_fmt(p_main['prob_metrics']['roc_auc'], 4)}` (95% ДИ `{_fmt_ci(p_main['ci95']['roc_auc_ci95'])}`)\n"
            f"  - **Brier Score:** `{_fmt(p_main['prob_metrics']['brier'], 4)}` (95% ДИ `{_fmt_ci(p_main['ci95']['brier_ci95'])}`, "
            f"Dummy Brier = `{_fmt(t3['dummy_test']['brier'], 4)}`, ΔBrier 95% ДИ `{_fmt_ci(p_main['ci95'].get('delta_brier_vs_dummy_ci95'))}`)\n"
            f"  - **LogLoss:** `{_fmt(p_main['prob_metrics']['log_loss'], 4)}`\n"
        )
        tm = p_main["threshold_metrics"]
        tk25 = p_main["topk"]["top_25"]
        w(
            f"  - **На рабочем пороге (`{metrics['winner']['primary_threshold_mode']}`, `t = {p_main['threshold']:.4f}`):** "
            f"TP={tm['tp']}, FP={tm['fp']}, FN={tm['fn']}, TN={tm['tn']}, "
            f"Precision=`{_fmt(tm['precision'])}`, Recall=`{_fmt(tm['recall'])}`, F1=`{_fmt(tm['f1'])}`, "
            f"Specificity=`{_fmt(tm.get('specificity'))}`, NPV=`{_fmt(tm.get('npv'))}`, F2=`{_fmt(tm.get('f2'))}`\n"
            f"  - **Бюджет инспекций Top-25% (K={tk25['k']}):** "
            f"Recall@Top-25%=`{_fmt(tk25['recall'])}`, Precision@Top-25%=`{_fmt(tk25['precision'])}`, Lift@Top-25%=`{_fmt(tk25['lift'], 2)}`\n"
        )

        w("### 5.1. Таблица рабочих режимов на `test.csv`\n")
        w("| Режим | Порог / K | TP | FP | FN | Precision | Recall | Specificity | NPV | F1 / Lift |")
        w("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        n_pos_test = int(p_main["prob_metrics"]["n_pos"])
        for mode, tk in p_main["topk"].items():
            w(
                f"| `{mode}` | K={tk['k']} ({tk['frac']*100:.0f}%) | {tk['tp']} | {tk['fp']} | {n_pos_test - tk['tp']} | "
                f"{_fmt(tk['precision'])} | {_fmt(tk['recall'])} | — | — | Lift={_fmt(tk['lift'], 2)} |"
            )
        for mode, m_op in p_main["operating_points_test"].items():
            w(
                f"| `{mode}` | t={m_op['threshold']:.4f} | {m_op['tp']} | {m_op['fp']} | {m_op['fn']} | "
                f"{_fmt(m_op['precision'])} | {_fmt(m_op['recall'])} | {_fmt(m_op.get('specificity'))} | "
                f"{_fmt(m_op.get('npv'))} | F1={_fmt(m_op['f1'])} / F2={_fmt(m_op.get('f2'))} |"
            )
        w("")

        if p_main.get("risk_zones"):
            w("### 5.1b. Светофор зон риска на `test.csv`\n")
            w("| Зона риска | Скважин (% фонда) | Факт. коррозия | Доля коррозии в зоне | Доля от всех аварий |")
            w("|---|---:|---:|---:|---:|")
            for z in p_main["risk_zones"]:
                w(
                    f"| {z['description']} | {z['n_rows']} ({z['share_of_fund']*100:.1f}%) | "
                    f"{z['n_pos']} | {_fmt(z['corrosion_rate'])} | {z['share_of_all_corrosion']*100:.1f}% |"
                )
            w("")

        w("### 5.2. Сегментный разрез на `test.csv`\n")
        w("| Сегмент | Строк | Положит. | Доля `y=1` | Средн. `p` | AP | ROC-AUC | Brier | Доля ≥ `t` | FP | FN |")
        w("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for seg in p_main["segments"]:
            w(
                f"| {seg['segment']} | {seg['n_rows']} | {seg['n_pos']} | {_fmt(seg['base_rate'])} | "
                f"{_fmt(seg['mean_prob'])} | {_fmt(seg['ap'])} | {_fmt(seg['roc_auc'])} | {_fmt(seg['brier'])} | "
                f"{_fmt(seg['share_above_threshold'])} | {seg.get('fp', 0)} | {seg.get('fn', 0)} |"
            )
        w("")

        ra_te = p_main["rounding_audit"]
        w(
            f"**Rounding Audit (`test.csv`):** AP `{_fmt(ra_te['original']['ap'], 4)}` → `{_fmt(ra_te['rounded']['ap'], 4)}` "
            f"(ΔAP = `{ra_te['delta_ap']:+.4f}`, ΔROC-AUC = `{ra_te['delta_roc_auc']:+.4f}`, ΔBrier = `{ra_te['delta_brier']:+.4f}`, "
            f"max |Δp| = `{ra_te['max_prob_abs_diff']:.4f}`) — **{'ПРОЙДЕН' if ra_te['passed'] else 'НЕ ПРОЙДЕН'}**.\n"
        )

        if "reference_train_plus_val" in t3:
            ref = t3["reference_train_plus_val"]
            w(
                f"**Справочный вариант (дообучение той же конфигурации на `train + validation`, N=900, перенос порога с `validation`):** "
                f"AP = `{_fmt(ref['prob_metrics']['ap'], 4)}` (`{_fmt_ci(ref['ci95']['ap_ci95'])}`), "
                f"ROC-AUC = `{_fmt(ref['prob_metrics']['roc_auc'], 4)}`, "
                f"Brier = `{_fmt(ref['prob_metrics']['brier'], 4)}`, "
                f"Recall@Top-25% = `{_fmt(ref['topk']['top_25']['recall'])}`.\n"
            )
        w("![PR и калибровка на test](plots/calibration_pr_test.png)\n")

    # 6. Applicability limitations & Reproducibility (TZ 1.2 & DoD #4)
    w("## 6. Ограничения области применимости и воспроизводимость\n")
    w("1. **Отсутствие календарных дат:** в данных нет дат замеров, монтажа НКТ и отказов; модель оценивает ретроспективное сходство с аварийными записями (текущий риск выявления), а не календарный срок до отказа (например, «отказ за 90 дней»).")
    w("2. **Смещённость метки `0` и одноклассовых ДО:** все нули в исходной выгрузке имеют низкую достоверность диагностики (не гарантируют физическое отсутствие коррозии); ДО `C01_391` и `C01_075` содержат только положительные записи, а `C02_317` — только нули, поэтому общая `AP` выше внутриплощадочной и должна читаться вместе с сегментным разрезом `C02_276`.")
    w("3. **Пределы переноса на новые месторождения (LOGO):** качество на полностью удержанных месторождениях (`C02_276`, `C02_557`) существенно ниже внутрифондового CV, в том числе из-за константного `CO2 = 100 мг/л` на `C02_276` и отсутствия сведений об ингибировании на `C02_557` / `C01_365`.")
    w("4. **Границы текущей задачи:** регрессия скорости коррозии в мм/год и анализ выживаемости вынесены за рамки данного ТЗ.")
    w("\n### SHA-256 контрольные суммы использованных файлов\n")
    for path_key, digest in metrics["data_hashes"].items():
        w(f"- `{path_key}`: `{digest}`")
    w("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def run_train_and_validate(config_path: Path, output_dir: Path, n_jobs: int = -1) -> dict[str, Any]:
    """Execute Level 1 (CV + LOGO on train.csv) and Level 2 (validation.csv) WITHOUT accessing test.csv."""
    config = json.loads(config_path.read_text(encoding="utf-8"))
    data_dir = Path(config.get("data_dir", "data"))
    if not data_dir.is_absolute():
        data_dir = ROOT / data_dir
    seed = int(config["random_seed"])
    boot_iters = int(config.get("bootstrap_iters", 4000))
    boot_seed = int(config.get("bootstrap_seed", 42))

    # Load STRICTLY train and validation (never touch test.csv here!).
    X_train, y_train, groups_train = load_classification_split("train", data_dir)
    meta_train = load_splits_meta("train", data_dir)
    X_val, y_val, groups_val = load_classification_split("validation", data_dir)
    meta_val = load_splits_meta("validation", data_dir)

    assert not (set(groups_train) & set(groups_val)), "Well overlap between train and validation!"

    level1 = _run_level1_selection(config, X_train, y_train, groups_train, meta_train, n_jobs=n_jobs)

    # Fit Dummy baseline on full train.csv
    dummy_est = build_model_from_spec("dummy", {}, None, random_seed=seed).fit(X_train, y_train)
    dummy_val_probs = positive_proba(dummy_est, X_val)
    dummy_val_metrics = compute_prob_metrics(y_val, dummy_val_probs)
    dummy_val_ci = cluster_bootstrap_ci(y_val, dummy_val_probs, groups_val, n_iters=boot_iters, seed=boot_seed)

    # Level 2: Fit frozen base finalists on full train.csv, check OOF Platt calibration, evaluate on validation.csv
    print("[Level 2] Fitting frozen base finalists on full train.csv and evaluating on validation.csv...", flush=True)
    fitted_finalists: dict[str, Any] = {}
    oof_finalists_cal_or_raw: dict[str, np.ndarray] = {}
    oof_stack_cal_or_raw: dict[str, np.ndarray] = {}
    val_probs_finalists: dict[str, np.ndarray] = {}
    level2_finalists: dict[str, dict[str, Any]] = {}
    cv_seeds_tuple = tuple(int(s) for s in config["cv_seeds"])
    n_splits_cfg = int(config["cv_splits"])
    recall_floor_cfg = float(config.get("recall_floor", 0.78))

    def _apply_cal_stack(stack: np.ndarray, cal_model: PlattCalibratedModel, enabled: bool) -> np.ndarray:
        arr = np.asarray(stack, dtype=float)
        if enabled and cal_model.calibrator is not None:
            return np.vstack(
                [
                    np.clip(
                        cal_model.calibrator.predict_proba(
                            np.log(np.clip(arr[r], 1e-6, 1.0 - 1e-6) / (1.0 - np.clip(arr[r], 1e-6, 1.0 - 1e-6))).reshape(-1, 1)
                        )[:, 1],
                        0.0,
                        1.0,
                    )
                    for r in range(arr.shape[0])
                ]
            )
        return arr

    base_order = ["logreg", "ebm", "catboost", *level1.get("extra_families", [])]
    for family in base_order:
        rec = level1["finalists"][family]
        f1_feats = tuple(rec["f1_features"]) or None
        raw_est = build_model_from_spec(rec["family"], rec["params"], f1_feats, random_seed=seed).fit(X_train, y_train)
        cal_est = PlattCalibratedModel.fit_from_oof(raw_est, rec["oof_probs"], y_train)

        p_raw = positive_proba(raw_est, X_val)
        p_cal = positive_proba(cal_est, X_val)
        m_raw = compute_prob_metrics(y_val, p_raw)
        m_cal = compute_prob_metrics(y_val, p_cal)

        # Prefer Platt calibration only when it improves validation Brier (strictly monotonic -> AP unchanged).
        use_cal = bool(m_cal["brier"] < m_raw["brier"] - 1e-4 or rec["params"].get("class_weight") == "balanced")
        chosen_est = cal_est if use_cal else raw_est
        chosen_p = p_cal if use_cal else p_raw
        chosen_m = m_cal if use_cal else m_raw

        # Compute leak-free OOF probabilities on the exact same probability scale as chosen_est
        oof_stack_scaled = _apply_cal_stack(rec["oof_stack"], cal_est, use_cal)
        oof_scaled = oof_stack_scaled.mean(axis=0)
        oof_finalists_cal_or_raw[family] = oof_scaled
        oof_stack_cal_or_raw[family] = oof_stack_scaled
        t_oof_f1 = select_oof_best_f1_threshold(y_train, oof_scaled)
        t_oof_mf1 = select_mean_fold_f1_threshold(
            y_train,
            groups_train,
            oof_stack_scaled,
            cv_seeds=cv_seeds_tuple,
            n_splits=n_splits_cfg,
            recall_floor=recall_floor_cfg,
        )

        ci = cluster_bootstrap_ci(
            y_val, chosen_p, groups_val, n_iters=boot_iters, seed=boot_seed, baseline_probs=dummy_val_probs
        )
        ops = select_operating_points(
            y_val,
            chosen_p,
            budget_fractions=tuple(config["budget_fractions"]),
            recall_targets=tuple(config["recall_targets"]),
            oof_f1_threshold=t_oof_f1,
            oof_mean_fold_f1_threshold=t_oof_mf1,
        )
        t_primary = ops[config["primary_threshold_mode"]]["threshold"]
        red_mode = config.get("red_threshold_mode", "top_25")
        t_red = ops[red_mode]["threshold"]
        ra = run_rounding_audit(
            chosen_est, X_val, y_val, t_primary, max_drop=float(config.get("rounding_audit_max_drop", 0.05))
        )
        segs = compute_segment_report(y_val, chosen_p, meta_val, t_primary)
        zones = compute_risk_zone_summary(y_val, chosen_p, t_primary, t_red)
        cv_f1_mean = float(
            np.mean([compute_threshold_metrics(y_train, oof_stack_scaled[r], t_primary)["f1"] for r in range(oof_stack_scaled.shape[0])])
        )
        val_f1_primary = float(ops[config["primary_threshold_mode"]]["f1"])

        bag_suffix = f", {rec['params']['n_seeds']}x bag" if rec["params"].get("n_seeds", 1) > 1 else ""
        label = f"{family} ({rec['feature_set']}{bag_suffix})"
        fitted_finalists[family] = chosen_est
        val_probs_finalists[label] = chosen_p
        level2_finalists[family] = {
            "label": label,
            "family": rec["family"],
            "feature_set": rec["feature_set"],
            "f1_features": rec["f1_features"],
            "params": rec["params"],
            "calibrated": use_cal,
            "cv_ap_mean": rec["cv_ap_mean"],
            "cv_ap_std": rec["cv_ap_std"],
            "cv_f1_mean": cv_f1_mean,
            "cv_roc_auc_mean": rec["cv_roc_auc_mean"],
            "cv_brier_mean": rec["cv_brier_mean"],
            "logo": rec["logo"],
            "raw_val": m_raw,
            "cal_val": m_cal,
            "chosen_val": chosen_m,
            "ci95": ci,
            "operating_points": ops,
            "primary_threshold": t_primary,
            "red_threshold": t_red,
            "rounding_audit": ra,
            "segments": segs,
            "risk_zones": zones,
            "selection_score": float(0.25 * rec["cv_ap_mean"] + 0.25 * chosen_m["ap"] + 0.25 * cv_f1_mean + 0.25 * val_f1_primary),
        }

    # Evaluate Soft Voting ensembles on validation.csv using already-fitted base finalists (prefit=True)
    for ens_key, ens_rec in level1.get("ensembles", {}).items():
        norm_w = ens_rec["weights"]
        members_prefit = [(m, fitted_finalists[m], norm_w[m]) for m in norm_w]
        ens_est = SoftVotingEnsemble(members=members_prefit, prefit=True)
        oof_ens_stack = sum(norm_w[m] * oof_stack_cal_or_raw[m] for m in norm_w)
        oof_ens = oof_ens_stack.mean(axis=0)
        cal_ens = PlattCalibratedModel.fit_from_oof(ens_est, oof_ens, y_train)

        p_raw = positive_proba(ens_est, X_val)
        p_cal = positive_proba(cal_ens, X_val)
        m_raw = compute_prob_metrics(y_val, p_raw)
        m_cal = compute_prob_metrics(y_val, p_cal)
        use_cal = bool(m_cal["brier"] < m_raw["brier"] - 1e-4)
        chosen_est = cal_ens if use_cal else ens_est
        chosen_p = p_cal if use_cal else p_raw
        chosen_m = m_cal if use_cal else m_raw

        oof_stack_scaled = _apply_cal_stack(oof_ens_stack, cal_ens, use_cal)
        oof_scaled = oof_stack_scaled.mean(axis=0)
        oof_stack_cal_or_raw[ens_key] = oof_stack_scaled
        t_oof_f1 = select_oof_best_f1_threshold(y_train, oof_scaled)
        t_oof_mf1 = select_mean_fold_f1_threshold(
            y_train,
            groups_train,
            oof_stack_scaled,
            cv_seeds=cv_seeds_tuple,
            n_splits=n_splits_cfg,
            recall_floor=recall_floor_cfg,
        )

        ci = cluster_bootstrap_ci(
            y_val, chosen_p, groups_val, n_iters=boot_iters, seed=boot_seed, baseline_probs=dummy_val_probs
        )
        ops = select_operating_points(
            y_val,
            chosen_p,
            budget_fractions=tuple(config["budget_fractions"]),
            recall_targets=tuple(config["recall_targets"]),
            oof_f1_threshold=t_oof_f1,
            oof_mean_fold_f1_threshold=t_oof_mf1,
        )
        t_primary = ops[config["primary_threshold_mode"]]["threshold"]
        red_mode = config.get("red_threshold_mode", "top_25")
        t_red = ops[red_mode]["threshold"]
        ra = run_rounding_audit(
            chosen_est, X_val, y_val, t_primary, max_drop=float(config.get("rounding_audit_max_drop", 0.05))
        )
        segs = compute_segment_report(y_val, chosen_p, meta_val, t_primary)
        zones = compute_risk_zone_summary(y_val, chosen_p, t_primary, t_red)
        cv_f1_mean = float(
            np.mean([compute_threshold_metrics(y_train, oof_stack_scaled[r], t_primary)["f1"] for r in range(oof_stack_scaled.shape[0])])
        )
        val_f1_primary = float(ops[config["primary_threshold_mode"]]["f1"])

        label = ens_rec["label"]
        fitted_finalists[ens_key] = chosen_est
        val_probs_finalists[label] = chosen_p
        # Persist calibrated flag per member so train+val refit matches exactly
        serializable_members = [
            {
                **ms,
                "calibrated": level2_finalists[ms["name"]]["calibrated"],
            }
            for ms in ens_rec["params"]["members"]
        ]
        level2_finalists[ens_key] = {
            "label": label,
            "family": "soft_voting",
            "key": ens_key,
            "feature_set": ens_rec["feature_set"],
            "f1_features": [],
            "params": {"members": serializable_members},
            "calibrated": use_cal,
            "cv_ap_mean": ens_rec["cv_ap_mean"],
            "cv_ap_std": ens_rec["cv_ap_std"],
            "cv_f1_mean": cv_f1_mean,
            "cv_roc_auc_mean": ens_rec["cv_roc_auc_mean"],
            "cv_brier_mean": ens_rec["cv_brier_mean"],
            "logo": ens_rec["logo"],
            "raw_val": m_raw,
            "cal_val": m_cal,
            "chosen_val": chosen_m,
            "ci95": ci,
            "operating_points": ops,
            "primary_threshold": t_primary,
            "red_threshold": t_red,
            "rounding_audit": ra,
            "segments": segs,
            "risk_zones": zones,
            "selection_score": float(0.25 * ens_rec["cv_ap_mean"] + 0.25 * chosen_m["ap"] + 0.25 * cv_f1_mean + 0.25 * val_f1_primary),
        }

    # Winner selection (TZ 6 Level 2.3): pass rounding audit, highest combined CV+Val AP, tie-break lower Brier
    passing = [(k, v) for k, v in level2_finalists.items() if v["rounding_audit"]["passed"]]
    pool_candidates = passing if passing else list(level2_finalists.items())
    pool_candidates.sort(key=lambda kv: (-kv[1]["selection_score"], kv[1]["chosen_val"]["brier"]))
    winner_key, winner_info = pool_candidates[0]
    winner_family = winner_info["family"]
    winner_est = fitted_finalists[winner_key]
    winner_threshold = float(winner_info["primary_threshold"])
    winner_red_threshold = float(winner_info["red_threshold"])
    winner_val_probs = positive_proba(winner_est, X_val)
    winner_fold_summary = compute_fold_summary(
        y_train,
        groups_train,
        oof_stack_cal_or_raw[winner_key][0],
        winner_threshold,
        seed=cv_seeds_tuple[0],
        n_splits=n_splits_cfg,
    )

    print(
        f"[Level 2] Selected winner: {winner_info['label']} "
        f"(CV AP={winner_info['cv_ap_mean']:.4f}, Val AP={winner_info['chosen_val']['ap']:.4f}, "
        f"Val Brier={winner_info['chosen_val']['brier']:.4f}, t={winner_threshold:.4f}, t_red={winner_red_threshold:.4f})",
        flush=True,
    )

    # Generate validation predictions CSV (TZ 8.3 + risk_zone)
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    val_pred_df = build_prediction_frame(
        X=X_val,
        wells=groups_val,
        estimator=winner_est,
        threshold=winner_threshold,
        red_threshold=winner_red_threshold,
        y_true=y_val,
        meta_df=meta_val,
    )
    val_pred_df.to_csv(output_dir / "val_predictions.csv", index=False, encoding="utf-8-sig")

    error_analysis = extract_top_errors(
        X=X_val,
        y_true=y_val,
        probs=winner_val_probs,
        meta_df=meta_val,
        wells=groups_val,
        explanations=val_pred_df["top_features_explanation"].tolist(),
        n=5,
    )

    # Generate mandatory plots (plot key families + winner so chart remains legible)
    plot_series: dict[str, np.ndarray] = {"Dummy (prior)": dummy_val_probs}
    for k_show in ("logreg", "ebm", "catboost", "rf", "xgboost", "tabpfn", winner_key):
        if k_show in level2_finalists:
            lbl = level2_finalists[k_show]["label"]
            plot_series[lbl] = val_probs_finalists[lbl]
    _plot_calibration_and_pr(
        y_val,
        plot_series,
        plots_dir / "calibration_pr_val.png",
        "Validation",
    )
    _plot_ebm_global(fitted_finalists["ebm"], plots_dir / "ebm_global.png")
    _plot_catboost_shap(
        fitted_finalists["catboost"],
        X_val,
        plots_dir / "catboost_shap_summary.png",
        plots_dir / "catboost_shap_dependence.png",
    )

    # Build comparison summary table covering ALL 4 families for both F0 and F1 (DoD #4)
    comparison_summary: list[dict[str, Any]] = [
        {
            "label": "Dummy (prior)",
            "family": "dummy",
            "feature_set": "F0",
            "cv_ap_mean": level1["dummy"]["cv_ap_mean"],
            "cv_ap_std": level1["dummy"]["cv_ap_std"],
            "cv_roc_auc_mean": level1["dummy"]["cv_roc_auc_mean"],
            "cv_brier_mean": level1["dummy"]["cv_brier_mean"],
            "logo": level1["dummy"]["logo"],
            "val": dummy_val_metrics,
            "val_ci": dummy_val_ci,
        }
    ]
    for fam in ("logreg", "ebm", "catboost"):
        f0_rec = level1["best_f0"][fam]
        f1_rec = level1["f1_selected"].get(fam, level1["f1_all"][fam])
        fin_info = level2_finalists[fam]
        for tag, rec in (("F0", f0_rec), (f1_rec["feature_set"], f1_rec)):
            is_finalist_set = rec["feature_set"] == fin_info["feature_set"]
            comparison_summary.append(
                {
                    "label": f"{fam} ({tag})" + (" ★" if fam == winner_key and is_finalist_set else ""),
                    "family": fam,
                    "feature_set": tag,
                    "cv_ap_mean": rec["cv_ap_mean"],
                    "cv_ap_std": rec["cv_ap_std"],
                    "cv_roc_auc_mean": rec["cv_roc_auc_mean"],
                    "cv_brier_mean": rec["cv_brier_mean"],
                    "logo": rec["logo"],
                    "val": fin_info["chosen_val"] if is_finalist_set else None,
                    "val_ci": fin_info["ci95"] if is_finalist_set else None,
                }
            )
    for fam in level1.get("extra_families", []):
        fin_info = level2_finalists[fam]
        comparison_summary.append(
            {
                "label": fin_info["label"] + (" ★" if fam == winner_key else ""),
                "family": fam,
                "feature_set": fin_info["feature_set"],
                "cv_ap_mean": fin_info["cv_ap_mean"],
                "cv_ap_std": fin_info["cv_ap_std"],
                "cv_roc_auc_mean": fin_info["cv_roc_auc_mean"],
                "cv_brier_mean": fin_info["cv_brier_mean"],
                "logo": fin_info["logo"],
                "val": fin_info["chosen_val"],
                "val_ci": fin_info["ci95"],
            }
        )
    for ens_key in level1.get("ensembles", {}):
        fin_info = level2_finalists[ens_key]
        comparison_summary.append(
            {
                "label": fin_info["label"] + (" ★" if ens_key == winner_key else ""),
                "family": "soft_voting",
                "feature_set": fin_info["feature_set"],
                "cv_ap_mean": fin_info["cv_ap_mean"],
                "cv_ap_std": fin_info["cv_ap_std"],
                "cv_roc_auc_mean": fin_info["cv_roc_auc_mean"],
                "cv_brier_mean": fin_info["cv_brier_mean"],
                "logo": fin_info["logo"],
                "val": fin_info["chosen_val"],
                "val_ci": fin_info["ci95"],
            }
        )

    # Save cv_results.csv
    level1["cv_table"].to_csv(output_dir / "cv_results.csv", index=False, encoding="utf-8-sig")

    # Save frozen model.joblib artifact (TZ 8.1)
    artifact_payload = {
        "estimator": winner_est,
        "dummy_estimator": dummy_est,
        "threshold": winner_threshold,
        "red_threshold": winner_red_threshold,
        "primary_threshold_mode": config["primary_threshold_mode"],
        "red_threshold_mode": config.get("red_threshold_mode", "top_25"),
        "operating_points": winner_info["operating_points"],
        "winner_spec": {
            "family": winner_family,
            "feature_set": winner_info["feature_set"],
            "f1_features": winner_info["f1_features"],
            "params": winner_info["params"],
            "calibrated": winner_info["calibrated"],
            "random_seed": seed,
            "label": winner_info["label"],
        },
        "schema_features": list(FEATURES),
        "schema_categories": list(CATEGORIES),
        "config": config,
    }
    joblib.dump(artifact_payload, output_dir / "model.joblib")

    metrics_payload = _json_safe(
        {
            "environment": {
                "python_version": platform.python_version(),
                "platform": platform.platform(),
                "packages": _installed_packages(),
            },
            "config": config,
            "data_hashes": compute_data_hashes(data_dir, parts=("train", "validation")),
            "winner": {
                "label": winner_info["label"],
                "family": winner_family,
                "feature_set": winner_info["feature_set"],
                "f1_features": winner_info["f1_features"],
                "params": winner_info["params"],
                "calibrated": winner_info["calibrated"],
                "primary_threshold_mode": config["primary_threshold_mode"],
                "red_threshold_mode": config.get("red_threshold_mode", "top_25"),
                "threshold": winner_threshold,
                "red_threshold": winner_red_threshold,
                "operating_points": winner_info["operating_points"],
            },
            "comparison_summary": comparison_summary,
            "level1": {
                "f1_ablation": level1["f1_ablation"],
                "variant_comparisons": level1["variant_comparisons"],
            },
            "level2": {
                "dummy": {"val": dummy_val_metrics, "ci95": dummy_val_ci},
                "finalists": level2_finalists,
                "winner_segments": winner_info["segments"],
                "winner_risk_zones": winner_info["risk_zones"],
                "winner_fold_summary": winner_fold_summary,
                "winner_rounding_audit": winner_info["rounding_audit"],
                "error_analysis": error_analysis,
            },
        }
    )

    (output_dir / "metrics.json").write_text(
        json.dumps(metrics_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _render_report(metrics_payload, output_dir / "report.md")
    print(f"[Level 2] Saved frozen model, validation metrics, plots, and report to {output_dir}")
    return metrics_payload


def run_evaluate_test(artifact_path: Path, output_dir: Path) -> dict[str, Any]:
    """Level 3: Single closed final evaluation on test.csv using frozen artifact."""
    artifact = joblib.load(artifact_path)
    config = artifact["config"]
    data_dir = Path(config.get("data_dir", "data"))
    if not data_dir.is_absolute():
        data_dir = ROOT / data_dir
    boot_iters = int(config.get("bootstrap_iters", 4000))
    boot_seed = int(config.get("bootstrap_seed", 42))

    X_test, y_test, groups_test = load_classification_split("test", data_dir)
    meta_test = load_splits_meta("test", data_dir)

    winner_est = artifact["estimator"]
    dummy_est = artifact["dummy_estimator"]
    threshold = float(artifact["threshold"])
    red_threshold = float(artifact.get("red_threshold", threshold))
    ops_val = artifact["operating_points"]

    p_test = positive_proba(winner_est, X_test)
    p_dummy = positive_proba(dummy_est, X_test)

    prob_m = compute_prob_metrics(y_test, p_test)
    dummy_m = compute_prob_metrics(y_test, p_dummy)
    ci95 = cluster_bootstrap_ci(
        y_test, p_test, groups_test, n_iters=boot_iters, seed=boot_seed, baseline_probs=p_dummy
    )
    thr_m = compute_threshold_metrics(y_test, p_test, threshold)
    topk = {
        f"top_{int(round(frac * 100))}": compute_topk_metrics(y_test, p_test, frac)
        for frac in config["budget_fractions"]
    }
    op_test = {
        mode: compute_threshold_metrics(y_test, p_test, float(pt["threshold"]))
        for mode, pt in ops_val.items()
        if not mode.startswith("top_")
    }
    segments = compute_segment_report(y_test, p_test, meta_test, threshold)
    risk_zones = compute_risk_zone_summary(y_test, p_test, threshold, red_threshold)
    rounding = run_rounding_audit(
        winner_est, X_test, y_test, threshold, max_drop=float(config.get("rounding_audit_max_drop", 0.05))
    )

    # Optional reference variant (TZ 6 Level 3): refit exact frozen spec on train+val (900 rows)
    X_tr, y_tr, g_tr = load_classification_split("train", data_dir)
    X_va, y_va, g_va = load_classification_split("validation", data_dir)
    assert not ((set(g_tr) | set(g_va)) & set(groups_test)), "Well overlap with test.csv!"
    X_full = pd.concat([X_tr, X_va], ignore_index=True)
    y_full = pd.concat([y_tr, y_va], ignore_index=True)
    g_full = pd.concat([g_tr, g_va], ignore_index=True)

    spec = artifact["winner_spec"]
    f1_feats = tuple(spec["f1_features"]) or None
    ref_base = build_model_from_spec(
        spec["family"], spec["params"], f1_feats, random_seed=int(spec["random_seed"])
    ).fit(X_full, y_full)
    if spec["calibrated"] and spec["family"] != "soft_voting":
        cv_full = run_repeated_group_cv(
            lambda: build_model_from_spec(
                spec["family"], spec["params"], f1_feats, random_seed=int(spec["random_seed"])
            ),
            X_full,
            y_full,
            g_full,
            cv_seeds=tuple(config["cv_seeds"]),
            n_splits=int(config["cv_splits"]),
        )
        ref_est: Any = PlattCalibratedModel.fit_from_oof(ref_base, cv_full["oof_probs_mean"], y_full)
    else:
        ref_est = ref_base

    p_ref = positive_proba(ref_est, X_test)
    ref_result = {
        "prob_metrics": compute_prob_metrics(y_test, p_ref),
        "ci95": cluster_bootstrap_ci(
            y_test, p_ref, groups_test, n_iters=boot_iters, seed=boot_seed, baseline_probs=p_dummy
        ),
        "threshold_metrics": compute_threshold_metrics(y_test, p_ref, threshold),
        "topk": {
            f"top_{int(round(frac * 100))}": compute_topk_metrics(y_test, p_ref, frac)
            for frac in config["budget_fractions"]
        },
    }

    # Save test_predictions.csv (TZ 8.3)
    output_dir.mkdir(parents=True, exist_ok=True)
    test_pred_df = build_prediction_frame(
        X=X_test,
        wells=groups_test,
        estimator=winner_est,
        threshold=threshold,
        red_threshold=red_threshold,
        y_true=y_test,
        meta_df=meta_test,
    )
    test_pred_df.to_csv(output_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")

    _plot_calibration_and_pr(
        y_test,
        {"Dummy (prior)": p_dummy, spec["label"]: p_test},
        output_dir / "plots" / "calibration_pr_test.png",
        "Test (closed)",
    )

    metrics_file = output_dir / "metrics.json"
    metrics_payload = json.loads(metrics_file.read_text(encoding="utf-8")) if metrics_file.exists() else {}
    metrics_payload.setdefault("data_hashes", {}).update(compute_data_hashes(data_dir, parts=("test",)))
    metrics_payload["level3_test"] = _json_safe(
        {
            "dummy_test": dummy_m,
            "primary_train_only": {
                "threshold": threshold,
                "red_threshold": red_threshold,
                "prob_metrics": prob_m,
                "ci95": ci95,
                "threshold_metrics": thr_m,
                "topk": topk,
                "operating_points_test": op_test,
                "segments": segments,
                "risk_zones": risk_zones,
                "rounding_audit": rounding,
            },
            "reference_train_plus_val": ref_result,
        }
    )

    metrics_file.write_text(json.dumps(metrics_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if "winner" in metrics_payload and "comparison_summary" in metrics_payload:
        _render_report(metrics_payload, output_dir / "report.md")

    print(
        f"[Level 3] Closed test complete: AP={prob_m['ap']:.4f} {ci95['ap_ci95']}, "
        f"ROC-AUC={prob_m['roc_auc']:.4f}, Brier={prob_m['brier']:.4f}, "
        f"Recall@Top-25%={topk['top_25']['recall']:.3f}"
    )
    return metrics_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train, validate, or evaluate NKT corrosion classifier")
    parser.add_argument("--config", default="configs/default.json", help="Path to JSON config")
    parser.add_argument("--output", default="artifacts", help="Output directory for artifacts")
    parser.add_argument("--evaluate-test", action="store_true", help="Run single closed final evaluation on test.csv")
    parser.add_argument("--artifact", default="artifacts/model.joblib", help="Path to frozen model.joblib for --evaluate-test")
    parser.add_argument("--n-jobs", type=int, default=-1, help="Parallel workers for CV grid search")
    args = parser.parse_args()

    if args.evaluate_test:
        run_evaluate_test(Path(args.artifact), Path(args.output))
    else:
        run_train_and_validate(Path(args.config), Path(args.output), n_jobs=args.n_jobs)


if __name__ == "__main__":
    main()
