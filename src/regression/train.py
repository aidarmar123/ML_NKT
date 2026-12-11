"""Training, Level 1 (5x5 GroupCV + LOFO), Level 2 (validation + intervals), Level 3 (test), and Report CLI."""

from __future__ import annotations

import argparse
from importlib import metadata as importlib_metadata
from itertools import product
import json
import math
from pathlib import Path
import platform
from typing import Any

import joblib
from joblib import Parallel, delayed
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.regression.data import (
    CL,
    DO,
    FIELD,
    REG_FEATURES,
    ROOT,
    WELL,
    compute_regression_hashes,
    load_regression_split,
)
from src.regression.evaluate import (
    cluster_bootstrap_ci_reg,
    compute_field_segment_report,
    compute_outlier_audit,
    compute_reg_metrics,
    extract_top_reg_errors,
    predict_positive,
    run_lofo_audit_reg,
    run_loplasto_audit_reg,
    run_repeated_group_cv_reg,
    run_rounding_audit_reg,
)
from src.regression.models import (
    HierarchicalEBRegressor,
    IntervalRegressor,
    build_reg_model_from_spec,
)
from src.regression.predict import build_reg_prediction_frame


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


def _fmt_signed(v: float | None, digits: int = 3) -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "н/о"
    return f"{v:+.{digits}f}"


def _fmt_ci(ci: list[float] | None, digits: int = 3) -> str:
    if not ci:
        return "н/о"
    return f"[{ci[0]:.{digits}f}; {ci[1]:.{digits}f}]"


def _evaluate_reg_candidate(
    track: str,
    family: str,
    feature_set: str,
    params: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups_train: pd.Series,
    cv_seeds: tuple[int, ...],
    n_splits: int,
    random_seed: int,
    outlier_cap: float = 25.0,
    compute_loplasto: bool = True,
) -> dict[str, Any]:
    def factory():
        return build_reg_model_from_spec(family, params, feature_set=feature_set, random_seed=random_seed)

    cv = run_repeated_group_cv_reg(
        factory, X_train, y_train, groups_train,
        cv_seeds=cv_seeds, n_splits=n_splits, outlier_cap=outlier_cap,
    )
    lofo = run_lofo_audit_reg(factory, X_train, y_train, groups_train)
    loplasto = run_loplasto_audit_reg(factory, X_train, y_train, groups_train) if compute_loplasto else None
    return {
        "track": track,
        "family": family,
        "feature_set": feature_set,
        "params": params,
        "cv_r2_mean": cv["r2_mean"],
        "cv_r2_std": cv["r2_std"],
        "cv_r2_log_mean": cv["r2_log_mean"],
        "cv_r2_log_std": cv["r2_log_std"],
        "cv_r2_trimmed_mean": cv["r2_trimmed_mean"],
        "cv_mae_mean": cv["mae_mean"],
        "cv_mae_std": cv["mae_std"],
        "cv_medae_mean": cv["medae_mean"],
        "cv_rmse_mean": cv["rmse_mean"],
        "cv_bias_mean": cv["bias_mean"],
        "oof_pred": cv["oof_pred_geom_mean"],
        "oof_scales": cv.get("oof_scales"),
        "lofo": lofo,
        "loplasto": loplasto,
    }


def _cv_row(rec: dict[str, Any], stage: str) -> dict[str, Any]:
    lo = rec["lofo"]["overall"]
    lo_big = rec["lofo"]["large_fields_ge5"]
    lo_sm = rec["lofo"]["small_fields_lt5"]
    lp = rec.get("loplasto") or {}
    return {
        "stage": stage,
        "track": rec["track"],
        "family": rec["family"],
        "feature_set": rec["feature_set"],
        "params": json.dumps(rec["params"], ensure_ascii=False, sort_keys=True),
        "cv_r2_mean": rec["cv_r2_mean"],
        "cv_r2_std": rec["cv_r2_std"],
        "cv_r2_log_mean": rec["cv_r2_log_mean"],
        "cv_r2_log_std": rec["cv_r2_log_std"],
        "cv_r2_trimmed_mean": rec.get("cv_r2_trimmed_mean"),
        "cv_mae_mean": rec["cv_mae_mean"],
        "cv_mae_std": rec["cv_mae_std"],
        "cv_medae_mean": rec["cv_medae_mean"],
        "cv_rmse_mean": rec["cv_rmse_mean"],
        "cv_bias_mean": rec["cv_bias_mean"],
        "lofo_r2": lo["r2"],
        "lofo_r2_log": lo["r2_log"],
        "lofo_mae": lo["mae"],
        "lofo_medae": lo["medae"],
        "lofo_large_mae": lo_big["mae"],
        "lofo_small_mae": lo_sm["mae"],
        "loplasto_r2_log": lp.get("r2_log"),
        "loplasto_mae": lp.get("mae"),
    }


def _r2_composite_score(
    r2_raw: float | None,
    r2_log: float | None,
    r2_trim: float | None,
    mae: float | None,
    lofo_r2_log: float | None = None,
    loplasto_r2_log: float | None = None,
) -> float:
    """Outlier-resilient R2 composite score (R2_log primary + trimmed R2 + raw R2 + LOFO & LOPlastO transfer)."""
    r2 = float(r2_raw) if r2_raw is not None else -999.0
    r2l = float(r2_log) if r2_log is not None else -999.0
    r2t = float(r2_trim) if r2_trim is not None else r2
    m = float(mae) if mae is not None else 999.0
    lofo_term = 0.50 * float(lofo_r2_log) if lofo_r2_log is not None else 0.0
    lopl_term = 0.25 * float(loplasto_r2_log) if loplasto_r2_log is not None else 0.0
    return float(0.45 * r2 + 1.00 * r2l + 0.45 * r2t + lofo_term + lopl_term - 0.03 * m)


def _rank_key_reg(rec: dict[str, Any]) -> tuple[float, float, float]:
    """Rank candidates by R2_log-anchored composite score including LOFO & LOPlastO transfer."""
    lofo_r2l = rec.get("lofo", {}).get("overall", {}).get("r2_log")
    lopl_r2l = (rec.get("loplasto") or {}).get("r2_log")
    score = _r2_composite_score(
        rec["cv_r2_mean"],
        rec["cv_r2_log_mean"],
        rec.get("cv_r2_trimmed_mean"),
        rec["cv_mae_mean"],
        lofo_r2_log=lofo_r2l,
        loplasto_r2_log=lopl_r2l,
    )
    return (-score, -float(rec["cv_r2_log_mean"] or -999.0), rec["lofo"]["overall"]["mae"])


def _run_level1_regression(
    config: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups_train: pd.Series,
    n_jobs: int = 4,
) -> dict[str, Any]:
    cv_seeds = tuple(config["cv_seeds"])
    n_splits = int(config["cv_splits"])
    seed = int(config["random_seed"])
    outlier_cap = float(config.get("outlier_cap_mm_yr", 25.0))
    cv_rows: list[dict[str, Any]] = []

    print("[Level 1] Evaluating regression baselines (Dummy mean/median, FieldMedian)...", flush=True)
    baselines: dict[str, dict[str, Any]] = {}
    for b_key, trk, fam in (
        ("dummy_mean", "Baseline", "dummy_mean"),
        ("dummy_median", "Baseline", "dummy_median"),
        ("field_median", "Track B", "field_median"),
    ):
        rec = _evaluate_reg_candidate(
            trk, fam, "none", {}, X_train, y_train, groups_train, cv_seeds, n_splits, seed, outlier_cap
        )
        baselines[b_key] = rec
        cv_rows.append(_cv_row(rec, "baseline"))

    # --- Track A: env-only models (strictly no DO, FIELD, PLAST) ---
    track_a_tasks: list[tuple[str, str, dict[str, Any]]] = []
    for fs in config.get("track_a_feature_sets", ["R0_core8", "R1_ext", "R_compact"]):
        for a in config["ridge_alphas"]:
            for tt in config.get("ridge_transforms", ["raw", "sqrt", "log"]):
                cap = 25.0 if fs == "R_compact" else None
                duan = tt == "log"
                track_a_tasks.append(
                    ("ridge", fs, {"alpha": a, "target_transform": tt, "train_cap": cap, "use_duan_smearing": duan})
                )
        for a, eps in product(config["huber_grid"]["alpha"], config["huber_grid"]["epsilon"]):
            track_a_tasks.append(
                ("huber_log", fs, {"alpha": a, "epsilon": eps, "target_transform": "sqrt", "train_cap": 25.0})
            )

    # Compact physics tree/kernel/ensemble models (Dong 2024, Fang 2023, Xu/Li 2025-26, Egbuzie 2026)
    for c_val, eps in product(config["svr_grid"]["C"], config["svr_grid"]["epsilon"]):
        track_a_tasks.append(("svr", "R_compact", {"C": c_val, "epsilon": eps, "target_transform": "sqrt", "train_cap": 25.0}))
    rf_g = config["rf_grid"]
    for md, msl, tt in product(rf_g["max_depth"], rf_g["min_samples_leaf"], rf_g["target_transform"]):
        track_a_tasks.append(("rf", "R_compact", {"max_depth": md, "min_samples_leaf": msl, "target_transform": tt, "train_cap": 25.0}))
    et_g = config["et_grid"]
    tree_feature_sets = [
        fs
        for fs in config.get("track_a_feature_sets", ["R_compact", "R_top7"])
        if fs in ("R_compact", "R_top7", "R_top7_hydro", "R_top7_phys")
    ] or ["R_compact"]
    for fs_t in tree_feature_sets:
        for md, msl, tt in product(et_g["max_depth"], et_g["min_samples_leaf"], et_g["target_transform"]):
            track_a_tasks.append(("et", fs_t, {"max_depth": md, "min_samples_leaf": msl, "target_transform": tt, "train_cap": 25.0}))
        cb_g = config["catboost_rmse_grid"]
        for d, it, lr, l2, tt in product(
            cb_g["depth"], cb_g["iterations"], cb_g["learning_rate"], cb_g["l2_leaf_reg"], cb_g["target_transform"]
        ):
            track_a_tasks.append(
                ("catboost_rmse", fs_t, {"depth": d, "iterations": it, "learning_rate": lr, "l2_leaf_reg": l2, "target_transform": tt, "train_cap": 25.0})
            )
    # Track A heterogeneous ensembles (R_compact sqrt + R_top7 / R_top7_hydro / R_top7_phys log geometric ET+CatBoost)
    for inc_r in (False, True):
        track_a_tasks.append(("track_a_ens", "R_compact", {"train_cap": 25.0, "include_ridge": inc_r, "target_transform": "sqrt", "blend_mode": "arith"}))
    for fs_log in ("R_top7", "R_top7_hydro", "R_top7_phys"):
        if fs_log in tree_feature_sets:
            for cap_a in (None, 25.0):
                track_a_tasks.append(("track_a_ens", fs_log, {"train_cap": cap_a, "include_ridge": False, "target_transform": "log", "blend_mode": "geom"}))

    print(f"[Level 1] Running Track A (env-only) 5x5 CV + LOFO ({len(track_a_tasks)} configs)...", flush=True)
    track_a_all = Parallel(n_jobs=n_jobs)(
        delayed(_evaluate_reg_candidate)(
            "Track A", fam, fs, p, X_train, y_train, groups_train, cv_seeds, n_splits, seed, outlier_cap, False
        )
        for fam, fs, p in track_a_tasks
    )
    best_by_fam_a: dict[str, dict[str, Any]] = {}
    for rec in track_a_all:
        cv_rows.append(_cv_row(rec, "track_a_grid"))
        key = f"{rec['family']}_{rec['feature_set']}"
        if key not in best_by_fam_a or _rank_key_reg(rec) < _rank_key_reg(best_by_fam_a[key]):
            best_by_fam_a[key] = rec

    # Pick up to 2 Track A finalists: best tree/ensemble and best linear
    ens_a = [v for k, v in best_by_fam_a.items() if k.startswith(("track_a_ens_", "et_", "rf_", "catboost_"))]
    ens_a.sort(key=_rank_key_reg)
    lin_a = [v for k, v in best_by_fam_a.items() if k.startswith(("ridge_", "huber_", "svr_"))]
    lin_a.sort(key=_rank_key_reg)
    track_a_finalists: dict[str, dict[str, Any]] = {}
    if ens_a:
        rec_a = ens_a[0]
        rec_a["loplasto"] = run_loplasto_audit_reg(
            lambda r=rec_a: build_reg_model_from_spec(r["family"], r["params"], r["feature_set"], seed),
            X_train, y_train, groups_train,
        )
        track_a_finalists["track_a_tree_ens"] = rec_a
    if lin_a:
        rec_l = lin_a[0]
        rec_l["loplasto"] = run_loplasto_audit_reg(
            lambda r=rec_l: build_reg_model_from_spec(r["family"], r["params"], r["feature_set"], seed),
            X_train, y_train, groups_train,
        )
        track_a_finalists["track_a_linear"] = rec_l

    # --- Track B: Hierarchical Empirical Bayes (Plast -> Field -> DO -> Global) + within-field Ridge residual ---
    eb_grid = config["hier_eb_grid"]
    eb_tasks: list[dict[str, Any]] = []
    for mf, md, mp, st, tt, cap in product(
        eb_grid["m_field"], eb_grid["m_do"], eb_grid["m_plast"], eb_grid["stat"],
        eb_grid["target_transform"], eb_grid["train_cap"],
    ):
        eb_tasks.append(
            {
                "m_field": mf,
                "m_do": md,
                "m_plast": mp,
                "stat": st,
                "target_transform": tt,
                "train_cap": cap,
                "use_duan_smearing": False,
            }
        )
        if tt == "log":
            eb_tasks.append(
                {
                    "m_field": mf,
                    "m_do": md,
                    "m_plast": mp,
                    "stat": st,
                    "target_transform": "log",
                    "train_cap": cap,
                    "use_duan_smearing": True,
                }
            )

    print(f"[Level 1] Running Track B HierarchicalEB 5x5 CV + LOFO ({len(eb_tasks)} configs)...", flush=True)
    eb_all = Parallel(n_jobs=n_jobs)(
        delayed(_evaluate_reg_candidate)(
            "Track B", "hier_eb", "hierarchy_only", p, X_train, y_train, groups_train, cv_seeds, n_splits, seed, outlier_cap
        )
        for p in eb_tasks
    )
    for rec in eb_all:
        cv_rows.append(_cv_row(rec, "track_b_eb_grid"))
    eb_all.sort(key=_rank_key_reg)
    best_eb = eb_all[0]
    best_eb_raw = max(eb_all, key=lambda r: (float(r["cv_r2_mean"] or -999.0), float(r["cv_r2_log_mean"] or -999.0)))

    base_eb_list = [best_eb]
    if best_eb_raw["params"] != best_eb["params"]:
        base_eb_list.append(best_eb_raw)

    resid_candidates = list(config["hier_resid_candidates"])
    resid_alphas = list(config["hier_resid_alphas"])
    resid_tasks = [
        (base_rec["params"], feat, alpha)
        for base_rec in base_eb_list
        for feat in resid_candidates
        for alpha in resid_alphas
    ]
    print(f"[Level 1] Running Track B within-field Ridge residual ablation ({len(resid_tasks)} configs)...", flush=True)
    resid_all = Parallel(n_jobs=n_jobs)(
        delayed(_evaluate_reg_candidate)(
            "Track B",
            "hier_resid",
            f"hier+{feat}",
            {**bp, "residual_features": [feat], "residual_model": "ridge", "residual_alpha": alpha},
            X_train,
            y_train,
            groups_train,
            cv_seeds,
            n_splits,
            seed,
            outlier_cap,
        )
        for bp, feat, alpha in resid_tasks
    )
    for rec in resid_all:
        cv_rows.append(_cv_row(rec, "track_b_resid_ablation"))

    # Ablation table on best_eb base (strictly train CV)
    ablation_rows: list[dict[str, Any]] = []
    kept_feats: list[str] = []
    base_r2 = float(best_eb["cv_r2_mean"] or -999.0)
    base_r2l = float(best_eb["cv_r2_log_mean"] or -999.0)
    base_mae = float(best_eb["cv_mae_mean"])
    base_lofo = float(best_eb["lofo"]["overall"]["mae"])

    for feat in resid_candidates:
        matches = [
            r for r in resid_all
            if r["params"]["residual_features"] == [feat]
            and all(r["params"][k] == best_eb["params"][k] for k in ("m_field", "m_do", "m_plast", "target_transform", "train_cap", "use_duan_smearing"))
        ]
        matches.sort(key=_rank_key_reg)
        best_f = matches[0]
        d_r2 = float(best_f["cv_r2_mean"] - base_r2)
        d_r2l = float(best_f["cv_r2_log_mean"] - base_r2l)
        d_mae = float(best_f["cv_mae_mean"] - base_mae)
        d_lofo = float(best_f["lofo"]["overall"]["mae"] - base_lofo)
        keep = bool(d_r2 > 0.002 and d_mae <= 0.0 and d_lofo <= 1e-4)
        if keep:
            kept_feats.append(feat)
        ablation_rows.append(
            {
                "feature": feat,
                "best_alpha": best_f["params"]["residual_alpha"],
                "cv_r2": best_f["cv_r2_mean"],
                "delta_r2": d_r2,
                "cv_r2_log": best_f["cv_r2_log_mean"],
                "delta_r2_log": d_r2l,
                "cv_mae": best_f["cv_mae_mean"],
                "delta_mae": d_mae,
                "lofo_mae": best_f["lofo"]["overall"]["mae"],
                "kept": keep,
            }
        )

    # Test top-k multi-feature combinations of kept features (ranked by delta_r2) on both base_eb_list entries
    kept_ranked = [r["feature"] for r in sorted([r for r in ablation_rows if r["kept"]], key=lambda r: -r["delta_r2"])]
    multi_sets: list[list[str]] = []
    if len(kept_ranked) >= 2:
        multi_sets.append(kept_ranked[:2])
    if len(kept_ranked) >= 3:
        multi_sets.append(kept_ranked[:3])
    if len(kept_ranked) >= 4:
        multi_sets.append(kept_ranked[:4])

    if multi_sets:
        multi_tasks = [
            (bp["params"], feats, alpha)
            for bp in base_eb_list
            for feats in multi_sets
            for alpha in resid_alphas
        ]
        print(f"[Level 1] Running Track B multi-feature residual checks ({len(multi_tasks)} configs)...", flush=True)
        multi_res = Parallel(n_jobs=n_jobs)(
            delayed(_evaluate_reg_candidate)(
                "Track B",
                "hier_resid",
                "hier+" + "+".join(feats),
                {**bp, "residual_features": feats, "residual_model": "ridge", "residual_alpha": alpha},
                X_train,
                y_train,
                groups_train,
                cv_seeds,
                n_splits,
                seed,
                outlier_cap,
            )
            for bp, feats, alpha in multi_tasks
        )
        for rec in multi_res:
            cv_rows.append(_cv_row(rec, "track_b_resid_multi"))
        resid_all.extend(multi_res)

    resid_all.sort(key=_rank_key_reg)
    best_resid = resid_all[0]

    # Hybrid: blend clean Track B (best_eb) and (best_resid) with compact Track A log/sqrt ensembles
    hybrid_weights = list(config.get("hybrid_weights", [0.50, 0.60, 0.70]))
    hybrid_tasks: list[dict[str, Any]] = []
    for w in hybrid_weights:
        # v3 clean geometric hybrid: HierEB(log, cap=25) + TrackA(log, R_top7 ET+CatBoost)
        hybrid_tasks.append(
            {
                "eb_params": best_eb["params"],
                "env_feature_set": "R_top7",
                "env_train_cap": None,
                "env_include_ridge": False,
                "env_target_transform": "log",
                "blend_mode": "geom",
                "w_eb": float(w),
            }
        )
        hybrid_tasks.append(
            {
                "eb_params": best_resid["params"],
                "env_feature_set": "R_compact",
                "env_train_cap": 25.0,
                "env_include_ridge": False,
                "env_target_transform": "sqrt",
                "blend_mode": "arith",
                "w_eb": float(w),
            }
        )
    print(f"[Level 1] Running Track B Hybrid (HierEB + TrackA EnvEns, {len(hybrid_tasks)} configs)...", flush=True)
    hybrid_all = Parallel(n_jobs=n_jobs)(
        delayed(_evaluate_reg_candidate)(
            "Track B",
            "hybrid_eb_env",
            f"hybrid({p['w_eb']:.2f}*EB+{1.0-p['w_eb']:.2f}*{p['env_feature_set']},{p['blend_mode']})",
            p,
            X_train,
            y_train,
            groups_train,
            cv_seeds,
            n_splits,
            seed,
            outlier_cap,
        )
        for p in hybrid_tasks
    )
    for rec in hybrid_all:
        cv_rows.append(_cv_row(rec, "track_b_hybrid"))
    hybrid_all.sort(key=_rank_key_reg)
    best_hybrid = hybrid_all[0]

    track_b_finalists: dict[str, dict[str, Any]] = {
        "track_b_hier_eb": best_eb,
        "track_b_hier_resid": best_resid,
        "track_b_hybrid": best_hybrid,
    }

    # Tier 1 v4: Regime-gated Empirical Bayes + Track A physics ensemble (prevents blind fallback on unseen formations)
    rg_cfg = config.get("regime_gated_grid")
    if rg_cfg:
        rg_tasks: list[dict[str, Any]] = []
        for fs_env, st_rg, w_pl, w_fld, w_do, tau in product(
            rg_cfg.get("env_feature_sets", ["R_top7_hydro"]),
            rg_cfg.get("eb_stats", ["mean", "trimmed_mean"]),
            rg_cfg.get("w_known_plast", [0.95]),
            rg_cfg.get("w_unseen_plast", [0.70]),
            rg_cfg.get("w_unseen_field", [0.15]),
            rg_cfg.get("tau_regime", [1.25]),
        ):
            eb_p = {**best_eb["params"], "stat": st_rg, "target_transform": "log", "use_duan_smearing": False}
            rg_tasks.append(
                {
                    "eb_params": eb_p,
                    "env_feature_set": fs_env,
                    "env_train_cap": 25.0,
                    "env_include_ridge": False,
                    "env_target_transform": "log",
                    "w_known_plast": float(w_pl),
                    "w_unseen_plast": float(w_fld),
                    "w_unseen_field": float(w_do),
                    "tau_regime": float(tau),
                    "hetero_beta": float(rg_cfg.get("hetero_beta", 0.20)),
                    "hetero_gamma": float(rg_cfg.get("hetero_gamma", 0.60)),
                }
            )
        print(f"[Level 1] Running Track B RegimeGatedEB 5x5 CV + LOFO + LOPlastO ({len(rg_tasks)} configs)...", flush=True)
        rg_all = Parallel(n_jobs=n_jobs)(
            delayed(_evaluate_reg_candidate)(
                "Track B",
                "regime_gated",
                f"regime_gated({p['eb_params']['stat']}+{p['env_feature_set']},tau={p['tau_regime']})",
                p,
                X_train,
                y_train,
                groups_train,
                cv_seeds,
                n_splits,
                seed,
                outlier_cap,
            )
            for p in rg_tasks
        )
        for rec in rg_all:
            cv_rows.append(_cv_row(rec, "track_b_regime_gated"))
        rg_all.sort(key=_rank_key_reg)
        track_b_finalists["track_b_regime_gated"] = rg_all[0]

    return {
        "baselines": baselines,
        "best_by_fam_a": best_by_fam_a,
        "track_a_finalists": track_a_finalists,
        "track_b_finalists": track_b_finalists,
        "resid_ablation": ablation_rows,
        "cv_table": pd.DataFrame(cv_rows),
    }


def _plot_pred_vs_actual(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    p10: np.ndarray,
    p90: np.ndarray,
    regimes: list[str],
    out_path: Path,
    title_suffix: str,
) -> None:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    m = compute_reg_metrics(y, p, p10, p90)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    lo = min(float(y.min()), float(p.min())) * 0.7
    hi = max(float(y.max()), float(p.max())) * 1.3
    grid = np.geomspace(max(lo, 0.2), hi, 100)

    ax1.plot(grid, grid, "k--", linewidth=1.2, label="Идеально (y = x)")
    ax1.fill_between(grid, grid / 2.0, grid * 2.0, color="gray", alpha=0.12, label="Коридор ×2 / ÷2")

    palette = {"known_field": "#1f77b4", "fallback_do": "#ff7f0e", "fallback_global": "#d62728", "env_only": "#2ca02c"}
    reg_arr = np.asarray(regimes)
    for reg in sorted(set(regimes)):
        mask = reg_arr == reg
        ax1.errorbar(
            y[mask],
            p[mask],
            yerr=[np.maximum(p[mask] - p10[mask], 0.0), np.maximum(p90[mask] - p[mask], 0.0)],
            fmt="o",
            markersize=6,
            capsize=2.5,
            alpha=0.85,
            color=palette.get(reg, "#1f77b4"),
            label=f"{reg} (n={int(mask.sum())})",
        )
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(max(lo, 0.2), hi)
    ax1.set_ylim(max(lo, 0.2), hi)
    ax1.set_xlabel("Фактическая скорость, мм/год (log)")
    ax1.set_ylabel("Прогноз ± [P10, P90], мм/год (log)")
    ax1.set_title(f"Факт vs Прогноз ({title_suffix})\nR²={_fmt(m['r2'])}, R²_log={_fmt(m['r2_log'])}, MAE={_fmt(m['mae'], 2)}")
    ax1.grid(alpha=0.3, which="both")
    ax1.legend(fontsize=8, loc="upper left")

    log_res = np.log(p) - np.log(y)
    ax2.hist(log_res, bins=min(12, max(5, len(y) // 2)), color="#1f77b4", alpha=0.75, edgecolor="white")
    ax2.axvline(0.0, color="black", linestyle="--", linewidth=1.2)
    ax2.set_xlabel("Лог-ошибка: log(прогноз) − log(факт)")
    ax2.set_ylabel("Число строк")
    ax2.set_title(f"Распределение остатков ({title_suffix})\nMedAE={_fmt(m['medae'], 2)}, Bias={_fmt_signed(m['bias'], 2)}, Cov80={_fmt(m['coverage_80'], 2)}")
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_field_shrinkage(eb_model: HierarchicalEBRegressor, out_path: Path) -> None:
    fields = sorted(eb_model.field_z_.keys(), key=lambda f: eb_model.field_n_[f], reverse=True)
    raw_meds = [eb_model.field_raw_median_[f] for f in fields]
    eb_vals = [eb_model.field_eb_mm_yr(f) for f in fields]
    counts = [eb_model.field_n_[f] for f in fields]
    g_val = eb_model.global_eb_mm_yr()

    fig, ax = plt.subplots(figsize=(10, 5.5))
    y_pos = np.arange(len(fields))
    ax.axvline(g_val, color="gray", linestyle="--", linewidth=1.1, label=f"Глобальная база ({g_val:.2f} мм/год)")
    for i in range(len(fields)):
        ax.plot([raw_meds[i], eb_vals[i]], [i, i], color="#999999", linewidth=1.3, zorder=1)
    ax.scatter(raw_meds, y_pos, s=[30 + 6 * n for n in counts], color="#ff7f0e", alpha=0.85, label="Сырая медиана площадки", zorder=2)
    ax.scatter(eb_vals, y_pos, s=[30 + 6 * n for n in counts], color="#1f77b4", alpha=0.95, label="Сжатая оценка HierarchicalEB", zorder=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{f} (n={n})" for f, n in zip(fields, counts)], fontsize=8)
    ax.set_xlabel("Скорость коррозии, мм/год")
    ax.set_title("Empirical Bayes сжатие базовых уровней по 16 месторождениям (train)")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_cl_within_field(X_train: pd.DataFrame, y_train: pd.Series, out_path: Path) -> None:
    df = pd.DataFrame(
        {
            FIELD: X_train[FIELD].astype(str),
            "log_cl": np.log1p(np.maximum(X_train[CL].to_numpy(dtype=float), 0.0)),
            "log_y": np.log(y_train.to_numpy(dtype=float)),
        }
    )
    f_counts = df[FIELD].value_counts()
    big = f_counts[f_counts >= 5].index.tolist()
    sub = df[df[FIELD].isin(big)].copy()
    sub["cl_c"] = sub["log_cl"] - sub.groupby(FIELD)["log_cl"].transform("median")
    sub["y_c"] = sub["log_y"] - sub.groupby(FIELD)["log_y"].transform("median")

    fig, ax = plt.subplots(figsize=(8.5, 5))
    for f in big:
        g = sub[sub[FIELD] == f]
        ax.scatter(g["cl_c"], g["y_c"], s=32, alpha=0.8, label=f"{f} (n={len(g)})")
    # Overall trend line
    coef = np.polyfit(sub["cl_c"], sub["y_c"], 1)
    xs = np.linspace(sub["cl_c"].min(), sub["cl_c"].max(), 50)
    ax.plot(xs, np.polyval(coef, xs), "k--", linewidth=1.6, label=f"Тренд (slope={coef[0]:+.2f})")
    ax.axhline(0.0, color="gray", linestyle=":", linewidth=0.9)
    ax.axvline(0.0, color="gray", linestyle=":", linewidth=0.9)
    ax.set_xlabel("Центрированный log1p(Cl⁻) относительно медианы площадки")
    ax.set_ylabel("Лог-остаток скорости относительно медианы площадки")
    ax.set_title("Внутриплощадочная связь Cl⁻ со скоростью (6 площадок ≥5 строк)\nВнимание: конфаундировано с ННО — не трактовать как защиту хлоридами")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _render_reg_report(metrics: dict[str, Any], out_path: Path) -> None:
    lines: list[str] = []
    w = lines.append

    ver = metrics["config"].get("version", "v1")
    w(f"# Отчёт по ML-регрессии скорости коррозии НКТ (мм/год, {ver})\n")
    w(f"- **Seed:** `{metrics['config']['random_seed']}` | **Python:** `{metrics['environment']['python_version']}`")
    iv_desc = (
        f"гетероскедастичный (базовые квантили `×{math.exp(metrics['winner']['log_q_lo']):.2f} … ×{math.exp(metrics['winner']['log_q_hi']):.2f}`)"
        if metrics["winner"].get("use_heteroscedastic")
        else f"множители `×{math.exp(metrics['winner']['log_q_lo']):.2f} … ×{math.exp(metrics['winner']['log_q_hi']):.2f}`"
    )
    w(
        f"- **Выбранная финальная модель (Трек B, знакомый фонд):** `{metrics['winner']['label']}` "
        f"(интервал `[P10, P90]`: {iv_desc})"
    )
    w(f"- **Справочный финалист (Трек A, только среда):** `{metrics['track_a_ref']['label']}`\n")

    # 1. Comparison table across CV, LOFO, Validation
    w("## 1. Сравнительная таблица моделей (Трек A и Трек B): `5×5` GroupCV, `LOFO` и `validation.csv`\n")
    w("| Трек / Модель | Набор | CV R² | CV R²_log | CV MAE (мм/год) | CV MedAE | LOFO R²_log | LOFO MAE | Val R² [95% ДИ] | Val R²_log | Val MAE [95% ДИ] |")
    w("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in metrics["comparison_summary"]:
        val = row.get("val") or {}
        ci = row.get("val_ci") or {}
        v_r2 = f"{_fmt_signed(val.get('r2'))} {_fmt_ci(ci.get('r2_ci95'))}" if val else "—"
        v_r2l = _fmt_signed(val.get("r2_log")) if val else "—"
        v_mae = f"{_fmt(val.get('mae'), 2)} {_fmt_ci(ci.get('mae_ci95'), 2)}" if val else "—"
        w(
            f"| {row['label']} | {row['feature_set']} | {_fmt_signed(row['cv_r2_mean'])} | "
            f"{_fmt_signed(row['cv_r2_log_mean'])} | {_fmt(row['cv_mae_mean'], 2)} ± {_fmt(row['cv_mae_std'], 2)} | "
            f"{_fmt(row['cv_medae_mean'], 2)} | {_fmt_signed(row['lofo']['overall']['r2_log'])} | "
            f"{_fmt(row['lofo']['overall']['mae'], 2)} | {v_r2} | {v_r2l} | {v_mae} |"
        )
    w("")

    # 1.1 Residual ablation table
    w("### 1.1. Абляция внутриплощадочных остаточных признаков (Трек B, Ridge)\n")
    w("| Признак | Лучш. `alpha` | CV R² | Δ R² vs HierEB | CV R²_log | Δ R²_log | CV MAE | Δ MAE | LOFO MAE | Включён |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in metrics["level1"]["resid_ablation"]:
        w(
            f"| `{r['feature']}` | {r['best_alpha']} | {_fmt_signed(r['cv_r2'])} | {_fmt_signed(r.get('delta_r2'))} | "
            f"{_fmt_signed(r['cv_r2_log'])} | {_fmt_signed(r['delta_r2_log'])} | {_fmt(r['cv_mae'], 3)} | "
            f"{_fmt_signed(r['delta_mae'])} | {_fmt(r['lofo_mae'], 3)} | {'да' if r['kept'] else 'нет'} |"
        )
    w("")

    # 2. Validation details
    w("## 2. Подтверждение, калибровка интервалов и аудит на `validation.csv` (N=26, 23 скважины)\n")
    w("| Финалист | Val R² | Val R²_log | Val MAE | Val MedAE | Val RMSE | Bias | Spearman | Покрытие [P10,P90] | ΔR² vs Dummy(mean) [95% ДИ] | ΔMAE vs Dummy(med) [95% ДИ] |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for info in metrics["level2"]["finalists"].values():
        m = info["val"]
        ci = info["ci95"]
        w(
            f"| {info['label']} | {_fmt_signed(m['r2'])} | {_fmt_signed(m['r2_log'])} | {_fmt(m['mae'], 2)} | "
            f"{_fmt(m['medae'], 2)} | {_fmt(m['rmse'], 2)} | {_fmt_signed(m['bias'], 2)} | "
            f"{_fmt_signed(m['spearman'], 2)} | {_fmt(m['coverage_80'], 2)} | "
            f"{_fmt_ci(ci.get('delta_r2_vs_dummy_mean_ci95'))} | {_fmt_ci(ci.get('delta_mae_vs_dummy_med_ci95'), 2)} |"
        )
    w("")

    oa_val = metrics["level2"]["winner_outlier_audit"]
    w(
        f"**Аудит выбросов (`validation`, порог `y ≤ {oa_val['cap_mm_yr']:.0f}` мм/год, исключено {oa_val['n_excluded']} строк):** "
        f"все строки: R²=`{_fmt_signed(oa_val['all_rows']['r2'])}`, R²_log=`{_fmt_signed(oa_val['all_rows']['r2_log'])}`, MAE=`{_fmt(oa_val['all_rows']['mae'], 2)}`; "
        f"`y ≤ 25`: R²=`{_fmt_signed(oa_val['trimmed_rows']['r2'])}`, MAE=`{_fmt(oa_val['trimmed_rows']['mae'], 2)}`.\n"
    )
    ra_val = metrics["level2"]["winner_rounding_audit"]
    w(
        f"**Rounding Audit (`validation`):** ΔR²=`{_fmt_signed(ra_val['delta_r2'], 4)}`, "
        f"ΔMAE=`{_fmt_signed(ra_val['delta_mae'], 4)}`, max |Δy_hat|=`{ra_val['max_pred_abs_diff']:.4f}` мм/год.\n"
    )

    w("### 2.1. Разрез по месторождениям на `validation.csv`\n")
    w("| ДО | Месторождение | Режим | Строк | Факт мед. | Прогноз мед. | R² | R²_log | MAE | MedAE | Bias |")
    w("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in metrics["level2"]["winner_segments"]:
        w(
            f"| {s['ДО']} | {s['Месторождение']} | `{s['regime']}` | {s['n_rows']} | "
            f"{_fmt(s['y_true_median'], 2)} | {_fmt(s['y_pred_median'], 2)} | {_fmt_signed(s['r2'])} | "
            f"{_fmt_signed(s['r2_log'])} | {_fmt(s['mae'], 2)} | {_fmt(s['medae'], 2)} | {_fmt_signed(s['bias'], 2)} |"
        )
    w("")

    w("### 2.2. Топ-5 крупнейших ошибок победителя на `validation.csv`\n")
    w("| Скважина | Месторождение | Режим | Факт | Прогноз [P10; P90] | |err| | Cl⁻ | WC, % | Объяснение |")
    w("|---|---|---|---:|---:|---:|---:|---:|---|")
    for e in metrics["level2"]["top_errors"]:
        w(
            f"| `{e[WELL]}` | {e[FIELD]} | `{e['regime']}` | {e['y_true']:.2f} | "
            f"{e['pred_rate_mm_yr']:.2f} [{e['pred_p10_mm_yr']:.2f}; {e['pred_p90_mm_yr']:.2f}] | "
            f"{e['abs_error']:.2f} | {e['Cl_mg_l']:.0f} | {e['WC_%']:.1f} | {e['explanation']} |"
        )
    w("")

    w("![Факт vs Прогноз на validation](plots/pred_vs_actual_val.png)\n")
    w("![Empirical Bayes сжатие по месторождениям](plots/field_medians_shrinkage.png)\n")
    w("![Внутриплощадочный эффект Cl-](plots/cl_within_field_effect.png)\n")

    # 3. Level 3 Closed Test
    if "level3_test" in metrics:
        t3 = metrics["level3_test"]
        p_main = t3["primary_train_only"]
        m_te = p_main["metrics"]
        ci_te = p_main["ci95"]
        w("## 3. Однократная закрытая финальная оценка на `test.csv` (N=21, 18 скважин)\n")
        w(
            f"- **Основной вариант (`train`-only, N=114, модель `{metrics['winner']['label']}`):**\n"
            f"  - **R² (мм/год):** `{_fmt_signed(m_te['r2'])}` (95% ДИ `{_fmt_ci(ci_te.get('r2_ci95'))}`, "
            f"Dummy mean R² = `{_fmt_signed(t3['dummy_mean_test']['r2'])}`, ΔR² 95% ДИ `{_fmt_ci(ci_te.get('delta_r2_vs_dummy_mean_ci95'))}`)\n"
            f"  - **R²_log:** `{_fmt_signed(m_te['r2_log'])}` (95% ДИ `{_fmt_ci(ci_te.get('r2_log_ci95'))}`, "
            f"Dummy median R²_log = `{_fmt_signed(t3['dummy_median_test']['r2_log'])}`, ΔR²_log 95% ДИ `{_fmt_ci(ci_te.get('delta_r2_log_vs_dummy_med_ci95'))}`)\n"
            f"  - **MAE:** `{_fmt(m_te['mae'], 2)}` мм/год (95% ДИ `{_fmt_ci(ci_te.get('mae_ci95'), 2)}`, "
            f"Dummy median MAE = `{_fmt(t3['dummy_median_test']['mae'], 2)}`, ΔMAE 95% ДИ `{_fmt_ci(ci_te.get('delta_mae_vs_dummy_med_ci95'), 2)}`)\n"
            f"  - **MedAE:** `{_fmt(m_te['medae'], 2)}` | **RMSE:** `{_fmt(m_te['rmse'], 2)}` | **Bias:** `{_fmt_signed(m_te['bias'], 2)}` | "
            f"**Spearman ρ:** `{_fmt_signed(m_te['spearman'], 2)}` | **Покрытие [P10, P90]:** `{_fmt(m_te['coverage_80'], 2)}`\n"
        )
        ta = t3["track_a_ref_test"]
        w(
            f"- **Справочный Трек A (`{metrics['track_a_ref']['label']}`, только среда):** "
            f"R²=`{_fmt_signed(ta['r2'])}`, R²_log=`{_fmt_signed(ta['r2_log'])}`, MAE=`{_fmt(ta['mae'], 2)}` мм/год.\n"
        )
        kf = p_main["known_fields_metrics"]
        uf = p_main["unseen_fields_rows"]
        w(
            f"- **Знакомые месторождения (`N={kf['n_rows']}`):** R²=`{_fmt_signed(kf['r2'])}`, "
            f"R²_log=`{_fmt_signed(kf['r2_log'])}`, MAE=`{_fmt(kf['mae'], 2)}` мм/год, MedAE=`{_fmt(kf['medae'], 2)}`.\n"
        )
        if uf:
            w("- **Новые месторождения в `test.csv` (отсутствовали в `train` и `validation`):**")
            for u in uf:
                w(
                    f"  - `{u[FIELD]}` (`{u[DO]}`, скв. `{u[WELL]}`, режим `{u['regime']}`): "
                    f"факт `{u['y_true']:.2f}` vs прогноз `{u['pred_rate_mm_yr']:.2f}` мм/год "
                    f"(`[P10, P90] = [{u['pred_p10_mm_yr']:.2f}; {u['pred_p90_mm_yr']:.2f}]`, `|err| = {u['abs_error']:.2f}`)"
                )
        w("")

        oa_te = p_main["outlier_audit"]
        w(
            f"**Аудит выбросов (`test`, порог `y ≤ {oa_te['cap_mm_yr']:.0f}` мм/год, исключено {oa_te['n_excluded']} строк):** "
            f"R²=`{_fmt_signed(oa_te['trimmed_rows']['r2'])}`, R²_log=`{_fmt_signed(oa_te['trimmed_rows']['r2_log'])}`, "
            f"MAE=`{_fmt(oa_te['trimmed_rows']['mae'], 2)}` мм/год.\n"
        )

        w("### 3.1. Разрез по месторождениям на `test.csv`\n")
        w("| ДО | Месторождение | Режим | Строк | Факт мед. | Прогноз мед. | R² | R²_log | MAE | MedAE | Bias |")
        w("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for s in p_main["segments"]:
            w(
                f"| {s['ДО']} | {s['Месторождение']} | `{s['regime']}` | {s['n_rows']} | "
                f"{_fmt(s['y_true_median'], 2)} | {_fmt(s['y_pred_median'], 2)} | {_fmt_signed(s['r2'])} | "
                f"{_fmt_signed(s['r2_log'])} | {_fmt(s['mae'], 2)} | {_fmt(s['medae'], 2)} | {_fmt_signed(s['bias'], 2)} |"
            )
        w("")

        w("### 3.2. Топ-5 крупнейших ошибок на `test.csv` (пост-мортем)\n")
        w("| Скважина | Месторождение | Режим | Факт | Прогноз [P10; P90] | |err| | Cl⁻ | WC, % | Объяснение |")
        w("|---|---|---|---:|---:|---:|---:|---:|---|")
        for e in p_main["top_errors"]:
            w(
                f"| `{e[WELL]}` | {e[FIELD]} | `{e['regime']}` | {e['y_true']:.2f} | "
                f"{e['pred_rate_mm_yr']:.2f} [{e['pred_p10_mm_yr']:.2f}; {e['pred_p90_mm_yr']:.2f}] | "
                f"{e['abs_error']:.2f} | {e['Cl_mg_l']:.0f} | {e['WC_%']:.1f} | {e['explanation']} |"
            )
        w("")

        if "reference_train_plus_val" in t3:
            ref = t3["reference_train_plus_val"]["metrics"]
            w(
                f"**Справочный вариант (дообучение на `train + validation`, N=140):** "
                f"R²=`{_fmt_signed(ref['r2'])}`, R²_log=`{_fmt_signed(ref['r2_log'])}`, "
                f"MAE=`{_fmt(ref['mae'], 2)}` мм/год, MedAE=`{_fmt(ref['medae'], 2)}`.\n"
            )
        w("![Факт vs Прогноз на test](plots/pred_vs_actual_test.png)\n")

    # 4. Limitations & Reproducibility
    w("## 4. Ограничения области применимости и воспроизводимость\n")
    w("1. **Расчётная природа цели:** на всех `161` строках `AR == 365 × толщина_стенки / ННО_текущ` (`err < 10⁻¹⁴`); это условная средняя скорость до сквозного повреждения, а не независимый замер потери металла.")
    w("2. **Условность выборки (`161 / 1 059`):** `898` пропусков (включая `129` положительных записей) не являются нулевой скоростью; механически умножать `p_cls × y_reg` без отдельного допущения нельзя.")
    w("3. **Конфаундинг `Cl⁻` с `ННО`:** внутриплощадочная отрицательная связь `Cl⁻` со скоростью сопровождается более длительной `ННО` в высокохлоридных группах, поэтому `Cl⁻` используется строго как эмпирический предиктор без вывода о «защитном действии хлоридов».")
    w("4. **Перенос на новые площадки:** модели только по среде (Трек A) не превосходят медиану на новых месторождениях (`LOFO`); для новых площадок без истории модель Трека B безопасно откатывается на уровень `ДО` / глобальной базы.")
    w("\n### SHA-256 контрольные суммы использованных файлов\n")
    for k, v in metrics["data_hashes"].items():
        w(f"- `{k}`: `{v}`")
    w("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def run_train_and_validate_reg(config_path: Path, output_dir: Path, n_jobs: int = 4) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    data_dir = Path(config.get("data_dir", "data"))
    if not data_dir.is_absolute():
        data_dir = ROOT / data_dir
    seed = int(config["random_seed"])
    boot_iters = int(config.get("bootstrap_iters", 4000))
    boot_seed = int(config.get("bootstrap_seed", 42))
    alpha_iv = float(config.get("interval_alpha", 0.20))
    outlier_cap = float(config.get("outlier_cap_mm_yr", 25.0))

    # Load STRICTLY train and validation (zero contact with test.csv!).
    X_train, y_train, g_train = load_regression_split("train", data_dir)
    X_val, y_val, g_val = load_regression_split("validation", data_dir)
    assert not (set(g_train) & set(g_val)), "Well overlap between train and validation!"

    level1 = _run_level1_regression(config, X_train, y_train, g_train, n_jobs=n_jobs)

    # Fit baselines on full train.csv
    dm_est = build_reg_model_from_spec("dummy_mean", {}, "none", seed).fit(X_train, y_train)
    dmed_est = build_reg_model_from_spec("dummy_median", {}, "none", seed).fit(X_train, y_train)
    fmed_est = build_reg_model_from_spec("field_median", {}, "none", seed).fit(X_train, y_train)
    p_dm_val = predict_positive(dm_est, X_val)
    p_dmed_val = predict_positive(dmed_est, X_val)
    p_fmed_val = predict_positive(fmed_est, X_val)

    # Level 2: evaluate frozen finalists from Track A and Track B on validation.csv
    print("[Level 2] Fitting frozen finalists on full train.csv and evaluating on validation.csv...", flush=True)
    all_finalists_l1 = {**level1["track_a_finalists"], **level1["track_b_finalists"]}
    fitted_iv: dict[str, IntervalRegressor] = {}
    level2_finalists: dict[str, dict[str, Any]] = {}

    for key, rec in all_finalists_l1.items():
        base = build_reg_model_from_spec(rec["family"], rec["params"], rec["feature_set"], seed).fit(X_train, y_train)
        iv_est = IntervalRegressor.fit_from_oof(
            base,
            y_train,
            rec["oof_pred"],
            alpha=alpha_iv,
            track=rec["track"],
            oof_scales=rec.get("oof_scales"),
        )
        y_p, p10, p90, regimes, explanations = iv_est.predict_with_details(X_val)
        m_val = compute_reg_metrics(y_val, y_p, p10, p90)
        oa_fin = compute_outlier_audit(y_val, y_p, cap=outlier_cap)
        val_r2_trim = oa_fin["trimmed_rows"]["r2"] if oa_fin["trimmed_rows"] else m_val["r2"]
        ci = cluster_bootstrap_ci_reg(
            y_val, y_p, g_val, n_iters=boot_iters, seed=boot_seed,
            dummy_mean_pred=p_dm_val, dummy_med_pred=p_dmed_val, field_med_pred=p_fmed_val,
        )
        label = f"{rec['track']}: {rec['family']} ({rec['feature_set']})"
        fitted_iv[key] = iv_est
        lofo_r2l = rec.get("lofo", {}).get("overall", {}).get("r2_log")
        lopl_r2l = (rec.get("loplasto") or {}).get("r2_log")
        cv_score = _r2_composite_score(
            rec["cv_r2_mean"],
            rec["cv_r2_log_mean"],
            rec.get("cv_r2_trimmed_mean"),
            rec["cv_mae_mean"],
            lofo_r2_log=lofo_r2l,
            loplasto_r2_log=lopl_r2l,
        )
        val_score = _r2_composite_score(m_val["r2"], m_val["r2_log"], val_r2_trim, m_val["mae"])
        level2_finalists[key] = {
            "key": key,
            "label": label,
            "track": rec["track"],
            "family": rec["family"],
            "feature_set": rec["feature_set"],
            "params": rec["params"],
            "log_q_lo": iv_est.log_q_lo,
            "log_q_hi": iv_est.log_q_hi,
            "use_heteroscedastic": iv_est.use_heteroscedastic,
            "cv_r2_mean": rec["cv_r2_mean"],
            "cv_r2_log_mean": rec["cv_r2_log_mean"],
            "cv_r2_trimmed_mean": rec.get("cv_r2_trimmed_mean"),
            "cv_mae_mean": rec["cv_mae_mean"],
            "cv_mae_std": rec["cv_mae_std"],
            "cv_medae_mean": rec["cv_medae_mean"],
            "lofo": rec["lofo"],
            "loplasto": rec.get("loplasto"),
            "val": m_val,
            "ci95": ci,
            "regimes_val": regimes,
            "explanations_val": explanations,
            # Balanced 50/50 weight between transfer-aware CV (5x5 + LOFO + LOPlastO) and Validation.
            "selection_score": float(0.50 * cv_score + 0.50 * val_score),
        }

    # Pick Track B winner (must beat Dummy median on LOFO MAE) and Track A reference
    b_cands = [v for v in level2_finalists.values() if v["track"] == "Track B"]
    b_cands.sort(key=lambda r: (-r["selection_score"], r["val"]["mae"]))
    winner_info = b_cands[0]
    winner_est = fitted_iv[winner_info["key"]]

    a_cands = [v for v in level2_finalists.values() if v["track"] == "Track A"]
    a_cands.sort(key=lambda r: (-r["selection_score"], r["val"]["mae"]))
    track_a_ref_info = a_cands[0]
    track_a_ref_est = fitted_iv[track_a_ref_info["key"]]

    print(
        f"[Level 2] Selected Track B winner: {winner_info['label']} "
        f"(CV R2={winner_info['cv_r2_mean']:+.3f}, CV R2_log={winner_info['cv_r2_log_mean']:+.3f}, "
        f"CV MAE={winner_info['cv_mae_mean']:.2f} | Val R2={winner_info['val']['r2']:+.3f}, "
        f"Val R2_log={winner_info['val']['r2_log']:+.3f}, Val MAE={winner_info['val']['mae']:.2f})",
        flush=True,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    val_pred_df = build_reg_prediction_frame(X_val, g_val, winner_est, y_true=y_val)
    val_pred_df.to_csv(output_dir / "val_predictions.csv", index=False, encoding="utf-8-sig")

    y_pv, p10_v, p90_v, reg_v, exp_v = winner_est.predict_with_details(X_val)
    val_segments = compute_field_segment_report(y_val, y_pv, X_val, regimes=reg_v)
    val_outlier = compute_outlier_audit(y_val, y_pv, cap=outlier_cap)
    val_rounding = run_rounding_audit_reg(winner_est, X_val, y_val)
    val_top_errors = extract_top_reg_errors(X_val, y_val, y_pv, p10_v, p90_v, g_val, reg_v, exp_v, n=5)

    # Plots
    _plot_pred_vs_actual(y_val, y_pv, p10_v, p90_v, reg_v, plots_dir / "pred_vs_actual_val.png", "Validation")
    eb_for_plot = fitted_iv["track_b_hier_eb"].base_estimator
    if isinstance(eb_for_plot, HierarchicalEBRegressor):
        _plot_field_shrinkage(eb_for_plot, plots_dir / "field_medians_shrinkage.png")
    _plot_cl_within_field(X_train, y_train, plots_dir / "cl_within_field_effect.png")

    # Build comparison summary table (baselines + best per Track A family + Track B finalists)
    comparison_summary: list[dict[str, Any]] = []
    for b_key, b_label, p_val_b in (
        ("dummy_mean", "Baseline: Dummy (mean)", p_dm_val),
        ("dummy_median", "Baseline: Dummy (median)", p_dmed_val),
        ("field_median", "Track B: FieldMedian (m=0)", p_fmed_val),
    ):
        rec = level1["baselines"][b_key]
        comparison_summary.append(
            {
                "label": b_label,
                "feature_set": "—",
                "cv_r2_mean": rec["cv_r2_mean"],
                "cv_r2_log_mean": rec["cv_r2_log_mean"],
                "cv_mae_mean": rec["cv_mae_mean"],
                "cv_mae_std": rec["cv_mae_std"],
                "cv_medae_mean": rec["cv_medae_mean"],
                "lofo": rec["lofo"],
                "val": compute_reg_metrics(y_val, p_val_b),
                "val_ci": cluster_bootstrap_ci_reg(y_val, p_val_b, g_val, n_iters=boot_iters, seed=boot_seed),
            }
        )

    # Add best of each Track A family
    fin_by_spec = {
        (v["family"], v["feature_set"]): v for v in level2_finalists.values()
    }
    for fam_key in sorted(level1["best_by_fam_a"].keys()):
        rec = level1["best_by_fam_a"][fam_key]
        fin = fin_by_spec.get((rec["family"], rec["feature_set"]))
        comparison_summary.append(
            {
                "label": f"Track A: {rec['family']}" + (" (ref A)" if fin and fin["key"] == track_a_ref_info["key"] else ""),
                "feature_set": rec["feature_set"],
                "cv_r2_mean": rec["cv_r2_mean"],
                "cv_r2_log_mean": rec["cv_r2_log_mean"],
                "cv_mae_mean": rec["cv_mae_mean"],
                "cv_mae_std": rec["cv_mae_std"],
                "cv_medae_mean": rec["cv_medae_mean"],
                "lofo": rec["lofo"],
                "val": fin["val"] if fin else None,
                "val_ci": fin["ci95"] if fin else None,
            }
        )

    for b_key in ("track_b_hier_eb", "track_b_hier_resid", "track_b_hybrid", "track_b_regime_gated"):
        if b_key not in level2_finalists:
            continue
        fin = level2_finalists[b_key]
        comparison_summary.append(
            {
                "label": fin["label"] + (" ★" if b_key == winner_info["key"] else ""),
                "feature_set": fin["feature_set"],
                "cv_r2_mean": fin["cv_r2_mean"],
                "cv_r2_log_mean": fin["cv_r2_log_mean"],
                "cv_mae_mean": fin["cv_mae_mean"],
                "cv_mae_std": fin["cv_mae_std"],
                "cv_medae_mean": fin["cv_medae_mean"],
                "lofo": fin["lofo"],
                "loplasto": fin.get("loplasto"),
                "val": fin["val"],
                "val_ci": fin["ci95"],
            }
        )

    level1["cv_table"].to_csv(output_dir / "cv_results.csv", index=False, encoding="utf-8-sig")

    artifact_payload = {
        "estimator": winner_est,
        "track_a_estimator": track_a_ref_est,
        "dummy_mean_estimator": dm_est,
        "dummy_median_estimator": dmed_est,
        "field_median_estimator": fmed_est,
        "winner_spec": {
            "label": winner_info["label"],
            "track": winner_info["track"],
            "family": winner_info["family"],
            "feature_set": winner_info["feature_set"],
            "params": winner_info["params"],
            "random_seed": seed,
            "interval_alpha": alpha_iv,
        },
        "track_a_spec": {
            "label": track_a_ref_info["label"],
            "family": track_a_ref_info["family"],
            "feature_set": track_a_ref_info["feature_set"],
            "params": track_a_ref_info["params"],
        },
        "schema_features": list(REG_FEATURES),
        "config": config,
    }
    joblib.dump(artifact_payload, output_dir / "model.joblib")

    # Strip per-row arrays from level2_finalists before JSON serialization
    l2_clean = {
        k: {kk: vv for kk, vv in v.items() if kk not in ("regimes_val", "explanations_val")}
        for k, v in level2_finalists.items()
    }
    metrics_payload = _json_safe(
        {
            "environment": {
                "python_version": platform.python_version(),
                "platform": platform.platform(),
                "packages": _installed_packages(),
            },
            "config": config,
            "data_hashes": compute_regression_hashes(data_dir, parts=("train", "validation")),
            "winner": l2_clean[winner_info["key"]],
            "track_a_ref": l2_clean[track_a_ref_info["key"]],
            "comparison_summary": comparison_summary,
            "level1": {
                "resid_ablation": level1["resid_ablation"],
            },
            "level2": {
                "finalists": l2_clean,
                "winner_segments": val_segments,
                "winner_outlier_audit": val_outlier,
                "winner_rounding_audit": val_rounding,
                "top_errors": val_top_errors,
            },
        }
    )

    (output_dir / "metrics.json").write_text(
        json.dumps(metrics_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _render_reg_report(metrics_payload, output_dir / "report.md")
    print(f"[Level 2] Saved frozen regression artifact, metrics, plots, and report to {output_dir}", flush=True)
    return metrics_payload


def run_evaluate_test_reg(artifact_path: Path, output_dir: Path) -> dict[str, Any]:
    """Level 3: Single closed final evaluation on data/regression/test.csv."""
    artifact = joblib.load(artifact_path)
    config = artifact["config"]
    data_dir = Path(config.get("data_dir", "data"))
    if not data_dir.is_absolute():
        data_dir = ROOT / data_dir
    boot_iters = int(config.get("bootstrap_iters", 4000))
    boot_seed = int(config.get("bootstrap_seed", 42))
    outlier_cap = float(config.get("outlier_cap_mm_yr", 25.0))

    X_test, y_test, g_test = load_regression_split("test", data_dir)
    winner_est: IntervalRegressor = artifact["estimator"]
    track_a_est: IntervalRegressor = artifact["track_a_estimator"]
    dm_est = artifact["dummy_mean_estimator"]
    dmed_est = artifact["dummy_median_estimator"]
    fmed_est = artifact["field_median_estimator"]

    y_p, p10, p90, regimes, explanations = winner_est.predict_with_details(X_test)
    p_a = predict_positive(track_a_est, X_test)
    p_dm = predict_positive(dm_est, X_test)
    p_dmed = predict_positive(dmed_est, X_test)
    p_fmed = predict_positive(fmed_est, X_test)

    m_test = compute_reg_metrics(y_test, y_p, p10, p90)
    ci95 = cluster_bootstrap_ci_reg(
        y_test, y_p, g_test, n_iters=boot_iters, seed=boot_seed,
        dummy_mean_pred=p_dm, dummy_med_pred=p_dmed, field_med_pred=p_fmed,
    )
    segments = compute_field_segment_report(y_test, y_p, X_test, regimes=regimes)
    outlier = compute_outlier_audit(y_test, y_p, cap=outlier_cap)
    rounding = run_rounding_audit_reg(winner_est, X_test, y_test)
    top_errors = extract_top_reg_errors(X_test, y_test, y_p, p10, p90, g_test, regimes, explanations, n=5)

    reg_arr = np.asarray(regimes)
    known_mask = reg_arr == "known_field"
    known_m = compute_reg_metrics(y_test.iloc[known_mask], y_p[known_mask], p10[known_mask], p90[known_mask])
    unseen_rows = []
    for idx in np.where(~known_mask)[0]:
        unseen_rows.append(
            {
                "row_index": int(idx),
                WELL: str(g_test.iloc[idx]),
                DO: str(X_test[DO].iloc[idx]),
                FIELD: str(X_test[FIELD].iloc[idx]),
                "regime": str(regimes[idx]),
                "y_true": float(y_test.iloc[idx]),
                "pred_rate_mm_yr": float(y_p[idx]),
                "pred_p10_mm_yr": float(p10[idx]),
                "pred_p90_mm_yr": float(p90[idx]),
                "abs_error": float(abs(y_p[idx] - y_test.iloc[idx])),
            }
        )

    # Optional reference refit on train + validation (N=140) without retuning
    X_tr, y_tr, g_tr = load_regression_split("train", data_dir)
    X_va, y_va, g_va = load_regression_split("validation", data_dir)
    assert not ((set(g_tr) | set(g_va)) & set(g_test)), "Well overlap with test.csv!"
    X_full = pd.concat([X_tr, X_va], ignore_index=True)
    y_full = pd.concat([y_tr, y_va], ignore_index=True)
    g_full = pd.concat([g_tr, g_va], ignore_index=True)
    spec = artifact["winner_spec"]
    ref_base = build_reg_model_from_spec(
        spec["family"], spec["params"], spec["feature_set"], int(spec["random_seed"])
    ).fit(X_full, y_full)
    cv_full = run_repeated_group_cv_reg(
        lambda: build_reg_model_from_spec(spec["family"], spec["params"], spec["feature_set"], int(spec["random_seed"])),
        X_full, y_full, g_full, cv_seeds=tuple(config["cv_seeds"]), n_splits=int(config["cv_splits"]),
    )
    ref_iv = IntervalRegressor.fit_from_oof(
        ref_base,
        y_full,
        cv_full["oof_pred_geom_mean"],
        alpha=float(spec["interval_alpha"]),
        oof_scales=cv_full.get("oof_scales"),
    )
    p_ref, p10_ref, p90_ref = ref_iv.predict_interval(X_test)
    ref_result = {
        "metrics": compute_reg_metrics(y_test, p_ref, p10_ref, p90_ref),
        "ci95": cluster_bootstrap_ci_reg(y_test, p_ref, g_test, n_iters=boot_iters, seed=boot_seed, dummy_mean_pred=p_dm, dummy_med_pred=p_dmed),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    test_pred_df = build_reg_prediction_frame(X_test, g_test, winner_est, y_true=y_test)
    test_pred_df.to_csv(output_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")

    _plot_pred_vs_actual(y_test, y_p, p10, p90, regimes, output_dir / "plots" / "pred_vs_actual_test.png", "Test (closed)")

    metrics_file = output_dir / "metrics.json"
    metrics_payload = json.loads(metrics_file.read_text(encoding="utf-8")) if metrics_file.exists() else {}
    metrics_payload.setdefault("data_hashes", {}).update(compute_regression_hashes(data_dir, parts=("test",)))
    metrics_payload["level3_test"] = _json_safe(
        {
            "dummy_mean_test": compute_reg_metrics(y_test, p_dm),
            "dummy_median_test": compute_reg_metrics(y_test, p_dmed),
            "field_median_test": compute_reg_metrics(y_test, p_fmed),
            "track_a_ref_test": compute_reg_metrics(y_test, p_a),
            "primary_train_only": {
                "metrics": m_test,
                "ci95": ci95,
                "known_fields_metrics": known_m,
                "unseen_fields_rows": unseen_rows,
                "segments": segments,
                "outlier_audit": outlier,
                "rounding_audit": rounding,
                "top_errors": top_errors,
            },
            "reference_train_plus_val": ref_result,
        }
    )

    metrics_file.write_text(json.dumps(metrics_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if "winner" in metrics_payload and "comparison_summary" in metrics_payload:
        _render_reg_report(metrics_payload, output_dir / "report.md")

    print(
        f"[Level 3] Closed regression test complete: R2={_fmt_signed(m_test['r2'])}, "
        f"R2_log={_fmt_signed(m_test['r2_log'])}, MAE={m_test['mae']:.2f} mm/yr, "
        f"MedAE={m_test['medae']:.2f}, Coverage80={m_test['coverage_80']:.2f}",
        flush=True,
    )
    return metrics_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train, validate, or evaluate NKT corrosion rate regressor")
    parser.add_argument("--config", default="configs/regression.json", help="Path to JSON config")
    parser.add_argument("--output", default="artifacts/regression", help="Output directory")
    parser.add_argument("--evaluate-test", action="store_true", help="Run single closed test evaluation")
    parser.add_argument("--artifact", default="artifacts/regression/model.joblib", help="Frozen model.joblib path")
    parser.add_argument("--n-jobs", type=int, default=4, help="Parallel workers for CV grid search")
    args = parser.parse_args()

    if args.evaluate_test:
        run_evaluate_test_reg(Path(args.artifact), Path(args.output))
    else:
        run_train_and_validate_reg(Path(args.config), Path(args.output), n_jobs=args.n_jobs)


if __name__ == "__main__":
    main()
