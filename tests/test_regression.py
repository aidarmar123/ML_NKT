"""Tests for the regression dataset contract (TZ_regression Section 8.1)."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from scripts.prepare_regression import (
    DO,
    FIELD,
    NNO_COL,
    PARTS,
    PLAST,
    REG_CATS,
    REG_COLUMNS,
    REG_NUMERIC,
    REG_TARGET,
    ROOT,
    WALL_COL,
    WELL,
)

P_RES = "Давление пластовое, атм"
FORBIDDEN_IN_DATASET = {
    WALL_COL,
    NNO_COL,
    "Диаметр НКТ",
    "Факты выявления коррозии НКТ на скважине",
    "Тип повреждения",
    "Степень достоверности данных по повреждениям",
    "Отказы за весь период, кол-во",
    "Глубина перфорации, м",
}


def test_regression_data_contract():
    """Verify 114/26/21 rows, 24 clean columns, 0 well overlap, NaNs, and formula audit."""
    expected_rows = {"train": 114, "validation": 26, "test": 21}
    expected_wells = {"train": 106, "validation": 23, "test": 18}
    expected_p_res_na = {"train": 6, "validation": 2, "test": 1}
    well_sets: dict[str, set[str]] = {}

    for part in PARTS:
        reg = pd.read_csv(
            ROOT / f"data/regression/{part}.csv",
            encoding="utf-8-sig",
            dtype={WELL: str, DO: str, FIELD: str, PLAST: str, **{c: str for c in REG_CATS}},
        )
        assert tuple(reg.columns) == REG_COLUMNS
        assert len(reg.columns) == 24
        assert not (FORBIDDEN_IN_DATASET & set(reg.columns))
        assert len(reg) == expected_rows[part]
        assert reg[WELL].nunique() == expected_wells[part]

        y = pd.to_numeric(reg[REG_TARGET], errors="raise")
        assert np.all(np.isfinite(y)) and (y > 0).all()

        for col in (WELL, DO, FIELD, PLAST, *REG_CATS):
            assert reg[col].isna().sum() == 0
            assert (reg[col].str.strip() != "").all()

        for col in REG_NUMERIC:
            vals = pd.to_numeric(reg[col], errors="raise")
            na_count = int(vals.isna().sum())
            if col == P_RES:
                assert na_count == expected_p_res_na[part]
            else:
                assert na_count == 0, f"Unexpected NaNs in {part}.{col}: {na_count}"

        # Formula audit against source data/splits
        sp = pd.read_csv(ROOT / f"data/splits/{part}.csv", encoding="utf-8-sig", dtype={WELL: str})
        sp_reg = sp[sp[REG_TARGET].notna() & (sp[REG_TARGET].astype(str).str.strip() != "")].reset_index(drop=True)
        assert len(sp_reg) == len(reg)
        assert sp_reg[WELL].equals(reg[WELL])
        wall = pd.to_numeric(sp_reg[WALL_COL], errors="raise")
        nno = pd.to_numeric(sp_reg[NNO_COL], errors="raise")
        assert float((y - 365.0 * wall / nno).abs().max()) < 1e-9

        well_sets[part] = set(reg[WELL])

    for a, b in combinations(PARTS, 2):
        assert not (well_sets[a] & well_sets[b]), f"Well overlap between {a} and {b}"


def test_regression_train_groupkfold_no_well_overlap():
    """Verify GroupKFold(n_splits=5) on train.csv yields disjoint well groups across folds."""
    train = pd.read_csv(ROOT / "data/regression/train.csv", encoding="utf-8-sig", dtype={WELL: str})
    groups = train[WELL]
    gkf = GroupKFold(n_splits=5)
    for tr_idx, va_idx in gkf.split(train, train[REG_TARGET], groups=groups):
        assert set(groups.iloc[tr_idx]).isdisjoint(set(groups.iloc[va_idx]))


# --- Pipeline tests (TZ_regression Section 8.2 - 8.7) ---

from pathlib import Path
import joblib
import pytest

from src.regression.data import (
    CL,
    ESP_MODE,
    FORBIDDEN_REGRESSION_COLUMNS,
    P_WH,
    load_regression_split,
)
from src.regression.evaluate import predict_positive, run_loplasto_audit_reg
from src.regression.features import RegressionFeatureBuilder
from src.regression.models import (
    IntervalRegressor,
    make_catboost_reg,
    make_dummy_reg,
    make_et_reg,
    make_hierarchical_eb,
    make_huber_reg,
    make_hybrid_reg,
    make_quantile_l1_reg,
    make_regime_gated_reg,
    make_rf_reg,
    make_ridge_reg,
    make_svr_reg,
    make_track_a_ensemble,
)
from src.regression.predict import predict_reg_csv


@pytest.fixture(scope="module")
def reg_train_val():
    X_tr, y_tr, g_tr = load_regression_split("train")
    X_va, y_va, g_va = load_regression_split("validation")
    return X_tr, y_tr, g_tr, X_va, y_va, g_va


@pytest.fixture(scope="module")
def fitted_reg_models(reg_train_val):
    X_tr, y_tr, _, _, _, _ = reg_train_val
    models = {
        "dummy_mean": make_dummy_reg("mean"),
        "dummy_median": make_dummy_reg("median"),
        "ridge_raw": make_ridge_reg("R0_core8", alpha=10.0, use_log_target=False),
        "ridge_log": make_ridge_reg("R1_ext", alpha=10.0, use_log_target=True, use_duan_smearing=True),
        "ridge_compact_sqrt": make_ridge_reg("R_compact", alpha=30.0, target_transform="sqrt", train_cap=25.0),
        "huber_log": make_huber_reg("R0_core8", alpha=10.0, epsilon=1.35),
        "quantile_l1": make_quantile_l1_reg("R0_core8", alpha=0.2),
        "svr_compact": make_svr_reg("R_compact", C=1.5, epsilon=0.15),
        "rf_compact": make_rf_reg("R_compact", n_estimators=60, max_depth=5, random_seed=42),
        "et_compact": make_et_reg("R_compact", n_estimators=60, max_depth=6, random_seed=42),
        "catboost_rmse": make_catboost_reg("R_compact", depth=2, iterations=80, learning_rate=0.05, l2_leaf_reg=10.0, loss_function="RMSE", target_transform="sqrt", train_cap=25.0, include_esp=True, random_seed=42),
        "track_a_ens": make_track_a_ensemble("R_compact", train_cap=25.0, include_ridge=True, random_seed=42),
        "track_a_top7": make_track_a_ensemble("R_top7", train_cap=None, target_transform="log", blend_mode="geom", random_seed=42),
        "hier_eb": make_hierarchical_eb(m_field=2.0, m_do=1.0, m_plast=2.0, stat="mean", target_transform="sqrt", train_cap=25.0),
        "hier_resid": make_hierarchical_eb(m_field=2.0, m_do=1.0, m_plast=2.0, stat="mean", target_transform="sqrt", train_cap=25.0, residual_features=(CL,), residual_model="ridge", residual_alpha=20.0),
        "hybrid": make_hybrid_reg(
            eb_params=dict(m_field=1.0, m_do=1.0, m_plast=1.5, stat="mean", target_transform="log", train_cap=25.0),
            env_feature_set="R_top7",
            env_train_cap=None,
            env_target_transform="log",
            blend_mode="geom",
            w_eb=0.50,
            random_seed=42,
        ),
        "regime_gated": make_regime_gated_reg(
            eb_params=dict(m_field=1.5, m_do=1.0, m_plast=2.0, stat="mean", target_transform="log", train_cap=25.0),
            env_feature_set="R_top7",
            env_train_cap=None,
            env_target_transform="log",
            tau_regime=1.25,
            random_seed=42,
        ),
    }
    for est in models.values():
        est.fit(X_tr, y_tr)
    return models


def test_no_formula_or_diameter_leakage(reg_train_val):
    """TZ_regression 8.2: formula columns, Диаметр НКТ, and post-diagnostic columns are rejected; DO/FIELD stripped from Track A."""
    X_tr, y_tr, _, X_va, _, _ = reg_train_val
    assert not (FORBIDDEN_REGRESSION_COLUMNS & set(X_tr.columns))

    for fs in ("R1_ext", "R_compact", "R_top7", "R_top7_hydro", "R_top7_phys"):
        fb = RegressionFeatureBuilder(feature_set=fs).fit(X_tr, y_tr)
        X_a = fb.transform(X_va)
        assert DO not in X_a.columns and FIELD not in X_a.columns and PLAST not in X_a.columns

    hier = make_hierarchical_eb(residual_features=(CL,)).fit(X_tr, y_tr)
    rg = make_regime_gated_reg(
        eb_params=dict(m_field=1.5, m_do=1.0, m_plast=2.0, stat="mean", target_transform="log", train_cap=25.0),
        env_feature_set="R_top7_phys",
        random_seed=42,
    ).fit(X_tr, y_tr)
    for bad_col in (
        WALL_COL,
        NNO_COL,
        "Диаметр НКТ",
        "Тип повреждения",
        "Отказы за весь период, кол-во",
        "Степень достоверности данных по повреждениям",
        "Глубина перфорации, м",
        "Газовый фактор м3/т",
        "Feобщ",
        "марка стали",
    ):
        X_bad = X_tr.iloc[:4].copy()
        X_bad[bad_col] = 1.0
        with pytest.raises(ValueError, match="Forbidden/leakage"):
            fb.transform(X_bad)
        with pytest.raises(ValueError, match="Forbidden/leakage"):
            hier.predict(X_bad)
        with pytest.raises(ValueError, match="Forbidden/leakage"):
            rg.predict(X_bad)


def test_unseen_field_and_do_fallback(reg_train_val, fitted_reg_models):
    """TZ_regression 8.3: unseen fields (C02_626, C02_746), unseen DO, and unseen ESP='ПДД' predict >0 cleanly."""
    _, _, _, X_va, _, _ = reg_train_val
    X_edge = X_va.iloc[:4].copy().reset_index(drop=True)
    X_edge.loc[0, DO] = "C01_391"
    X_edge.loc[0, FIELD] = "C02_626"
    X_edge.loc[1, DO] = "C01_391"
    X_edge.loc[1, FIELD] = "C02_746"
    X_edge.loc[2, DO] = "NEW_DO"
    X_edge.loc[2, FIELD] = "NEW_FIELD"
    X_edge.loc[2, PLAST] = "NEW_PLAST"
    X_edge.loc[3, PLAST] = "UNSEEN_PLAST_ON_KNOWN_FIELD"
    X_edge.loc[3, ESP_MODE] = "ПДД"

    for name, est in fitted_reg_models.items():
        p = predict_positive(est, X_edge)
        assert p.shape == (4,), f"{name}: wrong shape"
        assert np.all(np.isfinite(p)) and np.all(p > 0.0), f"{name}: invalid predictions"

    for name in ("hier_eb", "hier_resid", "hybrid", "regime_gated"):
        p, regimes, exps = fitted_reg_models[name].predict_with_details(X_edge)
        assert regimes[0] == "fallback_do"
        assert regimes[1] == "fallback_do"
        assert regimes[2] == "fallback_global"
        assert regimes[3] == "known_field"
        assert len(exps) == 4 and all(isinstance(s, str) and len(s) > 0 for s in exps)


def test_missing_numeric_inference(reg_train_val, fitted_reg_models):
    """TZ_regression 8.4: NaN in P_RES and every numeric column yields valid positive predictions and intervals."""
    X_tr, y_tr, _, X_va, _, _ = reg_train_val
    rows = []
    r0 = X_va.iloc[0].copy()
    r0[P_RES] = np.nan
    r0[P_WH] = 0.05
    rows.append(r0)
    for col in REG_NUMERIC:
        r = X_va.iloc[1].copy()
        r[col] = np.nan
        rows.append(r)
    X_miss = pd.DataFrame(rows).reset_index(drop=True)

    for name, est in fitted_reg_models.items():
        p = predict_positive(est, X_miss)
        assert p.shape == (len(X_miss),)
        assert np.all(np.isfinite(p)) and np.all(p > 0.0)

    iv = IntervalRegressor.fit_from_oof(
        fitted_reg_models["hier_resid"], y_tr, predict_positive(fitted_reg_models["hier_resid"], X_tr)
    )
    yp, p10, p90 = iv.predict_interval(X_miss)
    assert np.all((p10 > 0) & (p10 <= yp) & (yp <= p90))


def test_strictly_positive_and_finite_predictions(reg_train_val, fitted_reg_models):
    """TZ_regression 8.5: strictly positive and finite predictions on validation and extreme inputs."""
    X_tr, y_tr, _, X_va, _, _ = reg_train_val
    X_extreme = X_va.iloc[:2].copy().reset_index(drop=True)
    X_extreme.loc[0, CL] = 1e6
    X_extreme.loc[1, CL] = 0.0

    for name, est in fitted_reg_models.items():
        for X_chk in (X_va, X_extreme):
            p = predict_positive(est, X_chk)
            assert np.all(np.isfinite(p)) and float(p.min()) > 0.0
        iv = IntervalRegressor.fit_from_oof(est, y_tr, predict_positive(est, X_tr))
        yp, p10, p90 = iv.predict_interval(X_va)
        assert np.all(np.isfinite(p10)) and np.all(np.isfinite(p90))
        assert np.all((p10 > 0) & (p10 <= yp) & (yp <= p90))


def test_determinism(reg_train_val):
    """TZ_regression 8.6: two independent runs with same seed match within < 1e-9."""
    X_tr, y_tr, _, X_va, _, _ = reg_train_val
    builders = {
        "huber": lambda: make_huber_reg("R1_ext", alpha=10.0),
        "catboost": lambda: make_catboost_reg("R_compact", depth=2, iterations=80, random_seed=42),
        "track_a_ens": lambda: make_track_a_ensemble("R_compact", train_cap=25.0, random_seed=42),
        "hier_resid": lambda: make_hierarchical_eb(m_field=2.0, m_do=1.0, m_plast=2.0, stat="mean", target_transform="sqrt", train_cap=25.0, residual_features=(CL,)),
        "regime_gated": lambda: make_regime_gated_reg(
            eb_params=dict(m_field=1.5, m_do=1.0, m_plast=2.0, stat="mean", target_transform="log", train_cap=25.0),
            env_feature_set="R_top7",
            random_seed=42,
        ),
    }
    for name, b in builders.items():
        p1 = predict_positive(b().fit(X_tr, y_tr), X_va)
        p2 = predict_positive(b().fit(X_tr, y_tr), X_va)
        diff = float(np.max(np.abs(p1 - p2)))
        assert diff < 1e-9, f"{name}: non-deterministic predictions, max diff={diff}"


def test_regression_predict_cli_contract(reg_train_val, fitted_reg_models, tmp_path: Path):
    """TZ_regression 8.7: predict_reg_csv works without target column and outputs required contract columns."""
    X_tr, y_tr, _, X_va, _, g_va = reg_train_val
    in_df = X_va.iloc[:8].copy()
    in_df.insert(0, WELL, g_va.iloc[:8].to_numpy())
    in_csv = tmp_path / "reg_in.csv"
    out_csv = tmp_path / "reg_out.csv"
    model_path = tmp_path / "model.joblib"
    in_df.to_csv(in_csv, index=False, encoding="utf-8-sig")

    base = fitted_reg_models["hier_resid"]
    iv = IntervalRegressor.fit_from_oof(base, y_tr, predict_positive(base, X_tr))
    joblib.dump({"estimator": iv}, model_path)

    out = predict_reg_csv(model_path, in_csv, out_csv)
    expected_cols = [
        "row_index",
        WELL,
        DO,
        FIELD,
        "pred_rate_mm_yr",
        "pred_p10_mm_yr",
        "pred_p90_mm_yr",
        "prediction_regime",
        "explanation",
    ]
    assert list(out.columns) == expected_cols
    assert len(out) == 8
    assert (out["pred_p10_mm_yr"] <= out["pred_rate_mm_yr"]).all()
    assert (out["pred_rate_mm_yr"] <= out["pred_p90_mm_yr"]).all()
    assert out_csv.exists()


def test_regime_gated_hetero_intervals_and_loplasto(reg_train_val, fitted_reg_models):
    """Tier 1 v4: regime gating decays EB weight on OOD regimes, widens hetero intervals, and LOPlastO runs cleanly."""
    X_tr, y_tr, g_tr, _, _, _ = reg_train_val
    rg = fitted_reg_models["regime_gated"]

    # Row 0: in-distribution known formation; Row 1: unseen formation with shifted regime; Row 2: unseen field
    X_cmp = X_tr.iloc[:3].copy().reset_index(drop=True)
    X_cmp.loc[1, PLAST] = "UNSEEN_SHALLOW_PLAST"
    X_cmp.loc[1, "Дебит жидкости, м3/сут"] = 800.0
    X_cmp.loc[1, "Температура, C"] = 35.0
    X_cmp.loc[2, DO] = "NEW_DO"
    X_cmp.loc[2, FIELD] = "NEW_FIELD"
    X_cmp.loc[2, PLAST] = "NEW_PLAST"

    w, dists, _ = rg._weights_and_diagnostics(X_cmp)
    assert w[0] > w[1] > w[2]
    assert dists[2] > dists[0]

    scales_tr = rg.uncertainty_scale(X_tr)
    iv = IntervalRegressor.fit_from_oof(rg, y_tr, predict_positive(rg, X_tr), oof_scales=scales_tr)
    assert iv.use_heteroscedastic is True
    yp, p10, p90 = iv.predict_interval(X_cmp)
    ratios = p90 / p10
    assert np.all((p10 > 0) & (p10 <= yp) & (yp <= p90))
    assert ratios[2] > ratios[0]

    loplasto = run_loplasto_audit_reg(
        lambda: make_hierarchical_eb(m_field=1.5, m_do=1.0, m_plast=2.0, stat="mean", target_transform="log"),
        X_tr,
        y_tr,
        g_tr,
    )
    assert loplasto["n_folds"] >= 1
    assert np.isfinite(loplasto["r2_log"]) and loplasto["mae"] > 0.0
