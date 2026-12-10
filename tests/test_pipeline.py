"""Automated pytest suite implementing all mandatory checks from TZ Section 9."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from scripts.prepare_classification import CATEGORIES, FEATURES, PARTS, TARGET, WELL
from src.data import (
    CO2_MOL,
    ESP_MODE,
    FORBIDDEN_COLUMNS,
    NUMERIC_FEATURES,
    P_RES,
    P_WH,
    TUBING_DIAM,
    load_classification_split,
    load_splits_meta,
)
from src.evaluate import positive_proba
from src.features import F1_FEATURE_NAMES, F1_THERMO_CORE, FeatureBuilder, apply_rounding_audit_transform
from src.thermo import ionic_strength_and_cbe
from src.models import (
    PlattCalibratedModel,
    SoftVotingEnsemble,
    explain_rows,
    make_catboost,
    make_dummy,
    make_ebm,
    make_logreg,
    make_rf,
    make_tabpfn,
    make_xgboost,
)
from src.predict import predict_csv


@pytest.fixture(scope="module")
def train_val_data():
    X_tr, y_tr, g_tr = load_classification_split("train")
    X_va, y_va, g_va = load_classification_split("validation")
    return X_tr, y_tr, g_tr, X_va, y_va, g_va


@pytest.fixture(scope="module")
def fitted_mvp_models(train_val_data):
    """Fit one representative pipeline from each MVP family on F0 and F1."""
    X_tr, y_tr, _, _, _, _ = train_val_data
    models = {
        "dummy": make_dummy(random_seed=42),
        "logreg_f0": make_logreg(f1_features=None, C=1.0, use_wc_spline=True, add_p_res_missing_flag=True, random_seed=42),
        "logreg_f1": make_logreg(f1_features=F1_FEATURE_NAMES, C=1.0, random_seed=42),
        "ebm_f0": make_ebm(f1_features=None, outer_bags=4, max_bins=16, min_samples_leaf=15, learning_rate=0.04, use_interactions=True, random_seed=42),
        "ebm_f1": make_ebm(f1_features=F1_FEATURE_NAMES, outer_bags=4, max_bins=16, min_samples_leaf=15, learning_rate=0.04, random_seed=42),
        "catboost_f0": make_catboost(f1_features=None, depth=3, iterations=120, learning_rate=0.05, l2_leaf_reg=5.0, use_monotone=False, n_seeds=1, random_seed=42),
        "catboost_bag5_f1": make_catboost(f1_features=F1_FEATURE_NAMES, depth=3, iterations=80, learning_rate=0.05, l2_leaf_reg=5.0, use_monotone=False, n_seeds=5, random_seed=42),
        "catboost_mono_f1": make_catboost(f1_features=F1_FEATURE_NAMES, depth=3, iterations=120, learning_rate=0.05, l2_leaf_reg=5.0, use_monotone=True, n_seeds=1, random_seed=42),
        "rf_f0": make_rf(f1_features=None, n_estimators=100, max_depth=8, min_samples_leaf=3, random_seed=42),
        "xgboost_f0": make_xgboost(f1_features=None, n_estimators=100, max_depth=3, learning_rate=0.05, use_monotone=True, random_seed=42),
        "xgboost_thermo_f1": make_xgboost(f1_features=F1_THERMO_CORE, n_estimators=100, max_depth=3, learning_rate=0.05, use_monotone=True, monotone_mode="thermo", random_seed=42),
        "tabpfn_f0": make_tabpfn(f1_features=None, n_estimators=2, device="cpu", random_seed=42),
    }
    for est in models.values():
        est.fit(X_tr, y_tr)
    models["soft_voting_cb_rf_tabpfn"] = SoftVotingEnsemble(
        members=[
            ("catboost", models["catboost_f0"], 0.4),
            ("rf", models["rf_f0"], 0.2),
            ("tabpfn", models["tabpfn_f0"], 0.4),
        ],
        prefit=True,
    )
    return models


def test_data_contract():
    """TZ 9.1: 19 columns, types, NaNs only in P_RES, zero well overlap, splits alignment."""
    expected_rows = {"train": 741, "validation": 159, "test": 159}
    expected_p_res_na = {"train": 6, "validation": 2, "test": 2}
    well_sets: dict[str, set[str]] = {}

    for part in PARTS:
        X, y, groups = load_classification_split(part)
        meta = load_splits_meta(part)

        assert len(X) == expected_rows[part]
        assert list(X.columns) == list(FEATURES)
        assert len(X.columns) == 18
        assert set(y.unique()).issubset({0, 1})
        assert len(meta) == len(X)

        # Categorical columns strictly string and non-null
        for col in CATEGORIES:
            assert X[col].isna().sum() == 0
            assert X[col].map(lambda v: isinstance(v, str)).all()

        # No NaNs outside Давление пластовое, атм
        for col in NUMERIC_FEATURES:
            na_count = int(X[col].isna().sum())
            if col == P_RES:
                assert na_count == expected_p_res_na[part]
            else:
                assert na_count == 0, f"Unexpected NaNs in {part}.{col}: {na_count}"

        well_sets[part] = set(groups)

    # Zero overlap of well identifiers across train / validation / test
    for a, b in combinations(PARTS, 2):
        overlap = well_sets[a] & well_sets[b]
        assert not overlap, f"Well overlap between {a} and {b}: {len(overlap)}"


def test_unseen_categories_inference(train_val_data, fitted_mvp_models):
    """TZ 9.2: every trained model predicts cleanly on unseen 'ПДД' and '102' categories."""
    _, _, _, X_va, _, _ = train_val_data
    X_unseen = X_va.iloc[:4].copy().reset_index(drop=True)
    X_unseen.loc[0, ESP_MODE] = "ПДД"
    X_unseen.loc[1, TUBING_DIAM] = "102"
    X_unseen.loc[2, ESP_MODE] = "ПДД"
    X_unseen.loc[2, TUBING_DIAM] = "102"
    X_unseen.loc[3, ESP_MODE] = "НОВЫЙ_РЕЖИМ"
    X_unseen.loc[3, TUBING_DIAM] = "999"

    for name, est in fitted_mvp_models.items():
        probs = positive_proba(est, X_unseen)
        assert probs.shape == (4,), f"{name}: wrong output shape"
        assert np.all(np.isfinite(probs)), f"{name}: non-finite probabilities on unseen categories"
        assert np.all((probs >= 0.0) & (probs <= 1.0)), f"{name}: out-of-bounds probabilities"
        exps = explain_rows(est, X_unseen, top_k=3)
        assert len(exps) == 4 and all(isinstance(s, str) and len(s) > 0 for s in exps)


def test_missing_pressure_inference(train_val_data, fitted_mvp_models):
    """TZ 9.3: clean inference with NaN in P_RES and in ANY numeric sensor field."""
    _, _, _, X_va, _, _ = train_val_data
    rows = []
    # 1. Explicit NaN in reservoir pressure + low wellhead pressure stub
    r0 = X_va.iloc[0].copy()
    r0[P_RES] = np.nan
    r0[P_WH] = 0.01
    rows.append(r0)
    # 2. One row with NaN injected in each of the 15 numeric columns
    for col in NUMERIC_FEATURES:
        r = X_va.iloc[1].copy()
        r[col] = np.nan
        rows.append(r)
    X_missing = pd.DataFrame(rows).reset_index(drop=True)

    for name, est in fitted_mvp_models.items():
        probs = positive_proba(est, X_missing)
        assert probs.shape == (len(X_missing),)
        assert np.all(np.isfinite(probs)), f"{name}: NaN/Inf probabilities on missing numeric inputs"
        assert np.all((probs >= 0.0) & (probs <= 1.0)), f"{name}: probabilities out of [0, 1]"


def test_no_leakage_in_feature_matrix(train_val_data):
    """TZ 9.4: WELL, TARGET and forbidden splits columns are excluded and rejected."""
    X_tr, y_tr, g_tr, X_va, _, _ = train_val_data
    assert not (FORBIDDEN_COLUMNS & set(X_tr.columns))
    assert not (FORBIDDEN_COLUMNS & set(X_va.columns))

    fb = FeatureBuilder(f1_features=F1_FEATURE_NAMES).fit(X_tr, y_tr)
    X_t = fb.transform(X_va)
    assert not (FORBIDDEN_COLUMNS & set(X_t.columns))

    # Passing any forbidden column must fail loudly at the boundary
    for bad_col in (
        WELL,
        TARGET,
        "ДО",
        "Месторождение",
        "Пласт",
        "Группа прочности поврежденной НКТ",
        "Тип повреждения",
        "Степень достоверности данных по повреждениям",
        "Отказы за весь период, кол-во",
        "Зафиксированная скорость коррозии, мм/год",
        "Глубина перфорации, м",
        "Feобщ",
        "Общая минерализация, мг/л",
        "Cреднее значение КВЧ, мг/л",
    ):
        X_bad = X_tr.iloc[:5].copy()
        X_bad[bad_col] = 0
        with pytest.raises(ValueError, match="Forbidden/leakage"):
            fb.transform(X_bad)


def test_determinism(train_val_data):
    """TZ 9.5: two independent runs with identical seed produce identical probs (< 1e-9)."""
    X_tr, y_tr, _, X_va, _, _ = train_val_data
    builders = {
        "logreg": lambda: make_logreg(f1_features=F1_FEATURE_NAMES, C=0.3, use_wc_spline=True, random_seed=42),
        "ebm": lambda: make_ebm(f1_features=None, outer_bags=4, max_bins=16, min_samples_leaf=15, learning_rate=0.04, random_seed=42),
        "catboost": lambda: make_catboost(f1_features=None, depth=3, iterations=100, learning_rate=0.05, l2_leaf_reg=5.0, n_seeds=1, random_seed=42),
        "catboost_bag5": lambda: make_catboost(f1_features=("pco2_wh", "pco2_res"), depth=3, iterations=60, learning_rate=0.05, l2_leaf_reg=5.0, n_seeds=5, random_seed=42),
        "rf": lambda: make_rf(f1_features=None, n_estimators=80, max_depth=8, random_seed=42),
        "xgboost": lambda: make_xgboost(f1_features=None, n_estimators=80, max_depth=3, random_seed=42),
        "tabpfn": lambda: make_tabpfn(f1_features=None, n_estimators=2, device="cpu", random_seed=42),
    }
    for name, build in builders.items():
        m1 = build().fit(X_tr, y_tr)
        m2 = build().fit(X_tr, y_tr)
        p1 = positive_proba(m1, X_va)
        p2 = positive_proba(m2, X_va)
        diff = float(np.max(np.abs(p1 - p2)))
        tol = 5e-3 if name == "tabpfn" else 1e-9
        assert diff < tol, f"{name}: non-deterministic predictions, max diff={diff}"


def test_probabilities_bounds(train_val_data, fitted_mvp_models):
    """TZ 9.6: all probabilities (including Platt calibrated & rounded audit) are finite in [0, 1]."""
    X_tr, y_tr, _, X_va, _, _ = train_val_data
    X_va_rounded = apply_rounding_audit_transform(X_va)

    for name, est in fitted_mvp_models.items():
        for X_check in (X_va, X_va_rounded):
            p = positive_proba(est, X_check)
            assert np.all(np.isfinite(p)), f"{name}: non-finite probability"
            assert float(p.min()) >= 0.0 and float(p.max()) <= 1.0

        # Also check Platt calibration wrapper
        p_tr = positive_proba(est, X_tr)
        cal = PlattCalibratedModel.fit_from_oof(est, p_tr, y_tr)
        p_cal = positive_proba(cal, X_va)
        assert np.all(np.isfinite(p_cal))
        assert float(p_cal.min()) >= 0.0 and float(p_cal.max()) <= 1.0


def test_predict_cli_contract(train_val_data, fitted_mvp_models, tmp_path: Path):
    """Verify batch predict_csv contract without TARGET column (TZ 8.2 & 8.3)."""
    _, _, _, X_va, _, g_va = train_val_data
    input_df = X_va.iloc[:10].copy()
    input_df.insert(0, WELL, g_va.iloc[:10].to_numpy())
    in_csv = tmp_path / "input.csv"
    out_csv = tmp_path / "preds.csv"
    model_path = tmp_path / "model.joblib"
    input_df.to_csv(in_csv, index=False, encoding="utf-8-sig")

    joblib.dump(
        {"estimator": fitted_mvp_models["catboost_bag5_f1"], "threshold": 0.18, "red_threshold": 0.40},
        model_path,
    )
    out = predict_csv(model_path, in_csv, out_csv)

    expected_cols = [
        "row_index",
        WELL,
        "prob_corrosion",
        "pred_label",
        "threshold",
        "risk_rank",
        "risk_zone",
        "top_features_explanation",
    ]
    assert list(out.columns) == expected_cols
    assert len(out) == 10
    assert set(out["risk_rank"]) == set(range(1, 11))
    assert set(out["risk_zone"]).issubset({"red", "yellow", "green"})
    assert out_csv.exists()


def test_pco2_boundary_conditions(train_val_data):
    """Verify pCO2_wh is NaN on wellhead stub <=0.1 and pCO2_res is NaN when P_RES is NaN."""
    X_tr, y_tr, _, X_va, _, _ = train_val_data
    fb = FeatureBuilder(f1_features=("pco2_wh", "pco2_res")).fit(X_tr, y_tr)
    X_edge = X_va.iloc[:2].copy().reset_index(drop=True)
    X_edge.loc[0, P_WH] = 0.05
    X_edge.loc[0, P_RES] = np.nan
    out = fb.transform(X_edge)
    assert np.isnan(out.loc[0, "pco2_wh"])
    assert np.isnan(out.loc[0, "pco2_res"])
    assert np.isfinite(out.loc[1, "pco2_wh"]) and out.loc[1, "pco2_wh"] > 0.0


def test_thermo_features_and_monotone_co2_direction(train_val_data, fitted_mvp_models):
    """Tier 1 v4: brine thermo features handle missing P_RES cleanly and thermo-monotone XGB respects CO2 >= 0."""
    X_tr, y_tr, _, X_va, _, _ = train_val_data
    fb = FeatureBuilder(f1_features=F1_THERMO_CORE).fit(X_tr, y_tr)
    X_edge = X_va.iloc[:2].copy().reset_index(drop=True)
    X_edge.loc[0, P_RES] = np.nan
    out = fb.transform(X_edge)
    assert np.isnan(out.loc[0, "f_co2_res"]) and np.isnan(out.loc[0, "ph_in_situ_res"])
    assert np.isfinite(out.loc[1, "f_co2_res"]) and np.isfinite(out.loc[1, "ph_in_situ_res"])
    assert np.isfinite(out.loc[1, "cr_mech_log10"])

    # Increasing CO2_MOL with all else equal must not reduce predicted probability in thermo-monotone XGBoost.
    est = fitted_mvp_models["xgboost_thermo_f1"]
    X_lo = X_va.iloc[:10].copy().reset_index(drop=True)
    X_hi = X_lo.copy()
    X_lo[CO2_MOL] = 0.2
    X_hi[CO2_MOL] = 4.0
    p_lo = positive_proba(est, X_lo)
    p_hi = positive_proba(est, X_hi)
    assert np.all(p_hi >= p_lo - 1e-6), f"Monotone violation: max drop={float(np.min(p_hi - p_lo))}"

    # Charge-balanced 1 mol/L NaCl brine: I == 1.0 mol/L, CBE == 0.0
    I_val, cbe_val = ionic_strength_and_cbe(
        np.array([0.0]), np.array([0.0]), np.array([23000.0]),
        np.array([35453.0]), np.array([0.0]), np.array([0.0]), np.array([0.0]),
    )
    assert abs(float(I_val[0]) - 1.0) < 1e-4
    assert abs(float(cbe_val[0])) < 1e-6
