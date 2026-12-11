"""Sklearn-compatible feature transformers for F0 (raw 17) and F1 (physics-guided)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, SplineTransformer, StandardScaler

from src.data import (
    CA,
    CATEGORIES,
    CL,
    CO2,
    CO2_MOL,
    CO3,
    FEATURES,
    FLOW,
    HCO3,
    IONS,
    MG,
    MISSING_CATEGORY,
    NA_K,
    NUMERIC_FEATURES,
    P_RES,
    P_WH,
    PH,
    SO4,
    TEMP,
    TUBING_DIAM,
    WATER_CUT,
    WATER_FLOW,
    assert_no_forbidden_columns,
)
from src.thermo import (
    ATM_TO_BAR,
    emulsion_water_wetting,
    ionic_strength_and_cbe,
    mechanistic_co2_rate,
    norsok_co2_fugacity,
    oddo_tomson_ph_and_si,
)

# Inner tubing diameters (m) by nominal GOST/API outer diameter (mm).
# Combined string and unseen diameters map to NaN by design.
TUBING_INNER_DIAM_M: dict[str, float] = {
    "48": 0.040,
    "60": 0.050,
    "73": 0.062,
    "89": 0.076,
    "102": 0.089,
    "139.7": 0.124,
}

F1_FEATURE_NAMES: tuple[str, ...] = (
    "cl_hco3_molar",
    "larson_skold_idx",
    "lsi_proxy",
    "ion_sum_7",
    "dp_wellbore",
    "v_sl_proxy",
    "v_sw_proxy",
    "p_wh_low_flag",
    "pco2_wh",
    "pco2_res",
    "ionic_strength",
    "f_co2_res",
    "f_co2_wh",
    "ph_in_situ_res",
    "si_caco3_res",
    "delta_si_caco3",
    "cr_mech_log10",
    "tau_w_liq",
    "water_wetting",
)
F1_THERMO_CORE: tuple[str, ...] = ("f_co2_res", "ph_in_situ_res", "delta_si_caco3", "cr_mech_log10")

# Skewed non-negative features eligible for log1p in linear models (TZ 4.1).
LOG1P_BASE_FEATURES: frozenset[str] = frozenset(
    (*IONS, FLOW, WATER_FLOW, P_WH, P_RES, CO2, CO2_MOL)
)
LOG1P_F1_FEATURES: frozenset[str] = frozenset(
    (
        "cl_hco3_molar",
        "larson_skold_idx",
        "ion_sum_7",
        "v_sl_proxy",
        "v_sw_proxy",
        "pco2_wh",
        "pco2_res",
        "ionic_strength",
        "f_co2_res",
        "f_co2_wh",
        "tau_w_liq",
    )
)


def _safe_log1p(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.maximum(np.asarray(x, dtype=float), 0.0))


def _compute_f1_columns(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Compute all candidate F1 physics-guided features strictly from the 17 inputs."""
    cl = df[CL].where(df[CL].ge(0))
    so4 = df[SO4].where(df[SO4].ge(0))
    hco3_pos = df[HCO3].where(df[HCO3].gt(0))
    co3 = df[CO3].where(df[CO3].ge(0))
    ca = df[CA].where(df[CA].ge(0))
    hco3_nonneg = df[HCO3].where(df[HCO3].ge(0))

    cl_hco3_molar = (cl / 35.45) / (hco3_pos / 61.02)

    ls_num = cl / 35.45 + 2.0 * so4 / 96.06
    ls_den = hco3_nonneg / 61.02 + 2.0 * co3 / 60.01
    larson_skold_idx = ls_num / ls_den.where(ls_den.gt(0))

    lsi_proxy = df[PH] + np.log10(ca + 1.0) + np.log10(hco3_nonneg + 1.0)
    ion_sum_7 = df[list(IONS)].sum(axis=1, skipna=False)

    p_wh = df[P_WH]
    dp_wellbore = (df[P_RES] - p_wh).where(df[P_RES].notna() & p_wh.gt(0.1))

    d_in = df[TUBING_DIAM].astype(str).str.strip().map(TUBING_INNER_DIAM_M)
    area = np.pi * (d_in ** 2) / 4.0
    v_sl_proxy = (df[FLOW].where(df[FLOW].ge(0)) / 86400.0) / area
    v_sw_proxy = (df[WATER_FLOW].where(df[WATER_FLOW].ge(0)) / 86400.0) / area

    p_wh_low_flag = p_wh.le(0.1).astype(float).where(p_wh.notna())

    co2_mol = df[CO2_MOL].where(df[CO2_MOL].ge(0))
    pco2_wh = p_wh.where(p_wh.gt(0.1)) * co2_mol / 100.0
    pco2_res = df[P_RES].where(df[P_RES].gt(0)) * co2_mol / 100.0

    # Tier 1 brine thermodynamics (NORSOK M-506 fugacity, Oddo-Tomson in-situ pH & SI, Sechenov, shear, wetting).
    t_c = df[TEMP].to_numpy(dtype=float)
    wc_arr = df[WATER_CUT].to_numpy(dtype=float)
    v_sl_arr = v_sl_proxy.to_numpy(dtype=float)
    p_res_bar = df[P_RES].where(df[P_RES].gt(0)).to_numpy(dtype=float) * ATM_TO_BAR
    p_wh_bar = (p_wh.where(p_wh.gt(0.1)).to_numpy(dtype=float) + 1.0) * ATM_TO_BAR
    t_wh_est = np.maximum(15.0, 0.5 * t_c + 0.5 * np.minimum(15.0, t_c))
    y_co2_arr = co2_mol.to_numpy(dtype=float)

    I_arr, _ = ionic_strength_and_cbe(
        df[CA].to_numpy(dtype=float),
        df[MG].to_numpy(dtype=float),
        df[NA_K].to_numpy(dtype=float),
        df[CL].to_numpy(dtype=float),
        df[SO4].to_numpy(dtype=float),
        df[HCO3].to_numpy(dtype=float),
        df[CO3].to_numpy(dtype=float),
    )
    I_eff = np.where(np.isfinite(I_arr), I_arr, 0.5)
    f_co2_res_arr = norsok_co2_fugacity(p_res_bar, t_c, y_co2_arr)
    f_co2_wh_arr = norsok_co2_fugacity(p_wh_bar, t_wh_est, y_co2_arr)
    ph_is_res_arr, si_res_arr = oddo_tomson_ph_and_si(
        t_c, p_res_bar, I_eff, df[HCO3].to_numpy(dtype=float), df[CA].to_numpy(dtype=float), f_co2_res_arr
    )
    _, si_wh_arr = oddo_tomson_ph_and_si(
        t_wh_est, p_wh_bar, I_eff, df[HCO3].to_numpy(dtype=float), df[CA].to_numpy(dtype=float), f_co2_wh_arr
    )
    rho_l = 850.0 * np.clip(1.0 - wc_arr / 100.0, 0.0, 1.0) + 1020.0 * np.clip(wc_arr / 100.0, 0.0, 1.0)
    tau_w_arr = 0.5 * 0.005 * rho_l * (v_sl_arr ** 2)
    w_wet_arr = emulsion_water_wetting(wc_arr, v_sl_arr)
    cr_arr = mechanistic_co2_rate(t_c, f_co2_res_arr, ph_is_res_arr, I_eff, tau_w_pa=np.where(np.isfinite(tau_w_arr), tau_w_arr, 5.0))
    cr_log10_arr = np.where(np.isfinite(cr_arr), np.log10(np.maximum(cr_arr, 1e-4)), np.nan)

    cols = {
        "cl_hco3_molar": cl_hco3_molar,
        "larson_skold_idx": larson_skold_idx,
        "lsi_proxy": lsi_proxy,
        "ion_sum_7": ion_sum_7,
        "dp_wellbore": dp_wellbore,
        "v_sl_proxy": v_sl_proxy,
        "v_sw_proxy": v_sw_proxy,
        "p_wh_low_flag": p_wh_low_flag,
        "pco2_wh": pco2_wh,
        "pco2_res": pco2_res,
        "ionic_strength": pd.Series(I_arr, index=df.index),
        "f_co2_res": pd.Series(f_co2_res_arr, index=df.index),
        "f_co2_wh": pd.Series(f_co2_wh_arr, index=df.index),
        "ph_in_situ_res": pd.Series(ph_is_res_arr, index=df.index),
        "si_caco3_res": pd.Series(si_res_arr, index=df.index),
        "delta_si_caco3": pd.Series(si_wh_arr - si_res_arr, index=df.index),
        "cr_mech_log10": pd.Series(cr_log10_arr, index=df.index),
        "tau_w_liq": pd.Series(tau_w_arr, index=df.index),
        "water_wetting": pd.Series(w_wet_arr, index=df.index),
    }
    return {k: s.replace([np.inf, -np.inf], np.nan).astype(float) for k, s in cols.items()}


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Validate 17 raw features and optionally append selected F1 physics features."""

    def __init__(self, f1_features: tuple[str, ...] | list[str] | None = None):
        self.f1_features = f1_features

    def _resolved_f1(self) -> tuple[str, ...]:
        if not self.f1_features:
            return ()
        selected = tuple(self.f1_features)
        unknown = set(selected) - set(F1_FEATURE_NAMES)
        if unknown:
            raise ValueError(f"Unknown F1 features: {sorted(unknown)}")
        return selected

    def fit(self, X: pd.DataFrame, y=None):
        self._validate_input(X)
        self.feature_names_out_ = tuple(FEATURES) + self._resolved_f1()
        self.numeric_features_out_ = tuple(
            c for c in self.feature_names_out_ if c not in CATEGORIES
        )
        return self

    def _validate_input(self, X: pd.DataFrame) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("FeatureBuilder expects a pandas DataFrame")
        assert_no_forbidden_columns(X)
        missing = [c for c in FEATURES if c not in X.columns]
        if missing:
            raise ValueError(f"Missing required features: {missing}")

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._validate_input(X)
        out = X.loc[:, list(FEATURES)].copy()
        for col in NUMERIC_FEATURES:
            out[col] = pd.to_numeric(out[col], errors="raise").astype(float)
        for col in CATEGORIES:
            out[col] = out[col].where(out[col].notna(), MISSING_CATEGORY).astype(str)
        selected_f1 = self._resolved_f1()
        if selected_f1:
            computed = _compute_f1_columns(out)
            for col in selected_f1:
                out[col] = computed[col]
        return out


class MissingFlagAdder(BaseEstimator, TransformerMixin):
    """Optionally append a binary missingness indicator for reservoir pressure only."""

    def __init__(self, col: str = P_RES, enabled: bool = False):
        self.col = col
        self.enabled = enabled

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.enabled:
            return X
        out = X.copy()
        out[f"{self.col}__isna"] = out[self.col].isna().astype(float)
        return out


def build_linear_preprocessor(
    f1_features: tuple[str, ...] | None = None,
    use_wc_spline: bool = False,
    add_p_res_missing_flag: bool = False,
) -> Pipeline:
    """Build fit-in-fold preprocessing pipeline for LogisticRegression."""
    f1 = tuple(f1_features or ())
    log_cols = [c for c in (*NUMERIC_FEATURES, *f1) if c in (LOG1P_BASE_FEATURES | LOG1P_F1_FEATURES)]
    other_num = [c for c in (*NUMERIC_FEATURES, *f1) if c not in log_cols]
    if use_wc_spline and WATER_CUT in other_num:
        other_num.remove(WATER_CUT)

    transformers = [
        (
            "log_num",
            Pipeline(
                [
                    ("impute", SimpleImputer(strategy="median")),
                    ("log1p", FunctionTransformer(_safe_log1p, feature_names_out="one-to-one")),
                    ("scale", StandardScaler()),
                ]
            ),
            log_cols,
        ),
        (
            "plain_num",
            Pipeline(
                [
                    ("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler()),
                ]
            ),
            other_num,
        ),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            list(CATEGORIES),
        ),
    ]
    if use_wc_spline:
        transformers.insert(
            1,
            (
                "wc_spline",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("spline", SplineTransformer(n_knots=4, degree=3, include_bias=False)),
                        ("scale", StandardScaler()),
                    ]
                ),
                [WATER_CUT],
            ),
        )
    if add_p_res_missing_flag:
        transformers.append(("p_res_na", "passthrough", [f"{P_RES}__isna"]))

    return Pipeline(
        [
            ("features", FeatureBuilder(f1_features=f1 or None)),
            ("missing_flag", MissingFlagAdder(col=P_RES, enabled=add_p_res_missing_flag)),
            ("encode", ColumnTransformer(transformers=transformers, remainder="drop")),
        ]
    )


def apply_rounding_audit_transform(X: pd.DataFrame) -> pd.DataFrame:
    """Round water cut and liquid flow to integers and recompute water flow (TZ 7.2)."""
    out = X.copy()
    out[WATER_CUT] = out[WATER_CUT].round(0)
    out[FLOW] = out[FLOW].round(0)
    out[WATER_FLOW] = out[FLOW] * out[WATER_CUT] / 100.0
    return out
