"""Sklearn-compatible feature transformers for regression Track A (R0_core8 / R1_ext)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.regression.data import (
    CA,
    CL,
    CO2,
    CO2_MOL,
    CO3,
    DO,
    ESP_MODE,
    FIELD,
    FLOW,
    HCO3,
    MG,
    MISSING_CATEGORY,
    NA_K,
    P_RES,
    P_WH,
    PH,
    PLAST,
    PUMP_DEPTH,
    REG_CATS,
    REG_CORE_8,
    SO4,
    TEMP,
    WATER_DENS,
    WC,
    WELL_DEPTH,
    assert_no_forbidden_regression_columns,
)
from src.thermo import (
    ATM_TO_BAR,
    ionic_strength_and_cbe,
    mechanistic_co2_rate,
    norsok_co2_fugacity,
    oddo_tomson_ph_and_si,
    ramey_wellhead_temp,
)

R1_EXT_BASE: tuple[str, ...] = (*REG_CORE_8, MG, NA_K, CO2_MOL, P_WH, P_RES)
R1_EXT_DERIVED: tuple[str, ...] = ("pco2_wh", "pco2_res")
R1_EXT_FEATURES: tuple[str, ...] = (*R1_EXT_BASE, *R1_EXT_DERIVED)
R1_WITH_ZEROS_FEATURES: tuple[str, ...] = (*R1_EXT_FEATURES, SO4, CO3)

# Compact physics-informed feature set (Fang et al. 2023 + De Waard-Milliams + wellbore geometry).
R_COMPACT_DERIVED: tuple[str, ...] = ("dp_wellbore", "dwm_log10_cr")
R_COMPACT_FEATURES: tuple[str, ...] = (
    P_RES,
    P_WH,
    PUMP_DEPTH,
    WELL_DEPTH,
    TEMP,
    PH,
    WC,
    FLOW,
    CL,
    HCO3,
    CA,
    CO2_MOL,
    *R_COMPACT_DERIVED,
)
# Pruned 7-feature physical core for small-N (N=114) stability and unseen-field (LOFO) transfer.
R_TOP7_FEATURES: tuple[str, ...] = (
    "dp_wellbore",
    P_RES,
    P_WH,
    PUMP_DEPTH,
    TEMP,
    PH,
    CL,
)
# Tier 1 v4 hydrodynamic & mechanistic Track A sets (strictly zero diameter/wall/NNO leakage).
R_TIER1_DERIVED: tuple[str, ...] = ("water_flow", "t_wh_ramey", "cr_norsok_log10")
R_TOP7_HYDRO_FEATURES: tuple[str, ...] = (*R_TOP7_FEATURES, "water_flow")
R_TOP7_PHYS_FEATURES: tuple[str, ...] = (*R_TOP7_FEATURES, "water_flow", "t_wh_ramey", "cr_norsok_log10")
ALL_DERIVED: frozenset[str] = frozenset((*R1_EXT_DERIVED, *R_COMPACT_DERIVED, *R_TIER1_DERIVED))

LOG1P_REG_FEATURES: frozenset[str] = frozenset(
    (FLOW, "water_flow", CO2, CL, HCO3, CA, MG, NA_K, SO4, CO3, P_WH, P_RES, CO2_MOL, "pco2_wh", "pco2_res")
)


def _safe_log1p(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.maximum(np.asarray(x, dtype=float), 0.0))


def resolve_feature_set(feature_set: str | tuple[str, ...]) -> tuple[str, ...]:
    if isinstance(feature_set, tuple):
        return feature_set
    if feature_set == "R0_core8":
        return REG_CORE_8
    if feature_set == "R1_ext":
        return R1_EXT_FEATURES
    if feature_set == "R1_ext_with_zeros":
        return R1_WITH_ZEROS_FEATURES
    if feature_set == "R_compact":
        return R_COMPACT_FEATURES
    if feature_set == "R_top7":
        return R_TOP7_FEATURES
    if feature_set == "R_top7_hydro":
        return R_TOP7_HYDRO_FEATURES
    if feature_set == "R_top7_phys":
        return R_TOP7_PHYS_FEATURES
    raise ValueError(f"Unknown regression feature set: {feature_set}")


class RegressionFeatureBuilder(BaseEstimator, TransformerMixin):
    """Validate inputs, reject leakage, strip hierarchy in Track A, and compute pCO2."""

    def __init__(self, feature_set: str | tuple[str, ...] = "R0_core8", include_esp: bool = False):
        self.feature_set = feature_set
        self.include_esp = include_esp

    def _target_columns(self) -> tuple[str, ...]:
        cols = resolve_feature_set(self.feature_set)
        if self.include_esp and ESP_MODE not in cols:
            cols = (*cols, ESP_MODE)
        return cols

    def fit(self, X: pd.DataFrame, y=None):
        self._validate(X)
        self.feature_names_out_ = self._target_columns()
        return self

    def _validate(self, X: pd.DataFrame) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("RegressionFeatureBuilder expects a pandas DataFrame")
        assert_no_forbidden_regression_columns(X, allow_hierarchy=True)
        cols = set(self._target_columns())
        needed = cols - set(ALL_DERIVED)
        if set(R1_EXT_DERIVED) & cols:
            needed |= {P_WH, P_RES, CO2_MOL}
        if "dp_wellbore" in cols:
            needed |= {P_WH, P_RES}
        if "dwm_log10_cr" in cols:
            needed |= {TEMP, P_RES, CO2_MOL}
        if "water_flow" in cols:
            needed |= {FLOW, WC}
        if "t_wh_ramey" in cols:
            needed |= {TEMP, PUMP_DEPTH, FLOW}
        if "cr_norsok_log10" in cols:
            needed |= {TEMP, P_RES, WELL_DEPTH, CO2_MOL, FLOW, CA, MG, NA_K, CL, SO4, HCO3, CO3}
        missing = sorted(needed - set(X.columns))
        if missing:
            raise ValueError(f"Missing required features for {self.feature_set}: {missing}")

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._validate(X)
        cols = self._target_columns()
        out = pd.DataFrame(index=X.index)
        for col in cols:
            if col == "pco2_wh":
                p_wh = pd.to_numeric(X[P_WH], errors="raise").astype(float)
                co2_m = pd.to_numeric(X[CO2_MOL], errors="raise").astype(float)
                out[col] = (p_wh.where(p_wh.gt(0.1)) * co2_m.where(co2_m.ge(0)) / 100.0).astype(float)
            elif col == "pco2_res":
                p_res = pd.to_numeric(X[P_RES], errors="raise").astype(float)
                co2_m = pd.to_numeric(X[CO2_MOL], errors="raise").astype(float)
                out[col] = (p_res.where(p_res.gt(0)) * co2_m.where(co2_m.ge(0)) / 100.0).astype(float)
            elif col == "dp_wellbore":
                p_res = pd.to_numeric(X[P_RES], errors="raise").astype(float)
                p_wh = pd.to_numeric(X[P_WH], errors="raise").astype(float)
                out[col] = (p_res - p_wh).where(p_res.notna() & p_wh.gt(0.1)).astype(float)
            elif col == "dwm_log10_cr":
                temp_k = pd.to_numeric(X[TEMP], errors="raise").astype(float) + 273.15
                p_res_bar = pd.to_numeric(X[P_RES], errors="raise").astype(float) * ATM_TO_BAR
                co2_m = pd.to_numeric(X[CO2_MOL], errors="raise").astype(float)
                pco2_bar = (p_res_bar.where(p_res_bar.gt(0)) * co2_m.where(co2_m.ge(0)) / 100.0).clip(lower=1e-5)
                out[col] = (5.8 - 1710.0 / temp_k.where(temp_k.gt(0)) + 0.67 * np.log10(pco2_bar)).astype(float)
            elif col == "water_flow":
                q_liq = pd.to_numeric(X[FLOW], errors="raise").astype(float).clip(lower=0.0)
                wc_s = pd.to_numeric(X[WC], errors="raise").astype(float).clip(lower=0.0, upper=100.0)
                out[col] = (q_liq * wc_s / 100.0).astype(float)
            elif col == "t_wh_ramey":
                t_c = pd.to_numeric(X[TEMP], errors="raise").to_numpy(dtype=float)
                h_p = pd.to_numeric(X[PUMP_DEPTH], errors="raise").to_numpy(dtype=float)
                q_l = pd.to_numeric(X[FLOW], errors="raise").to_numpy(dtype=float)
                out[col] = ramey_wellhead_temp(t_c, h_p, q_l).astype(float)
            elif col == "cr_norsok_log10":
                t_c = pd.to_numeric(X[TEMP], errors="raise").to_numpy(dtype=float)
                p_r = pd.to_numeric(X[P_RES], errors="raise").to_numpy(dtype=float)
                h_w = pd.to_numeric(X[WELL_DEPTH], errors="raise").to_numpy(dtype=float)
                p_est_bar = np.where(np.isfinite(p_r) & (p_r > 0.0), p_r, 0.08 * np.maximum(h_w, 500.0)) * ATM_TO_BAR
                co2_m = pd.to_numeric(X[CO2_MOL], errors="raise").to_numpy(dtype=float)
                q_l = np.maximum(pd.to_numeric(X[FLOW], errors="raise").to_numpy(dtype=float), 0.0)
                I_arr, _ = ionic_strength_and_cbe(
                    pd.to_numeric(X[CA], errors="raise").to_numpy(dtype=float),
                    pd.to_numeric(X[MG], errors="raise").to_numpy(dtype=float),
                    pd.to_numeric(X[NA_K], errors="raise").to_numpy(dtype=float),
                    pd.to_numeric(X[CL], errors="raise").to_numpy(dtype=float),
                    pd.to_numeric(X[SO4], errors="raise").to_numpy(dtype=float),
                    pd.to_numeric(X[HCO3], errors="raise").to_numpy(dtype=float),
                    pd.to_numeric(X[CO3], errors="raise").to_numpy(dtype=float),
                )
                I_eff = np.where(np.isfinite(I_arr), I_arr, 0.5)
                fco2 = norsok_co2_fugacity(p_est_bar, t_c, co2_m)
                ph_is, _ = oddo_tomson_ph_and_si(
                    t_c, p_est_bar, I_eff,
                    pd.to_numeric(X[HCO3], errors="raise").to_numpy(dtype=float),
                    pd.to_numeric(X[CA], errors="raise").to_numpy(dtype=float),
                    fco2,
                )
                # Nominal 73 mm inner diameter (0.062 m) so tubing diameter is NEVER accessed or leaked.
                v_nom = (q_l / 86400.0) / (np.pi * (0.062 ** 2) / 4.0)
                tau_nom = np.maximum(0.5 * 0.005 * 1000.0 * (v_nom ** 2), 1.0)
                cr = mechanistic_co2_rate(t_c, fco2, ph_is, I_eff, tau_w_pa=tau_nom)
                out[col] = np.where(np.isfinite(cr), np.log10(np.maximum(cr, 1e-4)), np.nan).astype(float)
            elif col in REG_CATS:
                out[col] = X[col].where(X[col].notna(), MISSING_CATEGORY).astype(str).str.strip()
            else:
                out[col] = pd.to_numeric(X[col], errors="raise").astype(float)
        # Hard anti-leakage guarantee: Track A output never exposes DO, FIELD, or PLAST.
        assert DO not in out.columns and FIELD not in out.columns and PLAST not in out.columns
        return out


def build_linear_reg_preprocessor(
    feature_set: str | tuple[str, ...] = "R0_core8",
    include_esp: bool = False,
) -> Pipeline:
    """Build fit-in-fold preprocessing pipeline for linear/robust Track A regressors."""
    cols = resolve_feature_set(feature_set)
    if include_esp and ESP_MODE not in cols:
        cols = (*cols, ESP_MODE)
    num_cols = [c for c in cols if c not in REG_CATS]
    cat_cols = [c for c in cols if c in REG_CATS]
    log_cols = [c for c in num_cols if c in LOG1P_REG_FEATURES]
    plain_cols = [c for c in num_cols if c not in LOG1P_REG_FEATURES]

    transformers = []
    if log_cols:
        transformers.append(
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
            )
        )
    if plain_cols:
        transformers.append(
            (
                "plain_num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                plain_cols,
            )
        )
    if cat_cols:
        transformers.append(
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_cols,
            )
        )

    return Pipeline(
        [
            ("features", RegressionFeatureBuilder(feature_set=feature_set, include_esp=include_esp)),
            ("encode", ColumnTransformer(transformers=transformers, remainder="drop")),
        ]
    )


def apply_regression_rounding_audit(X: pd.DataFrame) -> pd.DataFrame:
    """Round WC and liquid flow to integers for Rounding Audit (TZ_regression Section 6.1)."""
    out = X.copy()
    if WC in out.columns:
        out[WC] = out[WC].round(0)
    if FLOW in out.columns:
        out[FLOW] = out[FLOW].round(0)
    return out
