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
    REG_CATS,
    REG_CORE_8,
    SO4,
    TEMP,
    WC,
    assert_no_forbidden_regression_columns,
)

R1_EXT_BASE: tuple[str, ...] = (*REG_CORE_8, MG, NA_K, CO2_MOL, P_WH, P_RES)
R1_EXT_DERIVED: tuple[str, ...] = ("pco2_wh", "pco2_res")
R1_EXT_FEATURES: tuple[str, ...] = (*R1_EXT_BASE, *R1_EXT_DERIVED)
R1_WITH_ZEROS_FEATURES: tuple[str, ...] = (*R1_EXT_FEATURES, SO4, CO3)

LOG1P_REG_FEATURES: frozenset[str] = frozenset(
    (FLOW, CO2, CL, HCO3, CA, MG, NA_K, SO4, CO3, P_WH, P_RES, CO2_MOL, "pco2_wh", "pco2_res")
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
        needed = set(self._target_columns()) - set(R1_EXT_DERIVED)
        if set(R1_EXT_DERIVED) & set(self._target_columns()):
            needed |= {P_WH, P_RES, CO2_MOL}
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
            elif col in REG_CATS:
                out[col] = X[col].where(X[col].notna(), MISSING_CATEGORY).astype(str).str.strip()
            else:
                out[col] = pd.to_numeric(X[col], errors="raise").astype(float)
        # Hard anti-leakage guarantee: Track A output never exposes DO or FIELD.
        assert DO not in out.columns and FIELD not in out.columns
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
