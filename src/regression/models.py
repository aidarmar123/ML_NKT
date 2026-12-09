"""Regression model factories (Track A env-only & Track B hierarchical EB + residual) and intervals."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.stats import trim_mean
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import HuberRegressor, QuantileRegressor, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.regression.data import (
    DO,
    FIELD,
    MISSING_CATEGORY,
    REG_CATS,
    assert_no_forbidden_regression_columns,
)
from src.regression.features import (
    LOG1P_REG_FEATURES,
    RegressionFeatureBuilder,
    build_linear_reg_preprocessor,
)


def _agg_log(vals: np.ndarray, stat: str) -> float:
    arr = np.asarray(vals, dtype=float)
    if stat == "mean":
        return float(np.mean(arr))
    if stat == "median":
        return float(np.median(arr))
    if stat == "trimmed_mean":
        if len(arr) >= 5:
            return float(trim_mean(arr, proportiontocut=0.1))
        return float(np.median(arr))
    raise ValueError(f"Unknown stat: {stat}")


def _transform_resid_col(series: pd.Series, col: str) -> np.ndarray:
    vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    if col in LOG1P_REG_FEATURES:
        return np.where(np.isfinite(vals), np.log1p(np.maximum(vals, 0.0)), np.nan)
    return vals


class ClippedRegressor(BaseEstimator, RegressorMixin):
    """Wrap a raw-scale regressor to guarantee strictly positive finite predictions."""

    def __init__(self, estimator: Any, min_val: float = 0.1, max_val: float = 150.0):
        self.estimator = estimator
        self.min_val = min_val
        self.max_val = max_val

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray):
        self.estimator_ = copy.deepcopy(self.estimator).fit(X, np.asarray(y, dtype=float))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        raw = np.asarray(self.estimator_.predict(X), dtype=float)
        return np.clip(raw, self.min_val, self.max_val)


class LogTargetRegressor(BaseEstimator, RegressorMixin):
    """Train regressor in log(y) space and safely exponentiate back to mm/year (> 0)."""

    def __init__(self, estimator: Any, min_log: float = -2.0, max_log: float = 5.0):
        self.estimator = estimator
        self.min_log = min_log
        self.max_log = max_log

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray):
        yv = np.asarray(y, dtype=float)
        if np.any(yv <= 0):
            raise ValueError("LogTargetRegressor requires strictly positive targets")
        self.estimator_ = copy.deepcopy(self.estimator).fit(X, np.log(yv))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        z = np.asarray(self.estimator_.predict(X), dtype=float)
        return np.exp(np.clip(z, self.min_log, self.max_log))


class HierarchicalEBRegressor(BaseEstimator, RegressorMixin):
    """3-level Empirical Bayes shrinkage (Field -> DO -> Global) in log(y) + optional within-field residual."""

    def __init__(
        self,
        m_field: float = 1.0,
        m_do: float = 2.0,
        stat: str = "mean",
        residual_features: tuple[str, ...] | list[str] | None = None,
        residual_alpha: float = 5.0,
        residual_epsilon: float = 1.35,
        min_log: float = -2.0,
        max_log: float = 5.0,
    ):
        self.m_field = m_field
        self.m_do = m_do
        self.stat = stat
        self.residual_features = residual_features
        self.residual_alpha = residual_alpha
        self.residual_epsilon = residual_epsilon
        self.min_log = min_log
        self.max_log = max_log

    def _clean_key(self, series: pd.Series) -> np.ndarray:
        return series.where(series.notna(), MISSING_CATEGORY).astype(str).str.strip().to_numpy()

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray):
        assert_no_forbidden_regression_columns(X, allow_hierarchy=True)
        for key in (DO, FIELD):
            if key not in X.columns:
                raise ValueError(f"HierarchicalEBRegressor requires column {key!r}")
        yv = np.asarray(y, dtype=float)
        if np.any(yv <= 0):
            raise ValueError("Target values must be strictly positive")

        z = np.log(yv)
        dos = self._clean_key(X[DO])
        fields = self._clean_key(X[FIELD])

        self.z_global_ = _agg_log(z, self.stat)
        self.do_z_: dict[str, float] = {}
        for d in np.unique(dos):
            vals = z[dos == d]
            self.do_z_[str(d)] = float(
                (len(vals) * _agg_log(vals, self.stat) + self.m_do * self.z_global_)
                / (len(vals) + self.m_do)
            )

        self.field_z_: dict[str, float] = {}
        self.field_raw_median_: dict[str, float] = {}
        self.field_n_: dict[str, int] = {}
        for f in np.unique(fields):
            mask = fields == f
            vals = z[mask]
            # Majority DO for this field on train fold
            d_vals, d_counts = np.unique(dos[mask], return_counts=True)
            d_dom = str(d_vals[int(np.argmax(d_counts))])
            prior = self.do_z_.get(d_dom, self.z_global_)
            self.field_z_[str(f)] = float(
                (len(vals) * _agg_log(vals, self.stat) + self.m_field * prior)
                / (len(vals) + self.m_field)
            )
            self.field_raw_median_[str(f)] = float(np.median(yv[mask]))
            self.field_n_[str(f)] = int(len(vals))

        z_base_tr = np.array(
            [self.field_z_.get(f, self.do_z_.get(d, self.z_global_)) for f, d in zip(fields, dos)],
            dtype=float,
        )

        self.resid_cols_ = tuple(self.residual_features) if self.residual_features else ()
        self.resid_model_: Pipeline | None = None
        self.feat_field_med_: dict[str, dict[str, float]] = {}
        self.feat_global_med_: dict[str, float] = {}

        if self.resid_cols_:
            Xc = np.zeros((len(X), len(self.resid_cols_)), dtype=float)
            for j, col in enumerate(self.resid_cols_):
                if col not in X.columns:
                    raise ValueError(f"Missing residual feature {col!r}")
                arr = _transform_resid_col(X[col], col)
                g_med = float(np.nanmedian(arr)) if np.any(np.isfinite(arr)) else 0.0
                self.feat_global_med_[col] = g_med
                f_meds: dict[str, float] = {}
                for f in np.unique(fields):
                    f_arr = arr[fields == f]
                    f_meds[str(f)] = float(np.nanmedian(f_arr)) if np.any(np.isfinite(f_arr)) else g_med
                self.feat_field_med_[col] = f_meds
                for i, (val, f) in enumerate(zip(arr, fields)):
                    Xc[i, j] = 0.0 if not np.isfinite(val) else float(val - f_meds.get(str(f), g_med))

            # Fit robust Huber residual model; guard against degenerate all-zero centered columns
            if np.any(np.std(Xc, axis=0) > 1e-12):
                self.resid_model_ = Pipeline(
                    [
                        ("scale", StandardScaler()),
                        (
                            "huber",
                            HuberRegressor(
                                alpha=self.residual_alpha,
                                epsilon=self.residual_epsilon,
                                max_iter=1000,
                            ),
                        ),
                    ]
                )
                self.resid_model_.fit(Xc, z - z_base_tr)
        return self

    def predict_with_details(self, X: pd.DataFrame) -> tuple[np.ndarray, list[str], list[str]]:
        assert_no_forbidden_regression_columns(X, allow_hierarchy=True)
        dos = self._clean_key(X[DO])
        fields = self._clean_key(X[FIELD])

        z_base = np.empty(len(X), dtype=float)
        regimes: list[str] = []
        base_descs: list[str] = []
        known_mask = np.zeros(len(X), dtype=float)

        for i, (f, d) in enumerate(zip(fields, dos)):
            if f in self.field_z_:
                z_base[i] = self.field_z_[f]
                regimes.append("known_field")
                known_mask[i] = 1.0
                base_descs.append(f"база {f}={np.exp(z_base[i]):.2f} мм/год (n={self.field_n_[f]})")
            elif d in self.do_z_:
                z_base[i] = self.do_z_[d]
                regimes.append("fallback_do")
                base_descs.append(f"fallback_do {d}={np.exp(z_base[i]):.2f} мм/год")
            else:
                z_base[i] = self.z_global_
                regimes.append("fallback_global")
                base_descs.append(f"fallback_global={np.exp(z_base[i]):.2f} мм/год")

        adj = np.zeros(len(X), dtype=float)
        explanations: list[str] = []

        if self.resid_cols_ and self.resid_model_ is not None:
            Xc = np.zeros((len(X), len(self.resid_cols_)), dtype=float)
            for j, col in enumerate(self.resid_cols_):
                arr = _transform_resid_col(X[col], col)
                g_med = self.feat_global_med_[col]
                f_meds = self.feat_field_med_[col]
                for i, (val, f) in enumerate(zip(arr, fields)):
                    Xc[i, j] = 0.0 if not np.isfinite(val) else float(val - f_meds.get(str(f), g_med))
            adj = self.resid_model_.predict(Xc) * known_mask
            # Clip residual log-shift safely to +/- 1.5 (~0.22x to ~4.5x) to avoid sensor outlier explosion
            adj = np.clip(adj, -1.5, 1.5)
            sc = self.resid_model_.named_steps["scale"]
            coefs = self.resid_model_.named_steps["huber"].coef_
            Z_sc = sc.transform(Xc)
            for i in range(len(X)):
                if known_mask[i] > 0:
                    contribs = Z_sc[i] * coefs
                    top_j = np.argsort(-np.abs(contribs))[:2]
                    parts = [f"{self.resid_cols_[j]} (×{np.exp(contribs[j]):.2f})" for j in top_j if abs(contribs[j]) > 1e-4]
                    extra = ("; " + ", ".join(parts)) if parts else ""
                    explanations.append(base_descs[i] + extra)
                else:
                    explanations.append(base_descs[i] + "; остаток=0 (новая площадка)")
        else:
            explanations = base_descs

        y_pred = np.exp(np.clip(z_base + adj, self.min_log, self.max_log))
        return y_pred, regimes, explanations

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        y_pred, _, _ = self.predict_with_details(X)
        return y_pred


class IntervalRegressor(BaseEstimator, RegressorMixin):
    """Wrap a fitted regressor with multiplicative [P10, P90] intervals calibrated on train OOF log-residuals."""

    def __init__(
        self,
        base_estimator: Any,
        log_q_lo: float,
        log_q_hi: float,
        track: str = "B",
    ):
        self.base_estimator = base_estimator
        self.log_q_lo = float(min(log_q_lo, 0.0))
        self.log_q_hi = float(max(log_q_hi, 0.0))
        self.track = track

    @classmethod
    def fit_from_oof(
        cls,
        fitted_base: Any,
        y_train: np.ndarray | pd.Series,
        oof_pred: np.ndarray,
        alpha: float = 0.20,
        track: str = "B",
    ) -> "IntervalRegressor":
        yv = np.asarray(y_train, dtype=float)
        pv = np.maximum(np.asarray(oof_pred, dtype=float), 1e-6)
        log_res = np.log(yv) - np.log(pv)
        q_lo, q_hi = np.quantile(log_res, [alpha / 2.0, 1.0 - alpha / 2.0])
        return cls(base_estimator=fitted_base, log_q_lo=float(q_lo), log_q_hi=float(q_hi), track=track)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.base_estimator.predict(X), dtype=float)

    def predict_interval(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y_pred = self.predict(X)
        p10 = np.maximum(y_pred * np.exp(self.log_q_lo), 1e-3)
        p90 = np.maximum(y_pred * np.exp(self.log_q_hi), y_pred)
        return y_pred, np.minimum(p10, y_pred), p90

    def predict_with_details(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[str]]:
        if hasattr(self.base_estimator, "predict_with_details"):
            y_pred, regimes, explanations = self.base_estimator.predict_with_details(X)
        else:
            y_pred = self.predict(X)
            regimes = ["env_only"] * len(X)
            explanations = [f"прогноз по среде={v:.2f} мм/год" for v in y_pred]
        p10 = np.minimum(np.maximum(y_pred * np.exp(self.log_q_lo), 1e-3), y_pred)
        p90 = np.maximum(y_pred * np.exp(self.log_q_hi), y_pred)
        return y_pred, p10, p90, regimes, explanations


def make_dummy_reg(strategy: str = "median") -> Pipeline:
    return Pipeline(
        [
            ("features", RegressionFeatureBuilder(feature_set="R0_core8")),
            ("model", DummyRegressor(strategy=strategy)),
        ]
    )


def make_ridge_reg(
    feature_set: str = "R0_core8",
    alpha: float = 10.0,
    use_log_target: bool = True,
) -> Any:
    pipe = Pipeline([("prep", build_linear_reg_preprocessor(feature_set)), ("model", Ridge(alpha=alpha))])
    return LogTargetRegressor(pipe) if use_log_target else ClippedRegressor(pipe, min_val=0.1)


def make_huber_reg(
    feature_set: str = "R0_core8",
    alpha: float = 10.0,
    epsilon: float = 1.35,
) -> LogTargetRegressor:
    pipe = Pipeline(
        [
            ("prep", build_linear_reg_preprocessor(feature_set)),
            ("model", HuberRegressor(alpha=alpha, epsilon=epsilon, max_iter=1000)),
        ]
    )
    return LogTargetRegressor(pipe)


def make_quantile_l1_reg(
    feature_set: str = "R0_core8",
    alpha: float = 0.2,
) -> LogTargetRegressor:
    pipe = Pipeline(
        [
            ("prep", build_linear_reg_preprocessor(feature_set)),
            ("model", QuantileRegressor(quantile=0.5, alpha=alpha, solver="highs")),
        ]
    )
    return LogTargetRegressor(pipe)


def make_catboost_reg(
    feature_set: str = "R0_core8",
    depth: int = 2,
    iterations: int = 100,
    learning_rate: float = 0.03,
    l2_leaf_reg: float = 10.0,
    include_esp: bool = False,
    random_seed: int = 42,
) -> LogTargetRegressor:
    cat_cols = list(REG_CATS) if include_esp else []
    cb = CatBoostRegressor(
        loss_function="MAE",
        depth=depth,
        iterations=iterations,
        learning_rate=learning_rate,
        l2_leaf_reg=l2_leaf_reg,
        cat_features=cat_cols if cat_cols else None,
        random_seed=random_seed,
        thread_count=1,
        verbose=False,
        allow_writing_files=False,
    )
    pipe = Pipeline(
        [
            ("features", RegressionFeatureBuilder(feature_set=feature_set, include_esp=include_esp)),
            ("model", cb),
        ]
    )
    return LogTargetRegressor(pipe)


def make_hierarchical_eb(
    m_field: float = 1.0,
    m_do: float = 2.0,
    stat: str = "mean",
    residual_features: tuple[str, ...] | list[str] | None = None,
    residual_alpha: float = 5.0,
    residual_epsilon: float = 1.35,
) -> HierarchicalEBRegressor:
    return HierarchicalEBRegressor(
        m_field=m_field,
        m_do=m_do,
        stat=stat,
        residual_features=tuple(residual_features) if residual_features else None,
        residual_alpha=residual_alpha,
        residual_epsilon=residual_epsilon,
    )


def build_reg_model_from_spec(
    family: str,
    params: dict[str, Any],
    feature_set: str = "R0_core8",
    random_seed: int = 42,
) -> Any:
    if family == "dummy_mean":
        return make_dummy_reg("mean")
    if family == "dummy_median":
        return make_dummy_reg("median")
    if family == "ridge_raw":
        return make_ridge_reg(feature_set=feature_set, use_log_target=False, **params)
    if family == "ridge_log":
        return make_ridge_reg(feature_set=feature_set, use_log_target=True, **params)
    if family == "huber_log":
        return make_huber_reg(feature_set=feature_set, **params)
    if family == "quantile_l1_log":
        return make_quantile_l1_reg(feature_set=feature_set, **params)
    if family == "catboost_log":
        return make_catboost_reg(feature_set=feature_set, random_seed=random_seed, **params)
    if family == "field_median":
        return make_hierarchical_eb(m_field=0.0, m_do=0.0, stat="median")
    if family in ("hier_eb", "hier_resid"):
        return make_hierarchical_eb(**params)
    raise ValueError(f"Unknown regression family: {family}")
