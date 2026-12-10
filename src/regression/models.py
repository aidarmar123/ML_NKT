"""Regression model factories (Track A env-only, Track B hierarchical EB/hybrid) and intervals."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.stats import trim_mean
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, QuantileRegressor, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from src.regression.data import (
    DO,
    FIELD,
    FLOW,
    MISSING_CATEGORY,
    PLAST,
    PUMP_DEPTH,
    REG_CATS,
    TEMP,
    WC,
    assert_no_forbidden_regression_columns,
)
from src.regression.features import (
    LOG1P_REG_FEATURES,
    RegressionFeatureBuilder,
    build_linear_reg_preprocessor,
)


def _agg_stat(vals: np.ndarray, stat: str) -> float:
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


def _fwd_target(yv: np.ndarray, transform: str) -> np.ndarray:
    if transform == "log":
        return np.log(yv)
    if transform == "sqrt":
        return np.sqrt(yv)
    if transform == "raw":
        return yv.copy()
    raise ValueError(f"Unknown target_transform: {transform}")


def _inv_target(zv: np.ndarray, transform: str, min_val: float = 0.1, max_val: float = 150.0) -> np.ndarray:
    z = np.asarray(zv, dtype=float)
    if transform == "log":
        return np.clip(np.exp(np.clip(z, -2.5, 5.05)), min_val, max_val)
    if transform == "sqrt":
        return np.clip(np.maximum(z, np.sqrt(min_val)) ** 2, min_val, max_val)
    if transform == "raw":
        return np.clip(z, min_val, max_val)
    raise ValueError(f"Unknown target_transform: {transform}")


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


class TargetTransformRegressor(BaseEstimator, RegressorMixin):
    """Train regressor with target transform (log/sqrt/raw), optional train-only cap, and Duan smearing."""

    def __init__(
        self,
        estimator: Any,
        target_transform: str = "log",
        train_cap: float | None = None,
        use_duan_smearing: bool = False,
        min_val: float = 0.1,
        max_val: float = 150.0,
    ):
        self.estimator = estimator
        self.target_transform = target_transform
        self.train_cap = train_cap
        self.use_duan_smearing = use_duan_smearing
        self.min_val = min_val
        self.max_val = max_val

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray):
        yv = np.asarray(y, dtype=float)
        if np.any(yv <= 0):
            raise ValueError("TargetTransformRegressor requires strictly positive targets")
        y_fit = np.minimum(yv, float(self.train_cap)) if self.train_cap is not None else yv
        z_fit = _fwd_target(y_fit, self.target_transform)
        self.estimator_ = copy.deepcopy(self.estimator).fit(X, z_fit)
        self.smear_factor_ = 1.0
        if self.use_duan_smearing and self.target_transform == "log":
            p_tr = _inv_target(self.estimator_.predict(X), "log", self.min_val, self.max_val)
            self.smear_factor_ = float(np.clip(np.mean(y_fit / p_tr), 0.5, 3.0))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        z = np.asarray(self.estimator_.predict(X), dtype=float)
        p = _inv_target(z, self.target_transform, self.min_val, self.max_val)
        return np.clip(p * self.smear_factor_, self.min_val, self.max_val)


class LogTargetRegressor(TargetTransformRegressor):
    """Backward-compatible log(y) regressor wrapper."""

    def __init__(self, estimator: Any, min_log: float = -2.0, max_log: float = 5.0):
        super().__init__(
            estimator=estimator,
            target_transform="log",
            train_cap=None,
            use_duan_smearing=False,
            min_val=float(np.exp(min_log)),
            max_val=float(np.exp(max_log)),
        )
        self.min_log = min_log
        self.max_log = max_log


class TrackAEnsembleRegressor(BaseEstimator, RegressorMixin):
    """Weighted ensemble of diverse Track A (env-only) regressors (arithmetic or geometric)."""

    def __init__(self, members: list[tuple[str, Any, float]], blend_mode: str = "arith"):
        self.members = members
        self.blend_mode = blend_mode

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray):
        self.fitted_members_: list[tuple[str, Any, float]] = []
        w_sum = sum(w for _, _, w in self.members)
        for name, est, w in self.members:
            fitted = copy.deepcopy(est).fit(X, y)
            self.fitted_members_.append((name, fitted, float(w) / float(w_sum)))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.blend_mode == "geom":
            log_pred = np.zeros(len(X), dtype=float)
            for _, est, w in self.fitted_members_:
                p = np.maximum(np.asarray(est.predict(X), dtype=float), 0.1)
                log_pred += w * np.log(p)
            return np.clip(np.exp(log_pred), 0.1, 150.0)
        pred = np.zeros(len(X), dtype=float)
        for _, est, w in self.fitted_members_:
            pred += w * np.asarray(est.predict(X), dtype=float)
        return np.clip(pred, 0.1, 150.0)


class HierarchicalEBRegressor(BaseEstimator, RegressorMixin):
    """Empirical Bayes hierarchy (Plast -> Field -> DO -> Global) + optional within-field residual."""

    def __init__(
        self,
        m_field: float = 2.0,
        m_do: float = 1.0,
        m_plast: float | None = None,
        stat: str = "mean",
        target_transform: str = "log",
        train_cap: float | None = None,
        use_duan_smearing: bool = False,
        residual_features: tuple[str, ...] | list[str] | None = None,
        residual_model: str = "ridge",
        residual_alpha: float = 20.0,
        residual_epsilon: float = 1.35,
        min_val: float = 0.1,
        max_val: float = 150.0,
    ):
        self.m_field = m_field
        self.m_do = m_do
        self.m_plast = m_plast
        self.stat = stat
        self.target_transform = target_transform
        self.train_cap = train_cap
        self.use_duan_smearing = use_duan_smearing
        self.residual_features = residual_features
        self.residual_model = residual_model
        self.residual_alpha = residual_alpha
        self.residual_epsilon = residual_epsilon
        self.min_val = min_val
        self.max_val = max_val

    def _clean_key(self, series: pd.Series) -> np.ndarray:
        return series.where(series.notna(), MISSING_CATEGORY).astype(str).str.strip().to_numpy()

    def _base_lookup(
        self,
        dos: np.ndarray,
        fields: np.ndarray,
        plasts: np.ndarray | None,
    ) -> tuple[np.ndarray, list[str], list[str], np.ndarray]:
        z_base = np.empty(len(fields), dtype=float)
        regimes: list[str] = []
        base_descs: list[str] = []
        known_mask = np.zeros(len(fields), dtype=float)

        for i in range(len(fields)):
            f = str(fields[i])
            d = str(dos[i])
            pl = str(plasts[i]) if plasts is not None else ""
            if self.m_plast is not None and plasts is not None and (f, pl) in self.plast_z_:
                z_base[i] = self.plast_z_[(f, pl)]
                regimes.append("known_field")
                known_mask[i] = 1.0
                base_mm = float(_inv_target(np.array([z_base[i]]), self.target_transform, self.min_val, self.max_val)[0]) * self.smear_factor_
                base_descs.append(f"база {f}/{pl}={base_mm:.2f} мм/год (n={self.plast_n_[(f, pl)]})")
            elif f in self.field_z_:
                z_base[i] = self.field_z_[f]
                regimes.append("known_field")
                known_mask[i] = 1.0
                base_mm = float(_inv_target(np.array([z_base[i]]), self.target_transform, self.min_val, self.max_val)[0]) * self.smear_factor_
                base_descs.append(f"база {f}={base_mm:.2f} мм/год (n={self.field_n_[f]})")
            elif d in self.do_z_:
                z_base[i] = self.do_z_[d]
                regimes.append("fallback_do")
                base_mm = float(_inv_target(np.array([z_base[i]]), self.target_transform, self.min_val, self.max_val)[0]) * self.smear_factor_
                base_descs.append(f"fallback_do {d}={base_mm:.2f} мм/год")
            else:
                z_base[i] = self.z_global_
                regimes.append("fallback_global")
                base_mm = float(_inv_target(np.array([z_base[i]]), self.target_transform, self.min_val, self.max_val)[0]) * self.smear_factor_
                base_descs.append(f"fallback_global={base_mm:.2f} мм/год")
        return z_base, regimes, base_descs, known_mask

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray):
        assert_no_forbidden_regression_columns(X, allow_hierarchy=True)
        for key in (DO, FIELD):
            if key not in X.columns:
                raise ValueError(f"HierarchicalEBRegressor requires column {key!r}")
        yv = np.asarray(y, dtype=float)
        if np.any(yv <= 0):
            raise ValueError("Target values must be strictly positive")

        y_fit = np.minimum(yv, float(self.train_cap)) if self.train_cap is not None else yv
        z = _fwd_target(y_fit, self.target_transform)
        dos = self._clean_key(X[DO])
        fields = self._clean_key(X[FIELD])
        plasts = self._clean_key(X[PLAST]) if (self.m_plast is not None and PLAST in X.columns) else None

        self.z_global_ = _agg_stat(z, self.stat)
        self.do_z_: dict[str, float] = {}
        for d in np.unique(dos):
            vals = z[dos == d]
            self.do_z_[str(d)] = float(
                (len(vals) * _agg_stat(vals, self.stat) + self.m_do * self.z_global_)
                / (len(vals) + self.m_do)
            )

        self.field_z_: dict[str, float] = {}
        self.field_raw_median_: dict[str, float] = {}
        self.field_n_: dict[str, int] = {}
        for f in np.unique(fields):
            mask = fields == f
            vals = z[mask]
            d_vals, d_counts = np.unique(dos[mask], return_counts=True)
            d_dom = str(d_vals[int(np.argmax(d_counts))])
            prior = self.do_z_.get(d_dom, self.z_global_)
            self.field_z_[str(f)] = float(
                (len(vals) * _agg_stat(vals, self.stat) + self.m_field * prior)
                / (len(vals) + self.m_field)
            )
            self.field_raw_median_[str(f)] = float(np.median(yv[mask]))
            self.field_n_[str(f)] = int(len(vals))

        self.plast_z_: dict[tuple[str, str], float] = {}
        self.plast_n_: dict[tuple[str, str], int] = {}
        if self.m_plast is not None and plasts is not None:
            for f in np.unique(fields):
                f_mask = fields == f
                for pl in np.unique(plasts[f_mask]):
                    mask = f_mask & (plasts == pl)
                    vals = z[mask]
                    self.plast_z_[(str(f), str(pl))] = float(
                        (len(vals) * _agg_stat(vals, self.stat) + self.m_plast * self.field_z_[str(f)])
                        / (len(vals) + self.m_plast)
                    )
                    self.plast_n_[(str(f), str(pl))] = int(len(vals))

        self.smear_factor_ = 1.0
        z_base_tr, _, _, _ = self._base_lookup(dos, fields, plasts)

        self.resid_cols_ = tuple(self.residual_features) if self.residual_features else ()
        self.resid_model_: Pipeline | None = None
        self.feat_field_med_: dict[str, dict[str, float]] = {}
        self.feat_global_med_: dict[str, float] = {}
        self.resid_clip_ = float(max(1.5, 2.5 * float(np.std(z - z_base_tr)))) if len(z) > 1 else 1.5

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

            if np.any(np.std(Xc, axis=0) > 1e-12):
                if self.residual_model == "ridge":
                    reg = Ridge(alpha=float(self.residual_alpha))
                elif self.residual_model == "huber":
                    reg = HuberRegressor(
                        alpha=float(self.residual_alpha),
                        epsilon=float(self.residual_epsilon),
                        max_iter=1000,
                    )
                else:
                    raise ValueError(f"Unknown residual_model: {self.residual_model}")
                self.resid_model_ = Pipeline([("scale", StandardScaler()), ("reg", reg)])
                self.resid_model_.fit(Xc, z - z_base_tr)

        if self.use_duan_smearing and self.target_transform == "log":
            z_tr_hat = z_base_tr.copy()
            if self.resid_model_ is not None:
                z_tr_hat += np.clip(self.resid_model_.predict(Xc), -self.resid_clip_, self.resid_clip_)
            p_tr = _inv_target(z_tr_hat, "log", self.min_val, self.max_val)
            self.smear_factor_ = float(np.clip(np.mean(y_fit / p_tr), 0.5, 3.0))

        return self

    def field_eb_mm_yr(self, field: str) -> float:
        """Return shrunk field-level baseline in mm/year (used for shrinkage plot)."""
        val = float(_inv_target(np.array([self.field_z_[field]]), self.target_transform, self.min_val, self.max_val)[0])
        return float(np.clip(val * self.smear_factor_, self.min_val, self.max_val))

    def global_eb_mm_yr(self) -> float:
        val = float(_inv_target(np.array([self.z_global_]), self.target_transform, self.min_val, self.max_val)[0])
        return float(np.clip(val * self.smear_factor_, self.min_val, self.max_val))

    def predict_with_details(self, X: pd.DataFrame) -> tuple[np.ndarray, list[str], list[str]]:
        assert_no_forbidden_regression_columns(X, allow_hierarchy=True)
        dos = self._clean_key(X[DO])
        fields = self._clean_key(X[FIELD])
        plasts = self._clean_key(X[PLAST]) if (self.m_plast is not None and PLAST in X.columns) else None

        z_base, regimes, base_descs, known_mask = self._base_lookup(dos, fields, plasts)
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
            adj = np.clip(self.resid_model_.predict(Xc), -self.resid_clip_, self.resid_clip_) * known_mask
            sc = self.resid_model_.named_steps["scale"]
            coefs = self.resid_model_.named_steps["reg"].coef_
            Z_sc = sc.transform(Xc)
            for i in range(len(X)):
                if known_mask[i] > 0:
                    contribs = Z_sc[i] * coefs
                    top_j = np.argsort(-np.abs(contribs))[:2]
                    if self.target_transform == "log":
                        parts = [
                            f"{self.resid_cols_[j]} (×{np.exp(np.clip(contribs[j], -1.5, 1.5)):.2f})"
                            for j in top_j
                            if abs(contribs[j]) > 1e-4
                        ]
                    else:
                        parts = [
                            f"{self.resid_cols_[j]} ({contribs[j]:+.2f})"
                            for j in top_j
                            if abs(contribs[j]) > 1e-4
                        ]
                    extra = ("; " + ", ".join(parts)) if parts else ""
                    explanations.append(base_descs[i] + extra)
                else:
                    explanations.append(base_descs[i] + "; остаток=0 (новая площадка)")
        else:
            explanations = base_descs

        y_pred = _inv_target(z_base + adj, self.target_transform, self.min_val, self.max_val) * self.smear_factor_
        return np.clip(y_pred, self.min_val, self.max_val), regimes, explanations

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        y_pred, _, _ = self.predict_with_details(X)
        return y_pred


class HybridEBEnvRegressor(BaseEstimator, RegressorMixin):
    """Weighted blend of Track B HierarchicalEBRegressor and Track A env-only ensemble."""

    def __init__(
        self,
        eb_estimator: HierarchicalEBRegressor,
        env_estimator: Any,
        w_eb: float = 0.75,
        blend_mode: str = "arith",
    ):
        self.eb_estimator = eb_estimator
        self.env_estimator = env_estimator
        self.w_eb = float(w_eb)
        self.blend_mode = blend_mode

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray):
        self.eb_ = copy.deepcopy(self.eb_estimator).fit(X, y)
        self.env_ = copy.deepcopy(self.env_estimator).fit(X, y)
        return self

    def predict_with_details(self, X: pd.DataFrame) -> tuple[np.ndarray, list[str], list[str]]:
        p_eb, regimes, eb_exps = self.eb_.predict_with_details(X)
        p_env = np.maximum(np.asarray(self.env_.predict(X), dtype=float), 0.1)
        if self.blend_mode == "geom":
            y_pred = np.clip(
                np.exp(self.w_eb * np.log(np.maximum(p_eb, 0.1)) + (1.0 - self.w_eb) * np.log(p_env)),
                0.1,
                150.0,
            )
        else:
            y_pred = np.clip(self.w_eb * p_eb + (1.0 - self.w_eb) * p_env, 0.1, 150.0)
        explanations = [
            f"{exp}; среда={pe:.2f} (вес {1.0 - self.w_eb:.0%})"
            for exp, pe in zip(eb_exps, p_env)
        ]
        return y_pred, regimes, explanations

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        y_pred, _, _ = self.predict_with_details(X)
        return y_pred


class RegimeGatedHybridRegressor(BaseEstimator, RegressorMixin):
    """Regime-gated geometric blend of HierarchicalEB and Track A physics ensemble.

    Decays hierarchy weight smoothly as a well departs from the field/formation physical regime
    cloud (log1p(Q_liq), T_res, H_pump, WC), preventing blind fallback on unseen formations.
    """

    def __init__(
        self,
        eb_estimator: HierarchicalEBRegressor,
        env_estimator: Any,
        w_known_plast: float = 0.95,
        w_unseen_plast: float = 0.70,
        w_unseen_field: float = 0.15,
        tau_regime: float = 1.25,
        hetero_beta: float = 0.20,
        hetero_gamma: float = 0.60,
    ):
        self.eb_estimator = eb_estimator
        self.env_estimator = env_estimator
        self.w_known_plast = float(w_known_plast)
        self.w_unseen_plast = float(w_unseen_plast)
        self.w_unseen_field = float(w_unseen_field)
        self.tau_regime = float(tau_regime)
        self.hetero_beta = float(hetero_beta)
        self.hetero_gamma = float(hetero_gamma)

    @staticmethod
    def _raw_regime_matrix(X: pd.DataFrame) -> np.ndarray:
        q = np.log1p(np.maximum(pd.to_numeric(X[FLOW], errors="coerce").to_numpy(dtype=float), 0.0))
        t = pd.to_numeric(X[TEMP], errors="coerce").to_numpy(dtype=float)
        h = pd.to_numeric(X[PUMP_DEPTH], errors="coerce").to_numpy(dtype=float)
        wc = pd.to_numeric(X[WC], errors="coerce").to_numpy(dtype=float)
        return np.column_stack([q, t, h, wc])

    def _clean_key(self, series: pd.Series) -> np.ndarray:
        return series.where(series.notna(), MISSING_CATEGORY).astype(str).str.strip().to_numpy()

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray):
        assert_no_forbidden_regression_columns(X, allow_hierarchy=True)
        self.eb_ = copy.deepcopy(self.eb_estimator).fit(X, y)
        self.env_ = copy.deepcopy(self.env_estimator).fit(X, y)

        raw_r = self._raw_regime_matrix(X)
        self.reg_imp_ = SimpleImputer(strategy="median").fit(raw_r)
        self.reg_sc_ = StandardScaler().fit(self.reg_imp_.transform(raw_r))
        R = self.reg_sc_.transform(self.reg_imp_.transform(raw_r))

        fields = self._clean_key(X[FIELD])
        plasts = self._clean_key(X[PLAST]) if PLAST in X.columns else np.full(len(X), MISSING_CATEGORY)
        self.field_center_: dict[str, np.ndarray] = {}
        self.plast_center_: dict[tuple[str, str], np.ndarray] = {}
        for f in np.unique(fields):
            f_mask = fields == f
            self.field_center_[str(f)] = np.median(R[f_mask], axis=0)
            for pl in np.unique(plasts[f_mask]):
                self.plast_center_[(str(f), str(pl))] = np.median(R[f_mask & (plasts == pl)], axis=0)
        return self

    def _weights_and_diagnostics(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        R = self.reg_sc_.transform(self.reg_imp_.transform(self._raw_regime_matrix(X)))
        fields = self._clean_key(X[FIELD])
        plasts = self._clean_key(X[PLAST]) if PLAST in X.columns else np.full(len(X), MISSING_CATEGORY)
        dos = self._clean_key(X[DO])

        w = np.empty(len(X), dtype=float)
        dists = np.empty(len(X), dtype=float)
        ns = np.empty(len(X), dtype=float)
        dim_norm = float(np.sqrt(R.shape[1]))
        tau = max(self.tau_regime, 0.1)

        for i in range(len(X)):
            f, pl, d = str(fields[i]), str(plasts[i]), str(dos[i])
            if (f, pl) in self.plast_center_:
                dist = float(np.linalg.norm(R[i] - self.plast_center_[(f, pl)]) / dim_norm)
                dists[i] = dist
                ns[i] = float(self.eb_.plast_n_.get((f, pl), 1))
                w[i] = self.w_known_plast * float(np.exp(-0.5 * (dist / tau) ** 2))
            elif f in self.field_center_:
                dist = float(np.linalg.norm(R[i] - self.field_center_[f]) / dim_norm)
                dists[i] = dist
                ns[i] = float(self.eb_.field_n_.get(f, 1))
                w[i] = self.w_unseen_plast * float(np.exp(-0.5 * (dist / tau) ** 2))
            else:
                dists[i] = 2.5
                ns[i] = 0.0
                w[i] = self.w_unseen_field if d in self.eb_.do_z_ else 0.0
        return w, dists, ns

    def uncertainty_scale(self, X: pd.DataFrame) -> np.ndarray:
        _, dists, ns = self._weights_and_diagnostics(X)
        d2 = np.minimum(dists ** 2, 9.0)
        return np.sqrt(1.0 + self.hetero_beta * d2 + self.hetero_gamma / (ns + 1.0))

    def predict_with_details(self, X: pd.DataFrame) -> tuple[np.ndarray, list[str], list[str]]:
        assert_no_forbidden_regression_columns(X, allow_hierarchy=True)
        p_eb, regimes, eb_exps = self.eb_.predict_with_details(X)
        p_env = np.maximum(np.asarray(self.env_.predict(X), dtype=float), 0.1)
        w, dists, _ = self._weights_and_diagnostics(X)
        y_pred = np.clip(
            np.exp(w * np.log(np.maximum(p_eb, 0.1)) + (1.0 - w) * np.log(p_env)),
            0.1,
            150.0,
        )
        explanations = [
            f"{exp} (вес EB={wi:.0%}, d_реж={di:.2f}); среда={pe:.2f}"
            for exp, wi, di, pe in zip(eb_exps, w, dists, p_env)
        ]
        return y_pred, regimes, explanations

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        y_pred, _, _ = self.predict_with_details(X)
        return y_pred


class IntervalRegressor(BaseEstimator, RegressorMixin):
    """Wrap a fitted regressor with multiplicative (optionally heteroscedastic) [P10, P90] intervals."""

    def __init__(
        self,
        base_estimator: Any,
        log_q_lo: float,
        log_q_hi: float,
        track: str = "B",
        use_heteroscedastic: bool = False,
    ):
        self.base_estimator = base_estimator
        self.log_q_lo = float(min(log_q_lo, 0.0))
        self.log_q_hi = float(max(log_q_hi, 0.0))
        self.track = track
        self.use_heteroscedastic = bool(use_heteroscedastic)

    @classmethod
    def fit_from_oof(
        cls,
        fitted_base: Any,
        y_train: np.ndarray | pd.Series,
        oof_pred: np.ndarray,
        alpha: float = 0.20,
        track: str = "B",
        oof_scales: np.ndarray | None = None,
    ) -> "IntervalRegressor":
        yv = np.asarray(y_train, dtype=float)
        pv = np.maximum(np.asarray(oof_pred, dtype=float), 1e-6)
        log_res = np.log(yv) - np.log(pv)
        use_hetero = (
            oof_scales is not None
            and hasattr(fitted_base, "uncertainty_scale")
            and len(oof_scales) == len(yv)
            and np.all(np.isfinite(oof_scales))
            and np.all(oof_scales > 0.0)
        )
        if use_hetero:
            log_res = log_res / np.asarray(oof_scales, dtype=float)
        q_lo, q_hi = np.quantile(log_res, [alpha / 2.0, 1.0 - alpha / 2.0])
        return cls(
            base_estimator=fitted_base,
            log_q_lo=float(q_lo),
            log_q_hi=float(q_hi),
            track=track,
            use_heteroscedastic=use_hetero,
        )

    def _scales(self, X: pd.DataFrame) -> np.ndarray:
        if self.use_heteroscedastic and hasattr(self.base_estimator, "uncertainty_scale"):
            s = np.asarray(self.base_estimator.uncertainty_scale(X), dtype=float)
            return np.clip(np.where(np.isfinite(s), s, 1.0), 0.5, 3.0)
        return np.ones(len(X), dtype=float)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.base_estimator.predict(X), dtype=float)

    def predict_interval(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y_pred = self.predict(X)
        s = self._scales(X)
        p10 = np.maximum(y_pred * np.exp(self.log_q_lo * s), 1e-3)
        p90 = np.maximum(y_pred * np.exp(self.log_q_hi * s), y_pred)
        return y_pred, np.minimum(p10, y_pred), p90

    def predict_with_details(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[str]]:
        if hasattr(self.base_estimator, "predict_with_details"):
            y_pred, regimes, explanations = self.base_estimator.predict_with_details(X)
        else:
            y_pred = self.predict(X)
            regimes = ["env_only"] * len(X)
            explanations = [f"прогноз по среде={v:.2f} мм/год" for v in y_pred]
        s = self._scales(X)
        p10 = np.minimum(np.maximum(y_pred * np.exp(self.log_q_lo * s), 1e-3), y_pred)
        p90 = np.maximum(y_pred * np.exp(self.log_q_hi * s), y_pred)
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
    target_transform: str | None = None,
    train_cap: float | None = None,
    use_duan_smearing: bool = False,
) -> Any:
    pipe = Pipeline([("prep", build_linear_reg_preprocessor(feature_set)), ("model", Ridge(alpha=alpha))])
    tt = target_transform if target_transform is not None else ("log" if use_log_target else "raw")
    return TargetTransformRegressor(
        pipe,
        target_transform=tt,
        train_cap=train_cap,
        use_duan_smearing=use_duan_smearing,
    )


def make_huber_reg(
    feature_set: str = "R0_core8",
    alpha: float = 10.0,
    epsilon: float = 1.35,
    target_transform: str = "log",
    train_cap: float | None = None,
    use_duan_smearing: bool = False,
) -> TargetTransformRegressor:
    pipe = Pipeline(
        [
            ("prep", build_linear_reg_preprocessor(feature_set)),
            ("model", HuberRegressor(alpha=alpha, epsilon=epsilon, max_iter=1000)),
        ]
    )
    return TargetTransformRegressor(
        pipe,
        target_transform=target_transform,
        train_cap=train_cap,
        use_duan_smearing=use_duan_smearing,
    )


def make_quantile_l1_reg(
    feature_set: str = "R0_core8",
    alpha: float = 0.2,
) -> TargetTransformRegressor:
    pipe = Pipeline(
        [
            ("prep", build_linear_reg_preprocessor(feature_set)),
            ("model", QuantileRegressor(quantile=0.5, alpha=alpha, solver="highs")),
        ]
    )
    return TargetTransformRegressor(pipe, target_transform="log")


def make_svr_reg(
    feature_set: str = "R_compact",
    C: float = 1.5,
    epsilon: float = 0.15,
    target_transform: str = "sqrt",
    train_cap: float | None = 25.0,
    use_duan_smearing: bool = False,
) -> TargetTransformRegressor:
    pipe = Pipeline(
        [
            ("prep", build_linear_reg_preprocessor(feature_set)),
            ("model", SVR(C=C, epsilon=epsilon, kernel="rbf")),
        ]
    )
    return TargetTransformRegressor(
        pipe,
        target_transform=target_transform,
        train_cap=train_cap,
        use_duan_smearing=use_duan_smearing,
    )


def make_rf_reg(
    feature_set: str = "R_compact",
    n_estimators: int = 300,
    max_depth: int = 5,
    min_samples_leaf: int = 4,
    max_features: str | float = "sqrt",
    target_transform: str = "sqrt",
    train_cap: float | None = 25.0,
    use_duan_smearing: bool = False,
    random_seed: int = 42,
) -> TargetTransformRegressor:
    pipe = Pipeline(
        [
            ("prep", build_linear_reg_preprocessor(feature_set)),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    max_features=max_features,
                    random_state=random_seed,
                    n_jobs=1,
                ),
            ),
        ]
    )
    return TargetTransformRegressor(
        pipe,
        target_transform=target_transform,
        train_cap=train_cap,
        use_duan_smearing=use_duan_smearing,
    )


def make_et_reg(
    feature_set: str = "R_compact",
    n_estimators: int = 300,
    max_depth: int = 6,
    min_samples_leaf: int = 3,
    max_features: str | float = 0.7,
    target_transform: str = "sqrt",
    train_cap: float | None = 25.0,
    use_duan_smearing: bool = False,
    random_seed: int = 42,
) -> TargetTransformRegressor:
    pipe = Pipeline(
        [
            ("prep", build_linear_reg_preprocessor(feature_set)),
            (
                "model",
                ExtraTreesRegressor(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    max_features=max_features,
                    random_state=random_seed,
                    n_jobs=1,
                ),
            ),
        ]
    )
    return TargetTransformRegressor(
        pipe,
        target_transform=target_transform,
        train_cap=train_cap,
        use_duan_smearing=use_duan_smearing,
    )


def make_catboost_reg(
    feature_set: str = "R0_core8",
    depth: int = 3,
    iterations: int = 150,
    learning_rate: float = 0.03,
    l2_leaf_reg: float = 10.0,
    loss_function: str = "RMSE",
    target_transform: str = "sqrt",
    train_cap: float | None = None,
    use_duan_smearing: bool = False,
    include_esp: bool = False,
    random_seed: int = 42,
) -> TargetTransformRegressor:
    cat_cols = list(REG_CATS) if include_esp else []
    cb = CatBoostRegressor(
        loss_function=loss_function,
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
    return TargetTransformRegressor(
        pipe,
        target_transform=target_transform,
        train_cap=train_cap,
        use_duan_smearing=use_duan_smearing,
    )


def make_track_a_ensemble(
    feature_set: str = "R_compact",
    train_cap: float | None = 25.0,
    include_ridge: bool = False,
    target_transform: str = "sqrt",
    blend_mode: str = "arith",
    random_seed: int = 42,
) -> TrackAEnsembleRegressor:
    if feature_set in ("R_top7", "R_top7_hydro", "R_top7_phys") and target_transform == "log":
        members: list[tuple[str, Any, float]] = [
            (
                "et",
                make_et_reg(
                    feature_set=feature_set,
                    n_estimators=200,
                    max_depth=6,
                    min_samples_leaf=3,
                    max_features=0.7,
                    target_transform="log",
                    train_cap=train_cap,
                    random_seed=random_seed,
                ),
                0.50,
            ),
            (
                "cb_rmse",
                make_catboost_reg(
                    feature_set=feature_set,
                    depth=3,
                    iterations=150,
                    learning_rate=0.03,
                    l2_leaf_reg=15.0,
                    loss_function="RMSE",
                    target_transform="log",
                    train_cap=train_cap,
                    random_seed=random_seed,
                ),
                0.50,
            ),
        ]
        return TrackAEnsembleRegressor(members=members, blend_mode=blend_mode)

    members = [
        (
            "et",
            make_et_reg(
                feature_set=feature_set,
                max_depth=6,
                min_samples_leaf=3,
                max_features=0.7,
                target_transform=target_transform,
                train_cap=train_cap,
                random_seed=random_seed,
            ),
            0.35 if include_ridge else 0.45,
        ),
        (
            "rf",
            make_rf_reg(
                feature_set=feature_set,
                max_depth=5,
                min_samples_leaf=4,
                max_features="sqrt",
                target_transform=target_transform,
                train_cap=train_cap,
                random_seed=random_seed,
            ),
            0.25 if include_ridge else 0.30,
        ),
        (
            "cb_rmse",
            make_catboost_reg(
                feature_set=feature_set,
                depth=3,
                iterations=150,
                learning_rate=0.03,
                l2_leaf_reg=10.0,
                loss_function="RMSE",
                target_transform=target_transform,
                train_cap=train_cap,
                random_seed=random_seed,
            ),
            0.20 if include_ridge else 0.25,
        ),
    ]
    if include_ridge:
        members.append(
            (
                "ridge",
                make_ridge_reg(
                    feature_set=feature_set,
                    alpha=50.0,
                    target_transform="log" if target_transform == "log" else "raw",
                    train_cap=train_cap,
                ),
                0.20,
            )
        )
    return TrackAEnsembleRegressor(members=members, blend_mode=blend_mode)


def make_hierarchical_eb(
    m_field: float = 2.0,
    m_do: float = 1.0,
    m_plast: float | None = None,
    stat: str = "mean",
    target_transform: str = "log",
    train_cap: float | None = None,
    use_duan_smearing: bool = False,
    residual_features: tuple[str, ...] | list[str] | None = None,
    residual_model: str = "ridge",
    residual_alpha: float = 20.0,
    residual_epsilon: float = 1.35,
) -> HierarchicalEBRegressor:
    return HierarchicalEBRegressor(
        m_field=m_field,
        m_do=m_do,
        m_plast=m_plast,
        stat=stat,
        target_transform=target_transform,
        train_cap=train_cap,
        use_duan_smearing=use_duan_smearing,
        residual_features=tuple(residual_features) if residual_features else None,
        residual_model=residual_model,
        residual_alpha=residual_alpha,
        residual_epsilon=residual_epsilon,
    )


def make_hybrid_reg(
    eb_params: dict[str, Any],
    env_feature_set: str = "R_compact",
    env_train_cap: float | None = 25.0,
    env_include_ridge: bool = False,
    env_target_transform: str = "sqrt",
    blend_mode: str = "arith",
    w_eb: float = 0.75,
    random_seed: int = 42,
) -> HybridEBEnvRegressor:
    eb = make_hierarchical_eb(**eb_params)
    env = make_track_a_ensemble(
        feature_set=env_feature_set,
        train_cap=env_train_cap,
        include_ridge=env_include_ridge,
        target_transform=env_target_transform,
        blend_mode=blend_mode,
        random_seed=random_seed,
    )
    return HybridEBEnvRegressor(eb_estimator=eb, env_estimator=env, w_eb=w_eb, blend_mode=blend_mode)


def make_regime_gated_reg(
    eb_params: dict[str, Any],
    env_feature_set: str = "R_top7_hydro",
    env_train_cap: float | None = 25.0,
    env_include_ridge: bool = False,
    env_target_transform: str = "log",
    w_known_plast: float = 0.95,
    w_unseen_plast: float = 0.70,
    w_unseen_field: float = 0.15,
    tau_regime: float = 1.25,
    hetero_beta: float = 0.20,
    hetero_gamma: float = 0.60,
    random_seed: int = 42,
) -> RegimeGatedHybridRegressor:
    eb = make_hierarchical_eb(**eb_params)
    env = make_track_a_ensemble(
        feature_set=env_feature_set,
        train_cap=env_train_cap,
        include_ridge=env_include_ridge,
        target_transform=env_target_transform,
        blend_mode="geom",
        random_seed=random_seed,
    )
    return RegimeGatedHybridRegressor(
        eb_estimator=eb,
        env_estimator=env,
        w_known_plast=w_known_plast,
        w_unseen_plast=w_unseen_plast,
        w_unseen_field=w_unseen_field,
        tau_regime=tau_regime,
        hetero_beta=hetero_beta,
        hetero_gamma=hetero_gamma,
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
    if family == "ridge":
        return make_ridge_reg(feature_set=feature_set, **params)
    if family == "huber_log":
        return make_huber_reg(feature_set=feature_set, **params)
    if family == "quantile_l1_log":
        return make_quantile_l1_reg(feature_set=feature_set, **params)
    if family == "svr":
        return make_svr_reg(feature_set=feature_set, **params)
    if family == "rf":
        return make_rf_reg(feature_set=feature_set, random_seed=random_seed, **params)
    if family == "et":
        return make_et_reg(feature_set=feature_set, random_seed=random_seed, **params)
    if family == "catboost_log":
        return make_catboost_reg(
            feature_set=feature_set,
            loss_function="MAE",
            target_transform="log",
            random_seed=random_seed,
            **params,
        )
    if family == "catboost_rmse":
        return make_catboost_reg(
            feature_set=feature_set,
            loss_function="RMSE",
            random_seed=random_seed,
            **params,
        )
    if family == "track_a_ens":
        return make_track_a_ensemble(feature_set=feature_set, random_seed=random_seed, **params)
    if family == "field_median":
        return make_hierarchical_eb(m_field=0.0, m_do=0.0, stat="median", target_transform="log")
    if family in ("hier_eb", "hier_resid"):
        return make_hierarchical_eb(**params)
    if family == "hybrid_eb_env":
        return make_hybrid_reg(random_seed=random_seed, **params)
    if family == "regime_gated":
        return make_regime_gated_reg(random_seed=random_seed, **params)
    raise ValueError(f"Unknown regression family: {family}")
