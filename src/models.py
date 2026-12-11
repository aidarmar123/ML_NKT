"""Model factories (Dummy, LogReg, EBM, CatBoost, RF, XGBoost, TabPFN v2, SoftVoting), calibration, and explanations."""

from __future__ import annotations

import copy
import os
from pathlib import Path
import random
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import DMatrix, XGBClassifier

from src.data import CATEGORIES, CO2, CO2_MOL, FEATURES, FLOW, PH, WATER_CUT, WATER_FLOW
from src.features import FeatureBuilder, build_linear_preprocessor

_MONOTONE_WATER: dict[str, int] = {WATER_CUT: 1, WATER_FLOW: 1}
_MONOTONE_THERMO: dict[str, int] = {
    WATER_CUT: 1,
    WATER_FLOW: 1,
    CO2_MOL: 1,
    CO2: 1,
    "f_co2_res": 1,
    "f_co2_wh": 1,
    "cr_mech_log10": 1,
    "ph_in_situ_res": -1,
    "tau_w_liq": 1,
    "water_wetting": 1,
}


def _monotone_vector(cols: list[str], monotone_mode: str = "water") -> list[int]:
    signs = _MONOTONE_THERMO if monotone_mode == "thermo" else _MONOTONE_WATER
    return [signs.get(c, 0) for c in cols]

# Ensure sandbox-safe cache dirs before importing skrub/tabpfn lazily.
os.environ.setdefault("SKB_DATA_DIRECTORY", "/tmp/skrub_data")
os.environ.setdefault("TABPFN_MODEL_CACHE_DIR", "/tmp/tabpfn_cache")
os.environ.setdefault("HF_HOME", "/tmp/hf_cache")


def _logit(p: np.ndarray) -> np.ndarray:
    p_clipped = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(p_clipped / (1.0 - p_clipped))


class PlattCalibratedModel(BaseEstimator, ClassifierMixin):
    """Post-hoc Platt (sigmoid) calibrator fit strictly on train OOF predictions."""

    def __init__(self, base_estimator: Any, calibrator: LogisticRegression | None = None):
        self.base_estimator = base_estimator
        self.calibrator = calibrator
        self.classes_ = np.array([0, 1])

    @classmethod
    def fit_from_oof(
        cls,
        fitted_base_estimator: Any,
        oof_probs: np.ndarray,
        y_train: np.ndarray | pd.Series,
    ) -> "PlattCalibratedModel":
        cal = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        cal.fit(_logit(oof_probs).reshape(-1, 1), np.asarray(y_train, dtype=int))
        return cls(base_estimator=fitted_base_estimator, calibrator=cal)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        raw = self.base_estimator.predict_proba(X)[:, 1]
        if self.calibrator is None:
            p = np.clip(raw, 0.0, 1.0)
        else:
            p = np.clip(self.calibrator.predict_proba(_logit(raw).reshape(-1, 1))[:, 1], 0.0, 1.0)
        return np.column_stack([1.0 - p, p])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class CatDtypeConverter(BaseEstimator, TransformerMixin):
    """Convert categorical columns to train-fitted pandas CategoricalDtype for XGBoost (unseen -> NaN)."""

    def __init__(self, cat_cols: tuple[str, ...] = CATEGORIES):
        self.cat_cols = cat_cols

    def fit(self, X: pd.DataFrame, y=None):
        self.categories_: dict[str, list[str]] = {
            c: sorted(X[c].astype(str).unique().tolist()) for c in self.cat_cols if c in X.columns
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for c, cats in self.categories_.items():
            s = out[c].astype(str)
            out[c] = pd.Categorical(s.where(s.isin(cats), np.nan), categories=cats)
        return out


class DeterministicTabPFN(BaseEstimator, ClassifierMixin):
    """Bit-for-bit deterministic TabPFN v2 classifier wrapper with offline cache safety."""

    def __init__(
        self,
        n_estimators: int = 8,
        device: str = "cpu",
        random_seed: int = 42,
    ):
        self.n_estimators = n_estimators
        self.device = device
        self.random_seed = random_seed

    def _seed_all(self) -> None:
        import torch

        seed = int(self.random_seed)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    def _ensure_offline_env(self) -> None:
        cache_dir = Path(os.environ.get("TABPFN_MODEL_CACHE_DIR", "/tmp/tabpfn_cache"))
        if cache_dir.exists() and any(cache_dir.glob("*.ckpt")):
            os.environ.setdefault("HF_HUB_OFFLINE", "1")

    def fit(self, X: np.ndarray | pd.DataFrame, y: np.ndarray | pd.Series):
        self._ensure_offline_env()
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion

        self._seed_all()
        self.model_ = TabPFNClassifier.create_default_for_version(
            ModelVersion.V2,
            device=self.device,
            n_estimators=int(self.n_estimators),
            n_preprocessing_jobs=1,
            random_state=int(self.random_seed),
        )
        self.model_.fit(np.asarray(X, dtype=np.float32), np.asarray(y, dtype=int))
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        self._ensure_offline_env()
        self._seed_all()
        probs = np.asarray(self.model_.predict_proba(np.asarray(X, dtype=np.float32)), dtype=float)
        return np.clip(probs, 0.0, 1.0)

    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class SoftVotingEnsemble(BaseEstimator, ClassifierMixin):
    """Weighted probability average of pre-built or unfitted heterogeneous pipelines."""

    def __init__(self, members: list[tuple[str, Any, float]], prefit: bool = False):
        self.members = members
        self.prefit = prefit
        self.classes_ = np.array([0, 1])
        if prefit:
            w_sum = sum(w for _, _, w in members)
            self.fitted_members_ = [(name, est, float(w) / float(w_sum)) for name, est, w in members]

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray):
        w_sum = sum(w for _, _, w in self.members)
        self.fitted_members_: list[tuple[str, Any, float]] = []
        for name, est, w in self.members:
            fitted = est if self.prefit else copy.deepcopy(est).fit(X, y)
            self.fitted_members_.append((name, fitted, float(w) / float(w_sum)))
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p1 = np.zeros(len(X), dtype=float)
        for _, est, w in self.fitted_members_:
            p1 += w * np.asarray(est.predict_proba(X)[:, 1], dtype=float)
        p1 = np.clip(p1, 0.0, 1.0)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def make_dummy(random_seed: int = 42) -> Pipeline:
    return Pipeline(
        [
            ("features", FeatureBuilder(f1_features=None)),
            ("model", DummyClassifier(strategy="prior", random_state=random_seed)),
        ]
    )


def make_logreg(
    f1_features: tuple[str, ...] | None = None,
    C: float = 1.0,
    use_wc_spline: bool = False,
    add_p_res_missing_flag: bool = False,
    class_weight: str | None = None,
    random_seed: int = 42,
) -> Pipeline:
    prep = build_linear_preprocessor(
        f1_features=f1_features,
        use_wc_spline=use_wc_spline,
        add_p_res_missing_flag=add_p_res_missing_flag,
    )
    clf = LogisticRegression(
        C=C,
        max_iter=1000,
        solver="lbfgs",
        class_weight=class_weight,
        random_state=random_seed,
    )
    return Pipeline([("prep", prep), ("model", clf)])


def make_ebm(
    f1_features: tuple[str, ...] | None = None,
    outer_bags: int = 8,
    max_bins: int = 32,
    min_samples_leaf: int = 15,
    learning_rate: float = 0.04,
    use_interactions: bool = False,
    random_seed: int = 42,
) -> Pipeline:
    f1 = tuple(f1_features or ())
    cols = list(FEATURES) + list(f1)
    feature_types = ["nominal" if c in CATEGORIES else "continuous" for c in cols]
    if use_interactions:
        interactions: Any = [
            (cols.index(WATER_CUT), cols.index(FLOW)),
            (cols.index(WATER_CUT), cols.index(PH)),
            (cols.index(PH), cols.index(CO2)),
        ]
    else:
        interactions = 0

    clf = ExplainableBoostingClassifier(
        feature_types=feature_types,
        interactions=interactions,
        outer_bags=outer_bags,
        max_bins=max_bins,
        min_samples_leaf=min_samples_leaf,
        learning_rate=learning_rate,
        random_state=random_seed,
        n_jobs=1,
    )
    return Pipeline([("features", FeatureBuilder(f1_features=f1 or None)), ("model", clf)])


class SeedBaggedCatBoost(BaseEstimator, ClassifierMixin):
    """Deterministic multi-seed ensemble of CatBoostClassifier with averaged TreeSHAP."""

    def __init__(
        self,
        cat_features: list[str],
        depth: int = 4,
        iterations: int = 200,
        learning_rate: float = 0.03,
        l2_leaf_reg: float = 10.0,
        monotone_constraints: list[int] | None = None,
        n_seeds: int = 1,
        random_seed: int = 42,
    ):
        self.cat_features = cat_features
        self.depth = depth
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.l2_leaf_reg = l2_leaf_reg
        self.monotone_constraints = monotone_constraints
        self.n_seeds = n_seeds
        self.random_seed = random_seed

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray):
        self.estimators_: list[CatBoostClassifier] = []
        self.classes_ = np.array([0, 1])
        for i in range(int(self.n_seeds)):
            params: dict[str, Any] = dict(
                loss_function="Logloss",
                cat_features=list(self.cat_features),
                depth=self.depth,
                iterations=self.iterations,
                learning_rate=self.learning_rate,
                l2_leaf_reg=self.l2_leaf_reg,
                random_seed=int(self.random_seed) + i,
                thread_count=1,
                verbose=False,
                allow_writing_files=False,
            )
            if self.monotone_constraints is not None:
                params["monotone_constraints"] = list(self.monotone_constraints)
            cb = CatBoostClassifier(**params)
            cb.fit(X, y)
            self.estimators_.append(cb)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        probs = np.mean([est.predict_proba(X) for est in self.estimators_], axis=0)
        return np.clip(probs, 0.0, 1.0)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def get_shap_values(self, X: pd.DataFrame) -> np.ndarray:
        pool = Pool(X, cat_features=list(self.cat_features))
        shaps = [
            np.asarray(est.get_feature_importance(pool, type="ShapValues"), dtype=float)
            for est in self.estimators_
        ]
        return np.mean(shaps, axis=0)


def make_catboost(
    f1_features: tuple[str, ...] | None = None,
    depth: int = 4,
    iterations: int = 350,
    learning_rate: float = 0.03,
    l2_leaf_reg: float = 5.0,
    use_monotone: bool = False,
    monotone_mode: str = "water",
    n_seeds: int = 1,
    random_seed: int = 42,
) -> Pipeline:
    f1 = tuple(f1_features or ())
    cols = list(FEATURES) + list(f1)
    mono = _monotone_vector(cols, monotone_mode) if use_monotone else None
    clf = SeedBaggedCatBoost(
        cat_features=list(CATEGORIES),
        depth=depth,
        iterations=iterations,
        learning_rate=learning_rate,
        l2_leaf_reg=l2_leaf_reg,
        monotone_constraints=mono,
        n_seeds=n_seeds,
        random_seed=random_seed,
    )
    return Pipeline(
        [
            ("features", FeatureBuilder(f1_features=f1 or None)),
            ("model", clf),
        ]
    )


def make_rf(
    f1_features: tuple[str, ...] | None = None,
    n_estimators: int = 400,
    max_depth: int | None = 8,
    min_samples_leaf: int = 3,
    max_features: str | float = "sqrt",
    random_seed: int = 42,
) -> Pipeline:
    prep = build_linear_preprocessor(f1_features=f1_features)
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        random_state=random_seed,
        n_jobs=1,
    )
    return Pipeline([("prep", prep), ("model", clf)])


def make_xgboost(
    f1_features: tuple[str, ...] | None = None,
    n_estimators: int = 250,
    max_depth: int = 3,
    learning_rate: float = 0.03,
    min_child_weight: float = 3.0,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    reg_lambda: float = 5.0,
    use_monotone: bool = True,
    monotone_mode: str = "water",
    random_seed: int = 42,
) -> Pipeline:
    f1 = tuple(f1_features or ())
    cols = list(FEATURES) + list(f1)
    mono = tuple(_monotone_vector(cols, monotone_mode)) if use_monotone else None
    params: dict[str, Any] = dict(
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        enable_categorical=True,
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        min_child_weight=min_child_weight,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        reg_lambda=reg_lambda,
        random_state=random_seed,
        n_jobs=1,
    )
    if mono is not None:
        params["monotone_constraints"] = mono
    return Pipeline(
        [
            ("features", FeatureBuilder(f1_features=f1 or None)),
            ("cat", CatDtypeConverter()),
            ("model", XGBClassifier(**params)),
        ]
    )


def make_hgb(
    f1_features: tuple[str, ...] | None = None,
    random_seed: int = 42,
    max_iter: int = 200,
    max_depth: int = 4,
    max_leaf_nodes: int = 15,
    learning_rate: float = 0.03,
    min_samples_leaf: int = 15,
    l2_regularization: float = 5.0,
) -> Pipeline:
    """HistGradientBoostingClassifier with native categoricals and fit-in-fold F1 features."""
    return Pipeline(
        [
            ("features", FeatureBuilder(f1_features=f1_features)),
            ("cat", CatDtypeConverter(cat_cols=CATEGORIES)),
            (
                "model",
                HistGradientBoostingClassifier(
                    max_iter=int(max_iter),
                    max_depth=int(max_depth),
                    max_leaf_nodes=int(max_leaf_nodes),
                    learning_rate=float(learning_rate),
                    min_samples_leaf=int(min_samples_leaf),
                    l2_regularization=float(l2_regularization),
                    categorical_features="from_dtype",
                    random_state=int(random_seed),
                ),
            ),
        ]
    )


def make_tabpfn(
    f1_features: tuple[str, ...] | None = None,
    n_estimators: int = 8,
    device: str = "cpu",
    random_seed: int = 42,
) -> Pipeline:
    prep = build_linear_preprocessor(f1_features=f1_features)
    clf = DeterministicTabPFN(
        n_estimators=n_estimators,
        device=device,
        random_seed=random_seed,
    )
    return Pipeline([("prep", prep), ("model", clf)])


def make_soft_voting(
    member_specs: list[dict[str, Any]],
    random_seed: int = 42,
) -> SoftVotingEnsemble:
    """Build an unfitted SoftVotingEnsemble from serializable member specs."""
    members: list[tuple[str, Any, float]] = []
    for spec in member_specs:
        fam = spec["family"]
        params = spec.get("params", {})
        f1 = tuple(spec.get("f1_features") or ()) or None
        weight = float(spec["weight"])
        est = build_model_from_spec(fam, params, f1_features=f1, random_seed=random_seed)
        members.append((spec.get("name", fam), est, weight))
    return SoftVotingEnsemble(members=members, prefit=False)


def build_model_from_spec(
    family: str,
    params: dict[str, Any],
    f1_features: tuple[str, ...] | None = None,
    random_seed: int = 42,
) -> Any:
    """Instantiate a pipeline or ensemble from a serializable family name and parameter dict."""
    if family == "dummy":
        return make_dummy(random_seed=random_seed)
    if family == "logreg":
        return make_logreg(f1_features=f1_features, random_seed=random_seed, **params)
    if family == "ebm":
        return make_ebm(f1_features=f1_features, random_seed=random_seed, **params)
    if family == "catboost":
        return make_catboost(f1_features=f1_features, random_seed=random_seed, **params)
    if family == "rf":
        return make_rf(f1_features=f1_features, random_seed=random_seed, **params)
    if family == "xgboost":
        return make_xgboost(f1_features=f1_features, random_seed=random_seed, **params)
    if family == "hgb":
        return make_hgb(f1_features=f1_features, random_seed=random_seed, **params)
    if family == "tabpfn":
        return make_tabpfn(f1_features=f1_features, random_seed=random_seed, **params)
    if family == "soft_voting":
        return make_soft_voting(member_specs=params["members"], random_seed=random_seed)
    raise ValueError(f"Unknown model family: {family}")


def unwrap_pipeline(estimator: Any) -> Any:
    if isinstance(estimator, PlattCalibratedModel):
        return estimator.base_estimator
    if isinstance(estimator, (Pipeline, SoftVotingEnsemble)):
        return estimator
    raise TypeError(f"Unsupported estimator type: {type(estimator)}")


def _map_encoded_name_to_parent(encoded_name: str, known_features: tuple[str, ...]) -> str:
    """Map ColumnTransformer output name back to its parent feature name."""
    raw = encoded_name.split("__", 1)[1] if "__" in encoded_name else encoded_name
    if raw in known_features:
        return raw
    for feat in sorted(known_features, key=len, reverse=True):
        if raw.startswith(f"{feat}_"):
            return feat
    return raw


def _format_top_k(names: list[str], values: np.ndarray, top_k: int = 3) -> str:
    order = np.argsort(-np.abs(values), kind="mergesort")[:top_k]
    return "; ".join(f"{names[idx]} ({values[idx]:+.3f})" for idx in order)


def _compute_feature_contribs(estimator: Any, X: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    """Return (feature_names, matrix [n_rows, n_features]) of local signed contributions."""
    core = unwrap_pipeline(estimator)

    if isinstance(core, SoftVotingEnsemble):
        # Aggregate normalized parent-feature contributions across explainable members.
        # Skip TabPFN permutation if tree/linear members already provide fast exact SHAP.
        members = core.fitted_members_
        fast_members = [
            (n, e, w)
            for n, e, w in members
            if not (
                isinstance(unwrap_pipeline(e), Pipeline)
                and isinstance(
                    unwrap_pipeline(e).named_steps.get("model"),
                    (DeterministicTabPFN, HistGradientBoostingClassifier),
                )
            )
        ]
        chosen = fast_members if fast_members else members
        w_tot = sum(w for _, _, w in chosen)
        all_names: list[str] = []
        per_member: list[tuple[list[str], np.ndarray, float]] = []
        for _, est, w in chosen:
            names, mat = _compute_feature_contribs(est, X)
            per_member.append((names, mat, w / w_tot))
            for fn in names:
                if fn not in all_names:
                    all_names.append(fn)
        idx_map = {fn: i for i, fn in enumerate(all_names)}
        agg = np.zeros((len(X), len(all_names)), dtype=float)
        for names, mat, wn in per_member:
            for j, fn in enumerate(names):
                agg[:, idx_map[fn]] += wn * mat[:, j]
        return all_names, agg

    pipe: Pipeline = core
    model = pipe.named_steps["model"]

    if isinstance(model, LogisticRegression):
        prep = pipe.named_steps["prep"]
        fb = prep.named_steps["features"]
        ct = prep.named_steps["encode"]
        Z = prep.transform(X)
        coefs = model.coef_[0]
        raw_names = list(ct.get_feature_names_out())
        known = tuple(fb.feature_names_out_) + tuple(f"{c}__isna" for c in fb.feature_names_out_)
        parent_names = [_map_encoded_name_to_parent(n, known) for n in raw_names]
        unique_parents = list(dict.fromkeys(parent_names))
        parent_idx = {p: i for i, p in enumerate(unique_parents)}
        agg = np.zeros((len(X), len(unique_parents)), dtype=float)
        contribs = Z * coefs
        for j, p in enumerate(parent_names):
            agg[:, parent_idx[p]] += contribs[:, j]
        return unique_parents, agg

    if isinstance(model, ExplainableBoostingClassifier):
        X_feat = pipe.named_steps["features"].transform(X)
        local = model.explain_local(X_feat)
        first = local.data(0)
        names = list(first["names"])
        mat = np.zeros((len(X_feat), len(names)), dtype=float)
        for i in range(len(X_feat)):
            mat[i] = np.asarray(local.data(i)["scores"], dtype=float)
        return names, mat

    if isinstance(model, SeedBaggedCatBoost):
        X_feat = pipe.named_steps["features"].transform(X)
        shap_vals = model.get_shap_values(X_feat)[:, :-1]
        return list(X_feat.columns), shap_vals

    if isinstance(model, CatBoostClassifier):
        X_feat = pipe.named_steps["features"].transform(X)
        pool = Pool(X_feat, cat_features=list(CATEGORIES))
        shap_vals = np.asarray(model.get_feature_importance(pool, type="ShapValues"), dtype=float)[:, :-1]
        return list(X_feat.columns), shap_vals

    if isinstance(model, XGBClassifier):
        X_feat = pipe.named_steps["features"].transform(X)
        X_cat = pipe.named_steps["cat"].transform(X_feat)
        dmat = DMatrix(X_cat, enable_categorical=True)
        contribs = np.asarray(model.get_booster().predict(dmat, pred_contribs=True), dtype=float)[:, :-1]
        return list(X_feat.columns), contribs

    if isinstance(model, RandomForestClassifier):
        import shap

        prep = pipe.named_steps["prep"]
        fb = prep.named_steps["features"]
        ct = prep.named_steps["encode"]
        Z = prep.transform(X)
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(Z)
        if isinstance(sv, list):
            mat_enc = np.asarray(sv[1], dtype=float)
        elif np.asarray(sv).ndim == 3:
            mat_enc = np.asarray(sv, dtype=float)[:, :, 1]
        else:
            mat_enc = np.asarray(sv, dtype=float)
        raw_names = list(ct.get_feature_names_out())
        known = tuple(fb.feature_names_out_)
        parent_names = [_map_encoded_name_to_parent(n, known) for n in raw_names]
        unique_parents = list(dict.fromkeys(parent_names))
        parent_idx = {p: i for i, p in enumerate(unique_parents)}
        agg = np.zeros((len(X), len(unique_parents)), dtype=float)
        for j, p in enumerate(parent_names):
            agg[:, parent_idx[p]] += mat_enc[:, j]
        return unique_parents, agg

    if isinstance(model, HistGradientBoostingClassifier):
        X_feat = pipe.named_steps["features"].transform(X)
        X_cat = pipe.named_steps["cat"].transform(X_feat)
        base_logits = _logit(model.predict_proba(X_cat)[:, 1])
        feat_names = list(X_feat.columns)
        agg = np.zeros((len(X_feat), len(feat_names)), dtype=float)
        for j, col in enumerate(feat_names):
            X_occ = X_cat.copy()
            X_occ[col] = np.nan
            occ_logits = _logit(model.predict_proba(X_occ)[:, 1])
            agg[:, j] = base_logits - occ_logits
        return feat_names, agg

    if isinstance(model, DeterministicTabPFN):
        # Batched standardized-feature zero-occlusion sensitivity in log-odds space.
        prep = pipe.named_steps["prep"]
        fb = prep.named_steps["features"]
        ct = prep.named_steps["encode"]
        Z = np.asarray(prep.transform(X), dtype=np.float32)
        n_rows = len(Z)
        raw_names = list(ct.get_feature_names_out())
        known = tuple(fb.feature_names_out_)
        parent_names = [_map_encoded_name_to_parent(n, known) for n in raw_names]
        unique_parents = list(dict.fromkeys(parent_names))
        blocks = [Z]
        for pname in unique_parents:
            cols_j = [j for j, pn in enumerate(parent_names) if pn == pname]
            Z_occ = Z.copy()
            Z_occ[:, cols_j] = 0.0
            blocks.append(Z_occ)
        all_logits = _logit(model.predict_proba(np.vstack(blocks))[:, 1])
        base_logits = all_logits[:n_rows]
        agg = np.zeros((n_rows, len(unique_parents)), dtype=float)
        for p_idx in range(len(unique_parents)):
            occ_logits = all_logits[(p_idx + 1) * n_rows : (p_idx + 2) * n_rows]
            agg[:, p_idx] = base_logits - occ_logits
        return unique_parents, agg

    raise TypeError(f"Unsupported model type for explanation: {type(model)}")


def explain_rows(estimator: Any, X: pd.DataFrame, top_k: int = 3) -> list[str]:
    """Compute exact per-row top-k log-odds feature contributions for any model or ensemble."""
    core = unwrap_pipeline(estimator)
    if isinstance(core, Pipeline) and isinstance(core.named_steps.get("model"), DummyClassifier):
        return ["базовая частота класса (prior)"] * len(X)
    names, mat = _compute_feature_contribs(estimator, X)
    return [_format_top_k(names, mat[i], top_k=top_k) for i in range(len(X))]
