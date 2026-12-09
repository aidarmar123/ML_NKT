"""Model factories (Dummy, LogisticRegression, EBM, CatBoost), calibration, and local explanations."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data import CATEGORIES, CO2, FEATURES, FLOW, PH, WATER_CUT, WATER_FLOW
from src.features import FeatureBuilder, build_linear_preprocessor


def _logit(p: np.ndarray) -> np.ndarray:
    p_clipped = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(p_clipped / (1.0 - p_clipped))


class PlattCalibratedModel(BaseEstimator, ClassifierMixin):
    """Post-hoc Platt (sigmoid) calibrator fit strictly on train OOF predictions."""

    def __init__(self, base_estimator: Pipeline, calibrator: LogisticRegression | None = None):
        self.base_estimator = base_estimator
        self.calibrator = calibrator
        self.classes_ = np.array([0, 1])

    @classmethod
    def fit_from_oof(
        cls,
        fitted_base_estimator: Pipeline,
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
    outer_bags: int = 16,
    max_bins: int = 32,
    min_samples_leaf: int = 15,
    learning_rate: float = 0.02,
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
    n_seeds: int = 1,
    random_seed: int = 42,
) -> Pipeline:
    f1 = tuple(f1_features or ())
    cols = list(FEATURES) + list(f1)
    mono = [1 if c in (WATER_CUT, WATER_FLOW) else 0 for c in cols] if use_monotone else None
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


def build_model_from_spec(
    family: str,
    params: dict[str, Any],
    f1_features: tuple[str, ...] | None = None,
    random_seed: int = 42,
) -> Pipeline:
    """Instantiate a pipeline from a serializable family name and parameter dict."""
    if family == "dummy":
        return make_dummy(random_seed=random_seed)
    if family == "logreg":
        return make_logreg(f1_features=f1_features, random_seed=random_seed, **params)
    if family == "ebm":
        return make_ebm(f1_features=f1_features, random_seed=random_seed, **params)
    if family == "catboost":
        return make_catboost(f1_features=f1_features, random_seed=random_seed, **params)
    raise ValueError(f"Unknown model family: {family}")


def unwrap_pipeline(estimator: Any) -> Pipeline:
    if isinstance(estimator, PlattCalibratedModel):
        return estimator.base_estimator
    if isinstance(estimator, Pipeline):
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


def explain_rows(estimator: Any, X: pd.DataFrame, top_k: int = 3) -> list[str]:
    """Compute exact per-row top-k log-odds feature contributions for any MVP model."""
    pipe = unwrap_pipeline(estimator)
    model = pipe.named_steps["model"]

    if isinstance(model, DummyClassifier):
        return ["базовая частота класса (prior)"] * len(X)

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
        return [_format_top_k(unique_parents, agg[i], top_k=top_k) for i in range(len(X))]

    if isinstance(model, ExplainableBoostingClassifier):
        X_feat = pipe.named_steps["features"].transform(X)
        local = model.explain_local(X_feat)
        explanations: list[str] = []
        for i in range(len(X_feat)):
            data = local.data(i)
            names = list(data["names"])
            scores = np.asarray(data["scores"], dtype=float)
            explanations.append(_format_top_k(names, scores, top_k=top_k))
        return explanations

    if isinstance(model, SeedBaggedCatBoost):
        X_feat = pipe.named_steps["features"].transform(X)
        shap_vals = model.get_shap_values(X_feat)
        feat_names = list(X_feat.columns)
        return [_format_top_k(feat_names, shap_vals[i, :-1], top_k=top_k) for i in range(len(X_feat))]

    if isinstance(model, CatBoostClassifier):
        X_feat = pipe.named_steps["features"].transform(X)
        pool = Pool(X_feat, cat_features=list(CATEGORIES))
        shap_vals = np.asarray(model.get_feature_importance(pool, type="ShapValues"), dtype=float)
        feat_names = list(X_feat.columns)
        return [_format_top_k(feat_names, shap_vals[i, :-1], top_k=top_k) for i in range(len(X_feat))]

    raise TypeError(f"Unsupported model type for explanation: {type(model)}")
