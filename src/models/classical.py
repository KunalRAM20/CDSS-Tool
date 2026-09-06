"""
Classical machine-learning models operating on the extracted feature vectors.

Each builder returns an unfitted scikit-learn ``Pipeline`` that standardizes the
features and then applies the estimator, matching the list of Random
Forest, Extra Trees, SVM, KNN, Gradient Boosting, and XGBoost.
"""
from __future__ import annotations

from sklearn.ensemble import (ExtraTreesClassifier, GradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import config

try:
    from xgboost import XGBClassifier
    XGB_AVAILABLE = True
except Exception:  # pragma: no cover - XGBoost is optional
    XGB_AVAILABLE = False

P = config.CLASSICAL_PARAMS


def _pipe(estimator) -> Pipeline:
    return Pipeline([("scaler", StandardScaler()), ("clf", estimator)])


def build_random_forest() -> Pipeline:
    params = dict(P.get("RandomForest", {}))
    params.pop("random_state", None)
    params.pop("class_weight", None)
    return _pipe(RandomForestClassifier(
        random_state=config.RANDOM_STATE, n_jobs=1,
        class_weight=config.CLASS_WEIGHT, **params))


def build_svm() -> Pipeline:
    params = dict(P.get("SVM", {}))
    params.pop("random_state", None)
    params.pop("class_weight", None)
    return _pipe(SVC(
        random_state=config.RANDOM_STATE,
        class_weight=config.CLASS_WEIGHT, **params))


def build_knn() -> Pipeline:
    params = dict(P.get("KNN", {}))
    return _pipe(KNeighborsClassifier(**params))


def build_gradient_boosting() -> Pipeline:
    params = dict(P.get("GradientBoosting", {}))
    params.pop("random_state", None)
    return _pipe(GradientBoostingClassifier(
        random_state=config.RANDOM_STATE, **params))


def build_extra_trees() -> Pipeline:
    params = dict(P.get("ExtraTrees", {}))
    params.pop("random_state", None)
    params.pop("class_weight", None)
    return _pipe(ExtraTreesClassifier(
        random_state=config.RANDOM_STATE, n_jobs=1,
        class_weight=config.CLASS_WEIGHT, **params))


def build_xgboost(scale_pos_weight: float = 1.0, **overrides) -> Pipeline:
    if not XGB_AVAILABLE:
        raise RuntimeError("XGBoost is not installed.")
    params = dict(P.get("XGBoost", {}))
    params.pop("random_state", None)
    params.pop("scale_pos_weight", None)
    params.update(overrides)
    return _pipe(XGBClassifier(
        scale_pos_weight=scale_pos_weight,
        random_state=config.RANDOM_STATE, n_jobs=1, **params))


def build_all_classical() -> dict:
    models = {
        "RandomForest": build_random_forest(),
        "ExtraTrees": build_extra_trees(),
        "SVM": build_svm(),
        "KNN": build_knn(),
        "GradientBoosting": build_gradient_boosting(),
    }
    if XGB_AVAILABLE:
        models["XGBoost"] = build_xgboost()
    return models
