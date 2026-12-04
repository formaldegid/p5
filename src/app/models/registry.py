"""Реестр моделей «зоопарка».

Каждая запись: фабрика (функция, возвращающая не обученную модель),
поддерживаемые задачи, список гиперпараметров по умолчанию.
Гибридные ансамбли (Voting / Stacking) доступны для обеих задач.
"""

from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
    StackingClassifier,
    StackingRegressor,
    VotingClassifier,
    VotingRegressor,
)
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .deeplearning import TORCH_AVAILABLE, make_mlp_classifier, make_mlp_regressor


def _hybrid_bases(task):
    if task == "classification":
        return [
            ("lr", LogisticRegression(max_iter=2000)),
            ("rf", RandomForestClassifier(n_estimators=200, random_state=42)),
            ("gb", GradientBoostingClassifier(random_state=42)),
        ]
    return [
        ("ridge", Ridge()),
        ("rf", RandomForestRegressor(n_estimators=200, random_state=42)),
        ("gb", GradientBoostingRegressor(random_state=42)),
    ]


def make_stacking(task):
    bases = _hybrid_bases(task)
    if task == "classification":
        return StackingClassifier(
            estimators=bases, final_estimator=LogisticRegression(max_iter=2000)
        )
    return StackingRegressor(estimators=bases, final_estimator=Ridge())


def make_voting(task):
    bases = _hybrid_bases(task)
    if task == "classification":
        return VotingClassifier(estimators=bases, voting="soft")
    return VotingRegressor(estimators=bases)


REGISTRY = {
    # --- линейные ---
    "logreg": {
        "name": "Логистическая регрессия",
        "tasks": ["classification"],
        "group": "linear",
        "factory": lambda **kw: LogisticRegression(max_iter=2000, **kw),
    },
    "linear": {
        "name": "Линейная регрессия",
        "tasks": ["regression"],
        "group": "linear",
        "factory": lambda **kw: LinearRegression(**kw),
    },
    "ridge": {
        "name": "Гребневая регрессия (Ridge)",
        "tasks": ["regression"],
        "group": "linear",
        "factory": lambda **kw: Ridge(**kw),
    },
    "lasso": {
        "name": "Lasso-регрессия",
        "tasks": ["regression"],
        "group": "linear",
        "factory": lambda **kw: Lasso(**kw),
    },
    # --- деревья и ансамбли ---
    "tree": {
        "name": "Дерево решений",
        "tasks": ["classification", "regression"],
        "group": "trees",
        "factory": lambda task, **kw: (
            DecisionTreeClassifier(random_state=42, **kw)
            if task == "classification"
            else DecisionTreeRegressor(random_state=42, **kw)
        ),
    },
    "rf": {
        "name": "Случайный лес",
        "tasks": ["classification", "regression"],
        "group": "trees",
        "factory": lambda task, **kw: (
            RandomForestClassifier(n_estimators=300, random_state=42, **kw)
            if task == "classification"
            else RandomForestRegressor(n_estimators=300, random_state=42, **kw)
        ),
    },
    "gb": {
        "name": "Градиентный бустинг (GBM)",
        "tasks": ["classification", "regression"],
        "group": "trees",
        "factory": lambda task, **kw: (
            GradientBoostingClassifier(random_state=42, **kw)
            if task == "classification"
            else GradientBoostingRegressor(random_state=42, **kw)
        ),
    },
    # --- метрические / SVM ---
    "knn": {
        "name": "K ближайших соседей",
        "tasks": ["classification", "regression"],
        "group": "instance",
        "factory": lambda task, **kw: (
            KNeighborsClassifier(**kw)
            if task == "classification"
            else KNeighborsRegressor(**kw)
        ),
    },
    "svm": {
        "name": "SVM (ядро RBF)",
        "tasks": ["classification", "regression"],
        "group": "instance",
        "factory": lambda task, **kw: (
            SVC(probability=True, **kw) if task == "classification" else SVR(**kw)
        ),
    },
    # --- гибридизация ---
    "voting": {
        "name": "Гибрид: Voting-ансамбль",
        "tasks": ["classification", "regression"],
        "group": "hybrid",
        "factory": lambda task, **kw: make_voting(task),
    },
    "stacking": {
        "name": "Гибрид: Stacking (мета-модель поверх базовых)",
        "tasks": ["classification", "regression"],
        "group": "hybrid",
        "factory": lambda task, **kw: make_stacking(task),
    },
}

# Модуль глубокого обучения
DL_REGISTRY = {
    "mlp": {
        "name": "MLP (нейросеть, PyTorch)"
        if TORCH_AVAILABLE
        else "MLP (sklearn fallback)",
        "tasks": ["classification", "regression"],
        "group": "deeplearning",
        "factory": lambda task, **kw: (
            make_mlp_classifier(**kw)
            if task == "classification"
            else make_mlp_regressor(**kw)
        ),
    },
}


def available_models(task: str, include_dl: bool = True) -> dict:
    """Все модели зоопарка, подходящие под задачу."""
    out = {k: v for k, v in REGISTRY.items() if task in v["tasks"]}
    if include_dl:
        out.update({k: v for k, v in DL_REGISTRY.items() if task in v["tasks"]})
    return out


def build_model(model_key: str, task: str, params: dict | None = None):
    params = params or {}
    models = {**REGISTRY, **DL_REGISTRY}
    if model_key not in models:
        raise KeyError(f"Модель '{model_key}' не найдена в зоопарке")
    entry = models[model_key]
    if task not in entry["tasks"]:
        raise ValueError(f"Модель '{entry['name']}' не поддерживает задачу '{task}'")
    return (
        entry["factory"](task=task, **params)
        if "task" in _factory_params(entry)
        else entry["factory"](**params)
    )


def _factory_params(entry):
    import inspect

    try:
        return inspect.signature(entry["factory"]).parameters
    except (TypeError, ValueError):
        return {}
