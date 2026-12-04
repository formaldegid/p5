"""Обучение модели, метрики, важность признаков, графики."""

import base64
import io

import matplotlib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def compute_metrics(model, X_test, y_test, task: str) -> dict:
    y_pred = model.predict(X_test)
    if task == "classification":
        out = {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(
                float(
                    precision_score(y_test, y_pred, average="weighted", zero_division=0)
                ),
                4,
            ),
            "recall": round(
                float(
                    recall_score(y_test, y_pred, average="weighted", zero_division=0)
                ),
                4,
            ),
            "f1": round(
                float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4
            ),
        }
        if hasattr(model, "predict_proba"):
            try:
                proba = model.predict_proba(X_test)
                if proba.shape[1] == 2:
                    out["roc_auc"] = round(float(roc_auc_score(y_test, proba[:, 1])), 4)
                else:
                    out["roc_auc"] = round(
                        float(
                            roc_auc_score(
                                y_test, proba, multi_class="ovr", average="weighted"
                            )
                        ),
                        4,
                    )
            except ValueError:
                pass
        return out
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    return {
        "r2": round(float(r2_score(y_test, y_pred)), 4),
        "rmse": round(rmse, 4),
        "mae": round(float(mean_absolute_error(y_test, y_pred)), 4),
    }


def feature_importance(model, X_test, y_test, feature_names, task) -> dict:
    """Важность признаков: встроенная или permutation importance."""
    names = np.array(feature_names)
    if hasattr(model, "feature_importances_"):
        idx = np.argsort(model.feature_importances_)[::-1][:10]
        return {names[i]: round(float(model.feature_importances_[i]), 4) for i in idx}
    try:
        from sklearn.inspection import permutation_importance

        scoring = "f1_weighted" if task == "classification" else "r2"
        r = permutation_importance(
            model, X_test, y_test, n_repeats=5, random_state=42, scoring=scoring
        )
        idx = np.argsort(r.importances_mean)[::-1][:10]
        return {names[i]: round(float(r.importances_mean[i]), 4) for i in idx}
    except (ValueError, TypeError, AttributeError):
        return {}


def confusion_matrix_figure(model, X_test, y_test, class_names) -> str:
    """Возвращает base64-PNG матрицы ошибок."""
    cm = confusion_matrix(y_test, model.predict(X_test))
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)), class_names, rotation=30)
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Предсказано")
    ax.set_ylabel("Истина")
    ax.set_title("Матрица ошибок")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                cm[i, j],
                ha="center",
                va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black",
            )
    fig.colorbar(im)
    fig.tight_layout()
    return _fig_to_base64(fig)


def regression_scatter_figure(model, X_test, y_test) -> str:
    y_pred = model.predict(X_test)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.scatter(y_test, y_pred, alpha=0.5, s=15)
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    ax.plot(lims, lims, "r--", lw=1)
    ax.set_xlabel("Истинное значение")
    ax.set_ylabel("Предсказание")
    ax.set_title("Регрессия: истина vs предсказание")
    fig.tight_layout()
    return _fig_to_base64(fig)


def _fig_to_base64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def format_predictions(model, prepared: dict, task: str) -> dict:
    """Формирует словарь истинных и предсказанных значений (с обратной декодировкой)."""
    y_pred = model.predict(prepared["X_test"])
    if task == "classification" and prepared.get("target_encoder") is not None:
        y_pred = prepared["target_encoder"].inverse_transform(
            np.asarray(y_pred, dtype=int)
        )
        y_true = prepared["target_encoder"].inverse_transform(
            np.asarray(prepared["y_test"], dtype=int)
        )
    else:
        y_true = np.asarray(prepared["y_test"]).ravel()
    return {
        "y_true": y_true.tolist(),
        "y_pred": np.asarray(y_pred).ravel().tolist(),
    }


def train_model(model, prepared: dict, task: str):
    """Обучает выбранную модель на подготовленных данных, возвращает результаты."""
    model.fit(prepared["X_train"], prepared["y_train"])
    metrics = compute_metrics(model, prepared["X_test"], prepared["y_test"], task)
    importances = feature_importance(
        model, prepared["X_test"], prepared["y_test"], prepared["feature_names"], task
    )
    result = {"metrics": metrics, "importances": importances}

    if task == "classification":
        classes = (
            prepared["target_encoder"].classes_
            if prepared["target_encoder"] is not None
            else np.unique(prepared["y_test"])
        )
        result["confusion_matrix_png"] = confusion_matrix_figure(
            model, prepared["X_test"], prepared["y_test"], list(classes)
        )
    else:
        result["regression_scatter_png"] = regression_scatter_figure(
            model, prepared["X_test"], prepared["y_test"]
        )

    result["predictions"] = format_predictions(model, prepared, task)
    return result
