"""Веб-приложение «Зоопарк моделей ИИ».

Сценарий: загрузка датасета -> настройка задачи -> выбор модели ->
обучение -> метрики, графики, скачивание предсказаний.
"""

import io
import os
import pickle
import uuid
from collections.abc import Callable

import joblib
import numpy as np
import pandas as pd
from flask import (
    Flask,
    flash,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from sklearn.datasets import make_classification

from .data_service import analyze_dataset, infer_task, load_dataset, prepare_data
from .models.registry import available_models, build_model
from .trainer import train_model

STORE = "/tmp/zoo_store"


def build_demo_dataframe(n_samples: int = 800, random_state: int = 42) -> pd.DataFrame:
    """Чистая детерминированная функция генерации демо-датасета."""
    rng = np.random.default_rng(random_state)
    X, y = make_classification(
        n_samples=n_samples,
        n_features=8,
        n_informative=5,
        weights=[0.85, 0.15],
        random_state=random_state,
    )
    df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(8)])
    df["category"] = rng.choice(["A", "B", "C"], size=len(df))
    df["target"] = y
    mask = rng.random(df.shape) < 0.05
    df[df.columns[:-1]] = df[df.columns[:-1]].mask(mask[:, :-1])
    return df


def extract_model_params(key: str, form_data: dict) -> dict:
    """Чистый парсер гиперпараметров из словаря формы."""
    if key != "mlp":
        return {}
    return {
        "epochs": int(form_data.get("epochs", 60)),
        "hidden": (
            int(form_data.get("hidden1", 128)),
            int(form_data.get("hidden2", 64)),
        ),
    }


def select_best_model(results: dict) -> str | None:
    """Выбирает ключ лучшей модели по метрике f1 или r2."""
    return max(
        results,
        key=lambda k: results[k]["metrics"].get(
            "f1", results[k]["metrics"].get("r2", 0)
        ),
        default=None,
    )


def run_training_batch(
    model_keys: list,
    task: str,
    prepared: dict,
    form_data: dict | None = None,
    model_builder: Callable = build_model,
    trainer_fn: Callable = train_model,
) -> tuple:
    """Обучает набор моделей без привязки к диску и HTTP (DIP)."""
    if not model_keys:
        raise ValueError("Выберите хотя бы одну модель.")

    form_data = form_data or {}
    trained_models, results, errors = {}, {}, {}

    for key in model_keys:
        try:
            params = extract_model_params(key, form_data)
            model = model_builder(key, task, params)
            results[key] = trainer_fn(model, prepared, task)
            trained_models[key] = model
        except Exception as exc:  # noqa: BLE001
            errors[key] = str(exc)

    best = select_best_model(results)
    return trained_models, results, errors, best


def create_app(store_dir: str | None = None):
    app = Flask(__name__)
    app.secret_key = "zoo-secret-change-me"
    active_store = store_dir or STORE
    os.makedirs(active_store, exist_ok=True)

    def _path(ds_id, name):
        return os.path.join(active_store, f"{ds_id}_{name}")

    def _load(ds_id):
        with open(_path(ds_id, "df.pkl"), "rb") as f:
            return pickle.load(f)

    def _save(ds_id, name, obj):
        with open(_path(ds_id, name), "wb") as f:
            pickle.dump(obj, f)

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/demo")
    def demo():
        """Демо-набор: классификация с пропусками и дисбалансом классов."""
        df = build_demo_dataframe(n_samples=800, random_state=42)
        ds_id = str(uuid.uuid4())
        _save(ds_id, "df.pkl", df)
        session["ds_id"] = ds_id
        flash("Демо-набор загружен (классификация, есть пропуски и дисбаланс).")
        return redirect(url_for("setup"))

    @app.route("/upload", methods=["POST"])
    def upload():
        f = request.files.get("dataset")
        if not f or not f.filename:
            flash("Выберите файл с данными.")
            return redirect(url_for("index"))
        try:
            df = load_dataset(f)
        except Exception as e:  # noqa: BLE001
            flash(f"Не удалось прочитать файл: {e}")
            return redirect(url_for("index"))
        if df.empty or df.shape[1] < 2:
            flash("Файл должен содержать минимум 2 колонки.")
            return redirect(url_for("index"))
        ds_id = str(uuid.uuid4())
        _save(ds_id, "df.pkl", df)
        session["ds_id"] = ds_id
        return redirect(url_for("setup"))

    @app.route("/setup")
    def setup():
        ds_id = session.get("ds_id")
        if not ds_id or not os.path.exists(_path(ds_id, "df.pkl")):
            flash("Сначала загрузите датасет.")
            return redirect(url_for("index"))
        df = _load(ds_id)
        report = analyze_dataset(df)
        return render_template("setup.html", report=report, columns=report.columns)

    @app.route("/configure", methods=["POST"])
    def configure():
        ds_id = session.get("ds_id")
        df = _load(ds_id)
        target = request.form["target"]
        task = request.form.get("task") or infer_task(df, target)
        cfg = {
            "target": target,
            "task": task,
            "test_size": float(request.form.get("test_size", 0.25)),
            "handle_imbalance": bool(request.form.get("handle_imbalance")),
            "drop_duplicates": bool(request.form.get("drop_duplicates")),
        }
        _save(ds_id, "cfg.pkl", cfg)
        models = available_models(task)
        return render_template("models.html", models=models, task=task, cfg=cfg)

    @app.route("/train", methods=["POST"])
    def train():
        model_keys = request.form.getlist("model_keys")
        if not model_keys:
            flash("Выберите хотя бы одну модель.")
            return redirect(url_for("setup"))

        ds_id = session.get("ds_id")
        df = _load(ds_id)
        with open(_path(ds_id, "cfg.pkl"), "rb") as f:
            cfg = pickle.load(f)

        try:
            prepared = prepare_data(
                df,
                cfg["target"],
                cfg["task"],
                test_size=cfg["test_size"],
                handle_imbalance=cfg["handle_imbalance"],
                drop_duplicates=cfg["drop_duplicates"],
            )
        except ValueError as e:
            flash(f"Ошибка подготовки данных: {e}")
            return redirect(url_for("setup"))

        trained_models, results, errors, best = run_training_batch(
            model_keys=model_keys,
            task=cfg["task"],
            prepared=prepared,
            form_data=request.form,
            model_builder=build_model,
            trainer_fn=train_model,
        )
        for key, model in trained_models.items():
            joblib.dump(model, _path(ds_id, f"model_{key}.pkl"))
            _save(ds_id, f"result_{key}.pkl", results[key])

        return render_template(
            "results.html",
            results=results,
            errors=errors,
            task=cfg["task"],
            best=best,
            report=prepared["report"],
            resampled=prepared["resampled"],
            target=cfg["target"],
        )

    @app.route("/download/<model_key>")
    def download(model_key):
        ds_id = session.get("ds_id")
        with open(_path(ds_id, f"result_{model_key}.pkl"), "rb") as f:
            res = pickle.load(f)
        pred = pd.DataFrame(
            {
                "y_true": res["predictions"]["y_true"],
                "y_pred": res["predictions"]["y_pred"],
            }
        )
        buf = io.BytesIO()
        pred.to_csv(buf, index=False, encoding="utf-8-sig")
        buf.seek(0)
        return send_file(
            buf,
            mimetype="text/csv",
            as_attachment=True,
            download_name=f"predictions_{model_key}.csv",
        )

    return app
