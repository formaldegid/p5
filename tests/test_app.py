import io

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from app.data_service import (
    analyze_dataset,
    clean_raw_dataframe,
    infer_task,
    prepare_data,
    random_oversample,
)
from app.trainer import (
    compute_metrics,
    feature_importance,
    format_predictions,
)
from app.web import build_demo_dataframe, run_training_batch


class TestDataService:
    def test_infer_task(self, sample_classification_df, sample_regression_df):
        assert infer_task(sample_classification_df, "target") == "classification"
        assert infer_task(sample_regression_df, "target") == "regression"

    def test_analyze_dataset(self, sample_classification_df):
        report = analyze_dataset(sample_classification_df, target="target")
        assert report.n_rows == 100
        assert report.n_cols == 5
        assert report.missing_total > 0
        assert "target" in report.columns

    def test_prepare_data_classification(self, sample_classification_df):
        prepared = prepare_data(
            sample_classification_df,
            target="target",
            task="classification",
            test_size=0.2,
            handle_imbalance=False,
            drop_duplicates=True,
        )
        assert "X_train" in prepared
        assert "X_test" in prepared
        assert prepared["X_train"].shape[0] == 80
        assert prepared["X_test"].shape[0] == 20
        assert prepared["target_encoder"] is not None

    def test_random_oversample(self):
        X = np.array([[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]])
        y = np.array([0, 0, 0, 1, 1])
        _X_res, y_res = random_oversample(X, y, random_state=42)
        _, counts = np.unique(y_res, return_counts=True)
        assert counts[0] == counts[1]


class TestTrainer:
    def test_compute_metrics_classification(self, sample_classification_df):
        prepared = prepare_data(sample_classification_df, "target", "classification")
        model = RandomForestClassifier(random_state=42)
        model.fit(prepared["X_train"], prepared["y_train"])

        metrics = compute_metrics(
            model, prepared["X_test"], prepared["y_test"], "classification"
        )
        assert "accuracy" in metrics
        assert "f1" in metrics
        assert 0.0 <= metrics["accuracy"] <= 1.0

    def test_compute_metrics_regression(self, sample_regression_df):
        prepared = prepare_data(sample_regression_df, "target", "regression")
        model = RandomForestRegressor(random_state=42)
        model.fit(prepared["X_train"], prepared["y_train"])

        metrics = compute_metrics(
            model, prepared["X_test"], prepared["y_test"], "regression"
        )
        assert "r2" in metrics
        assert "rmse" in metrics
        assert "mae" in metrics

    def test_feature_importance(self, sample_classification_df):
        prepared = prepare_data(sample_classification_df, "target", "classification")
        model = RandomForestClassifier(random_state=42)
        model.fit(prepared["X_train"], prepared["y_train"])

        importances = feature_importance(
            model,
            prepared["X_test"],
            prepared["y_test"],
            prepared["feature_names"],
            "classification",
        )
        assert isinstance(importances, dict)
        assert len(importances) > 0


class TestWebInterface:
    def test_index_route(self, client):
        response = client.get("/")
        assert response.status_code == 200

    def test_demo_route(self, client):
        response = client.get("/demo", follow_redirects=True)
        assert response.status_code == 200
        assert b"setup" in response.data or b"target" in response.data.lower()

    def test_upload_invalid_file(self, client):
        data = {"dataset": (io.BytesIO(b"some invalid data"), "test.txt")}
        response = client.post("/upload", data=data, follow_redirects=True)
        assert response.status_code == 200

    def test_upload_valid_csv(self, client, sample_classification_df):
        csv_buffer = io.BytesIO()
        sample_classification_df.to_csv(csv_buffer, index=False)
        csv_buffer.seek(0)

        data = {"dataset": (csv_buffer, "dataset.csv")}
        response = client.post("/upload", data=data, follow_redirects=True)
        assert response.status_code == 200


class TestDataValidationAndRefactoredLogic:
    def test_clean_raw_dataframe_handles_empty_and_dirty_data(self):
        df = pd.DataFrame(
            {
                "age": [25, 30, np.nan, 40, 35, 28, np.nan, 50, 45, 33],
                "almost_empty": [np.nan] * 9 + [1.0],
                "constant_col": ["same"] * 10,
                "target": [0, 1, 0, 1, 0, 1, 1, 1, 0, 1],
            }
        )
        df.loc[10] = [np.nan, np.nan, np.nan, np.nan]
        df.loc[11] = [29.0, np.nan, "same", np.nan]

        cleaned = clean_raw_dataframe(df, target="target", task="classification")
        assert list(cleaned.columns) == ["age", "target"]
        assert len(cleaned) == 10

    def test_clean_raw_dataframe_coerces_text_in_numeric_columns(self):
        df = pd.DataFrame(
            {
                "income": ["50000", "60000", "error", "75000", "N/A", "80000"],
                "target": ["10.5", "20.0", "30.0", "bad_value", "50.5", "60.0"],
            }
        )

        cleaned = clean_raw_dataframe(df, target="target", task="regression")
        assert pd.api.types.is_numeric_dtype(cleaned["income"])
        assert len(cleaned) == 5
        assert cleaned["income"].isna().sum() == 2

    def test_categorical_encoding_to_numeric(self):
        df = pd.DataFrame(
            {
                "city": [
                    "Moscow",
                    "Kazan",
                    "Moscow",
                    np.nan,
                    "Kazan",
                    "Moscow",
                    "Perm",
                    "Kazan",
                ],
                "age": [25, 30, 35, 40, 22, 28, 45, 33],
                "target": ["no", "yes", "no", "yes", "no", "yes", "no", "yes"],
            }
        )

        prepared = prepare_data(
            df,
            target="target",
            task="classification",
            test_size=0.25,
            handle_imbalance=False,
        )
        assert np.issubdtype(prepared["X_train"].dtype, np.number)
        assert np.issubdtype(prepared["y_train"].dtype, np.number)
        assert not np.isnan(prepared["X_train"]).any()

    def test_build_demo_dataframe_is_repeatable(self):
        df1 = build_demo_dataframe(n_samples=100, random_state=42)
        df2 = build_demo_dataframe(n_samples=100, random_state=42)
        assert df1.equals(df2)

    def test_run_training_batch_selects_best(self):
        fake_prepared = {
            "X_train": [
                [
                    1,
                ],
            ],
            "y_train": [
                0,
            ],
            "X_test": [
                [
                    1,
                ],
            ],
            "y_test": [
                0,
            ],
        }

        def fake_builder(key, task, params):
            return {"key": key}

        def fake_trainer(model, prepared, task):
            return {"metrics": {"f1": 0.92 if model["key"] == "rf" else 0.75}}

        _, _, errors, best = run_training_batch(
            model_keys=["logreg", "rf"],
            task="classification",
            prepared=fake_prepared,
            model_builder=fake_builder,
            trainer_fn=fake_trainer,
        )
        assert best == "rf"
        assert errors == {}

    def test_format_predictions_decodes_labels(self, sample_classification_df):
        prepared = prepare_data(sample_classification_df, "target", "classification")
        model = RandomForestClassifier(random_state=42).fit(
            prepared["X_train"], prepared["y_train"]
        )
        preds = format_predictions(model, prepared, "classification")
        assert set(preds.keys()) == {"y_true", "y_pred"}
        assert len(preds["y_true"]) == len(preds["y_pred"])
