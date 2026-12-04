import os
import sys

import numpy as np
import pandas as pd
import pytest

# Добавляем путь project/src в sys.path, чтобы python видел пакет app
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

from app.web import create_app


@pytest.fixture
def app():
    app = create_app()
    app.config.update(
        {
            "TESTING": True,
            "WTF_CSRF_ENABLED": False,
        }
    )
    yield app


@pytest.fixture
def client(app):
    return app.test_client()


@pytest.fixture
def sample_classification_df():
    np.random.seed(42)
    X, y = np.random.rand(100, 4), np.random.randint(0, 2, 100)
    df = pd.DataFrame(X, columns=[f"feat_{i}" for i in range(4)])
    df["target"] = y
    df.loc[0:5, "feat_0"] = np.nan  # Добавим пропуски для теста импутера
    return df


@pytest.fixture
def sample_regression_df():
    np.random.seed(42)
    X = np.random.rand(100, 4)
    y = X[:, 0] * 3 + X[:, 1] * 1.5 + np.random.normal(0, 0.1, 100)
    df = pd.DataFrame(X, columns=[f"feat_{i}" for i in range(4)])
    df["target"] = y
    return df
