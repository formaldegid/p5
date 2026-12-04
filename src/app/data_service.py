"""Сервис обработки данных пользователя.

Пайплайн: загрузка -> анализ -> очистка -> кодирование -> масштабирование
-> (для классификации) борьба с дисбалансом классов -> разбиение train/test.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, StandardScaler

SUPPORTED_EXTENSIONS = (".csv", ".xlsx", ".xls", ".json")


@dataclass
class DatasetReport:
    n_rows: int
    n_cols: int
    columns: list
    dtypes: dict
    missing: dict  # кол-во пропусков по колонкам
    missing_total: int
    duplicates: int
    constant_cols: list = field(default_factory=list)
    numeric_cols: list = field(default_factory=list)
    categorical_cols: list = field(default_factory=list)
    class_balance: dict = field(default_factory=dict)  # для классификации
    imbalance_ratio: float = 1.0


def load_dataset(file_storage) -> pd.DataFrame:
    """Загрузка CSV / Excel / JSON из uploaded-файла."""
    name = file_storage.filename.lower()
    if name.endswith(".csv"):
        try:
            return pd.read_csv(file_storage)
        except UnicodeDecodeError:
            file_storage.seek(0)
            return pd.read_csv(file_storage, encoding="cp1251")
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(file_storage)
    if name.endswith(".json"):
        return pd.read_json(file_storage)
    raise ValueError(
        f"Неподдерживаемый формат файла: {name}. "
        f"Допустимы: {', '.join(SUPPORTED_EXTENSIONS)}"
    )


def analyze_dataset(df: pd.DataFrame, target: str | None = None) -> DatasetReport:
    report = DatasetReport(
        n_rows=len(df),
        n_cols=df.shape[1],
        columns=list(df.columns),
        dtypes={c: str(df[c].dtype) for c in df.columns},
        missing={
            c: int(df[c].isna().sum())
            for c in df.columns
            if int(df[c].isna().sum()) > 0
        },
        missing_total=int(df.isna().sum().sum()),
        duplicates=int(df.duplicated().sum()),
        constant_cols=[c for c in df.columns if df[c].nunique(dropna=True) <= 1],
    )
    report.numeric_cols = list(df.select_dtypes(include=np.number).columns)
    report.categorical_cols = [c for c in df.columns if c not in report.numeric_cols]
    if target and target in df.columns:
        vc = df[target].value_counts(dropna=False)
        if len(vc) > 1:
            report.class_balance = {str(k): int(v) for k, v in vc.items()}
            report.imbalance_ratio = float(vc.min() / vc.max())
    return report


def infer_task(df: pd.DataFrame, target: str) -> str:
    """Эвристика: целевая нечисловая или мало уникальных -> классификация."""
    s = df[target]
    n_unique = s.nunique(dropna=True)
    if not pd.api.types.is_numeric_dtype(s) or n_unique <= max(10, 0.05 * len(s)):
        return "classification"
    return "regression"


def build_preprocessor(X: pd.DataFrame):
    """Собирает ColumnTransformer: пропуски -> кодирование -> масштабирование."""
    numeric_cols = list(X.select_dtypes(include=np.number).columns)
    cat_cols = [c for c in X.columns if c not in numeric_cols]

    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
            ),
        ]
    )
    transformers = []
    if numeric_cols:
        transformers.append(("num", num_pipe, numeric_cols))
    if cat_cols:
        transformers.append(("cat", cat_pipe, cat_cols))

    preprocessor = ColumnTransformer(transformers, remainder="drop")
    return preprocessor, numeric_cols, cat_cols


def random_oversample(X: np.ndarray, y: np.ndarray, random_state: int = 42):
    """Простой случайный оверсэмплинг миноритарных классов (без imblearn)."""
    rng = np.random.default_rng(random_state)
    classes, counts = np.unique(y, return_counts=True)
    max_count = counts.max()
    idx_parts = []
    for cls in classes:
        cls_idx = np.where(y == cls)[0]
        extra = rng.choice(cls_idx, size=max_count - len(cls_idx), replace=True)
        idx_parts.append(np.concatenate([cls_idx, extra]))
    idx = np.concatenate(idx_parts)
    rng.shuffle(idx)
    return X[idx], y[idx]


def prepare_data(
    df: pd.DataFrame,
    target: str,
    task: str,
    test_size: float = 0.25,
    handle_imbalance: bool = True,
    drop_duplicates: bool = True,
    random_state: int = 42,
):
    """Полный цикл подготовки данных.

    Возвращает: X_train, X_test, y_train, y_test, preprocessor,
    feature_names, target_encoder (для классификации), report.
    """
    df = clean_raw_dataframe(
        df, target=target, task=task, drop_duplicates=drop_duplicates
    )

    X = df.drop(columns=[target])
    y_raw = df[target]

    target_encoder = None
    if task == "classification":
        target_encoder = LabelEncoder()
        y = target_encoder.fit_transform(y_raw.astype(str))
    else:
        y = y_raw.astype(float).to_numpy()

    report = analyze_dataset(df, target)

    stratify_y = None
    if task == "classification":
        _, class_counts = np.unique(y, return_counts=True)
        if len(class_counts) < 2:
            raise ValueError(
                "В целевой колонке остался только 1 класс — обучение классификации невозможно."
            )
        if class_counts.min() >= 2 and len(y) * test_size >= len(class_counts):
            stratify_y = y

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify_y
    )

    preprocessor, num_cols, cat_cols = build_preprocessor(X_train)
    X_train_p = preprocessor.fit_transform(X_train)
    X_test_p = preprocessor.transform(X_test)

    # имена признаков после трансформации (для важностей)
    feature_names = list(num_cols) + list(cat_cols)

    resampled = False
    if task == "classification" and handle_imbalance and report.imbalance_ratio < 0.5:
        X_train_p, y_train = random_oversample(
            np.asarray(X_train_p), np.asarray(y_train), random_state
        )
        resampled = True

    return {
        "X_train": X_train_p,
        "X_test": X_test_p,
        "y_train": y_train,
        "y_test": y_test,
        "preprocessor": preprocessor,
        "feature_names": feature_names,
        "target_encoder": target_encoder,
        "report": report,
        "resampled": resampled,
    }


def clean_raw_dataframe(
    df: pd.DataFrame,
    target: str,
    task: str,
    drop_duplicates: bool = True,
    max_col_na_ratio: float = 0.8,
) -> pd.DataFrame:
    """Чистая функция очистки сырых данных:
    - удаление полностью пустых строк и колонок с >80% пропусков;
    - приведение 'грязных' числовых колонок (текст вместо чисел -> NaN);
    - удаление строк с пропуском или нечисловым значением в целевой колонке;
    - удаление константных колонок.
    """
    df = df.copy()
    if drop_duplicates:
        df = df.drop_duplicates()

    df = df.dropna(how="all")

    min_non_na = max(1, int(len(df) * (1.0 - max_col_na_ratio)))
    cols_to_keep = [
        c for c in df.columns if c == target or df[c].notna().sum() >= min_non_na
    ]
    df = df[cols_to_keep]

    for col in df.columns:
        if col == target and task == "classification":
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            converted = pd.to_numeric(df[col], errors="coerce")
            if converted.notna().mean() >= 0.5:
                df[col] = converted

    df = df.dropna(subset=[target])
    df = df.loc[
        :, [c for c in df.columns if c == target or df[c].nunique(dropna=True) > 1]
    ]

    if df.empty or df.shape[1] < 2:
        raise ValueError(
            "После очистки не осталось пригодных данных или признаков для обучения."
        )
    return df
