"""Сборка sklearn Pipeline: предобработка (ColumnTransformer) + модель."""
from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler


def build_pipeline(task: str, numeric: list[str], categorical: list[str],
                   log_target: bool = False, random_state: int = 42,
                   max_iter: int = 300, learning_rate: float = 0.08) -> Pipeline:
    """Pipeline = ColumnTransformer (числа / категории) -> градиентный бустинг.

    Все обучаемые шаги (медианы, масштаб, словари категорий) настраиваются
    только при fit на тренировочных данных.
    """
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        # редкие категории (< 10 объектов) объединяются в одну; категории, не встречавшиеся
        # на обучении, -> -1 (бустинг трактует как пропуск)
        ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, min_frequency=10)),
    ])
    preprocessor = ColumnTransformer(
        transformers=[("num", numeric_pipe, numeric), ("cat", categorical_pipe, categorical)],
        remainder="drop",
    )
    # порядок столбцов после ColumnTransformer: сначала числовые, затем категориальные
    cat_idx = list(range(len(numeric), len(numeric) + len(categorical))) or None

    params = dict(
        categorical_features=cat_idx,
        max_iter=max_iter,
        learning_rate=learning_rate,
        early_stopping=True,
        random_state=random_state
    )

    if task == "regression":
        model = HistGradientBoostingRegressor(**params)

        if log_target:  # для скошенных неотрицательных целей (цены) учимся на log1p
            model = TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)
    else:
        model = HistGradientBoostingClassifier(**params)
    return Pipeline([("preprocessor", preprocessor), ("model", model)])
