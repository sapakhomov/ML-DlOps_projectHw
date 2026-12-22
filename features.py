"""Общая логика подготовки признаков (без зависимостей от boto3).

Используется обучающим скриптом, API и ноутбуками, чтобы типы данных
на обучении и на инференсе обрабатывались одинаково.
"""
from __future__ import annotations

import re
from typing import Iterable

import numpy as np
import pandas as pd

MAX_CATEGORY_CARDINALITY = 200  # больше уникальных значений -> текст/идентификатор, столбец не используем (лимит HistGradientBoosting - 255)
MAX_CLASSES_FOR_CLASSIFICATION = 10

_ID_LIKE = re.compile(r"(^id$|_id$|^id_|url|uuid|^unnamed)", re.IGNORECASE)


def clean_target(y: pd.Series) -> pd.Series:
    """Приводит цель к числу, если она записана строкой вида '$1,234.00'."""
    if not pd.api.types.is_numeric_dtype(y) and not pd.api.types.is_bool_dtype(y):
        cleaned = y.astype(str).str.replace(r"[\$,€£\s]", "", regex=True)
        as_num = pd.to_numeric(cleaned, errors="coerce")
        if as_num.notna().mean() > 0.95:
            return as_num
    return y


def detect_task(y: pd.Series) -> str:
    """'regression' или 'classification' по типу и числу уникальных значений цели."""
    if pd.api.types.is_bool_dtype(y) or not pd.api.types.is_numeric_dtype(y):
        return "classification"
    if y.nunique() <= MAX_CLASSES_FOR_CLASSIFICATION:
        return "classification"
    return "regression"


def select_features(df: pd.DataFrame, target: str) -> tuple[list[str], list[str], list[str]]:
    """Возвращает (числовые, категориальные, отброшенные) столбцы.

    Отбрасываются: идентификаторы/ссылки, пустые и константные столбцы,
    текстовые столбцы с большим числом уникальных значений.
    """
    numeric, categorical, dropped = [], [], []
    for col in df.columns:
        s = df[col]
        if col == target:
            continue
        if _ID_LIKE.search(col) or s.notna().sum() == 0 or s.nunique(dropna=True) <= 1:
            dropped.append(col)
        elif pd.api.types.is_bool_dtype(s):
            categorical.append(col)
        elif pd.api.types.is_numeric_dtype(s):
            numeric.append(col)
        elif s.nunique(dropna=True) <= MAX_CATEGORY_CARDINALITY:
            categorical.append(col)
        else:
            dropped.append(col)
    return numeric, categorical, dropped


def normalize_frame(df: pd.DataFrame, numeric: Iterable[str], categorical: Iterable[str]) -> pd.DataFrame:
    """Числовые -> float, категориальные -> строки (пропуски остаются NaN).

    Отсутствующие столбцы добавляются как NaN - их заполнит imputer внутри Pipeline.
    """
    out = pd.DataFrame(index=df.index)
    for col in numeric:
        out[col] = pd.to_numeric(df[col], errors="coerce").astype(float) if col in df else np.nan
    for col in categorical:
        if col in df:
            s = df[col].astype(object)
            out[col] = s.where(s.isna(), s.astype(str))
        else:
            out[col] = np.nan
    return out
