"""Обучение модели: S3 -> model.pkl (+ метаданные). Запуск: python -m src.train

Контейнер выполняет весь процесс и завершается с кодом 0.
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             mean_squared_error, median_absolute_error, r2_score)
from sklearn.model_selection import train_test_split

from src.data import read_csv_from_s3, resolve_location
from src.features import clean_target, detect_task, normalize_frame, select_features
from src.pipeline import build_pipeline

RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))
TEST_SIZE = float(os.getenv("TEST_SIZE", "0.2"))
TARGET_COLUMN = os.getenv("TARGET_COLUMN", "price")
MODEL_DIR = Path(os.getenv("MODEL_DIR", "models"))


def evaluate(task: str, pipe, X_test, y_test) -> dict:
    pred = pipe.predict(X_test)
    if task == "regression":
        return {
            "MAE": float(mean_absolute_error(y_test, pred)),
            "MedianAE": float(median_absolute_error(y_test, pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))),
            "R2": float(r2_score(y_test, pred)),
        }
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "f1_macro": float(f1_score(y_test, pred, average="macro")),
    }


def main(df: pd.DataFrame | None = None, source: str | None = None) -> int:
    if df is None:
        bucket, key = resolve_location()
        source = f"s3://{bucket}/{key}"
        print(f"[train] Читаю {source}", flush=True)
        df = read_csv_from_s3(bucket, key)
    print(f"[train] Данные: {df.shape[0]} строк, {df.shape[1]} столбцов", flush=True)

    if TARGET_COLUMN not in df.columns:
        print(f"[train] ОШИБКА: нет столбца цели '{TARGET_COLUMN}'. Доступные: {list(df.columns)}. "
              f"Задайте переменную TARGET_COLUMN.", file=sys.stderr)
        return 1

    df = df.copy()
    df[TARGET_COLUMN] = clean_target(df[TARGET_COLUMN])
    df = df.dropna(subset=[TARGET_COLUMN]).reset_index(drop=True)
    task = detect_task(df[TARGET_COLUMN])
    numeric, categorical, dropped = select_features(df, TARGET_COLUMN)
    print(f"[train] Задача: {task}; числовых: {len(numeric)}, категориальных: {len(categorical)}, "
          f"отброшено: {len(dropped)}", flush=True)

    X = normalize_frame(df, numeric, categorical)
    y = df[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE,
        stratify=y if task == "classification" else None,
    )

    log_target = bool(task == "regression" and (y_train >= 0).all() and y_train.skew() > 1)
    pipe = build_pipeline(task, numeric, categorical, log_target=log_target, random_state=RANDOM_STATE)
    pipe.fit(X_train, y_train)

    metrics = evaluate(task, pipe, X_test, y_test)
    print(f"[train] Метрики на тесте: {json.dumps(metrics, ensure_ascii=False)}", flush=True)

    example = {k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v))
               for k, v in X_test.iloc[0].to_dict().items()}
    meta = {
        "task": task, "target": TARGET_COLUMN, "log_target": log_target,
        "numeric_features": numeric, "categorical_features": categorical,
        "dropped_columns": dropped, "metrics": metrics,
        "sklearn_version": sklearn.__version__, "source": source,
        "n_train": int(len(X_train)), "n_test": int(len(X_test)), "example": example,
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODEL_DIR / "model.pkl", "wb") as f:
        pickle.dump(pipe, f)
    with open(MODEL_DIR / "model_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2, default=str)
    print(f"[train] Сохранено: {MODEL_DIR / 'model.pkl'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
