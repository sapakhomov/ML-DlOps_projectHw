"""Локальный анализ и сравнение CSV с результатами инференса.

Запуск: streamlit run app.py
Ожидаемый формат: CSV с числовым столбцом prediction (или predictions).
"""
from __future__ import annotations

import io
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Анализ предсказаний", page_icon="📊", layout="wide")
st.title("Анализ результатов инференса")
st.write("Загрузите CSV с предсказаниями. Для сравнения можно добавить базовую и новую выборки.")

def prediction_column(df: pd.DataFrame) -> str | None:
    for candidate in ("prediction", "predictions", "pred", "y_pred"):
        if candidate in df.columns:
            return candidate
    numeric = df.select_dtypes(include="number").columns.tolist()
    return numeric[0] if numeric else None

def describe_sample(df: pd.DataFrame, name: str):
    col = prediction_column(df)
    if col is None:
        st.warning(f"В файле «{name}» не найден числовой столбец предсказаний.")
        return None
    values = pd.to_numeric(df[col], errors="coerce").dropna()
    if values.empty:
        st.warning(f"В столбце «{col}» нет числовых значений.")
        return None
    st.subheader(name)
    c1, c2, c3 = st.columns(3)
    c1.metric("Количество объектов", f"{len(values):,}".replace(",", " "))
    c2.metric("Среднее предсказание", f"{values.mean():,.2f}")
    c3.metric("Медиана", f"{values.median():,.2f}")
    st.dataframe(values.describe().to_frame("Статистика"), use_container_width=True)
    return values

base_file = st.file_uploader("Базовая выборка (CSV)", type=["csv"], key="base")
new_file = st.file_uploader("Новая выборка (CSV)", type=["csv"], key="new")
single_file = st.file_uploader("Или один CSV для анализа", type=["csv"], key="single")

def read_csv(upload):
    if upload is None:
        return None
    try:
        return pd.read_csv(upload)
    except Exception as exc:
        st.error(f"Не удалось прочитать CSV: {exc}")
        return None

if base_file or new_file:
    base_df, new_df = read_csv(base_file), read_csv(new_file)
    left, right = st.columns(2)
    with left:
        base_values = describe_sample(base_df, "Базовая выборка") if base_df is not None else None
    with right:
        new_values = describe_sample(new_df, "Новая выборка") if new_df is not None else None

    if base_values is not None and new_values is not None:
        st.subheader("Сравнение распределений")
        fig, ax = plt.subplots()
        ax.hist(base_values, bins=30, alpha=0.55, density=True, label="Базовая")
        ax.hist(new_values, bins=30, alpha=0.55, density=True, label="Новая")
        ax.set_xlabel("Предсказание")
        ax.set_ylabel("Плотность")
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)

        comparison = pd.DataFrame({
            "Базовая": base_values.describe(),
            "Новая": new_values.describe()
        })
        st.dataframe(comparison, use_container_width=True)

        fig2, ax2 = plt.subplots()
        ax2.boxplot([base_values, new_values], tick_labels=["Базовая", "Новая"])
        ax2.set_ylabel("Предсказание")
        ax2.set_title("Сравнение разброса предсказаний")
        st.pyplot(fig2)
        plt.close(fig2)
elif single_file:
    df = read_csv(single_file)
    if df is not None:
        values = describe_sample(df, "Загруженная выборка")
        if values is not None:
            st.subheader("Распределение предсказаний")
            fig, ax = plt.subplots()
            ax.hist(values, bins=30)
            ax.set_xlabel("Предсказание")
            ax.set_ylabel("Количество объектов")
            st.pyplot(fig)
            plt.close(fig)
            fig2, ax2 = plt.subplots()
            ax2.boxplot(values, tick_labels=["Предсказания"])
            ax2.set_ylabel("Значение")
            st.pyplot(fig2)
            plt.close(fig2)
else:
    st.info("Загрузите один CSV для анализа или две выборки для сравнения.")
