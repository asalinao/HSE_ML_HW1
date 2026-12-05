"""Запуск: streamlit run app.py."""

import pickle
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from preprocessing import prepare_input


ROOT = Path(__file__).resolve().parent
RAW_COLUMNS = [
    "name", "year", "km_driven", "fuel", "seller_type", "transmission",
    "owner", "mileage", "engine", "max_power", "torque", "seats",
]


@st.cache_resource
def load_artifact():
    # Загружаем только доверенный файл из репозитория, не пользовательский pickle.
    with (ROOT / "model.pickle").open("rb") as file:
        return pickle.load(file)


@st.cache_data
def load_eda_data():
    data = pd.read_csv(ROOT / "data" / "cars_train.csv")
    data = data.drop_duplicates(subset=RAW_COLUMNS).reset_index(drop=True)
    features = prepare_input(data, load_artifact())
    features["selling_price"] = data["selling_price"]
    return features


def predict_prices(data, artifact):
    missing = sorted(set(RAW_COLUMNS) - set(data.columns))
    if missing:
        raise ValueError("Отсутствуют столбцы: " + ", ".join(missing))
    if data.empty:
        raise ValueError("В CSV нет автомобилей.")
    if len(data) > 10_000:
        raise ValueError("Загрузите не более 10 000 строк за один раз.")
    data = data.copy()
    for column in ["name", "fuel", "seller_type", "transmission", "owner"]:
        if data[column].isna().any() or data[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"Заполните строковый столбец {column} во всех строках.")
        data[column] = data[column].astype(str).str.strip()
    for column in ["year", "km_driven", "seats"]:
        numeric = pd.to_numeric(data[column], errors="coerce")
        if (data[column].notna() & numeric.isna()).any():
            raise ValueError(f"В столбце {column} ожидаются числа.")
        if not np.isfinite(numeric.dropna().to_numpy()).all():
            raise ValueError(f"В столбце {column} ожидаются конечные числа.")
        if column in ["year", "seats"] and (numeric.dropna() % 1 != 0).any():
            raise ValueError(f"В столбце {column} ожидаются целые числа.")
    features = prepare_input(data, artifact)
    numeric = features.select_dtypes(include="number")
    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("Числовые признаки должны быть конечными числами.")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        predictions = artifact["model"].predict(features)
    unknown_categories = any("Found unknown categories" in str(w.message) for w in caught)
    return predictions, unknown_categories


def show_figure(figure):
    st.pyplot(figure, width=1200)
    plt.close(figure)


def show_eda():
    st.header("Исследование обучающей выборки")
    data = load_eda_data()
    st.caption(
        "Исходный cars_train.csv: дубликаты удалены по признакам, числовые пропуски "
        "заполнены сохранёнными медианами train, как в ноутбуке. "
        "Показаны признаки до Feature Engineering."
    )
    left, right = st.columns(2)
    left.metric("Автомобилей после удаления дубликатов", f"{len(data):,}")
    right.metric("Медианная цена", f"{data['selling_price'].median():,.0f}")

    st.subheader("Распределения цены и пробега")
    log_axis = st.checkbox("Логарифмическая шкала для распределений", value=True)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    for axis, column, label in zip(
        axes, ["selling_price", "km_driven"], ["Цена", "Пробег, км"],
    ):
        values = np.log1p(data[column]) if log_axis else data[column]
        axis.hist(values, bins=40, color="#4682b4", edgecolor="white")
        axis.set_xlabel(f"log(1 + {label})" if log_axis else label)
        axis.set_ylabel("Число автомобилей")
    figure.tight_layout()
    show_figure(figure)

    st.subheader("Связь характеристик с ценой")
    feature = st.selectbox("Характеристика", ["year", "km_driven", "mileage", "engine", "max_power", "torque", "seats", "max_torque_rpm"])
    figure, axis = plt.subplots(figsize=(10, 4))
    axis.scatter(data[feature], data["selling_price"], alpha=0.25, s=12)
    axis.set(xlabel=feature, ylabel="Цена")
    show_figure(figure)

    st.subheader("Карта корреляций")
    correlations = data.select_dtypes(include="number").corr(method="pearson")
    figure, axis = plt.subplots(figsize=(12, 9))
    sns.heatmap(
        correlations, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1,
        center=0, square=True, ax=axis,
    )
    figure.tight_layout()
    show_figure(figure)
    st.caption(
        "Корреляция Пирсона: от −1 до 1. Включена целевая цена selling_price. "
        "Коэффициент показывает линейную связь, но не доказывает причинность; "
        "его величина может зависеть от выбросов и заполнения пропусков."
    )


def show_predictions(artifact):
    st.header("Прогноз стоимости по CSV")
    st.write(
        "Загрузите CSV в формате исходных данных. Цена selling_price не нужна. "
        "Используйте полное название автомобиля в name и исходные английские "
        "названия категорий."
    )
    with st.expander("Формат данных и ограничения"):
        st.code(", ".join(RAW_COLUMNS), language="text")
        st.write(
            "Разделитель — запятая, кодировка UTF-8. Числовые пропуски заполняются "
            "медианами обучающей выборки. Строковые категории должны быть заполнены. "
            "mileage, engine и max_power допускают единицы измерения, "
            "например 23.4 kmpl, 1248 CC, 74 bhp. torque: 190Nm@ 2000rpm. "
            "Для очищенных данных можно дополнительно передать max_torque_rpm. "
            "Не более 10 000 строк."
        )
    example = pd.read_csv(ROOT / "data" / "cars_train.csv", nrows=3)[RAW_COLUMNS]
    st.download_button(
        "Скачать пример CSV", example.to_csv(index=False).encode("utf-8"),
        file_name="cars_example.csv", mime="text/csv",
    )
    uploaded = st.file_uploader("CSV с автомобилями", type=["csv"])
    if uploaded is None:
        return
    try:
        data = pd.read_csv(uploaded)
        predictions, unknown = predict_prices(data, artifact)
    except (ValueError, KeyError, TypeError, UnicodeError, pd.errors.ParserError) as error:
        st.error(f"Не удалось обработать CSV: {error}")
        return
    if unknown:
        st.warning(
            "Есть категории, которых не было при обучении. Они закодированы нулями; "
            "качество таких прогнозов может быть ниже."
        )
    if (predictions < 0).any():
        st.warning(
            "Модель выдала отрицательные цены для некоторых строк. "
            "Это ограничение линейной регрессии; такие прогнозы нельзя считать оценкой стоимости."
        )
    result = data.copy()
    result["predicted_price"] = predictions
    st.success(f"Получено прогнозов: {len(result)}")
    st.dataframe(result, hide_index=True)
    st.download_button(
        "Скачать прогнозы", result.to_csv(index=False).encode("utf-8"),
        file_name="car_predictions.csv", mime="text/csv",
    )
    st.caption("Прогноз ориентировочный: модель не учитывает состояние, регион и историю ДТП.")


def show_coefficients(artifact):
    st.header("Коэффициенты обученной Ridge")
    model = artifact["model"]
    table = pd.DataFrame({
        "Признак": model.named_steps["preprocessor"].get_feature_names_out(),
        "Коэффициент": model.named_steps["model"].coef_,
    })
    table["Модуль"] = table["Коэффициент"].abs()
    count = st.slider("Число признаков с наибольшим модулем веса", 5, 40, 10)
    top = table.nlargest(count, "Модуль").sort_values("Коэффициент")
    figure, axis = plt.subplots(figsize=(11, max(5, count * 0.3)))
    axis.barh(
        top["Признак"], top["Коэффициент"],
        color=["#cc6677" if value < 0 else "#4477aa" for value in top["Коэффициент"]],
    )
    axis.axvline(0, color="gray", linewidth=0.8)
    axis.set_xlabel("Коэффициент после стандартизации")
    figure.tight_layout()
    show_figure(figure)
    st.write(
        "Все признаки, включая OHE, стандартизованы. Коэффициент описывает изменение "
        "прогноза при увеличении преобразованного признака на одно стандартное "
        "отклонение train при фиксированных остальных признаках. "
    )
    st.dataframe(table.sort_values("Модуль", ascending=False), hide_index=True)


def main():
    st.set_page_config(page_title="Оценка стоимости автомобиля", layout="wide")
    st.title("Оценка стоимости автомобиля")
    artifact = load_artifact()
    st.caption(
        "Ridge, alpha=100 · Новые признаки + логарифм пробега + модель автомобиля "
        "+ владелец/дилер. Модель загружается из model.pickle без переобучения."
    )
    eda_tab, prediction_tab, coefficient_tab = st.tabs(
        ["Исследование данных", "Прогноз стоимости", "Коэффициенты модели"]
    )
    with eda_tab:
        show_eda()
    with prediction_tab:
        show_predictions(artifact)
    with coefficient_tab:
        show_coefficients(artifact)


if __name__ == "__main__":
    main()
