import json
from pathlib import Path

import pandas as pd
import streamlit as st

from inference import FEATURE_COLUMNS, load_model, predict_prices
from charts import coefficient_chart, coefficient_table, price_by_power, price_by_transmission, price_histogram


EXAMPLE_CSV = Path(__file__).with_name("examples") / "cars.csv"


@st.cache_resource
def get_model():
    return load_model()


def show_forecast():
    st.write("Загрузите CSV с характеристиками автомобилей, чтобы получить прогноз цены для каждой строки.")

    st.download_button(
        "Скачать пример CSV",
        data=EXAMPLE_CSV.read_bytes(),
        file_name="cars.csv",
        mime="text/csv",
    )
    uploaded = st.file_uploader("CSV с автомобилями", type="csv", help="Кодировка UTF-8, разделитель — запятая.")
    try:
        cars = pd.read_csv(EXAMPLE_CSV if uploaded is None else uploaded)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError):
        st.error("Не удалось прочитать файл. Используйте CSV в кодировке UTF-8 с запятыми, как в примере.")
        return

    missing = [column for column in FEATURE_COLUMNS if column not in cars]
    if missing:
        st.error("В CSV не хватает столбцов: " + ", ".join(missing))
        return
    if cars.empty:
        st.warning("В файле есть заголовок. Добавьте хотя бы одну строку с автомобилем.")
        return

    try:
        prices = predict_prices(cars, get_model())
    except (TypeError, ValueError) as error:
        st.error(f"Не удалось рассчитать цену. Проверьте данные в CSV. {error}")
        return

    results = cars.assign(predicted_selling_price=prices)
    st.subheader("Прогноз для примера" if uploaded is None else "Прогноз для вашего файла")
    st.dataframe(
        results[["predicted_selling_price", *FEATURE_COLUMNS]],
        hide_index=True,
        column_config={
            "predicted_selling_price": st.column_config.NumberColumn("Прогноз цены", format="%.0f")
        },
    )
    st.download_button(
        "Скачать прогнозы",
        data=results.to_csv(index=False).encode("utf-8-sig"),
        file_name="predictions.csv",
        mime="text/csv",
    )


def show_eda():
    summary = json.loads(Path(__file__).with_name("eda_summary.json").read_text(encoding="utf-8"))
    cars = f"{summary['cars']:,}".replace(",", " ")
    median = f"{summary['median_price']:,.0f}".replace(",", " ")
    st.subheader("Распределение цен")
    st.caption(f"Обучающая выборка после удаления повторов содержит {cars} автомобилей. Медиана цены — {median}.")
    st.altair_chart(price_histogram(summary), width="stretch")
    left, right = st.columns(2)
    with left:
        st.subheader("Мощность и цена")
        known_power = f"{sum(band['cars'] for band in summary['power_prices']):,}".replace(",", " ")
        st.caption(
            f"Мощность известна у {known_power} автомобилей. Точка показывает медиану цены, "
            "отрезок охватывает средние 50% цен в группе."
        )
        st.altair_chart(price_by_power(summary), width="stretch")
    with right:
        st.subheader("Цена по коробке передач")
        st.caption("Столбцы показывают медианные цены. Наведите курсор, чтобы увидеть размер каждой группы.")
        st.altair_chart(price_by_transmission(summary), width="stretch")


def show_coefficients():
    pipeline = get_model()["pipeline"]
    table = coefficient_table(pipeline)
    st.subheader("Коэффициенты Ridge")
    st.write(
        "При прочих равных числовой коэффициент показывает, как меняется прогноз при росте признака "
        "на одно стандартное отклонение. Для категории сравнение идёт с базовым значением, "
        "указанным в подсказке."
    )
    group = st.radio("Группа признаков", ["Все", "Числовые", "Категориальные"], horizontal=True)
    numeric = table["feature"].str.startswith("numeric__")
    if group == "Числовые":
        table = table[numeric]
    elif group == "Категориальные":
        table = table[~numeric]
    st.altair_chart(coefficient_chart(table), width="stretch")
    intercept = f"{pipeline.named_steps['model'].intercept_:,.0f}".replace(",", " ")
    st.caption(f"Свободный член модели — {intercept}. Черта на графике отмечает нулевой коэффициент.")


def main():
    st.set_page_config(page_title="Прогноз цены автомобиля", layout="wide")
    st.title("Прогноз цены автомобиля")
    prediction, analysis, weights = st.tabs(["Прогноз по CSV", "Анализ данных", "Коэффициенты модели"])
    with prediction:
        show_forecast()
    with analysis:
        show_eda()
    with weights:
        show_coefficients()


if __name__ == "__main__":
    main()
