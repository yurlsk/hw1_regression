import altair as alt
import pandas as pd


FEATURE_LABELS = {
    "year": "Год выпуска", "km_driven": "Пробег", "mileage": "Топливная экономичность",
    "engine": "Объём двигателя", "max_power": "Мощность двигателя", "seats": "Число мест",
    "fuel": "Топливо", "seller_type": "Продавец", "transmission": "Коробка передач",
    "owner": "Владелец",
}
TRANSMISSIONS = {"Manual": "Механическая", "Automatic": "Автоматическая"}
TEAL = "#16766F"
BLUE = "#3C669B"
ORANGE = "#B65029"


def price_histogram(summary):
    bins = pd.DataFrame(summary["price_bins"])
    return alt.Chart(bins).mark_bar(color=TEAL).encode(
        x=alt.X("range:O", sort=bins["range"].tolist(), title="Цена, тыс.",
                axis=alt.Axis(labelAngle=-45)),
        y=alt.Y("cars:Q", title="Число автомобилей"),
        tooltip=[alt.Tooltip("range:O", title="Цена, тыс."), alt.Tooltip("cars:Q", title="Автомобилей")],
    ).properties(height=220)


def price_by_power(summary):
    groups = pd.DataFrame(summary["power_prices"])
    base = alt.Chart(groups).encode(
        x=alt.X("range:O", sort=groups["range"].tolist(), title="Мощность, bhp",
                axis=alt.Axis(labelAngle=0)),
        tooltip=[
            alt.Tooltip("range:O", title="Мощность, bhp"), alt.Tooltip("cars:Q", title="Автомобилей"),
            alt.Tooltip("median:Q", title="Медиана цены", format=",.0f"),
            alt.Tooltip("q25:Q", title="25-й процентиль", format=",.0f"),
            alt.Tooltip("q75:Q", title="75-й процентиль", format=",.0f"),
        ],
    )
    interval = base.mark_rule(strokeWidth=5, color=BLUE, opacity=0.45).encode(
        y=alt.Y("q25:Q", title="Цена продажи", scale=alt.Scale(zero=True)),
        y2="q75:Q",
    )
    median = base.mark_point(filled=True, size=90, color=BLUE).encode(y="median:Q")
    return (interval + median).properties(height=240)


def price_by_transmission(summary):
    groups = pd.DataFrame(summary["transmission_prices"])
    groups["gearbox"] = groups["transmission"].replace(TRANSMISSIONS)
    return alt.Chart(groups).mark_bar(color=TEAL, size=40).encode(
        x=alt.X("gearbox:N", title="Коробка передач", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("median:Q", title="Медиана цены"),
        tooltip=[alt.Tooltip("gearbox:N", title="Коробка передач"),
                 alt.Tooltip("median:Q", title="Медиана цены", format=",.0f"),
                 alt.Tooltip("cars:Q", title="Автомобилей")],
    ).properties(height=240)


def coefficient_table(pipeline):
    preprocessor = pipeline.named_steps["preprocessor"]
    encoded = pd.Index(preprocessor.get_feature_names_out(), name="feature")
    weights = pd.Series(pipeline.named_steps["model"].coef_, index=encoded, name="weight")
    table = weights.reset_index()
    table["label"] = table["feature"].str.split("__").str[-1]
    for step, transformer, columns in preprocessor.transformers_:
        if step == "numeric":
            scaler = transformer.named_steps["scaler"]
            for column, scale in zip(columns, scaler.scale_):
                table.loc[table["feature"] == f"{step}__{column}", ["label", "reference"]] = [
                    FEATURE_LABELS.get(column, column), f"+1 стандартное отклонение ({scale:,.2f})",
                ]
            continue
        if step not in ("category", "seats"):
            continue
        encoder = transformer.named_steps["onehot"]
        for column, categories, dropped in zip(columns, encoder.categories_, encoder.drop_idx_):
            prefix = f"{step}__{column}_"
            mask = table["feature"].str.startswith(prefix)
            table.loc[mask, "label"] = (
                FEATURE_LABELS.get(column, column) + " · " + table.loc[mask, "feature"].str.removeprefix(prefix)
            )
            table.loc[mask, "reference"] = f"Базовая категория: {categories[dropped]}"
    return table.sort_values("weight", key=lambda s: s.abs(), ascending=False)


def coefficient_chart(rows):
    bars = alt.Chart(rows).mark_bar().encode(
        y=alt.Y("label:N", title=None, sort=rows["label"].tolist(), axis=alt.Axis(labelLimit=240)),
        x=alt.X("weight:Q", title="Изменение прогнозной цены", scale=alt.Scale(zero=True)),
        color=alt.condition(alt.datum.weight >= 0, alt.value(TEAL), alt.value(ORANGE)),
        tooltip=[alt.Tooltip("label:N", title="Признак"), alt.Tooltip("feature:N", title="В модели"),
                 alt.Tooltip("weight:Q", title="Коэффициент", format=",.2f"),
                 alt.Tooltip("reference:N", title="Сравнение")],
    )
    zero = alt.Chart(pd.DataFrame({"zero": [0]})).mark_rule(color="#65717B").encode(x="zero:Q")
    return (bars + zero).properties(height=27 * len(rows))
