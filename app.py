"""Streamlit dashboard for two CSV files with used car price predictions."""

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from car_price.predictions import distribution, read_prices

EXAMPLES = Path(__file__).parent / "examples"
LABELS = ["Базовая", "Новая"]
COLORS = ["#3564C4", "#008778"]


def number(value):
    return f"{value:,.0f}".replace(",", " ")


st.set_page_config(page_title="Цены автомобилей", layout="wide")
st.title("Прогнозы цен автомобилей")
source = st.radio("Источник", ["Пример", "Загрузить CSV"], horizontal=True, label_visibility="collapsed")
if source == "Пример":
    st.caption(
        "Базовая выборка — автомобили до 2015 года выпуска. Новая — с 2015 года. "
        "Сравниваем группы машин из одного тестового набора, а не цены в разные годы."
    )
    files = [EXAMPLES / "baseline.csv", EXAMPLES / "new.csv"]
else:
    st.caption("CSV в UTF-8 с полем predicted_price. Разделитель — запятая, дробная часть через точку.")
    files = [
        column.file_uploader(f"{label} выборка", type="csv")
        for column, label in zip(st.columns(2), LABELS)
    ]
    if any(file is None for file in files):
        st.info("Добавьте оба файла для сравнения.")
        st.stop()

samples = {}
for label, file in zip(LABELS, files):
    try:
        samples[label] = read_prices(file)
    except (ValueError, OSError) as error:
        st.error(f"{label} выборка. {error}")
        st.stop()

base, new = samples.values()
change = new.median() - base.median()
cards = st.columns(4)
cards[0].metric("Базовая · объявлений", number(len(base)), border=True)
cards[1].metric("Новая · объявлений", number(len(new)), border=True)
cards[2].metric("Базовая · медиана", number(base.median()), border=True)
cards[3].metric("Новая · медиана", number(new.median()), border=True)
if change == 0:
    st.write("Медианы прогнозов совпадают.")
else:
    direction = "выше" if change > 0 else "ниже"
    difference = f"{abs(change):,.2f}".replace(",", " ").replace(".", ",")
    st.write(f"Медиана прогнозов в новой выборке **{direction} на {difference}**.")

color = alt.Color("sample:N", title=None, scale=alt.Scale(domain=LABELS, range=COLORS),
                  legend=alt.Legend(orient="top"))
left, right = st.columns(2, gap="large")
with left:
    st.subheader("Ценовые диапазоны")
    st.caption("Доля объявлений внутри каждой выборки")
    bins = st.session_state.get("bins", 10)
    data = distribution(samples, bins)
    bars = alt.Chart(data).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("start:O", title="Нижняя граница цены", sort="ascending",
                axis=alt.Axis(format=",.0f", labelAngle=-40)),
        xOffset=alt.XOffset("sample:N", sort=LABELS),
        y=alt.Y("share:Q", title="Доля", axis=alt.Axis(format=".0%")),
        color=color,
        tooltip=[alt.Tooltip("sample:N", title="Выборка"),
                 alt.Tooltip("start:Q", title="От", format=",.2f"),
                 alt.Tooltip("end:Q", title="До", format=",.2f"),
                 alt.Tooltip("count:Q", title="Объявлений"),
                 alt.Tooltip("share:Q", title="Доля", format=".1%")],
    )
    st.altair_chart(bars.properties(height=270), width="stretch")
    st.slider("Число диапазонов", 5, 20, 10, key="bins")

with right:
    st.subheader("Цены по процентилям")
    st.caption("На отметке 50% показана медиана, на 90% — порог самых дорогих 10%")
    points = pd.DataFrame(
        [(label, p, value) for label, prices in samples.items()
         for p, value in prices.quantile([.05, .1, .25, .5, .75, .9, .95]).items()],
        columns=["sample", "percentile", "price"],
    )
    lines = alt.Chart(points).mark_line(point=True, strokeWidth=3).encode(
        x=alt.X("percentile:Q", title="Процентиль", axis=alt.Axis(format=".0%")),
        y=alt.Y("price:Q", title="Цена", axis=alt.Axis(format=",.0f")),
        color=color,
        tooltip=[alt.Tooltip("sample:N", title="Выборка"),
                 alt.Tooltip("percentile:Q", title="Процентиль", format=".0%"),
                 alt.Tooltip("price:Q", title="Цена", format=",.2f")],
    )
    st.altair_chart(lines.properties(height=270), width="stretch")

st.subheader("Сводка по выборкам")
summary = pd.DataFrame([{
    "Выборка": name, "Объявлений": len(prices), "Минимум": prices.min(),
    "Среднее": prices.mean(), "Медиана": prices.median(),
    "90-й процентиль": prices.quantile(.9), "Максимум": prices.max(),
} for name, prices in samples.items()])
st.dataframe(summary.round(2), hide_index=True, width="stretch")
st.caption("Все суммы приведены в единицах исходных файлов. Сравнение прогнозов без фактических цен не измеряет качество модели.")
