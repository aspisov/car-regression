import pickle
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.compose import TransformedTargetRegressor

from features import RAW

ROOT = Path(__file__).parent


@st.cache_resource
def load_model():
    with (ROOT / "model.pickle").open("rb") as file:
        return pickle.load(file)


@st.cache_data
def training_data():
    df = pd.read_csv(ROOT / "data/cars_train.csv")
    return df.drop_duplicates(RAW)


st.set_page_config(page_title="Цена автомобиля")
st.title("Цена автомобиля")
model = load_model()
df = training_data()
forecast, data, weights = st.tabs(["Прогноз", "Данные", "Коэффициенты"])

with forecast:
    example = df[RAW].head(3)
    st.download_button("Скачать пример CSV", example.to_csv(index=False).encode(),
                       "example.csv", "text/csv")
    upload = st.file_uploader("Загрузите CSV с характеристиками машин", type="csv")
    if upload is None:
        st.caption("Показан прогноз для примера.")
    try:
        cars = pd.read_csv(upload) if upload is not None else example
        missing = [col for col in RAW if col not in cars]
        if missing:
            st.error("Отсутствуют столбцы: " + ", ".join(missing))
        elif cars.empty:
            st.error("Файл пуст.")
        else:
            cars = cars[RAW].copy()
            for col in ["year", "km_driven", "seats"]:
                cars[col] = pd.to_numeric(cars[col], errors="raise")
            prices = model.predict(cars)
            result = cars.assign(predicted_price=prices.round(0))
            st.dataframe(result, hide_index=True)
            st.download_button("Скачать прогноз", result.to_csv(index=False).encode(),
                               "predictions.csv", "text/csv")
    except (ValueError, UnicodeError) as error:
        st.error(f"Проверьте содержимое CSV: {error}")

with data:
    st.subheader("Медианная цена по году выпуска")
    st.line_chart(df.groupby("year").selling_price.median(), y_label="Цена")
    st.subheader("Медианная цена по коробке передач")
    st.bar_chart(df.groupby("transmission").selling_price.median(), y_label="Цена")
    st.caption("Использованы объявления из train после удаления повторов.")

with weights:
    logarithmic = isinstance(model, TransformedTargetRegressor)
    pipeline = model.regressor_ if logarithmic else model
    names = pipeline["prep"].get_feature_names_out()
    coef = pd.Series(pipeline["ridge"].coef_, index=names, name="Коэффициент")
    st.subheader("Наибольшие коэффициенты по модулю")
    st.bar_chart(coef.loc[coef.abs().nlargest(15).index], horizontal=True, sort=False)
    units = "логарифма цены" if logarithmic else "цены"
    st.caption(f"Коэффициенты даны в единицах {units}. Числовые признаки стандартизованы. "
               "Для категорий показаны веса индикаторов.")
