import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

with open('model.pickle', 'rb') as f:
    data = pickle.load(f)

model = data['model']
encoder = data['encoder']
df = pd.read_csv('cars.csv')

st.title('Car Price Prediction')

page = st.sidebar.radio('Раздел', ['Анализ данных', 'Предсказание цены', 'Коэффициенты модели'])

if page == 'Анализ данных':
    st.header('Анализ данных')
    st.dataframe(df.head(10))
    st.write('Количество автомобилей:', len(df))
    
    fig, ax = plt.subplots()
    sns.histplot(df['selling_price'], bins=50, ax=ax)
    ax.set_title('Распределение цен')
    st.pyplot(fig)
    
    fig, ax = plt.subplots()
    sns.boxplot(data=df, x='transmission', y='selling_price', ax=ax)
    ax.set_title('Цена и тип коробки передач')
    st.pyplot(fig)
    
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.heatmap(df.corr(numeric_only=True), annot=True, fmt='.2f', cmap='coolwarm', ax=ax)
    ax.set_title('Корреляции признаков')
    st.pyplot(fig)

elif page == 'Предсказание цены':
    st.header('Введите характеристики автомобиля')
    
    year = st.number_input('Год выпуска', min_value=1900, value=2014)
    km = st.number_input('Пробег, км', min_value=0, value=70000)
    mileage = st.number_input('Топливная экономичность, км/л или км/кг', min_value=0.0, value=19.37)
    engine = st.number_input('Объём двигателя, CC', min_value=1, value=1248)
    power = st.number_input('Мощность, bhp', min_value=1.0, value=81.86)
    
    fuel = st.selectbox('Топливо', encoder.categories_[0])
    seller = st.selectbox('Тип продавца', encoder.categories_[1])
    transmission = st.selectbox('Коробка передач', encoder.categories_[2])
    owner = st.selectbox('Владелец', encoder.categories_[3])
    seats = st.selectbox('Количество мест', encoder.categories_[4], index=2)

    if st.button('Предсказать цену'):
        car = pd.DataFrame({
            'year': [year],
            'km_driven': [km],
            'mileage': [mileage],
            'engine': [engine],
            'max_power': [power],
            'fuel': [fuel],
            'seller_type': [seller],
            'transmission': [transmission],
            'owner': [owner],
            'seats': [seats]
        })
    
        cols = ['fuel', 'seller_type', 'transmission', 'owner', 'seats']
        car[encoder.get_feature_names_out(cols)] = encoder.transform(car[cols])
        car = car.drop(columns=cols)
        car = car[data['columns']]
    
        price = model.predict(car)[0]
        st.success(f'Предсказанная цена: {price:,.0f}')

else:
    st.header('Коэффициенты Ridge')
    
    coef = pd.Series(model.named_steps['ridge'].coef_, index=data['columns'])
    coef = coef.sort_values()
    
    fig, ax = plt.subplots(figsize=(10, 8))
    coef.plot.barh(ax=ax)
    ax.set_title('Коэффициенты стандартизированных признаков')
    st.pyplot(fig)
    st.dataframe(coef)
